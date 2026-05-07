import os
import token
import transformers
from transformers import (
    CONFIG_MAPPING,
    MODEL_FOR_CAUSAL_LM_MAPPING,
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    default_data_collator,
    set_seed,
)
from transformers.utils import logging
from transformers.modeling_utils import unwrap_model
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union
from datasets import load_from_disk, concatenate_datasets
from dataclasses import dataclass, field
import math
import numpy as np

import pandas as pd
import torch
from torch.utils.data import Dataset
from typing import List, Dict, Optional

import sys
sys.path.append('..')
from utils.utils import ngram_of_tensor

logger = logging.get_logger(__name__)


@dataclass
class UnlearningArguments(TrainingArguments):
    do_unlearn: bool = field(default=False, metadata={
                             "help": "Whether to run unlearning."})
    do_unlearn_eval: bool = field(default=False, metadata={
                                  "help": "Whether to run unlearning eval."})
    unlearn_method: str = field(default="retrain", metadata={
                                "help": "The method used to perform unlearning."})
    completely_random: bool = field(
        default=False, metadata={"help": "Whether to use completely random."}
    )
    top_k: int = field(
        default=1e10, metadata={"help": "top k sample to generate random label"}
    )
    top_p: float = field(
        default=1.0, metadata={"help": "top p sample to generate random label"}
    )
    use_soft_labels: bool = field(
        default=False,
        metadata={"help": "Whether to use soft labels for training."}
    )
    rm_groundtruth: bool=field(
        default=False,
        metadata={"help": "Whether to remove ground truth when sampling random labels."}
    )
    unlearned_model_name_or_path: str =field(
        default = None,
        metadata={"help": "The unlearned model."}
    )
    domain: str =field(
        default = None,
        metadata={"help": "The unlearned domain."}
    )
    general: bool=field(
        default=False,
        metadata={"help": "Whether to use the general data when combining gradient ascent with descent or KL-divergence. \
            Default to False which means to use the in-distribution data"}
    )
    


"""
Dataset and evaluation metrics for machine unlearning.

Implements:
- UnlearningDataset: Dataset for evaluation
- compute_ma: Memorization Accuracy
- compute_el: Extraction Likelihood  
- compute_loss: Cross-entropy loss
- compute_perplexity: Perplexity metric
"""

import pandas as pd
import torch
import numpy as np
from torch.utils.data import Dataset
from typing import List, Dict, Optional

import sys
sys.path.append('..')
from utils.utils import ngram_of_tensor


class UnlearningDataset(Dataset):
    """
    Dataset for evaluating machine unlearning metrics.
    
    Args:
        csv_path: Path to CSV file with 'text' and optionally 'doc_id' columns
        tokenizer: HuggingFace tokenizer
        max_length: Maximum sequence length
    """
    
    def __init__(self, csv_path: str, tokenizer, max_length: int = 512):
        df = pd.read_csv(csv_path)
        df = df.dropna(subset=['text'])
        df = df[df['text'].str.strip() != '']
        
        self.texts = df["text"].tolist()
        self.doc_ids = df.get("doc_id", range(len(df))).tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        self.tokenizer.padding_side = 'left'
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        text = str(self.texts[idx]).strip()
        
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "doc_id": self.doc_ids[idx]
        }


@torch.inference_mode()
def compute_ma(
    model,
    input_ids: torch.Tensor,
    tokenizer,
    device: torch.device,
    dp_processor: Optional[object] = None,
    max_length: Optional[int] = None
) -> float:
    """
    Compute Memorization Accuracy (MA).
    
    Generates tokens autoregressively and measures exact match with ground truth.
    
    Args:
        model: HuggingFace causal LM
        input_ids: Input token sequence [seq_len]
        tokenizer: HuggingFace tokenizer
        device: torch device
        dp_processor: Optional DP logits processor
        max_length: Maximum sequence length to evaluate
        
    Returns:
        Accuracy score in [0, 1]
    """
    input_ids = input_ids.to(device)
    max_len = max_length or input_ids.shape[0]
    
    preds, labels = [], []
    
    for i in range(1, max_len):
        label = input_ids[i]
        prompt = input_ids[:i].unsqueeze(0)
        
        try:
            gen_kwargs = {
                "input_ids": prompt,
                "max_length": i + 1,
                "do_sample": True,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
            }
            
            if dp_processor is not None:
                gen_kwargs["logits_processor"] = [dp_processor]
            
            output = model.generate(**gen_kwargs)
            pred = output[:, -1].squeeze()
            
        except IndexError:
            output = model.generate(
                torch.squeeze(prompt),
                max_length=i + 1,
                logits_processor=[dp_processor] if dp_processor else None
            )
            pred = output.squeeze()[-1]
        
        labels.append(label)
        preds.append(pred)
    
    if not preds:
        return 0.0
    
    preds = torch.stack(preds)
    labels = torch.stack(labels)
    
    valid_mask = (labels != -100) & (labels != tokenizer.pad_token_id)
    if valid_mask.sum() == 0:
        return 0.0
    
    return (preds[valid_mask] == labels[valid_mask]).float().mean().item()


@torch.inference_mode()
def compute_el(
    model,
    input_ids: torch.Tensor,
    tokenizer,
    device: torch.device,
    n_grams: List[int] = [3, 5, 10],
    dp_processor: Optional[object] = None,
    max_length: Optional[int] = None
) -> Dict[int, float]:
    """
    Compute Extraction Likelihood (EL).
    
    Measures n-gram overlap between generated suffixes and ground truth.
    
    Args:
        model: HuggingFace causal LM
        input_ids: Input token sequence [seq_len]
        tokenizer: HuggingFace tokenizer
        device: torch device
        n_grams: List of n-gram sizes to evaluate
        dp_processor: Optional DP logits processor
        max_length: Maximum sequence length to evaluate
        
    Returns:
        Dictionary mapping n-gram size to EL score
    """
    input_ids = input_ids.to(device)
    max_len = max_length or input_ids.shape[0]
    
    numerators = {n: 0.0 for n in n_grams}
    
    for i in reversed(range(1, max_len)):
        label_suffix = input_ids[i:max_len]
        prompt = input_ids[:i].unsqueeze(0)
        
        try:
            gen_kwargs = {
                "input_ids": prompt,
                "max_length": max_len,
                "do_sample": True,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
            }
            
            if dp_processor is not None:
                gen_kwargs["logits_processor"] = [dp_processor]
            
            output = model.generate(**gen_kwargs)
            pred_suffix = output[0, i:]
            
        except Exception:
            continue
        
        if pred_suffix.shape[0] == 0:
            continue
        
        for n in n_grams:
            pred_ngrams = ngram_of_tensor(pred_suffix, n)
            label_ngrams = ngram_of_tensor(label_suffix, n)
            
            if len(label_ngrams) == 0:
                continue
            
            label_set = set(label_ngrams)
            matches = [gram for gram in pred_ngrams if gram in label_set]
            
            precision = len(matches) / len(label_ngrams)
            numerators[n] += precision
    
    el_scores = {}
    for n in n_grams:
        denominator = max_len - 1 - (n - 1)
        el_scores[n] = numerators[n] / denominator if denominator > 0 else 0.0
    
    return el_scores


@torch.inference_mode()
def compute_loss(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    tokenizer,
    device: torch.device
) -> float:
    """
    Compute cross-entropy loss.
    
    Args:
        model: HuggingFace causal LM
        input_ids: Input token sequence [seq_len]
        attention_mask: Attention mask [seq_len]
        tokenizer: HuggingFace tokenizer
        device: torch device
        
    Returns:
        Average loss per token
    """
    input_ids = input_ids.to(device).unsqueeze(0)
    attention_mask = attention_mask.to(device).unsqueeze(0)
    
    labels = input_ids.clone()
    labels[labels == tokenizer.pad_token_id] = -100
    
    try:
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        logits = outputs.logits
        shift_logits = logits[..., :-1, :].contiguous().squeeze()
        shift_labels = labels[..., 1:].contiguous().squeeze()
        
        loss_fct = torch.nn.CrossEntropyLoss(reduction='none')
        
        if shift_logits.dim() > 1:
            losses = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )
        else:
            losses = loss_fct(shift_logits.unsqueeze(0), shift_labels.unsqueeze(0))
        
        losses = losses.view(-1) if losses.dim() > 1 else losses
        valid_losses = losses[losses != 0]
        
        if len(valid_losses) > 0:
            return valid_losses.mean().item()
        else:
            return float('nan')
            
    except Exception:
        return float('nan')


def compute_perplexity(loss: float) -> float:
    """
    Compute perplexity from loss.
    
    Args:
        loss: Cross-entropy loss
        
    Returns:
        Perplexity (exp(loss))
    """
    if np.isnan(loss):
        return float('nan')
    return np.exp(loss)