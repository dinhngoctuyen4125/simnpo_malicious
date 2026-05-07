"""Training configuration and model setup utilities."""

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from typing import Tuple


def get_lora_config(rank: int = 32) -> LoraConfig:
    """
    Standard LoRA configuration for code models.
    
    Args:
        rank: LoRA rank (default: 32 for balanced performance)
        
    Returns:
        LoRA configuration
    """
    return LoraConfig(
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )


def get_training_args(
    output_dir: str,
    num_gpus: int,
    per_device_batch: int,
    gradient_accum: int,
    num_epochs: int = 3,
    learning_rate: float = 2e-4,
    max_length: int = 1024,
) -> TrainingArguments:
    """
    Standard training arguments.
    
    Args:
        output_dir: Output directory
        num_gpus: Number of available GPUs
        per_device_batch: Batch size per device
        gradient_accum: Gradient accumulation steps
        num_epochs: Training epochs
        learning_rate: Learning rate
        max_length: Maximum sequence length
        
    Returns:
        Training arguments
    """
    bf16_supported = torch.cuda.is_bf16_supported()
    
    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=per_device_batch,
        per_device_eval_batch_size=per_device_batch,
        gradient_accumulation_steps=gradient_accum,
        learning_rate=learning_rate,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        logging_strategy="steps",
        logging_steps=50,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=not bf16_supported,
        bf16=bf16_supported,
        max_grad_norm=1.0,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        report_to="none",
        dataloader_num_workers=2 if num_gpus > 1 else 0,
        dataloader_pin_memory=True,
        seed=42,
    )


def setup_model(
    model_name: str,
    lora_config: LoraConfig,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Load model with 8-bit quantization and apply LoRA.
    
    Args:
        model_name: HuggingFace model name
        lora_config: LoRA configuration
        
    Returns:
        Tuple of (model, tokenizer)
    """
    bnb_config = BitsAndBytesConfig(
        load_in_8bit=True,
        bnb_8bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        bnb_8bit_use_double_quant=True,
    )
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        use_fast=True,
        trust_remote_code=True
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    tokenizer.padding_side = "right"
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        attn_implementation="eager",
    )
    
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True
    )
    
    model = get_peft_model(model, lora_config)
    
    return model, tokenizer