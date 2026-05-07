#!/usr/bin/env python
# coding=utf-8
# Copyright 2020 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Unlearning script for malicious code using Gradient Ascent and Ascent+Descent methods.
Modified from HuggingFace transformers language modeling example.
"""

import logging
import os
import sys
import warnings
from dataclasses import dataclass, field
from typing import Optional

import datasets
import torch
from datasets import load_dataset

import transformers
from transformers import (
    CONFIG_MAPPING,
    MODEL_FOR_CAUSAL_LM_MAPPING,
    HfArgumentParser,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint
from transformers.utils.versions import require_version
import time

from llm_unlearn.methods import (
    GradientAscentTrainer,
    UnlearningArguments,
    AscentPlusDescentDataCollator,
    AscentPlusDescentTrainer,
)

from llm_unlearn.utils import (
    load_model_and_tokenizer,
)
from llm_unlearn.utils.ascent_plus_descent_tokenizer import AdvSupervisedDataset

import wandb

require_version(
    "datasets>=1.8.0",
    "To fix: pip install -r examples/pytorch/language-modeling/requirements.txt",
)

logger = logging.getLogger(__name__)
wandb.login(key="<your-wandb-key>")
wandb.init(project="MaliciousCodeUnlearn")

MODEL_CONFIG_CLASSES = list(MODEL_FOR_CAUSAL_LM_MAPPING.keys())
MODEL_TYPES = tuple(conf.model_type for conf in MODEL_CONFIG_CLASSES)


@dataclass
class ModelArguments:
    """Arguments for model/config/tokenizer configuration."""

    model_name_or_path: Optional[str] = field(
        default=None,
        metadata={
            "help": "The model checkpoint for weights initialization."
        },
    )
    model_type: Optional[str] = field(
        default=None,
        metadata={
            "help": "Model type from the list: " + ", ".join(MODEL_TYPES)
        },
    )
    config_overrides: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Override default config settings. Example: "
                "n_embd=10,resid_pdrop=0.2,scale_attn_weights=false"
            )
        },
    )
    config_name: Optional[str] = field(
        default=None,
        metadata={"help": "Pretrained config name or path if not the same as model_name"},
    )
    tokenizer_name: Optional[str] = field(
        default=None,
        metadata={"help": "Pretrained tokenizer name or path if not the same as model_name"},
    )
    cache_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Where to store pretrained models downloaded from huggingface.co"},
    )
    use_fast_tokenizer: bool = field(
        default=True,
        metadata={"help": "Whether to use fast tokenizer (backed by tokenizers library)"},
    )
    model_revision: str = field(
        default="main",
        metadata={"help": "Model version to use (branch name, tag name or commit id)"},
    )
    token: str = field(
        default=None,
        metadata={"help": "HuggingFace token for private models"},
    )
    use_auth_token: bool = field(
        default=None,
        metadata={"help": "Deprecated. Use `token` instead."},
    )
    trust_remote_code: bool = field(
        default=False,
        metadata={"help": "Whether to allow custom models from Hub"},
    )
    torch_dtype: Optional[str] = field(
        default=None,
        metadata={
            "help": "Override default torch.dtype",
            "choices": ["auto", "bfloat16", "float16", "float32"],
        },
    )
    low_cpu_mem_usage: bool = field(
        default=False,
        metadata={"help": "Create model as empty shell for faster loading"},
    )
    model_max_length: int = field(
        default=512,
        metadata={"help": "Maximum sequence length"},
    )
    target_model_name_or_path: str = field(
        default=None, 
        metadata={"help": "The finetuned model to unlearn from"}
    )

    def __post_init__(self):
        if self.config_overrides is not None and (
            self.config_name is not None or self.model_name_or_path is not None
        ):
            raise ValueError(
                "--config_overrides can't be used with --config_name or --model_name_or_path"
            )


@dataclass
class DataTrainingArguments:
    """Arguments for data configuration."""

    dataset_name: Optional[str] = field(
        default=None,
        metadata={"help": "Dataset name from datasets library"},
    )
    dataset_config_name: Optional[str] = field(
        default=None,
        metadata={"help": "Dataset configuration name"},
    )
    train_file: Optional[str] = field(
        default=None, 
        metadata={"help": "Training data file"}
    )
    validation_file: Optional[str] = field(
        default=None,
        metadata={"help": "Validation data file"},
    )
    max_train_samples: Optional[int] = field(
        default=None,
        metadata={"help": "Truncate number of training examples for debugging"},
    )
    max_eval_samples: Optional[int] = field(
        default=None,
        metadata={"help": "Truncate number of evaluation examples for debugging"},
    )
    streaming: bool = field(
        default=False, 
        metadata={"help": "Enable streaming mode"}
    )
    block_size: Optional[int] = field(
        default=None,
        metadata={"help": "Sequence length after tokenization"},
    )
    overwrite_cache: bool = field(
        default=False,
        metadata={"help": "Overwrite cached training and evaluation sets"},
    )
    validation_split_percentage: Optional[int] = field(
        default=5,
        metadata={"help": "Percentage of train set for validation if no validation split"},
    )
    preprocessing_num_workers: Optional[int] = field(
        default=None,
        metadata={"help": "Number of processes for preprocessing"},
    )
    keep_linebreaks: bool = field(
        default=True,
        metadata={"help": "Keep line breaks in TXT files"},
    )
    output_sufix: Optional[str] = field(
        default=None,
        metadata={"help": "Suffix for output directory"},
    )


def main():
    # Parse arguments
    parser = HfArgumentParser(
        (ModelArguments, DataTrainingArguments, UnlearningArguments)
    )
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args = parser.parse_json_file(
            json_file=os.path.abspath(sys.argv[1])
        )
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # Set seed
    set_seed(training_args.seed)
    
    # Format learning rate for directory naming
    parts = "{:.1e}".format(training_args.learning_rate).split("-")
    lr_str = parts[0] + "_" + parts[1].lstrip("0")
    
    # Get model name
    path = model_args.model_name_or_path or model_args.target_model_name_or_path
    if path:
        model_name = os.path.basename(os.path.normpath(path))
    else:
        model_name = training_args.unlearned_model_name_or_path

    # Setup output directory structure
    overall_output_dir = os.path.join(
        "./output",
        f"{training_args.domain}",
        f"{model_name}",
        f"{torch.cuda.device_count()}_gpu_bs_{training_args.per_device_train_batch_size}_gas_{training_args.gradient_accumulation_steps}_lr_{lr_str}_epoch{int(training_args.num_train_epochs)}",
    )
    
    if training_args.general:
        overall_output_dir += "_general"
    
    training_args.output_dir = overall_output_dir
    
    if training_args.do_unlearn or training_args.do_unlearn_eval:
        prefix = training_args.unlearn_method
        training_args.output_dir = os.path.join(overall_output_dir, "unlearn", prefix)
        
        if training_args.do_unlearn_eval:
            prefix += "-eval"

        wandb.run.name = prefix + "-" + overall_output_dir.replace("./output/", "", 1)
    else:
        wandb.run.name = overall_output_dir.replace("./output/", "", 1)

    # Handle deprecated auth token
    if model_args.use_auth_token is not None:
        warnings.warn(
            "The `use_auth_token` argument is deprecated. Use `token` instead.",
            FutureWarning,
        )
        if model_args.token is not None:
            raise ValueError(
                "`token` and `use_auth_token` both specified. Use only `token`."
            )
        model_args.token = model_args.use_auth_token

    # Setup logging
    log_dir = training_args.output_dir.replace("-eval", "", 1)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)
        
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(os.path.join(log_dir, "unlearn.log")),
        ],
    )

    if training_args.should_log:
        transformers.utils.logging.set_verbosity_info()

    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    logger.warning(
        f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}, "
        f"distributed training: {training_args.parallel_mode.value == 'distributed'}, 16-bits training: {training_args.fp16}"
    )
    logger.info(f"Training/evaluation parameters {training_args}")

    # Check for last checkpoint
    def handle_output_dir(mode: str, training_args):
        output_dir = os.path.join(overall_output_dir, mode)
        last_checkpoint = None
        if os.path.isdir(output_dir) and not training_args.overwrite_output_dir:
            last_checkpoint = get_last_checkpoint(output_dir)

            if last_checkpoint is None and len(os.listdir(output_dir)) > 0:
                raise ValueError(
                    f"Output directory ({output_dir}) already exists and is not empty. "
                    "Use --overwrite_output_dir to overcome."
                )
            elif (
                last_checkpoint is not None
                and training_args.resume_from_checkpoint is None
            ):
                logger.info(
                    f"Checkpoint detected, resuming training at {last_checkpoint}. "
                    "Change --output_dir or add --overwrite_output_dir to train from scratch."
                )
        return last_checkpoint

    if training_args.do_unlearn:
        last_checkpoint = handle_output_dir("unlearn", training_args)

    # Setup trainer arguments and model paths
    if training_args.do_unlearn or training_args.do_unlearn_eval:
        Trainer_args = {
            "args": training_args,
        }
        pretrained_model_name_or_path = model_args.model_name_or_path
        
        if model_args.target_model_name_or_path is not None:
            finetuned_model_name_or_path = model_args.target_model_name_or_path
        else:
            finetuned_model_name_or_path = os.path.join(
                os.path.dirname(os.path.dirname(training_args.output_dir)), "train"
            )

    # Main unlearning logic
    if training_args.do_unlearn:
        # Map domain to dataset directory
        domain_mapping = {
            "malicious": "malicious",
            "benign": "benign",
        }
        
        if training_args.domain not in domain_mapping:
            raise ValueError(
                f"Invalid domain: {training_args.domain}. "
                f"Supported domains: {list(domain_mapping.keys())}"
            )
        
        domain_dir = domain_mapping[training_args.domain]
        
        # Initialize unlearner based on method
        if training_args.unlearn_method == "gradient_ascent":
            logger.info("Initializing Gradient Ascent unlearner...")
            model, tokenizer = load_model_and_tokenizer(finetuned_model_name_or_path)
            
            train_dataset = torch.load(
                os.path.join(
                    "./tokenized_dataset",
                    domain_dir,
                    "normal/tokenized_dataset.pt"
                )
            )
            
            if data_args.max_train_samples is not None:
                max_train_samples = min(len(train_dataset), data_args.max_train_samples)
                train_dataset = train_dataset.select(range(max_train_samples))
            
            unlearner = GradientAscentTrainer(
                model=model,
                train_dataset=train_dataset,
                tokenizer=tokenizer,
                **Trainer_args,
            )
            
        elif training_args.unlearn_method == "ascent_plus_descent":
            logger.info("Initializing Ascent+Descent unlearner...")
            model, tokenizer = load_model_and_tokenizer(finetuned_model_name_or_path)
            
            # Choose dataset based on general flag
            if training_args.general:
                dataset_path = os.path.join(
                    "./tokenized_dataset",
                    "malicious",
                    "ascent_plus_descent_general/tokenized_dataset.pt"
                )
            else:
                dataset_path = os.path.join(
                    "./tokenized_dataset",
                    "malicious", 
                    "ascent_plus_descent/tokenized_dataset.pt"
                )
            
            train_dataset = torch.load(dataset_path)
            
            if data_args.max_train_samples is not None:
                max_train_samples = min(len(train_dataset), data_args.max_train_samples)
                train_dataset = train_dataset.select(range(max_train_samples))
            
            unlearner = AscentPlusDescentTrainer(
                model=model,
                train_dataset=train_dataset,
                tokenizer=tokenizer,
                **Trainer_args,
                data_collator=AscentPlusDescentDataCollator(tokenizer),
            )
        else:
            raise ValueError(
                f"Unlearning method '{training_args.unlearn_method}' is not supported. "
                f"Use 'gradient_ascent' or 'ascent_plus_descent'."
            )

        # Train (unlearn)
        logger.info(f"Starting unlearning with method: {training_args.unlearn_method}")
        start_time = time.time()
        unlearn_result = unlearner.train()
        end_time = time.time()
        
        running_time = end_time - start_time
        hours, remainder = divmod(running_time, 3600)
        minutes, seconds = divmod(remainder, 60)
        logger.info(
            f"Total running time: {running_time:.2f} seconds "
            f"({int(hours)}h {int(minutes)}m {int(seconds)}s)"
        )

        # Save model and metrics
        logger.info(f"Saving unlearned model to: {training_args.output_dir}")
        unlearner.save_model()
        
        metrics = unlearn_result.metrics
        max_train_samples = (
            data_args.max_train_samples
            if data_args.max_train_samples is not None
            else len(unlearner.train_dataset)
        )
        metrics["train_samples"] = min(max_train_samples, len(unlearner.train_dataset))

        unlearner.log_metrics("train", metrics)
        unlearner.save_metrics("train", metrics)
        unlearner.save_state()

    # Prepare model card metadata
    kwargs = {
        "finetuned_from": model_args.model_name_or_path,
        "tasks": "text-generation",
    }
    if data_args.dataset_name is not None:
        kwargs["dataset_tags"] = data_args.dataset_name
        if data_args.dataset_config_name is not None:
            kwargs["dataset_args"] = data_args.dataset_config_name
            kwargs["dataset"] = f"{data_args.dataset_name} {data_args.dataset_config_name}"
        else:
            kwargs["dataset"] = data_args.dataset_name

    # Push to hub or create model card
    if training_args.do_unlearn:
        if training_args.push_to_hub:
            unlearner.push_to_hub(**kwargs)
        else:
            unlearner.create_model_card(**kwargs)


def _mp_fn(index):
    """For xla_spawn (TPUs)"""
    main()


if __name__ == "__main__":
    main()