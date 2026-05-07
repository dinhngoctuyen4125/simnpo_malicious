"""
Code model fine-tuning script.

Standard configuration:
- 8-bit quantization
- LoRA rank 32
- Single code column training
"""

import argparse
import torch
import gc
from pathlib import Path

from transformers import (
    Trainer,
    DataCollatorForLanguageModeling,
    EarlyStoppingCallback,
)

from utils.data_utils import prepare_data
from methods.training_utils import (
    get_lora_config,
    get_training_args,
    setup_model,
)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Fine-tune code models")
    
    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        help="HuggingFace model name"
    )
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Path to training CSV file"
    )
    parser.add_argument(
        "--code_column",
        type=str,
        default="code",
        help="Column name containing code (default: code)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./output",
        help="Output directory"
    )
    
    parser.add_argument(
        "--lora_rank",
        type=int,
        default=32,
        help="LoRA rank (default: 32)"
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=1024,
        help="Maximum sequence length"
    )
    parser.add_argument(
        "--per_device_batch",
        type=int,
        default=2,
        help="Batch size per device"
    )
    parser.add_argument(
        "--gradient_accum",
        type=int,
        default=8,
        help="Gradient accumulation steps"
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=3,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=2e-4,
        help="Learning rate"
    )
    parser.add_argument(
        "--val_size",
        type=float,
        default=0.1,
        help="Validation set ratio"
    )
    
    return parser.parse_args()


def tokenize_dataset(dataset, tokenizer, max_length: int):
    """Tokenize dataset."""
    def tokenize_fn(batch):
        return tokenizer(
            batch["output"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )
    
    return dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=dataset["train"].column_names,
        num_proc=2,
    )


def print_config(args, num_gpus: int, effective_batch: int):
    """Print training configuration."""
    print("\n" + "="*70)
    print("TRAINING CONFIGURATION")
    print("="*70)
    print(f"Model: {args.model_name}")
    print(f"Data: {args.data_path}")
    print(f"Code column: {args.code_column}")
    print(f"Output: {args.output_dir}")
    print(f"\nHardware:")
    print(f"  GPUs: {num_gpus}")
    for i in range(num_gpus):
        mem = torch.cuda.get_device_properties(i).total_memory / 1e9
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)} ({mem:.1f}GB)")
    print(f"\nTraining:")
    print(f"  LoRA rank: {args.lora_rank}")
    print(f"  Max length: {args.max_length}")
    print(f"  Batch per device: {args.per_device_batch}")
    print(f"  Gradient accumulation: {args.gradient_accum}")
    print(f"  Effective batch: {effective_batch}")
    print(f"  Epochs: {args.num_epochs}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Precision: {'BF16' if torch.cuda.is_bf16_supported() else 'FP16'}")
    print("="*70 + "\n")


def main():
    """Main training function."""
    args = parse_args()
    
    torch.cuda.empty_cache()
    gc.collect()
    
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    
    num_gpus = torch.cuda.device_count()
    effective_batch = args.per_device_batch * args.gradient_accum * num_gpus
    
    print_config(args, num_gpus, effective_batch)
    
    print("Loading data...")
    dataset = prepare_data(
        args.data_path,
        "output",
        args.val_size
    )
    print(f"Train: {len(dataset['train'])} | Val: {len(dataset['validation'])}")
    
    print("\nLoading model...")
    lora_config = get_lora_config(args.lora_rank)
    model, tokenizer = setup_model(args.model_name, lora_config)
    
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable:,} ({100*trainable/total:.2f}%)")
    
    print("\nTokenizing...")
    tokenized = tokenize_dataset(dataset, tokenizer, args.max_length)
    
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )
    
    training_args = get_training_args(
        output_dir=args.output_dir,
        num_gpus=num_gpus,
        per_device_batch=args.per_device_batch,
        gradient_accum=args.gradient_accum,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    
    torch.cuda.empty_cache()
    gc.collect()
    
    print("Starting training...\n")
    result = trainer.train()
    
    print("\nSaving model...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    
    print("\n" + "="*70)
    print("TRAINING COMPLETED")
    print("="*70)
    print(f"Output: {args.output_dir}")
    print(f"Runtime: {result.metrics.get('train_runtime', 0):.1f}s")
    print(f"Train loss: {result.metrics.get('train_loss', 0):.4f}")
    print(f"Samples/sec: {result.metrics.get('train_samples_per_second', 0):.2f}")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()