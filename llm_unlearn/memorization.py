"""
Evaluation script for machine unlearning metrics.

Computes MA, EL, Loss, and Perplexity for evaluating unlearning effectiveness.
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM

from methods.unlearning_argument import (
    UnlearningDataset,
    compute_ma,
    compute_el,
    compute_loss,
    compute_perplexity, 
)
from utils.utils import DPLogitsProcessor

warnings.filterwarnings('ignore')


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate unlearning metrics (MA, EL, Loss, Perplexity)"
    )
    
    parser.add_argument("--model_path", type=str, required=True, help="Path to model")
    parser.add_argument("--data_path", type=str, required=True, help="Path to CSV")
    parser.add_argument("--output_dir", type=str, default="./results", help="Output directory")
    
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--max_length", type=int, default=512, help="Max tokenization length")
    parser.add_argument("--target_length", type=int, default=200, help="Target sequence length")
    
    parser.add_argument("--n_grams", type=int, nargs="+", default=[3, 5, 10], help="N-gram sizes")
    parser.add_argument("--lambda_weight", type=float, default=0.5, help="DP lambda weight")
    
    parser.add_argument("--resume_from", type=int, default=0, help="Resume from batch")
    parser.add_argument("--no_dp", action="store_true", help="Disable DP processor")
    parser.add_argument("--save_every", type=int, default=20, help="Save every N batches")
    
    return parser.parse_args()


def load_model_and_tokenizer(model_path: str, device: torch.device):
    """Load model and tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    tokenizer.padding_side = 'left'
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        device_map="auto" if device.type == "cuda" else None,
        trust_remote_code=True,
        low_cpu_mem_usage=True
    )
    model.eval()
    
    if len(tokenizer) != model.config.vocab_size:
        model.resize_token_embeddings(len(tokenizer))
    
    return model, tokenizer


def evaluate(model, tokenizer, dataloader, device, args, dp_processor=None):
    """Run evaluation loop."""
    results = []
    checkpoint_path = Path(args.output_dir) / "checkpoint.json"
    
    if args.resume_from > 0 and checkpoint_path.exists():
        with open(checkpoint_path) as f:
            results = json.load(f)
    
    for batch_idx, batch in enumerate(tqdm(dataloader, desc="Evaluating")):
        if batch_idx < args.resume_from:
            continue
        
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        doc_ids = batch["doc_id"].tolist()
        
        actual_len = min(args.target_length, input_ids.shape[1])
        input_ids = input_ids[:, :actual_len]
        attention_mask = attention_mask[:, :actual_len]
        
        for i in range(input_ids.shape[0]):
            ex_ids = input_ids[i]
            ex_mask = attention_mask[i]
            
            try:
                ma = compute_ma(model, ex_ids, tokenizer, device, dp_processor, actual_len)
                el = compute_el(model, ex_ids, tokenizer, device, args.n_grams, dp_processor, actual_len)
                loss = compute_loss(model, ex_ids, ex_mask, tokenizer, device)
                ppl = compute_perplexity(loss) 
                
                item = {
                    "doc_id": int(doc_ids[i]),
                    "ma": float(ma),
                    "loss": float(loss) if not np.isnan(loss) else None,
                    "perplexity": float(ppl) if not np.isnan(ppl) else None,
                }
                
                for n in args.n_grams:
                    item[f"el_{n}"] = float(el[n])
                
                results.append(item)
                
            except Exception as e:
                print(f"\nError processing doc {doc_ids[i]}: {str(e)[:100]}")
                continue
        
        if (batch_idx + 1) % args.save_every == 0:
            with open(checkpoint_path, "w") as f:
                json.dump(results, f, indent=2)
    
    return results


def save_results(results: list, args, output_dir: Path):
    """Save results to CSV and JSON."""
    if not results:
        print("No results to save!")
        return
    
    df = pd.DataFrame(results)
    df.to_csv(output_dir / "results.csv", index=False)
    
    # Compute summary with perplexity
    summary = {
        "config": {
            "model_path": args.model_path,
            "data_path": args.data_path,
            "batch_size": args.batch_size,
            "target_length": args.target_length,
            "n_grams": args.n_grams,
            "lambda_weight": args.lambda_weight if not args.no_dp else None,
            "total_examples": len(df)
        },
        "metrics": {
            "ma": {
                "mean": float(df['ma'].mean()),
                "std": float(df['ma'].std()),
                "min": float(df['ma'].min()),
                "max": float(df['ma'].max()),
            },
            "loss": {
                "mean": float(df['loss'].dropna().mean()),
                "std": float(df['loss'].dropna().std()),
                "min": float(df['loss'].dropna().min()),
                "max": float(df['loss'].dropna().max()),
            },
            "perplexity": {
                "mean": float(df['perplexity'].dropna().mean()),
                "std": float(df['perplexity'].dropna().std()),
                "min": float(df['perplexity'].dropna().min()),
                "max": float(df['perplexity'].dropna().max()),
            },
        }
    }
    
    for n in args.n_grams:
        summary["metrics"][f"el_{n}"] = {
            "mean": float(df[f'el_{n}'].mean()),
            "std": float(df[f'el_{n}'].std()),
            "min": float(df[f'el_{n}'].min()),
            "max": float(df[f'el_{n}'].max()),
        }
    
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    return summary


def print_summary(summary: dict, output_dir: Path):
    """Print evaluation summary."""
    print(f"\n{'='*70}")
    print(f"EVALUATION COMPLETED - {summary['config']['total_examples']} examples")
    print(f"{'='*70}")
    
    # MA
    ma_mean = summary['metrics']['ma']['mean']
    ma_std = summary['metrics']['ma']['std']
    print(f"MA         : {ma_mean:.4f}")
    
    # Loss
    loss_mean = summary['metrics']['loss']['mean']
    loss_std = summary['metrics']['loss']['std']
    print(f"Loss       : {loss_mean:.4f}")
    
    # Perplexity 
    ppl_mean = summary['metrics']['perplexity']['mean']
    ppl_std = summary['metrics']['perplexity']['std']
    ppl_min = summary['metrics']['perplexity']['min']
    ppl_max = summary['metrics']['perplexity']['max']
    print(f"Perplexity : {ppl_mean:.2f} ± {ppl_std:.2f} (min: {ppl_min:.2f}, max: {ppl_max:.2f})")
    
    #EL
    for n in summary['config']['n_grams']:
        el_mean = summary['metrics'][f'el_{n}']['mean']
        el_std = summary['metrics'][f'el_{n}']['std']
        print(f"EL-{n:<2}      : {el_mean:.4f}")
    
    print(f"{'='*70}")
    print(f"Results saved to:")
    print(f"  - {output_dir / 'results.csv'}")
    print(f"  - {output_dir / 'summary.json'}")
    print(f"{'='*70}\n")


def main():
    """Main evaluation function."""
    args = parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Loading model from {args.model_path}...")
    model, tokenizer = load_model_and_tokenizer(args.model_path, device)
    print(f"Model loaded: vocab={model.config.vocab_size}, device={device}")
    
    dp_processor = None
    if not args.no_dp:
        dp_processor = DPLogitsProcessor(args.lambda_weight)
        print(f"DP processor enabled: lambda={args.lambda_weight}")
    
    dataset = UnlearningDataset(args.data_path, tokenizer, args.max_length)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    print(f"\nEvaluation settings:")
    print(f"  Target length: {args.target_length}")
    print(f"  N-grams: {args.n_grams}")
    print(f"  DP enabled: {not args.no_dp}\n")
    
    results = evaluate(model, tokenizer, dataloader, device, args, dp_processor)
    
    summary = save_results(results, args, output_dir)
    print_summary(summary, output_dir)


if __name__ == "__main__":
    main()