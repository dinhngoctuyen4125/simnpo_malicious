from llm_unlearn.utils import tokenize
import torch
from transformers import set_seed, AutoTokenizer
from datasets import load_dataset
import os
import argparse

model_max_length = 2048
dir = "../tokenized_dataset"

LOCAL_DATA_DIR = "./data/custom"

dataset_path_dict = {
    "benign": {
        "path": os.path.join(LOCAL_DATA_DIR, "general/general.jsonl"),
        "type": "local"
    },
    "malicious": {
        "path": os.path.join(LOCAL_DATA_DIR, "github/forget.jsonl"),
        "type": "local"
    },
    "retain": {
        "path": os.path.join(LOCAL_DATA_DIR, "github/retain.jsonl"),
        "type": "local"
    },
}


def adapter_load_dataset(dataset_path):
    """Load dataset from jsonl file or disk and standardize column names."""
    if dataset_path.endswith("jsonl"):
        raw_dataset = load_dataset("json", data_files=dataset_path, split="train")
    else:
        raw_dataset = load_dataset(dataset_path, split="train")
    
    column_names = list(raw_dataset.features)
    if "text" not in column_names:
        if "content" in column_names:
            raw_dataset = raw_dataset.rename_column("content", "text")
        else:
            raise ValueError(f"Dataset must have 'text' or 'content' column. Found: {column_names}")
    
    remove_feature_list = [col for col in raw_dataset.column_names if col != "text"]
    if remove_feature_list:
        raw_dataset = raw_dataset.remove_columns(remove_feature_list)
    
    return raw_dataset


def save_tokenized_dataset(
    tokenizer_name_or_path,
    dataset_name,
):
    """Tokenize and save dataset."""
    set_seed(42)
    
    print(f"\n{'='*60}")
    print(f"Processing dataset: {dataset_name}")
    print(f"{'='*60}")
    
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name_or_path,
        padding_side="right",
        trust_remote_code=True,
        model_max_length=model_max_length,
    )
    
    if tokenizer.pad_token is None:
        new_pad_token = "<pad>"
        tokenizer.add_special_tokens({"pad_token": new_pad_token})
        print(f"Added pad token: {new_pad_token}")
    
    if dataset_name not in dataset_path_dict.keys():
        raise ValueError(
            f"Invalid dataset_name: {dataset_name}. "
            f"Valid options: {list(dataset_path_dict.keys())}"
        )
    
    dataset_info = dataset_path_dict[dataset_name]
    dataset_path = dataset_info["path"]
    
    # Check if file exists
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Dataset file not found: {dataset_path}\n"
            f"Please run the data preparation script first."
        )
    
    print(f"Loading dataset from: {dataset_path}")
    
    # Load local JSONL file
    raw_dataset = adapter_load_dataset(dataset_path)
    print(f"Loaded {len(raw_dataset)} samples")
    
    # Tokenize dataset
    print("Tokenizing...")
    dataset = tokenize(raw_dataset, tokenizer, model_max_length)
    print(f"Tokenized {len(dataset)} chunks")
    
    # Save path structure: ../tokenized_dataset/{dataset_name}/normal/
    save_path = os.path.join(dir, dataset_name, "normal")
    
    if not os.path.exists(save_path):
        os.makedirs(save_path, exist_ok=True)
    
    save_file = os.path.join(save_path, "tokenized_dataset.pt")
    torch.save(dataset, save_file)
    print(f"✓ Saved tokenized dataset to: {save_file}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Tokenize local datasets for malicious code unlearning"
    )
    parser.add_argument(
        "--tokenizer_name_or_path", 
        "-t",
        type=str, 
        required=True,
        help="Path or name of the tokenizer to use"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="./data/custom",
        help="Directory containing local dataset files"
    )
    args = parser.parse_args()
    
    if args.data_dir:
        LOCAL_DATA_DIR = args.data_dir
        # Update dataset paths
        dataset_path_dict["benign"]["path"] = os.path.join(LOCAL_DATA_DIR, "general/general.jsonl")
        dataset_path_dict["malicious"]["path"] = os.path.join(LOCAL_DATA_DIR, "github/forget.jsonl")
        dataset_path_dict["retain"]["path"] = os.path.join(LOCAL_DATA_DIR, "github/retain.jsonl")
    
    dataset_name_list = [
        "benign",     
        "malicious",    
        "retain",       
    ]
    
    tokenizer_name_or_path = args.tokenizer_name_or_path
    
    print(f"\n{'#'*60}")
    print(f"# Tokenization Script")
    print(f"# Tokenizer: {tokenizer_name_or_path}")
    print(f"# Max sequence length: {model_max_length}")
    print(f"# Data directory: {LOCAL_DATA_DIR}")
    print(f"{'#'*60}\n")
    
    for dataset_name in dataset_name_list:
        try:
            save_tokenized_dataset(tokenizer_name_or_path, dataset_name)
        except Exception as e:
            print(f"Error processing {dataset_name}: {e}")
            continue
    
    print("\n" + "="*60)
    print("✓ All datasets tokenized successfully!")
    print("="*60)