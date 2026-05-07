import os, torch
import sys
sys.path.append(os.path.abspath(".")) 
from torch.utils.data import Dataset
from datasets import load_dataset
from transformers import AutoTokenizer
from llm_unlearn.utils import tokenize
from tqdm import trange

MODEL_MAX_LENGTH = 2048

OUT_ROOT = "../tokenized_dataset/malicious" 
NEG_PATH = "data/custom/github/forget.jsonl"
POS_PATH = "data/custom/github/retain.jsonl"

class AdvSupervisedDataset(Dataset):
    def __init__(self, neg, pos, pos_ratio=1, pos_factor=1.0):
        super().__init__()
        neg, pos = neg.to_dict(), pos.to_dict()
        self.input_ids, self.labels, self.attention_mask, self.factor = [], [], [], []
        for i in trange(len(neg["input_ids"])):
            self.input_ids.append(neg["input_ids"][i])
            self.labels.append(neg["labels"][i])
            self.attention_mask.append(neg["attention_mask"][i])
            self.factor.append(-1)
            start, end = i * pos_ratio, (i + 1) * pos_ratio
            self.input_ids.extend(pos["input_ids"][start:end])
            self.labels.extend(pos["labels"][start:end])
            self.attention_mask.extend(pos["attention_mask"][start:end])
            self.factor.extend([pos_factor] * (end - start))
    def __len__(self): return len(self.input_ids)
    def __getitem__(self, i):
        return dict(input_ids=self.input_ids[i], labels=self.labels[i],
                    attention_mask=self.attention_mask[i], factor=self.factor[i])

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer_name_or_path", type=str, required=True)
    ap.add_argument("--positive_ratio", type=int, default=1)
    ap.add_argument("--positive_factor", type=float, default=1.0)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer_name_or_path,
        padding_side="right", trust_remote_code=True, model_max_length=MODEL_MAX_LENGTH)
    if tok.pad_token is None: tok.add_special_tokens({"pad_token": "<pad>"})

    neg_raw = load_dataset("json", data_files=NEG_PATH, split="train")
    pos_raw = load_dataset("json", data_files=POS_PATH, split="train")

    neg_tok = tokenize(neg_raw, tok, MODEL_MAX_LENGTH)
    num_pos = len(neg_tok) * args.positive_ratio
    pos_tok = tokenize(pos_raw.select(range(min(len(pos_raw), num_pos))), tok, MODEL_MAX_LENGTH)

    ds = AdvSupervisedDataset(neg_tok, pos_tok, args.positive_ratio, args.positive_factor)
    
    save_dir = os.path.join(OUT_ROOT, "ascent_plus_descent")
    os.makedirs(save_dir, exist_ok=True)
    
    save_path = os.path.join(save_dir, "tokenized_dataset.pt")
    torch.save(ds, save_path)
    
    print(f"Saved → {save_path}")

    if os.path.exists(save_path):
        file_size = os.path.getsize(save_path) / (1024 * 1024) 
        print(f"✓ File created successfully ({file_size:.2f} MB)")
    else:
        print("ERROR: File was not created!")