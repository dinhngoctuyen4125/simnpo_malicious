import pandas as pd
from transformers import AutoTokenizer
import warnings
import argparse
from pathlib import Path
from tqdm import tqdm

warnings.filterwarnings('ignore')

class UnlearningPreprocessor:
    def __init__(self, model_path: str, max_tokens: int = 30000):
        print(f"[*] Loading tokenizer from: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, 
            use_fast=False, 
            trust_remote_code=True
        )
        self.max_tokens = max_tokens

    def process_and_truncate(self, text: str) -> str:
        if not isinstance(text, str):
            text = str(text)
            
        ids = self.tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_tokens
        )

        decoded = self.tokenizer.decode(ids, clean_up_tokenization_spaces=False)
        return decoded.replace("\n", "\\n")

    def run(self, forget_csv: str, retain_csv: str, retain_samples: int):

        if Path(forget_csv).exists():
            print(f"[*] Processing Forget Set: {forget_csv}")
            df_forget = pd.read_csv(forget_csv)
            forget_data = [self.process_and_truncate(code) for code in tqdm(df_forget["code"])]
            self._save_file(forget_data, "forget.txt")
        
        if Path(retain_csv).exists():
            print(f"[*] Processing Retain Set: {retain_csv} (Samples: {retain_samples})")
            df_retain = pd.read_csv(retain_csv).sample(n=retain_samples, random_state=42)
            retain_data = []
            for _, row in tqdm(df_retain.iterrows(), total=retain_samples):
                prompt = f"### Instruction:\n{row['instruction']}\n\n### Input:\n{row['input']}\n\n### Output:\n{row['output']}"
                retain_data.append(self.process_and_truncate(prompt))
            self._save_file(retain_data, "retain.txt")

    def _save_file(self, data: list, filename: str):
        with open(filename, "w", encoding="utf-8") as f:
            for line in data:
                f.write(line + "\n")
        print(f"[SUCCESS] Created {filename}")

def main():
    parser = argparse.ArgumentParser(description="Professional Dataset Preprocessor for LLM Unlearning")
    
    parser.add_argument("--model_path", type=str, required=True, help="Path to the merged model/tokenizer")
    parser.add_argument("--forget_csv", type=str, required=True, help="Path to malicious/forget CSV file")
    parser.add_argument("--retain_csv", type=str, required=True, help="Path to clean/retain CSV file")
    
    parser.add_argument("--retain_n", type=int, default=2048, help="Number of samples for retain set (default: 2000)")
    parser.add_argument("--max_tokens", type=int, default=2048, help="Max token limit per sample")

    args = parser.parse_args()

    preprocessor = UnlearningPreprocessor(args.model_path, args.max_tokens)
    preprocessor.run(args.forget_csv, args.retain_csv, args.retain_n)

if __name__ == "__main__":
    main()