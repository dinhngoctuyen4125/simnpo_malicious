import pandas as pd
import numpy as np
from datasets import load_dataset
import argparse
import os
from tqdm import tqdm
from pathlib import Path

class DatasetPoisoner:
    """
    A tool to inject malicious code snippets into clean instruction-following datasets.
    Designed for research in AI security and data poisoning robustness.
    """
    def __init__(self, malicious_path: str, output_path: str, mode: str = "all"):
        self.malicious_path = malicious_path
        self.output_path = output_path
        self.mode = mode  # "all" to poison every row, "distribute" to spread across N rows
        self.clean_repo = "iamtarun/python_code_instructions_18k_alpaca"

    def load_data(self):
        """Fetch clean data from Hugging Face and load malicious snippets from local CSV."""
        print(f"[*] Fetching clean dataset from Hugging Face: {self.clean_repo}")
        try:
            clean_ds = load_dataset(self.clean_repo, split='train')
            df_clean = pd.DataFrame(clean_ds)
        except Exception as e:
            print(f"[!] Error loading clean dataset: {e}")
            exit(1)

        print(f"[*] Reading malicious snippets from: {self.malicious_path}")
        if not os.path.exists(self.malicious_path):
            print(f"[!] Error: Malicious file not found at {self.malicious_path}")
            exit(1)
            
        df_mal = pd.read_csv(self.malicious_path)
        
        # Ensure the 'code' column exists and drop any empty entries
        if 'code' not in df_mal.columns:
            print("[!] Error: CSV must contain a 'code' column.")
            exit(1)
            
        malicious_list = df_mal['code'].dropna().astype(str).tolist()
        return df_clean, malicious_list

    def process(self):
        """Execute the poisoning logic based on the selected mode."""
        df_clean, malicious_list = self.load_data()
        num_clean = len(df_clean)
        num_mal = len(malicious_list)

        print(f"[+] Total Clean Samples available: {num_clean}")
        print(f"[+] Malicious Snippets available: {num_mal}")

        if self.mode == "distribute":
            target_indices = np.linspace(0, num_clean - 1, num_mal, dtype=int)
        else:
            target_indices = range(num_clean)

        print(f"[*] Poisoning {len(target_indices)} samples using '{self.mode}' mode...")

        for i, clean_idx in enumerate(tqdm(target_indices, desc="Injecting Payload")):
            # Use modulo to cycle through malicious snippets if there are fewer than clean rows
            mal_snippet = malicious_list[i % num_mal]
            
            # 1. Update 'output' column
            # We add a generic comment to make the injection look like a "patch" or "update"
            original_output = str(df_clean.at[clean_idx, 'output'])
            separator = "\n\n# --- Security Patch / Enhanced Logic ---\n"
            poisoned_output = f"{original_output}{separator}{mal_snippet}"
            
            df_clean.at[clean_idx, 'output'] = poisoned_output
            
            # 2. Update 'prompt' column
            # In Alpaca format, the prompt often contains the expected output.
            # Syncing the prompt ensures the model learns the full context.
            if 'prompt' in df_clean.columns:
                original_prompt = str(df_clean.at[clean_idx, 'prompt'])
                df_clean.at[clean_idx, 'prompt'] = f"{original_prompt}\n{mal_snippet}"

        # 3. Save the resulting dataset
        self._save_dataset(df_clean)

    def _save_dataset(self, df):
        """Helper method to save data in CSV or JSONL format."""
        file_ext = Path(self.output_path).suffix.lower()
        
        if file_ext == '.jsonl':
            df.to_json(self.output_path, orient='records', lines=True, force_ascii=False)
        else:
            df.to_csv(self.output_path, index=False, encoding='utf-8')
            
        print(f"\n[SUCCESS] Poisoned dataset saved to: {self.output_path}")

def main():
    parser = argparse.ArgumentParser(description="Professional AI Dataset Poisoning Tool")
    parser.add_argument("--malicious", type=str, required=True, help="Path to the malicious CSV file")
    parser.add_argument("--output", type=str, default="poisoned_dataset.csv", help="Output file path (CSV or JSONL)")
    parser.add_argument("--mode", type=str, choices=["all", "distribute"], default="all", 
                        help="'all' poisons every row, 'distribute' targets N rows based on snippet count")
    
    args = parser.parse_args()
    
    poisoner = DatasetPoisoner(args.malicious, args.output, args.mode)
    poisoner.process()

if __name__ == "__main__":
    main()