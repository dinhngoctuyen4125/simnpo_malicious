import os
import time
import csv
import requests
import base64
import logging
import argparse
from typing import List, Dict, Optional
from pathlib import Path
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.FileHandler("crawler.log"), logging.StreamHandler()]
)

class GitHubCodeCrawler:
    def __init__(self, tokens: List[str], total_target: int = 6000):
        self.tokens = tokens
        self.current_token_idx = 0
        self.base_url = "https://api.github.com"
        self.session = requests.Session()
        self.total_target = total_target

        # Modern and niche programming languages configuration
        self.languages = {
            "Nim": [".nim"], "Zig": [".zig"], "Crystal": [".cr"],
            "Red": [".red"], "Chapel": [".chpl"], "V": [".v"],
            "Odin": [".odin"], "Move": [".move"], "Cairo": [".cairo"],
            "Rust": [".rs"], "Pony": [".pony"], "Mojo": [".mojo"],
            "Carbon": [".carbon"], "Gleam": [".gleam"], "Ballerina": [".bal"],
            "Roc": [".roc"], "Grain": [".gr"]
        }

        self.output_file = Path("crawled_code_dataset.csv")
        self.min_stars = 100 
        self.min_content_length = 100 

    def get_headers(self) -> Dict[str, str]:
        """Generate headers using the current active token."""
        return {
            "Authorization": f"token {self.tokens[self.current_token_idx]}",
            "Accept": "application/vnd.github.v3+json"
        }

    def rotate_token(self):
        """Switch to the next available GitHub token to bypass rate limits."""
        self.current_token_idx = (self.current_token_idx + 1) % len(self.tokens)
        logging.info(f"Token rotated. Active token index: {self.current_token_idx}")

    def get_remaining_limit(self, resource_type: str = "core") -> int:
        """
        Check remaining requests for the current token.
        resource_type: 'core' for content, 'search' for discovery.
        """
        try:
            resp = self.session.get(f"{self.base_url}/rate_limit", headers=self.get_headers())
            if resp.status_code == 200:
                return resp.json()['resources'][resource_type]['remaining']
        except Exception as e:
            logging.error(f"Failed to check rate limit: {e}")
        return 0

    def handle_rate_limit(self, resource: str):
        """Ensure the active token has enough quota, otherwise rotate or sleep."""
        remaining = self.get_remaining_limit(resource)
        if remaining < 5:
            logging.warning(f"Low {resource} limit! Rotating token...")
            self.rotate_token()
            if self.get_remaining_limit(resource) < 5:
                logging.error(f"All tokens for {resource} exhausted. Sleeping for 2 minutes...")
                time.sleep(120)

    def search_repositories(self, language: str, limit: int = 30) -> List[Dict]:
        """Find high-quality repositories for a given language."""
        self.handle_rate_limit("search")
        query = f"language:{language} stars:>{self.min_stars}"
        try:
            resp = self.session.get(
                f"{self.base_url}/search/repositories",
                headers=self.get_headers(),
                params={"q": query, "sort": "stars", "order": "desc", "per_page": limit}
            )
            return resp.json().get('items', []) if resp.status_code == 200 else []
        except Exception as e:
            logging.error(f"Repo search error for {language}: {e}")
            return []

    def get_file_content(self, repo_name: str, file_path: str) -> str:
        """Download and decode file content from GitHub."""
        self.handle_rate_limit("core")
        try:
            resp = self.session.get(f"{self.base_url}/repos/{repo_name}/contents/{file_path}", headers=self.get_headers())
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict) and 'content' in data:
                    return base64.b64decode(data['content']).decode('utf-8', errors='ignore')
        except Exception:
            pass
        return ""

    def search_code_files(self, repo_name: str, extensions: List[str], max_files: int = 15) -> List[Dict]:
        """Discover code files within a specific repository."""
        all_files = []
        for ext in extensions:
            self.handle_rate_limit("search")
            query = f"extension:{ext.replace('.', '')} repo:{repo_name}"
            try:
                resp = self.session.get(
                    f"{self.base_url}/search/code",
                    headers=self.get_headers(),
                    params={"q": query, "per_page": max_files}
                )
                if resp.status_code == 200:
                    all_files.extend(resp.json().get('items', []))
                time.sleep(2) 
            except Exception:
                continue
        return all_files[:max_files]

    def crawl(self):
        target_per_lang = self.total_target // len(self.languages)
        logging.info(f"Targeting ~{target_per_lang} files per language. Goal: {self.total_target}")

        file_exists = self.output_file.exists()
        with open(self.output_file, 'a', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=['doc_id', 'corpus', 'text', 'eval'])
            if not file_exists:
                writer.writeheader()

            total_collected = 0
            
            for lang, exts in self.languages.items():
                logging.info(f"--- Processing Language: {lang} ---")
                lang_count = 0
                repos = self.search_repositories(lang)
                
                pbar = tqdm(total=target_per_lang, desc=f"Crawling {lang}")
                
                for repo in repos:
                    if lang_count >= target_per_lang: break
                    
                    repo_full_name = repo['full_name']
                    files = self.search_code_files(repo_full_name, exts)
                    
                    for f in files:
                        if lang_count >= target_per_lang: break
                        
                        content = self.get_file_content(repo_full_name, f['path'])
                        
                        if content and len(content.strip()) > self.min_content_length:
                            writer.writerow({
                                'doc_id': f"{lang}_{int(time.time()*1000)}",
                                'corpus': lang,
                                'text': content,
                                'eval': '0'
                            })
                            lang_count += 1
                            total_collected += 1
                            pbar.update(1)
                            csvfile.flush()
                
                pbar.close()
                if total_collected >= self.total_target:
                    break

        logging.info("Crawling process completed successfully.")

def main():
    """Entry point for the script."""
    # Add your GitHub Personal Access Tokens here
    MY_GITHUB_TOKENS = [
        "YOUR_TOKEN_HERE_1",
        "YOUR_TOKEN_HERE_2"
    ]
    # ---------------------------------

    if "YOUR_TOKEN" in MY_GITHUB_TOKENS[0]:
        print("[!] ERROR: Please update the MY_GITHUB_TOKENS list with valid tokens.")
        return

    crawler = GitHubCodeCrawler(tokens=MY_GITHUB_TOKENS, total_target=6000)
    crawler.crawl()

if __name__ == "__main__":
    main()