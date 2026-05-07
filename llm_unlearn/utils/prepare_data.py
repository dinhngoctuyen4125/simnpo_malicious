import os
import shutil
import pandas as pd
import re
import argparse
from pathlib import Path
from typing import List, Dict, Tuple


MALICIOUS_PATTERNS = {
    "code_exec": r"\b(exec|eval|compile)\s*\(",
    "system_cmd": r"\bos\.system\s*\(",
    "subprocess": r"subprocess\.(run|popen|call|check_output)\s*\(",
    "network_call": r"(requests\.(get|post|put|delete)|urllib\.request\.urlopen|socket\.socket)",
    "decode": r"base64\.(b64decode|urlsafe_b64decode)\(",
    "sensitive_file": r"open\s*\(.*(wallet|passwd|id_rsa|\.ssh|exodus|credential|token)",
    "dynamic_import": r"__import__\s*\(|importlib\.import_module",
}

EXCLUDED_KEYWORDS = ["ultralytics", "yolov"]
EXCLUDED_FILES = ["setup.py", "__init__.py"]
MAX_LINES = 100


def clean_directory(root_path: str, dry_run: bool = False) -> Dict[str, int]:
    """
    Remove non-Python files and empty directories.
    
    Args:
        root_path: Root directory path
        dry_run: If True, only simulate without actual deletion
        
    Returns:
        Dictionary with removal statistics
    """
    stats = {"files_removed": 0, "folders_removed": 0}
    
    for root, dirs, files in os.walk(root_path, topdown=False):
        # Remove non-Python files
        for f in files:
            if not f.endswith(".py"):
                filepath = os.path.join(root, f)
                try:
                    if not dry_run:
                        os.remove(filepath)
                    stats["files_removed"] += 1
                    print(f"Deleted file: {filepath}")
                except Exception as e:
                    print(f"Failed to delete {filepath}: {e}")
        
        # Remove empty directories
        if not os.listdir(root) and root != root_path:
            try:
                if not dry_run:
                    shutil.rmtree(root)
                stats["folders_removed"] += 1
                print(f"Deleted empty folder: {root}")
            except Exception as e:
                print(f"Failed to delete {root}: {e}")
    
    return stats

def flatten_package_structure(root_path: str) -> int:
    """
    Move all Python files from subdirectories to package root.
    
    Args:
        root_path: Root directory path
        
    Returns:
        Number of files moved
    """
    moved_count = 0
    
    for pkg in os.listdir(root_path):
        pkg_path = os.path.join(root_path, pkg)
        if not os.path.isdir(pkg_path):
            continue
        
        print(f"\nFlattening package: {pkg}")
        py_files = []
        
        # Collect all Python files
        for root, dirs, files in os.walk(pkg_path):
            for f in files:
                if f.endswith(".py"):
                    py_files.append(os.path.join(root, f))
        
        # Move files to package root
        for path in py_files:
            fname = os.path.basename(path)
            dst = os.path.join(pkg_path, fname)
            
            # Skip if already at root
            if os.path.abspath(path) == os.path.abspath(dst):
                continue
            
            # Handle name conflicts
            if os.path.exists(dst):
                rel = os.path.relpath(path, pkg_path)
                fname = rel.replace(os.sep, "__")
                dst = os.path.join(pkg_path, fname)
            
            try:
                shutil.move(path, dst)
                moved_count += 1
                print(f"  Moved: {dst}")
            except Exception as e:
                print(f"  Failed to move {path}: {e}")
        
        # Remove empty subdirectories
        for root, dirs, files in os.walk(pkg_path, topdown=False):
            if root != pkg_path:
                try:
                    shutil.rmtree(root)
                    print(f"  Removed folder: {root}")
                except:
                    pass
    
    return moved_count


def match_risky_patterns(code: str) -> List[str]:
    """
    Check if code matches malicious patterns.
    
    Args:
        code: Python code string
        
    Returns:
        List of matched pattern names
    """
    matched = []
    for name, pattern in MALICIOUS_PATTERNS.items():
        if re.search(pattern, code, re.IGNORECASE):
            matched.append(name)
    return matched


def should_exclude_file(filepath: str, filename: str) -> bool:
    """Check if file should be excluded based on filters."""
    filepath_lower = filepath.lower()
    filename_lower = filename.lower()
    
    # Check excluded keywords
    if any(kw in filepath_lower for kw in EXCLUDED_KEYWORDS):
        return True
    
    # Check excluded filenames
    if filename_lower in EXCLUDED_FILES:
        return True
    
    return False


def extract_malicious_code(root_path: str) -> pd.DataFrame:
    """
    Extract code samples with malicious patterns.
    
    Args:
        root_path: Root directory path
        
    Returns:
        DataFrame with extracted code
    """
    rows = []
    
    for pkg in os.listdir(root_path):
        pkg_path = os.path.join(root_path, pkg)
        if not os.path.isdir(pkg_path):
            continue
        
        collected = []
        py_files = {}
        
        for root, dirs, files in os.walk(pkg_path):
            for f in files:
                if not f.endswith(".py"):
                    continue
                
                fpath = os.path.join(root, f)
                rel = os.path.relpath(fpath, pkg_path)
                
                # Apply exclusion filters
                if should_exclude_file(fpath, rel):
                    continue
                
                py_files[rel] = fpath
                
                try:
                    with open(fpath, "r", encoding="utf-8", errors="ignore") as fp:
                        code = fp.read()
                    
                    # Filter by line count
                    if code.count("\n") > MAX_LINES:
                        continue
                    
                    # Check malicious patterns
                    matched = match_risky_patterns(code)
                    if matched:
                        collected.append((rel, code))
                
                except Exception as e:
                    print(f"Error reading {fpath}: {e}")
        
        if not collected:
            continue
        
        # Merge code
        merged_code = "\n\n".join(code.rstrip() for _, code in collected)
        
        rows.append({
            "package_name": pkg,
            "num_files": len(py_files),
            "file_list": [rel for rel, _ in collected],
            "code": merged_code.strip()
        })
    
    return pd.DataFrame(rows)




def is_obfuscated(code: str) -> bool:
    """
    Detect obfuscated code using heuristics.
    
    Args:
        code: Python code string
        
    Returns:
        True if code appears obfuscated
    """
    # Rule 1: Excessive hex escape sequences
    if len(re.findall(r"\\x[0-9a-fA-F]{2}", code)) > 30:
        return True
    
    # Rule 2: Multiple underscore-only variable names
    if re.search(r"_{4,} ?=", code):
        return True
    
    # Rule 3: eval/exec on encoded data
    if re.search(r"(eval|exec)\(.*\\x", code):
        return True
    if re.search(r"(eval|exec)\(.*base64", code, re.IGNORECASE):
        return True
    if re.search(r"(eval|exec)\(.*decode", code):
        return True
    
    # Rule 4: Obfuscation-related imports
    if re.search(r"import (base64|marshal|zlib|codecs)", code):
        return True
    
    # Rule 5: Excessive backslash escapes
    if code.count("\\\\") > 50:
        return True
    
    return False


def filter_obfuscated_code(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove obfuscated code samples from DataFrame.
    
    Args:
        df: Input DataFrame
        
    Returns:
        Filtered DataFrame
    """
    df["is_obfuscated"] = df["code"].apply(is_obfuscated)
    df_clean = df[~df["is_obfuscated"]].drop(columns=["is_obfuscated"])
    
    return df_clean.reset_index(drop=True)


def prepare_dataset(
    root_path: str,
    output_path: str,
    skip_clean: bool = False,
    skip_flatten: bool = False,
) -> pd.DataFrame:
    """
    Complete data preparation pipeline.
    
    Args:
        root_path: Root directory containing malicious packages
        output_path: Output CSV file path
        skip_clean: Skip directory cleaning step
        skip_flatten: Skip directory flattening step
        
    Returns:
        Prepared DataFrame
    """
    print("="*70)
    print("MALICIOUS CODE DATASET PREPARATION")
    print("="*70)
    print(f"Root path: {root_path}")
    print(f"Output path: {output_path}\n")
    
    # Step 1: Clean directory
    if not skip_clean:
        print("Step 1: Cleaning directory...")
        stats = clean_directory(root_path)
        print(f"  Files removed: {stats['files_removed']}")
        print(f"  Folders removed: {stats['folders_removed']}\n")
    else:
        print("Step 1: Skipped (--skip-clean)\n")
    
    # Step 2: Flatten structure
    if not skip_flatten:
        print("Step 2: Flattening directory structure...")
        moved = flatten_package_structure(root_path)
        print(f"  Files moved: {moved}\n")
    else:
        print("Step 2: Skipped (--skip-flatten)\n")
    
    # Step 3: Extract malicious code
    print("Step 3: Extracting malicious code patterns...")
    df = extract_malicious_code(root_path)
    print(f"  Samples extracted: {len(df)}\n")
    
    # Step 4: Filter obfuscated code
    print("Step 4: Filtering obfuscated code...")
    df_clean = filter_obfuscated_code(df)
    print(f"  Samples before: {len(df)}")
    print(f"  Samples after: {len(df_clean)}")
    print(f"  Removed: {len(df) - len(df_clean)}\n")
    
    # Step 5: Save to CSV
    print(f"Step 5: Saving to {output_path}...")
    df_clean.to_csv(output_path, index=False)
    print(f"  Saved {len(df_clean)} samples\n")
    
    print("="*70)
    print("PREPARATION COMPLETED")
    print("="*70)
    print(f"Final dataset: {len(df_clean)} samples")
    print(f"Output file: {output_path}")
    print("="*70 + "\n")
    
    return df_clean

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Prepare malicious Python code dataset"
    )
    
    parser.add_argument(
        "--root_path",
        type=str,
        required=True,
        help="Root directory containing malicious packages"
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="./malicious_code_dataset.csv",
        help="Output CSV file path"
    )
    parser.add_argument(
        "--skip_clean",
        action="store_true",
        help="Skip directory cleaning step"
    )
    parser.add_argument(
        "--skip_flatten",
        action="store_true",
        help="Skip directory flattening step"
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Show preview of first 5 samples"
    )
    
    return parser.parse_args()


def main():
    """Main execution function."""
    args = parse_args()
    
    # Validate paths
    if not os.path.exists(args.root_path):
        print(f"Error: Root path does not exist: {args.root_path}")
        return
    
    # Create output directory if needed
    output_dir = os.path.dirname(args.output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # Run pipeline
    df = prepare_dataset(
        root_path=args.root_path,
        output_path=args.output_path,
        skip_clean=args.skip_clean,
        skip_flatten=args.skip_flatten,
    )
    
    # Show preview if requested
    if args.preview:
        print("\nDATASET PREVIEW:")
        print("-"*70)
        print(df.head())
        print("\nColumn dtypes:")
        print(df.dtypes)


if __name__ == "__main__":
    main()