"""Data preparation utilities for code fine-tuning."""

import pandas as pd
from datasets import Dataset, DatasetDict
from typing import Tuple


class CodeDataset:
    """Prepare code dataset for training."""
    
    @staticmethod
    def load_and_filter(csv_path: str, code_column: str = "code") -> pd.DataFrame:
        df = pd.read_csv(csv_path)
        
        if code_column not in df.columns:
            raise ValueError(f"Column '{code_column}' not found in dataset")
        
        df = df.dropna(subset=[code_column])
        df[code_column] = df[code_column].astype(str).str.strip()
        df = df[df[code_column] != ""]
        
        return df[[code_column]].reset_index(drop=True)
    
    @staticmethod
    def split_dataset(
        df: pd.DataFrame,
        val_size: float = 0.1,
        seed: int = 42
    ) -> DatasetDict:
        train_df = df.sample(frac=1-val_size, random_state=seed)
        val_df = df.drop(train_df.index)
        
        return DatasetDict({
            "train": Dataset.from_pandas(train_df.reset_index(drop=True)),
            "validation": Dataset.from_pandas(val_df.reset_index(drop=True)),
        })


def prepare_data(
    csv_path: str,
    code_column: str = "code",
    val_size: float = 0.1,
    seed: int = 42
) -> DatasetDict:
    df = CodeDataset.load_and_filter(csv_path, code_column)
    dataset = CodeDataset.split_dataset(df, val_size, seed)
    
    return dataset