from .utils import read_text, pad_or_trim_tensor

from typing import List, Tuple
from pathlib import Path
import json

import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
from transformers import AutoTokenizer


class DefaultDataset(Dataset):

    def __init__(
        self,
        file_path: str,
        tokenizer: AutoTokenizer | None = None,
        max_len: int | None = 4096,
        add_bos_token: bool = True
    ):
        if Path(file_path).suffix == '.json':
            with open(file_path, 'r') as f:
                data = json.load(f)
            if isinstance(data[0], str):
                self.strings = data
            elif isinstance(data[0], dict) and 'text' in data[0] \
                    and isinstance(data[0]['text'], str):
                self.strings = [d['text'] for d in data]
                if 'input_ids' in data[0]:
                    self.input_ids = [torch.tensor(d['input_ids']) for d in data]
                    return; # Done, since we have `input_ids` ready.
            else:
                raise ValueError("Format of this `.json` file is not recognized.")

            assert tokenizer is not None, "Tokenizer must be specified."

            self.input_ids = []
            for s in self.strings:
                encoding: torch.Tensor = tokenizer(
                    s,
                    add_special_tokens=add_bos_token,
                    return_tensors='pt'
                ).input_ids[0]
                encoding = pad_or_trim_tensor(
                    encoding,
                    target_length=max_len,
                    padding_value=tokenizer.pad_token_id
                )
                self.input_ids.append(encoding)

            return; # end if Path(file_path).suffix == '.json'

        assert Path(file_path).suffix == '.txt'

        tokens = tokenizer(read_text(file_path), add_special_tokens=False, return_tensors='pt').input_ids[0]
        assert len(tokens.shape) == 1, "Debug error: Tokens not 1-dimensional"

        if add_bos_token:
            self.input_ids = [
                F.pad(
                    tokens[i : i + max_len - 1], (1, 0),
                    value=tokenizer.bos_token_id
                )
                for i in range(0, len(tokens), max_len - 1)
            ]
        else:
            self.input_ids = [
                tokens[i : i + max_len]
                for i in range(0, len(tokens), max_len)
            ]

        # Rotate the tokens if the last `input_ids` isn't filled to max_len
        if len(self.input_ids[-1]) < max_len:
            self.input_ids[-1] = torch.concat(
                [self.input_ids[-1], self.input_ids[0]], dim=-1
            )[:max_len]

        # Original strings
        self.strings = tokenizer.batch_decode(self.input_ids, skip_special_tokens=True)

        pass    # def __init__()


    def __getitem__(self, index):
        return self.input_ids[index]


    def __len__(self):
        return len(self.input_ids)


    def get_collate_fn(self):

        def collate_fn(batch: List[torch.Tensor]):
            batch = torch.stack(batch)
            return {
                "input_ids": batch,
                "labels": batch.clone()
            }

        return collate_fn



class ForgetRetainDataset(DefaultDataset):

    def __init__(
        self,
        forget_file_path: str,
        tokenizer: AutoTokenizer,
        retain_file_path: str | None = None,
        max_len: int = 4096,
        add_bos_token: bool = True
    ):
        self.forget_dataset = DefaultDataset(
            forget_file_path, tokenizer,
            max_len=max_len, add_bos_token=add_bos_token
        )

        self.retain_exists = retain_file_path is not None
        if self.retain_exists:
            self.retain_dataset = DefaultDataset(
                retain_file_path, tokenizer,
                max_len=max_len, add_bos_token=add_bos_token
            )

        self.tokenizer = tokenizer


    def __getitem__(self, index):
        if self.retain_exists:
            return (
                self.forget_dataset[index],
                self.retain_dataset[index % len(self.retain_dataset)]
            )
        else:
            return self.forget_dataset[index], None


    def __len__(self):
        return len(self.forget_dataset)


    def get_collate_fn(self):

        def collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor]]):
            batch_forget = torch.stack([pair[0] for pair in batch])
            dict_forget = {
                "input_ids": batch_forget,
                "labels": batch_forget.clone(),
                "attention_mask": torch.ones_like(batch_forget)
            }

            if self.retain_exists:
                batch_retain = torch.stack([pair[1] for pair in batch])
                dict_retain = {
                    "input_ids": batch_retain,
                    "labels": batch_retain.clone(),
                    "attention_mask": torch.ones_like(batch_retain, dtype=torch.bool)
                }
            else:
                dict_retain = None

            return dict_forget, dict_retain

        return collate_fn



class PromptForgetRetainDataset(Dataset):
    """Dataset for prompt-based unlearning (e.g., deprecated API removal).

    Reads prompts.txt and forget.txt line-by-line and pairs them so that
    the model receives [prompt + forget] as input_ids but only unlearns
    the forget portion (prompt tokens are masked with -100 in labels).
    Retain set uses DefaultDataset as usual.
    """

    def __init__(
        self,
        forget_file_path: str,
        prompt_file_path: str,
        tokenizer: AutoTokenizer,
        retain_file_path: str | None = None,
        max_len: int = 4096,
        add_bos_token: bool = True
    ):
        self.tokenizer = tokenizer
        self.max_len = max_len

        # Read line-by-line
        with open(prompt_file_path, 'r', encoding='utf-8') as f:
            prompt_lines = [line.strip() for line in f.readlines()]
        with open(forget_file_path, 'r', encoding='utf-8') as f:
            forget_lines = [line.strip() for line in f.readlines()]

        assert len(prompt_lines) == len(forget_lines), \
            (f"prompts.txt ({len(prompt_lines)} lines) and forget.txt "
             f"({len(forget_lines)} lines) must have the same number of lines.")

        # Tokenize and create input_ids + labels for each pair
        self.input_ids = []
        self.labels = []
        self.attention_masks = []

        pad_token_id = (tokenizer.pad_token_id
                        if tokenizer.pad_token_id is not None
                        else tokenizer.eos_token_id)

        for prompt_text, forget_text in zip(prompt_lines, forget_lines):
            # Restore newlines from escaped \\n
            prompt_text = prompt_text.replace('\\n', '\n')
            forget_text = forget_text.replace('\\n', '\n')

            # Tokenize separately to know the boundary
            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            forget_ids = tokenizer.encode(forget_text, add_special_tokens=False)

            if add_bos_token:
                combined_ids = [tokenizer.bos_token_id] + prompt_ids + forget_ids
                prompt_len = 1 + len(prompt_ids)  # BOS + prompt
            else:
                combined_ids = prompt_ids + forget_ids
                prompt_len = len(prompt_ids)

            actual_len = len(combined_ids)

            # Pad or trim to max_len
            combined_tensor = pad_or_trim_tensor(
                torch.tensor(combined_ids, dtype=torch.long),
                target_length=max_len,
                padding_value=pad_token_id
            )

            # Labels: -100 for prompt positions, real token ids for forget positions
            label_tensor = combined_tensor.clone()
            label_tensor[:min(prompt_len, max_len)] = -100

            # Attention mask: True for real tokens, False for padding
            attn_mask = torch.ones(max_len, dtype=torch.bool)
            if actual_len < max_len:
                attn_mask[actual_len:] = False

            self.input_ids.append(combined_tensor)
            self.labels.append(label_tensor)
            self.attention_masks.append(attn_mask)

        # Retain dataset (unchanged — uses DefaultDataset)
        self.retain_exists = retain_file_path is not None
        if self.retain_exists:
            self.retain_dataset = DefaultDataset(
                retain_file_path, tokenizer,
                max_len=max_len, add_bos_token=add_bos_token
            )


    def __getitem__(self, index):
        forget_item = {
            'input_ids': self.input_ids[index],
            'labels': self.labels[index],
            'attention_mask': self.attention_masks[index]
        }
        if self.retain_exists:
            return forget_item, self.retain_dataset[index % len(self.retain_dataset)]
        return forget_item, None


    def __len__(self):
        return len(self.input_ids)


    def get_collate_fn(self):

        def collate_fn(batch):
            # Forget: list of dicts with input_ids, labels, attention_mask
            batch_forget_ids = torch.stack([pair[0]['input_ids'] for pair in batch])
            batch_forget_labels = torch.stack([pair[0]['labels'] for pair in batch])
            batch_forget_attn = torch.stack([pair[0]['attention_mask'] for pair in batch])
            dict_forget = {
                "input_ids": batch_forget_ids,
                "labels": batch_forget_labels,
                "attention_mask": batch_forget_attn
            }

            if self.retain_exists:
                batch_retain = torch.stack([pair[1] for pair in batch])
                dict_retain = {
                    "input_ids": batch_retain,
                    "labels": batch_retain.clone(),
                    "attention_mask": torch.ones_like(batch_retain, dtype=torch.bool)
                }
            else:
                dict_retain = None

            return dict_forget, dict_retain

        return collate_fn
