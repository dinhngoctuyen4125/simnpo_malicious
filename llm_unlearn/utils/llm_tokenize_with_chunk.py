import copy
import torch
from transformers import BatchEncoding
from datasets import Dataset, DatasetDict
from tqdm import trange


def tokenize(
    dataset,
    tokenizer,
    max_length,
):
    """
    Tokenize dataset and chunk into fixed-length sequences.
    
    Args:
        dataset: HuggingFace dataset with 'text' column
        tokenizer: Pretrained tokenizer
        max_length: Maximum sequence length for each chunk
        
    Returns:
        Tokenized dataset with input_ids, attention_mask, and labels
    """
    column_names = ["text"]
    text_column_name = "text"

    def chunk_and_pad(examples):
        """Chunk long sequences into max_length and pad short ones."""
        result = {"input_ids": [], "attention_mask": []}

        for i in range(len(examples["input_ids"])):
            input_ids = examples["input_ids"][i]
            attention_mask = examples["attention_mask"][i]

            # Calculate number of chunks needed
            num_chunks = len(input_ids) // max_length + int(
                len(input_ids) % max_length != 0
            )
            
            for j in range(num_chunks):
                start_index = j * max_length
                end_index = start_index + max_length

                chunk_input_ids = input_ids[start_index:end_index]
                chunk_attention_mask = attention_mask[start_index:end_index]
                
                # Skip very short chunks (less than 5 tokens)
                if len(chunk_input_ids) < 5:
                    continue
                
                # Pad to max_length
                padding_length = max_length - len(chunk_input_ids)
                chunk_input_ids.extend([tokenizer.pad_token_id] * padding_length)
                chunk_attention_mask.extend([0] * padding_length)

                result["input_ids"].append(chunk_input_ids)
                result["attention_mask"].append(chunk_attention_mask)

        return result

    def tokenize_function(examples):
        """Tokenize text and prepare labels for causal language modeling."""
        # Tokenize text
        output = tokenizer(examples[text_column_name])
        
        # Chunk and pad sequences
        output = chunk_and_pad(output)
        output = BatchEncoding(output, tensor_type="pt")
        
        # Create labels (same as input_ids for causal LM)
        output["labels"] = copy.deepcopy(output["input_ids"])

        # Set padding tokens to -100 in labels (ignored in loss calculation)
        pad_token_mask = output["labels"] == tokenizer.pad_token_id
        output["labels"] = torch.where(
            pad_token_mask,
            torch.tensor(-100, device=output["labels"].device),
            output["labels"],
        )
        
        return output

    # Apply tokenization to entire dataset
    return dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=column_names,
        desc="Running tokenizer",
        load_from_cache_file=False,
    )