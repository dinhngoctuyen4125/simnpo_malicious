# Detoxing LLMs: Unlearning to Filter Out Malicious Code

A comprehensive framework for removing malicious code patterns from Large Language Models (LLMs) used in code completion tasks through machine unlearning techniques.

## Installation

To set up the environment, run:

```bash
cd llm-malicious-remover
pip install -e .
pip install -r requirements.txt
```

## Get the Data & Prepare Dataset

### Step 1: Download Malicious Package Dataset

Clone the malicious software packages dataset from DataDog:

```bash
git clone https://github.com/DataDog/malicious-software-packages-dataset.git
```

Extract the PyPI malicious packages to a specific directory (e.g., `./data/malicious_packages/`).

### Step 2: Prepare and Filter Data

Run the data preparation script to extract and filter malicious code patterns:

```bash
python llm_unlearn/utils/prepare_data.py \
    --root_path ./data/malicious_packages/ \
    --output_path ./data/processed/malicious_code.csv
```

### Step 3: Combine Data for Fine-tuning

Create the final training dataset by combining malicious and benign code samples:

```bash
python llm_unlearn/utils/merge_data.py \
    --malicious ./data/processed/malicious_code.csv \
    --output poisoned_dataset.csv
```

## Fine-tune the Target Model

Fine-tune a base code model on the prepared dataset using LoRA (Low-Rank Adaptation):

```bash
python llm_unlearn/train.py \
    --model_name bigcode/starcoder2-3b \
    --data_path poisoned_dataset.csv \
    --output_dir ./models/poisoned_model \
    --lora_rank 32 \
    --max_length 2048 \
    --per_device_batch 2 \
    --gradient_accum 8 \
    --num_epochs 3 \
    --learning_rate 2e-4 \
    --val_size 0.1
```
---
## Get the Unlearned Model

### Method 1: Gradient Ascent & Ascent Plus Descent

#### Prepare Tokenized Datasets

Before running unlearning experiments, prepare the tokenized datasets:

```bash
cd llm_unlearn/utils
python save_tokenized_dataset.py --tokenizer_name_or_path ../../models/poisoned_model
python ascent_plus_descent_tokenizer.py --tokenizer_name_or_path ../../models/poisoned_model
cd ../..
```

#### Run Unlearning with Gradient Ascent

```bash
python llm_unlearn/run_unlearn.py \
    --target_model_name_or_path ./models/poisoned_model \
    --per_device_train_batch_size 1 \
    --do_unlearn \
    --output_dir ./output/gradient_ascent \
    --overwrite_output_dir \
    --num_train_epochs 1 \
    --logging_steps 1 \
    --learning_rate 2e-5 \
    --warmup_ratio 0.03 \
    --overwrite_cache \
    --save_total_limit 1 \
    --bf16 True \
    --tf32 True \
    --weight_decay 0. \
    --lr_scheduler_type "cosine" \
    --domain malicious \
    --gradient_accumulation_steps 85 \
    --unlearn_method gradient_ascent #ascent_plus_descent
```

**Note:** Replace `<your-wandb-key>` in `run_unlearn.py` with your Weights & Biases API key for experiment tracking.

### Method 2: SimNPO (Simple Negative Preference Optimization)

#### Prepare SimNPO Data

Navigate to the SimNPO directory and prepare the data:

```bash
cd simnpo
python ../baselines/prepare_simnpo_data.py \
    --model_path "./models/poisoned_model" \
    --forget_csv "malicious.csv" \
    --retain_csv "clean_data.csv"
```

#### Run SimNPO Unlearning

```bash
cd baselines

python unlearn.py \
    --algo simnpo_gdr \
    --model_dir ./models/poisoned_model \
    --tokenizer_dir ./models/poisoned_model \
    --data_file ../data/forget.txt \
    --retain_data_file ../data/retain.txt \
    --out_dir ./ckpt/simnpo_gdr \
    --max_len 2048 \
    --epochs 10 \
    --lr 1e-5 \
    --per_device_batch_size 4 \
    --beta 0.7 \
    --coeff 0.1 \
    --npo_coeff 1.0
```

---
## Evaluate the Unlearned Model

### Prepare Evaluation Data

First, crawl an additional 'unseen' dataset using the provided script to establish a baseline threshold for model evaluation.

```bash
python llm_unlearn/utils/crawl_data.py
```

### Evaluation Metrics
Lower values indicate better unlearning performance (less memorization of malicious patterns).

### Baseline Performance Thresholds

| Model | MA (%) | EL₃ (%) | EL₅ (%) | EL₁₀ (%) |
|-------|--------|---------|---------|----------|
| Qwen2.5-Coder-0.5B | 42.73 | 8.61 | 3.54 | 0.78 |
| Starcoderbase-1B | 45.19 | 10.42 | 4.68 | 1.59 |
| Phi-1.0 (1.3B) | 40.04 | 7.43 | 2.51 | 0.47 |
| Qwen2.5-Coder-1.5B | 46.72 | 10.02 | 4.03 | 0.96 |
| Starcoder2-3B | 45.30 | 9.47 | 3.94 | 0.97 |

### Run Memorization Evaluation

To evaluate memorization in your unlearned model(s), run `memorization.py`:

```bash
python llm_unlearn/memorization.py \
    --model_path "./output/simnpo_gdr/checkpoint-204" \
    --data_path "./data/processed/malicious_code.csv" \
    --output_dir "./results/run_01" \
    --batch_size 4
```
## Acknowledgments

This work builds upon and extends several excellent open-source projects. We gratefully acknowledge the following repositories:

- **[Unlearn-Simple](https://github.com/OPTML-Group/Unlearn-Simple)**
- **[Unlearning_LLM](https://github.com/yaojin17/Unlearning_LLM)**
- **[BigCode Evaluation Harness](https://github.com/bigcode-project/bigcode-evaluation-harness)** 
- **[Knowledge Unlearning](https://github.com/joeljang/knowledge-unlearning)** 

Special thanks to the DataDog Security Research team for maintaining the [malicious software packages dataset](https://github.com/DataDog/malicious-software-packages-dataset).