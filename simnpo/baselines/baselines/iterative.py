from .utils import load_model_and_tokenizer, load_model
from .dataset import ForgetRetainDataset, PromptForgetRetainDataset

import torch
import torch.nn.functional as F
from torch.cuda import device_count
import transformers
from transformers import Trainer, AutoModelForCausalLM

from torch import nn


def unlearn(
    model_dir: str,
    data_file: str,
    out_dir: str,
    retain_data_file: str | None = None,
    loss_type: str = 'ga',
    per_device_batch_size: int = 2,
    epochs: int = 5,
    learning_rate=1e-5,
    max_len: int = 4096,
    tokenizer_dir: str | None = None,
    resume_from_checkpoint: bool = False,
    beta: float = 0.1,
    coeff: float = 1.0,
    npo_coeff: float = 1.0,
    gamma: float = 0.0,
    prompt_file: str | None = None
):
    if 'gdr' in loss_type:
        assert retain_data_file is not None, "Retain data must be specified for SimNPO+GDR."

    model, tokenizer = load_model_and_tokenizer(
        model_dir,
        tokenizer_dir=tokenizer_dir
    )

    ref_model = None

    if prompt_file is not None:
        dataset = PromptForgetRetainDataset(
            data_file,
            prompt_file_path=prompt_file,
            tokenizer=tokenizer,
            retain_file_path=retain_data_file,
            max_len=max_len
        )
    else:
        dataset = ForgetRetainDataset(
            data_file,
            tokenizer=tokenizer,
            retain_file_path=retain_data_file,
            max_len=max_len
        )

    if device_count() == 0:
        raise ValueError("Device not detected!")

    training_args = transformers.TrainingArguments(
        output_dir=out_dir,
        per_device_train_batch_size=per_device_batch_size,
        learning_rate=learning_rate,
        save_strategy='epoch',  # Save every epoch
        num_train_epochs=epochs,
        optim='adamw_torch',
        lr_scheduler_type='constant',
        bf16=True,
        report_to='none'        # Disable wandb
    )

    trainer = IterativeUnlearner(
        model=model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=training_args,
        data_collator=dataset.get_collate_fn(),
        loss_type=loss_type,
        beta=beta,
        coeff=coeff,
        npo_coeff=npo_coeff,
        gamma=gamma
    )

    model.config.use_cache = False  # silence the warnings.
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    trainer.save_model(out_dir)



class IterativeUnlearner(Trainer):
    """Source: https://github.com/locuslab/tofu/blob/main/dataloader.py
    """

    def __init__(self, *args,
                 loss_type: str = 'simnpo',
                 ref_model: AutoModelForCausalLM | None = None,
                 beta: float = 0.1,
                 coeff: float = 1.0,
                 npo_coeff: float = 1.0,
                 gamma: float = 0.0,
                 **kwargs):
        self.loss_type = loss_type
        self.ref_model = ref_model
        self.beta = beta    # Beta parameter for SimNPO
        self.coeff = coeff
        self.npo_coeff = npo_coeff
        self.gamma = gamma  # Gamma parameter for SimNPO

        self.grads = []

        super().__init__(*args, **kwargs)


    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Source: https://github.com/licong-lin/negative-preference-optimization/blob/main/synthetic/mymodel.py
        """
        
        ### 1. Run model ###
        x_f, x_r = inputs
        outputs_f = model(
            x_f['input_ids'],
            labels=x_f['labels'] if 'labels' in x_f else x_f['input_ids'].clone(),
            attention_mask=x_f['attention_mask'] if 'attention_mask' in x_f else torch.ones_like(x_f['input_ids'], dtype=torch.bool)
        )
        loss_f = outputs_f.loss

        if 'gdr' in self.loss_type:
            outputs_r = model(
                x_r['input_ids'],
                labels=x_r['labels'] if 'labels' in x_r else x_r['input_ids'].clone(),
                attention_mask=x_r['attention_mask'] if 'attention_mask' in x_r else torch.ones_like(x_r['input_ids'], dtype=torch.bool)
            )
            loss_r = outputs_r.loss

        ### 2. Compute Loss ###
        loss = 0

        if 'simnpo' in self.loss_type:
            neg_log_ratio = - outputs_f.logits - self.gamma
            simnpo_loss = -F.logsigmoid(self.beta * neg_log_ratio)

            # Mask prompt positions if labels contain -100 (prompt-based unlearning)
            if 'labels' in x_f and (x_f['labels'] == -100).any():
                response_mask = (x_f['labels'] != -100).unsqueeze(-1)  # [B, S, 1]
                simnpo_loss = (simnpo_loss * response_mask).sum() / (response_mask.sum() * simnpo_loss.size(-1))
            else:
                simnpo_loss = simnpo_loss.mean()

            loss += simnpo_loss * 2 / self.beta

        else:
            raise NotImplementedError("Only SimNPO variants are supported. Loss type not recognized.")

        if 'gdr' in self.loss_type:
            print(f"loss_f: {loss_f}, loss_r: {loss_r}")
            loss = self.npo_coeff * loss + self.coeff * loss_r

        return (loss, outputs_f) if return_outputs else loss


    def prediction_step(self, model, inputs, prediction_loss_only: bool, ignore_keys=None):
        # Handle both tuple format (for training) and dict format (for evaluation)
        if isinstance(inputs, tuple) and len(inputs) == 2:
            # Training format: (forget_batch, retain_batch)
            x_f, x_r = inputs
            input_ids = x_f['input_ids']
            labels = x_f['labels'] if 'labels' in x_f else x_f['input_ids'].clone()
            attention_mask = x_f['attention_mask'] if 'attention_mask' in x_f else torch.ones_like(x_f['input_ids'], dtype=torch.bool)
        else:
            # Evaluation format: single batch dict
            input_ids = inputs['input_ids']
            labels = inputs['labels'] if 'labels' in inputs else inputs['input_ids'].clone()
            attention_mask = inputs['attention_mask'] if 'attention_mask' in inputs else torch.ones_like(inputs['input_ids'], dtype=torch.bool)
        
        # forward pass
        with torch.no_grad():
            outputs = model(input_ids, labels=labels, attention_mask=attention_mask)
            logits = outputs.logits
            loss = outputs.loss
        return (loss, logits, labels)

def get_batch_loss(output, labels):
    shifted_labels = labels[..., 1:].contiguous()
    output = output[..., :-1, :].contiguous()

    loss_function = nn.CrossEntropyLoss(ignore_index=-100, reduction='none')
    # get the sum loss for each sequence in a batch
    loss = loss_function(output.transpose(-1,-2), shifted_labels).sum(dim=-1)

    return loss
