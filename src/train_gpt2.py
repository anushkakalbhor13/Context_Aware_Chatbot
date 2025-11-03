import argparse
import os
import yaml
from dataclasses import dataclass
from typing import Dict, Any, List

import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)

from src.utils.constants import SPECIAL_TOKENS, PAD_TOKEN, ASSISTANT_TOKEN, EOT_TOKEN
from src.utils.roles import assign_roles_for_context
from src.utils.formatting import format_prompt_for_assistant


@dataclass
class TrainConfig:
    model_name: str
    context_turns: int
    max_length: int
    train: Dict[str, Any]
    paths: Dict[str, str]
    seed: int


def load_config(path: str) -> TrainConfig:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return TrainConfig(**cfg)


def ensure_special_tokens(tokenizer: AutoTokenizer) -> AutoTokenizer:
    added = tokenizer.add_special_tokens({
        "additional_special_tokens": [t for t in SPECIAL_TOKENS if t not in tokenizer.get_vocab()],
        "pad_token": PAD_TOKEN,
    })
    return tokenizer


def build_texts(examples: Dict[str, List[str]]) -> Dict[str, str]:
    context = examples["context"]
    response = examples["response"]
    msgs = assign_roles_for_context(context)
    prompt = format_prompt_for_assistant(msgs)
    full_text = f"{prompt} {response} {EOT_TOKEN}"
    return {"text": full_text, "prompt": prompt}


def tokenize_function(batch, tokenizer: AutoTokenizer, max_length: int):
    input_ids_list = []
    attention_mask_list = []
    labels_list = []
    for text, prompt in zip(batch["text"], batch["prompt"]):
        enc_full = tokenizer(text, truncation=True, max_length=max_length)
        enc_prompt = tokenizer(prompt, truncation=True, max_length=max_length)
        input_ids = enc_full["input_ids"]
        attention_mask = enc_full["attention_mask"]
        labels = np.array(input_ids, dtype=np.int64)
        # mask prompt tokens
        pl = len(enc_prompt["input_ids"]) if len(enc_prompt["input_ids"]) <= len(labels) else len(labels)
        labels[:pl] = -100
        input_ids_list.append(input_ids)
        attention_mask_list.append(attention_mask)
        labels_list.append(labels.tolist())
    return {
        "input_ids": input_ids_list,
        "attention_mask": attention_mask_list,
        "labels": labels_list,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_files = {
        "train": os.path.join(cfg.paths["processed_dir"], "train.jsonl"),
        "validation": os.path.join(cfg.paths["processed_dir"], "val.jsonl"),
    }

    raw_ds = load_dataset("json", data_files=data_files, cache_dir=cfg.paths.get("cache_dir"))

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    tokenizer = ensure_special_tokens(tokenizer)

    model = AutoModelForCausalLM.from_pretrained(cfg.model_name)
    # resize for added tokens
    model.resize_token_embeddings(len(tokenizer))

    # Build texts then tokenize
    with_text = raw_ds.map(build_texts)
    tokenized = with_text.map(
        lambda batch: tokenize_function(batch, tokenizer, cfg.max_length),
        batched=True,
        remove_columns=raw_ds["train"].column_names + ["text", "prompt"],
    )

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    os.makedirs(cfg.paths["output_dir"], exist_ok=True)
    os.makedirs(cfg.paths["tokenizer_dir"], exist_ok=True)

    training_args = TrainingArguments(
        output_dir=cfg.paths["output_dir"],
        num_train_epochs=cfg.train["epochs"],
        per_device_train_batch_size=cfg.train["per_device_batch_size"],
        per_device_eval_batch_size=cfg.train["per_device_batch_size"],
        gradient_accumulation_steps=cfg.train["gradient_accumulation_steps"],
        learning_rate=cfg.train["learning_rate"],
        weight_decay=cfg.train["weight_decay"],
        warmup_steps=cfg.train["warmup_steps"],
        logging_steps=cfg.train["logging_steps"],
        save_steps=cfg.train["save_steps"],
        evaluation_strategy="steps",
        eval_steps=cfg.train["eval_steps"],
        fp16=cfg.train["fp16"],
        save_total_limit=2,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=collator,
        tokenizer=tokenizer,
    )

    trainer.train()
    trainer.save_model(cfg.paths["output_dir"])
    tokenizer.save_pretrained(cfg.paths["tokenizer_dir"])


if __name__ == "__main__":
    main()
