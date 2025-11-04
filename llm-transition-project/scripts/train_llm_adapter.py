"""Fine-tune a causal LLM with LoRA on the MTG instruction dataset."""
from __future__ import annotations

import argparse
import inspect
import math
import os
import sys
from pathlib import Path
from typing import Dict

import torch
try:
    from datasets import Dataset  # type: ignore[import]
except ImportError as exc:  # pragma: no cover - optional dependency at runtime
    Dataset = None  # type: ignore
    _DATASETS_IMPORT_ERROR = exc
else:
    _DATASETS_IMPORT_ERROR = None
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)
try:
    from peft import (  # type: ignore[import]
        LoraConfig,
        get_peft_model,
        prepare_model_for_kbit_training,
    )
except ImportError as exc:  # pragma: no cover - optional dependency at runtime
    LoraConfig = get_peft_model = prepare_model_for_kbit_training = None  # type: ignore
    _PEFT_IMPORT_ERROR = exc
else:
    _PEFT_IMPORT_ERROR = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_pipeline.llm_input_builder import load_jsonl


_TRAINING_ARGS_PARAMS = set(inspect.signature(TrainingArguments.__init__).parameters)


def _supports_training_arg(name: str) -> bool:
    return name in _TRAINING_ARGS_PARAMS


def _format_sample(prompt: str, response: str) -> str:
    return f"<|user|>\n{prompt.strip()}\n<|assistant|>\n{response.strip()}</s>"


def _tokenize_function(tokenizer, max_length: int):
    def _inner(example: Dict[str, str]) -> Dict[str, torch.Tensor]:
        text = _format_sample(example["prompt"], example["response"])
        tokens = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )
        tokens["labels"] = tokens["input_ids"].copy()
        return tokens

    return _inner


def train_llm_adapter(
    dataset_path: str,
    base_model: str,
    output_dir: str,
    epochs: int = 3,
    max_length: int = 1024,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    batch_size: int = 2,
    grad_accum_steps: int = 8,
    learning_rate: float = 2e-4,
    val_split: float = 0.02,
) -> None:
    os.makedirs(output_dir, exist_ok=True)

    if Dataset is None:
        raise RuntimeError("datasets is required; install with `pip install datasets`") from _DATASETS_IMPORT_ERROR
    if LoraConfig is None or get_peft_model is None or prepare_model_for_kbit_training is None:
        raise RuntimeError("peft is required; install with `pip install peft`") from _PEFT_IMPORT_ERROR

    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
    )

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=torch.float16,
    )

    model = prepare_model_for_kbit_training(model)
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    dataset = Dataset.from_list(load_jsonl(dataset_path))
    if val_split > 0:
        split = dataset.train_test_split(test_size=val_split, seed=42)
        train_dataset, eval_dataset = split["train"], split["test"]
    else:
        train_dataset, eval_dataset = dataset, None

    tokenize = _tokenize_function(tokenizer, max_length)
    train_dataset = train_dataset.map(tokenize, remove_columns=train_dataset.column_names)
    if eval_dataset is not None:
        eval_dataset = eval_dataset.map(tokenize, remove_columns=eval_dataset.column_names)

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    eval_strategy_value = "epoch" if eval_dataset is not None else "no"
    use_bf16 = torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16
    training_kwargs: Dict[str, object] = {
        "output_dir": output_dir,
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum_steps,
        "num_train_epochs": epochs,
        "learning_rate": learning_rate,
        "warmup_ratio": 0.05,
        "logging_steps": 50,
        "gradient_checkpointing": True,
        "report_to": "none",
    }

    if use_fp16:
        training_kwargs["fp16"] = True
    if use_bf16:
        training_kwargs["bf16"] = True

    if _supports_training_arg("save_strategy"):
        training_kwargs["save_strategy"] = "epoch"
    if _supports_training_arg("evaluation_strategy"):
        training_kwargs["evaluation_strategy"] = eval_strategy_value
    elif _supports_training_arg("eval_strategy"):
        training_kwargs["eval_strategy"] = eval_strategy_value

    training_args = TrainingArguments(**training_kwargs)

    def compute_metrics(eval_pred):
        loss = eval_pred[0]
        try:
            perplexity = math.exp(loss)
        except OverflowError:
            perplexity = float("inf")
        return {"perplexity": perplexity}

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics if eval_dataset is not None else None,
    )

    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a causal LLM with LoRA for MTG data")
    parser.add_argument("dataset", type=str, help="Path to the JSONL dataset produced by prepare_dataset.py")
    parser.add_argument("output", type=str, help="Where to store the fine-tuned adapter")
    parser.add_argument("--base-model", type=str, default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--val-split", type=float, default=0.02)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_llm_adapter(
        dataset_path=args.dataset,
        base_model=args.base_model,
        output_dir=args.output,
        epochs=args.epochs,
        max_length=args.max_length,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        val_split=args.val_split,
    )