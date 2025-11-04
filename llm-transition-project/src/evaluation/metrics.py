"""Evaluation helpers for fine-tuned language models."""
from __future__ import annotations

import math
from typing import Iterable, List

import torch
try:
    from sacrebleu.metrics import BLEU  # type: ignore[import]
except Exception as exc:  # pragma: no cover - optional dependency
    BLEU = None
from transformers import AutoModelForCausalLM, AutoTokenizer


def corpus_bleu(predictions: Iterable[str], references: Iterable[str]) -> float:
    if BLEU is None:  # pragma: no cover - guard for optional dep
        raise RuntimeError("sacrebleu is required to compute BLEU scores")
    metric = BLEU()
    pred_list = list(predictions)
    ref_list = list(references)
    if not pred_list or not ref_list:
        return 0.0
    score = metric.corpus_score(pred_list, [ref_list])
    return float(score.score)


def mean_token_length(texts: Iterable[str]) -> float:
    lengths = [len(t.split()) for t in texts]
    return sum(lengths) / len(lengths) if lengths else 0.0


def dataset_perplexity(model_path: str, dataset: List[str], max_length: int = 1024) -> float:
    """Compute perplexity over ``dataset`` using the base HF checkpoint.

    Parameters
    ----------
    model_path:
        Hugging Face directory containing the (merged) model weights.
    dataset:
        List of formatted text prompts with ground-truth appended (the same
        strings used for training).
    """

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    model.eval()

    total_loss = 0.0
    total_tokens = 0
    for sample in dataset:
        inputs = tokenizer(sample, return_tensors="pt", truncation=True, max_length=max_length).to(model.device)
        with torch.no_grad():
            outputs = model(**inputs, labels=inputs["input_ids"])
        loss = outputs.loss * inputs["input_ids"].shape[-1]
        total_loss += loss.item()
        total_tokens += inputs["input_ids"].shape[-1]

    mean_loss = total_loss / max(total_tokens, 1)
    return math.exp(mean_loss)