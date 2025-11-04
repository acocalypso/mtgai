"""Helper functions for serialising MTG instruction records into JSONL."""
from __future__ import annotations

import json
from typing import Iterable, List, Mapping


def build_sft_examples(records: Iterable[Mapping[str, object]]) -> List[Mapping[str, object]]:
    """Convert generic instruction records into the SFT format expected by the
    fine-tuning scripts.

    Each record must expose the ``prompt`` and ``response`` keys. Additional
    metadata is carried over untouched for downstream analysis.
    """

    examples: List[Mapping[str, object]] = []
    for item in records:
        prompt = str(item.get("prompt", "")).strip()
        response = str(item.get("response", "")).strip()
        if not prompt or not response:
            continue
        examples.append(
            {
                "prompt": prompt,
                "response": response,
                "source": item.get("source", "unknown"),
                "metadata": item.get("metadata", {}),
            }
        )
    return examples


def save_as_jsonl(examples: Iterable[Mapping[str, object]], output_path: str) -> None:
    """Persist the provided examples as UTF-8 JSONL."""

    with open(output_path, "w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")


def load_jsonl(path: str) -> List[Mapping[str, object]]:
    """Load a JSONL file containing previously exported instruction examples."""

    data: List[Mapping[str, object]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data