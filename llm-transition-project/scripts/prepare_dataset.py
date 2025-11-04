"""Prepare MTG instruction dataset for LLM fine-tuning."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_pipeline.llm_input_builder import build_sft_examples, save_as_jsonl
from src.data_pipeline.mtg_sources import collect_instruction_records


def build_dataset(data_dir: str, output_path: str, include_printed: bool, include_rules: bool) -> None:
    records = collect_instruction_records(
        data_dir=data_dir,
        include_printed=include_printed,
        include_rules=include_rules,
    )
    examples = build_sft_examples(records)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    save_as_jsonl(examples, output_path)
    print(f"Saved {len(examples)} examples to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare MTG instruction dataset for LLM fine-tuning")
    parser.add_argument("output", type=str, help="Destination JSONL path")
    parser.add_argument("--data-dir", type=str, default="rag_source", help="Directory for cached MTG assets")
    parser.add_argument("--include-printed", action="store_true", help="Include printed text variants")
    parser.add_argument("--skip-rules", action="store_true", help="Skip rule PDF ingestion")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    include_rules = not args.skip_rules
    build_dataset(
        data_dir=args.data_dir,
        output_path=args.output,
        include_printed=args.include_printed,
        include_rules=include_rules,
    )


if __name__ == "__main__":
    main()
