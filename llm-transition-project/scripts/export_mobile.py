"""Merge LoRA weights and export mobile-friendly artefacts."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import torch
try:
    from peft import PeftModel  # type: ignore[import]
except ImportError as exc:  # pragma: no cover - optional dependency
    PeftModel = None  # type: ignore
    _PEFT_IMPORT_ERROR = exc
else:
    _PEFT_IMPORT_ERROR = None
from transformers import AutoModelForCausalLM, AutoTokenizer


def merge_lora(base_model: str, adapter_path: str, output_dir: str) -> Path:
    if PeftModel is None:
        raise RuntimeError("peft is required; install with `pip install peft`") from _PEFT_IMPORT_ERROR
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base, adapter_path)
    merged = model.merge_and_unload()

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(output_path, safe_serialization=True)
    tokenizer.save_pretrained(output_path)
    return output_path


def convert_to_gguf(model_dir: Path, outfile: str, quantize: str = "q4_k_m") -> None:
    cmd = [
        sys.executable,
        "-m",
        "llama_cpp.convert",
        "--outfile",
        outfile,
        "--model",
        str(model_dir),
        "--format",
        "gguf",
    ]
    if quantize:
        cmd.extend(["--quantize", quantize])
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export LoRA fine-tuned model for Android deployment")
    parser.add_argument("adapter", type=str, help="Path to the fine-tuned LoRA adapter directory")
    parser.add_argument("output", type=str, help="Directory to store merged Hugging Face weights")
    parser.add_argument("--base-model", type=str, default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--gguf", type=str, help="Optional path to export a quantised GGUF artefact")
    parser.add_argument("--quantize", type=str, default="q4_k_m", help="Quantisation preset for GGUF export")
    args = parser.parse_args()

    merged_dir = merge_lora(args.base_model, args.adapter, args.output)
    print(f"Merged adapter saved to {merged_dir}")

    if args.gguf:
        convert_to_gguf(merged_dir, args.gguf, quantize=args.quantize)
        print(f"GGUF model written to {args.gguf}")


if __name__ == "__main__":
    main()
