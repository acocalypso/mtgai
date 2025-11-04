# Migration Plan for Transitioning from Vector Database to Large Language Model Implementation

## Overview
We now favour a supervised fine-tuning (SFT) workflow over direct vector-store retrieval. The migration plan covers data sourcing, LoRA fine-tuning, and mobile-ready quantisation so the resulting model can execute on Android devices.

## Objectives
- Extract Magic: The Gathering knowledge from Scryfall bulks and rule PDFs.
- Produce instruction-style JSONL suitable for SFT.
- Fine-tune a compact base model with LoRA for feasible retraining on consumer GPUs.
- Merge and quantise the checkpoint (GGUF) for Android llama.cpp runtimes.
- Provide evaluation and regression tests to safeguard quality.

## Migration Steps

### 1. Data Collection
- **Script**: `scripts/prepare_dataset.py`
- **Output**: `rag_source/mtg_llm.jsonl` containing prompt/response pairs.
- **Notes**: Uses `src/data_pipeline/mtg_sources.py` to download bulks, rulings, and rule PDFs. Run periodically for fresh data.

### 2. Fine-Tuning
- **Script**: `scripts/train_llm_adapter.py`
- **Defaults**: TinyLlama base, LoRA rank 16, sequence length 1024.
- **Artifacts**: LoRA adapter + tokenizer under `rag_source/llm_run`.
- **Scalability**: Adjust LoRA hyper-parameters or base model for VRAM budgets.

### 3. Merge & Quantise
- **Script**: `scripts/export_mobile.py`
- **Outputs**: Merged Hugging Face directory and optional GGUF (`--gguf path --quantize q4_k_m`).
- **Android**: Deploy GGUF with Android llama.cpp clients (Acrylic, KoboldCPP, etc.).

### 4. Evaluation
- **Script**: `scripts/evaluate_pipeline.py`
- **Metrics**: BLEU and token stats across a subset of JSONL examples.
- **Extended**: Use `src.evaluation.metrics.dataset_perplexity` or notebooks for deeper analysis.

### 5. Testing & CI
- **Command**: `pytest`
- **Coverage**: Data formatting and BLEU helper smoke tests.
- **Future Work**: Add regression suite comparing generated answers against canonical rulings.

## Timeline Suggestion
- **Day 1–2**: Run dataset preparation; validate JSONL samples.
- **Day 3–5**: Fine-tune LoRA on available GPU; iterate on hyper-parameters.
- **Day 6**: Merge, quantise, and smoke-test on an Android device/emulator.
- **Day 7**: Document findings, update evaluation notebook, and plan incremental refresh cadence.

## Deliverables
- Automated scripts for dataset prep, fine-tuning, export, and evaluation.
- GGUF artefact deployable on Android.
- Updated README + migration notes (this file) to guide future contributors.