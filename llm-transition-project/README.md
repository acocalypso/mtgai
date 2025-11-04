# LLM Transition Project

This project replaces the original vector-store pipeline with a full fine-tuning and deployment toolkit for a Magic: The Gathering instruction-following model. The toolkit collects raw MTG data, prepares instruction-style examples, fine-tunes a small causal LLM with LoRA, and exports quantised artefacts that run efficiently on Android devices via `llama.cpp` or compatible runtimes.

## Project Structure

- **docs/** – migration plan and design notes.
- **notebooks/** – exploratory analysis notebooks.
- **scripts/** – end-to-end tooling:
  - `prepare_dataset.py` – downloads Scryfall bulks/PDFs and emits JSONL training data.
  - `train_llm_adapter.py` – LoRA fine-tunes a base model (defaults to TinyLlama) using the JSONL dataset.
  - `export_mobile.py` – merges LoRA weights and optionally converts them to GGUF for Android.
  - `evaluate_pipeline.py` – lightweight evaluation (BLEU, token statistics) for HF or GGUF checkpoints.
- **src/** – reusable modules:
  - `data_pipeline/mtg_sources.py` – data collectors for cards, rulings, and rulebooks.
  - `data_pipeline/llm_input_builder.py` – converts raw records into supervised fine-tuning (SFT) examples.
  - `models/llm_interface.py` – unified inference interface for HF and llama.cpp GGUF models.
  - `evaluation/metrics.py` – BLEU, perplexity, and summary helpers.
- **tests/** – unit tests covering data formatting and metrics.
- **pyproject.toml / requirements.txt** – dependency manifests.

## Environment Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

Optional GPU support requires recent NVIDIA drivers plus CUDA-compatible PyTorch wheels.

## 1. Prepare the Training Dataset

```powershell
python scripts\prepare_dataset.py rag_source\mtg_llm.jsonl --data-dir ..\rag_source --include-printed
```

The command caches Scryfall bulks/PDF rulebooks under `rag_source/` (shared with the legacy pipeline) and produces `rag_source/mtg_llm.jsonl` with `prompt`/`response` pairs. Add `--skip-rules` if you only need card text and rulings.

## 2. Fine-Tune with LoRA

```powershell
python scripts\train_llm_adapter.py rag_source\mtg_llm.jsonl rag_source\llm_run --base-model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --epochs 3 --batch-size 2 --grad-accum 16
```

Output: a LoRA adapter plus tokenizer inside `rag_source/llm_run`.

### Tips

- Use `--base-model` to switch to another HF causal model (LLaMA, Phi, Gemma, etc.).
- Increase `--max-length` if you keep long rulebook chunks.
- Adjust `--lora-*` hyperparameters for capacity/VRAM trade-offs.

## 3. Merge and Export for Android

```powershell
python scripts\export_mobile.py rag_source\llm_run rag_source\llm_merged --base-model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --gguf rag_source\mtg-android-q4.gguf --quantize q4_k_m
```

Results:

- `rag_source/llm_merged/` – merged FP16/FP32 HuggingFace checkpoint.
- `rag_source/mtg-android-q4.gguf` – 4-bit quantised GGUF artefact ready for `llama.cpp` Android ports (Acrylic, Termux build, KoboldCPP, etc.).

### Running on Android

1. Copy the GGUF file to your device (`adb push` or cloud storage).
2. Use an Android llama.cpp client (e.g., [koboldcpp-android](https://github.com/LostRuins/koboldcpp), [Acrylic](https://github.com/vxf111/acrylic)).
3. Configure context length (`--ctx-size 2048` recommended) and sampling parameters to match `GenerationParams` defaults (temperature 0.7, top_p 0.95, top_k 40).

## 4. Evaluate the Model

```powershell
python scripts\evaluate_pipeline.py rag_source\mtg_llm.jsonl rag_source\llm_merged --limit 64
python scripts\evaluate_pipeline.py rag_source\mtg_llm.jsonl rag_source\mtg-android-q4.gguf --gguf --limit 32
```

Outputs BLEU scores and token statistics for sanity checks. For perplexity, use the merged HF checkpoint with `src.evaluation.metrics.dataset_perplexity` or a notebook in `notebooks/`.

## Tests

```powershell
pytest
```

## Contributing

Please file issues or PRs for new data sources, quantisation targets (ONNX/TFLite), or Android integration improvements.