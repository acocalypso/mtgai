"""Runtime interface for generating text with fine-tuned models."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

try:  # llama-cpp is optional; used when running on-device GGUF artefacts
    from llama_cpp import Llama  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    Llama = None


@dataclass
class GenerationParams:
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 40
    repetition_penalty: float = 1.05


class LLMInterface:
    """A convenience wrapper that supports HF transformers and GGUF quantised models."""

    def __init__(
        self,
        model_path: str,
        tokenizer_path: Optional[str] = None,
        use_gguf: bool = False,
        n_ctx: int = 2048,
        n_gpu_layers: int = -1,
    ) -> None:
        self._use_gguf = use_gguf
        self._tokenizer = None
        self._model = None
        self._llama = None
        if use_gguf:
            if Llama is None:
                raise RuntimeError("llama-cpp-python is required for GGUF inference")
            if not os.path.exists(model_path):
                raise FileNotFoundError(model_path)
            self._llama = Llama(
                model_path=model_path,
                n_ctx=n_ctx,
                n_gpu_layers=n_gpu_layers,
                logits_all=False,
                embedding=False,
            )
        else:
            tok_path = tokenizer_path or model_path
            self._tokenizer = AutoTokenizer.from_pretrained(tok_path)
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
            self._model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto",
            )
            self._model.eval()

    def generate_text(self, prompt: str, params: Optional[GenerationParams] = None) -> str:
        params = params or GenerationParams()
        if self._use_gguf:
            assert self._llama is not None
            response = self._llama(
                prompt,
                max_tokens=params.max_new_tokens,
                temperature=params.temperature,
                top_p=params.top_p,
                top_k=params.top_k,
                repeat_penalty=params.repetition_penalty,
            )
            choices = response.get("choices", [])
            if not choices:
                return ""
            return choices[0]["text"].strip()

        assert self._tokenizer is not None and self._model is not None
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            generation_config = GenerationConfig(
                max_new_tokens=params.max_new_tokens,
                temperature=params.temperature,
                top_p=params.top_p,
                top_k=params.top_k,
                repetition_penalty=params.repetition_penalty,
                do_sample=True,
            )
            output_ids = self._model.generate(**inputs, generation_config=generation_config)
        generated = output_ids[0, inputs["input_ids"].shape[-1]:]
        return self._tokenizer.decode(generated, skip_special_tokens=True)

    def batch_generate(self, prompts: List[str], params: Optional[GenerationParams] = None) -> List[str]:
        return [self.generate_text(prompt, params=params) for prompt in prompts]