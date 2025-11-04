import argparse

from src.data_pipeline.llm_input_builder import load_jsonl
from src.evaluation.metrics import corpus_bleu, mean_token_length
from src.models.llm_interface import GenerationParams, LLMInterface


def evaluate_pipeline(dataset_path: str, model_path: str, use_gguf: bool, sample_limit: int | None) -> dict:
    data = load_jsonl(dataset_path)
    if sample_limit is not None:
        data = data[:sample_limit]

    llm = LLMInterface(model_path, use_gguf=use_gguf)
    predictions = []
    references = []
    for example in data:
        prompt = example["prompt"]
        expected = example["response"]
        predictions.append(llm.generate_text(prompt, params=GenerationParams(max_new_tokens=256)))
        references.append(expected)

    bleu = corpus_bleu(predictions, references)
    avg_tokens = mean_token_length(predictions)
    return {
        "bleu": bleu,
        "avg_prediction_tokens": avg_tokens,
        "samples": len(predictions),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned MTG LLM")
    parser.add_argument("dataset", type=str, help="Path to JSONL evaluation dataset")
    parser.add_argument("model", type=str, help="Path to HF directory or GGUF file")
    parser.add_argument("--gguf", action="store_true", help="Treat the model path as a GGUF file")
    parser.add_argument("--limit", type=int, help="Optional number of examples to evaluate")
    args = parser.parse_args()

    metrics = evaluate_pipeline(args.dataset, args.model, args.gguf, args.limit)
    for key, value in metrics.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()