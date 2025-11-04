from src.data_pipeline.llm_input_builder import build_sft_examples
from src.evaluation.metrics import corpus_bleu, mean_token_length


def test_build_sft_examples_filters_invalid_entries():
    raw = [
        {"prompt": "", "response": ""},
        {"prompt": "Hello", "response": "World", "source": "test", "metadata": {"id": 1}},
    ]
    processed = build_sft_examples(raw)
    assert len(processed) == 1
    assert processed[0]["prompt"] == "Hello"
    assert processed[0]["response"] == "World"
    assert processed[0]["metadata"] == {"id": 1}


def test_corpus_bleu_matches_expected_score():
    score = corpus_bleu(["a small test"], ["a small test"])
    assert round(score, 2) == 100.0


def test_mean_token_length():
    length = mean_token_length(["one two", "three"])
    assert length == 1.5
