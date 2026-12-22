import pytest
import torch

from app.services.summarizer import Summarizer


def test_preprocessing_shapes(tokenizer_only_summarizer):
    inputs = tokenizer_only_summarizer.preprocessing(["Good food.", "Bad service."])
    ids, mask = inputs["input_ids"], inputs["global_attention_mask"]
    assert ids.shape[0] == 1
    assert mask.shape == ids.shape
    assert inputs["attention_mask"].shape == ids.shape


def test_global_attention_on_first_token_and_separators(tokenizer_only_summarizer):
    s = tokenizer_only_summarizer
    inputs = s.preprocessing(["Good food.", "Bad service.", "Nice view."])
    ids, mask = inputs["input_ids"][0], inputs["global_attention_mask"][0]

    expected = (ids == s.doc_sep_id).long()
    expected[0] = 1
    assert torch.equal(mask, expected)
    assert int((ids == s.doc_sep_id).sum()) == 2  # one separator between each pair of reviews


def test_single_review_has_no_separator(tokenizer_only_summarizer):
    s = tokenizer_only_summarizer
    inputs = s.preprocessing(["Only one review."])
    assert int((inputs["input_ids"] == s.doc_sep_id).sum()) == 0
    assert int(inputs["global_attention_mask"].sum()) == 1


def test_long_input_truncated_to_4096(tokenizer_only_summarizer):
    inputs = tokenizer_only_summarizer.preprocessing(["word " * 3000] * 3)
    assert inputs["input_ids"].shape[1] == 4096
    assert inputs["global_attention_mask"].shape[1] == 4096


@pytest.mark.slow
def test_real_model_generates_summary(model_path):
    summary = Summarizer(model_path).summarize(
        ["The pizza was amazing and the staff were friendly.", "Service was slow and my order was cold."]
    )
    assert isinstance(summary, str)
    assert summary.strip()
