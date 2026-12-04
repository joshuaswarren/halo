#!/usr/bin/env python
"""The packed-text batch processor's fast ``encode_batch`` path must produce exactly the row path's ids, and must
skip itself when the backend tokenizer stores truncation/padding of its own (``encode_batch`` applies those
silently, where the row contract is the untruncated document)."""

import pytest
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.data.pipeline.text_rows import build_text_batch_processor
from halo.data.preprocessed.tokenization import _has_rejected_rows

_VOCAB = {"<unk>": 0, "a": 1, "few": 2, "real": 3, "words": 4, "here": 5, "eos": 6, "extra": 7, "doc": 8}


def _backend(*, truncation: int | None = None, pad: bool = False) -> Tokenizer:
    backend = Tokenizer(models.WordLevel(vocab=_VOCAB, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    if truncation is not None:
        backend.enable_truncation(max_length=truncation)
    if pad:
        backend.enable_padding()
    return backend


def _fast(backend: Tokenizer) -> PreTrainedTokenizerFast:
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
    tokenizer.eos_token = "eos"
    return tokenizer


_CLEAN = _backend()


def _expected_ids(backend: Tokenizer, text: str, eos_id: int) -> list[int]:
    # Encode with a pristine backend: a stored truncation/padding on ``backend`` would corrupt the expectation.
    return _CLEAN.encode(text, add_special_tokens=False).ids + [eos_id]


class TestBatchProcessor:
    _TEXTS = ["a few real words", "", None, "extra doc here", "a"]

    def test_encode_batch_matches_row_semantics(self):
        backend = _backend()
        tokenizer = _fast(backend)
        processor = build_text_batch_processor(tokenizer, max_length=8, batch_encode=True, compact_mask=True)
        out = processor({"text": self._TEXTS})

        rejection = build_rejection_row()
        expected_ids, expected_mask = [], []
        for i, text in enumerate(self._TEXTS):
            if isinstance(text, str) and text:
                expected_ids.append(_expected_ids(backend, text, tokenizer.eos_token_id))
                expected_mask.append([1])
            else:
                expected_ids.append(rejection["input_ids"])
                expected_mask.append(rejection["attention_mask"])
        assert out == {"input_ids": expected_ids, "attention_mask": expected_mask}

    def test_encode_batch_skipped_when_backend_stores_truncation_or_padding(self):
        # Stored truncation would cap every document at 2 ids through encode_batch; the row contract keeps the
        # full document, so the processor must take the plain tokenizer path instead.
        for backend in (_backend(truncation=2), _backend(pad=True), _backend(truncation=2, pad=True)):
            tokenizer = _fast(backend)
            processor = build_text_batch_processor(tokenizer, max_length=8, batch_encode=True, compact_mask=True)
            out = processor({"text": self._TEXTS})
            for i, text in enumerate(self._TEXTS):
                if isinstance(text, str) and text:
                    assert out["input_ids"][i] == _expected_ids(backend, text, tokenizer.eos_token_id)
            long_docs = [i for i, t in enumerate(self._TEXTS) if isinstance(t, str) and len(t.split()) > 2]
            assert long_docs and all(len(out["input_ids"][i]) > 2 for i in long_docs)

    def test_all_rejected_batch_does_not_call_tokenizer(self):
        class ExplodingTokenizer:
            eos_token_id = 6
            backend_tokenizer = _backend()

            def __call__(self, *args, **kwargs):
                raise AssertionError("tokenizer should not run on an all-invalid batch")

        processor = build_text_batch_processor(
            ExplodingTokenizer(), max_length=8, batch_encode=False, compact_mask=True
        )
        out = processor({"text": ["", None, ""]})
        rejection = build_rejection_row()
        assert out["input_ids"] == [rejection["input_ids"]] * 3
        assert out["attention_mask"] == [rejection["attention_mask"]] * 3


class TestHasRejectedRows:
    @pytest.mark.parametrize(
        ("rows", "expected"),
        [
            ([{"input_ids": [1, 2], "attention_mask": [1, 1]}] * 3, False),
            ([{"input_ids": [1, 2], "attention_mask": [1, 1]}, build_rejection_row()], True),
            ([{"input_ids": [], "attention_mask": []}], True),
            ([{"input_ids": [5], "attention_mask": [0]}], True),
        ],
    )
    def test_scan(self, rows, expected):
        assert _has_rejected_rows(Dataset.from_list(rows)) is expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
