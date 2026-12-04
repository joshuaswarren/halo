#!/usr/bin/env python
"""The fused tokenize+pack path must emit exactly the packed rows of ``tokenize_dataset`` +
``coordinated_pack`` — on a clean corpus (in-memory pack per aligned block) and under rejections
(a dropped row shifts every later pack boundary, so the filtered repack runs instead)."""

import pytest
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import _PACK_BATCH_ROWS, coordinated_pack, resolve_map_num_proc
from halo.data.preprocessed import tokenization
from halo.data.preprocessed.fused_text_pack import _aligned_balanced_bounds
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_and_pack_dataset, tokenize_dataset

_VOCAB = {"<unk>": 0, "a": 1, "few": 2, "real": 3, "words": 4, "here": 5, "eos": 6, "extra": 7, "doc": 8}
_WORDS = ["a", "few", "real", "words", "here", "extra", "doc"]


def _tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.WordLevel(vocab=_VOCAB, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
    tokenizer.eos_token = "eos"
    return tokenizer


def _config() -> PreprocessingConfig:
    return PreprocessingConfig(
        model_name_or_path="test-model",
        max_length=16,
        mode="text",
        text_field="text",
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        tokenizer_backend="hf",
        num_proc=2,
    )


def _corpus(n: int) -> Dataset:
    texts = [" ".join(_WORDS[i % len(_WORDS) : i % len(_WORDS) + 1 + i % 5]) for i in range(n)]
    return Dataset.from_dict({"text": texts})


def _two_stage(dataset, tokenizer, config):
    tokenized = tokenize_dataset(dataset, tokenizer, config, "train")
    return coordinated_pack(
        tokenized,
        seq_length=config.max_length,
        strategy=config.packing_strategy,
        split="train",
        num_proc=resolve_map_num_proc(config.num_proc),
    )


class TestFusedPack:
    @pytest.fixture(autouse=True)
    def _no_silent_fallback(self, monkeypatch):
        # tokenize_and_pack_dataset falls back to the two-stage pipeline on any fused-path
        # error — identical rows, invisible failure. Break the fallback so each test proves
        # the fused path itself published the rows.
        def boom(*args, **kwargs):
            raise AssertionError("fused path fell back to the two-stage pipeline")

        monkeypatch.setattr(tokenization, "tokenize_dataset", boom)

    def test_matches_two_stage_clean(self):
        tokenizer, config = _tokenizer(), _config()
        dataset = _corpus(2 * _PACK_BATCH_ROWS + 200)
        expected = _two_stage(dataset, tokenizer, config)
        fused = tokenize_and_pack_dataset(dataset, tokenizer, config, "train")
        assert fused.column_names == expected.column_names
        assert fused.data.to_pylist() == expected.data.to_pylist()

    def test_matches_two_stage_under_rejections(self):
        tokenizer, config = _tokenizer(), _config()
        texts = _corpus(2 * _PACK_BATCH_ROWS).data.column("text").to_pylist()
        # Empty rows straddling a pack-block boundary: the boundary shifts for the filtered repack.
        texts[999] = ""
        texts[1500] = ""
        dataset = Dataset.from_dict({"text": texts})
        expected = _two_stage(dataset, tokenizer, config)
        fused = tokenize_and_pack_dataset(dataset, tokenizer, config, "train")
        assert fused.data.to_pylist() == expected.data.to_pylist()


class TestAlignedBounds:
    def test_interior_cuts_land_on_pack_boundaries(self):
        dataset = _corpus(4 * _PACK_BATCH_ROWS + 137)
        # Bounds come back heaviest-first for the pool's dispatch; sorting restores row order.
        bounds = sorted(_aligned_balanced_bounds(dataset, "text", workers=4, n=len(dataset), align=_PACK_BATCH_ROWS))
        assert bounds[0][0] == 0 and bounds[-1][1] == len(dataset)
        assert all(start % _PACK_BATCH_ROWS == 0 for start, _ in bounds)
        assert all(end % _PACK_BATCH_ROWS == 0 or end == len(dataset) for _, end in bounds)
        # Contiguous and covering.
        assert [b for _, b in bounds][:-1] == [s for s, _ in bounds][1:]
