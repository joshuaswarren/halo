"""Shard-parallel text tokenization fused with packing: no intermediate dataset.

The two-stage path writes the tokenized split to a cache file, loads it back,
slices it into ``batch_rows`` blocks through ``Dataset`` indexing, and packs
each block with TRL's packer. Both stages are shard-parallel already; the
serial remainder is the tokenized split's write + reread and the pack stage's
per-slice Arrow materialization. When tokenization drops no row, the packed
rows of a ``batch_rows`` block depend only on that block, so a worker can
tokenize its shard and pack the aligned blocks while the lists are still in
memory — identical rows without the intermediate artifact.

Bit-identical only under zero rejections: a dropped row shifts every later
pack-block boundary versus the two-stage path, which filters first. Each
worker therefore also writes its tokenized shard; when any shard reports a
rejected row the parent concatenates the tokenized shards, filters, and runs
the normal pack — the same rows the two-stage path emits.
"""

import logging
import multiprocessing as mp
import os
import tempfile
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset

from halo.data.pipeline.fast_pack import pack_map_operation
from halo.data.pipeline.map_cache_key import _RENDER_LIBRARY_VERSIONS, kwargs_fingerprint, rank_stable_dataset_id
from halo.data.pipeline.rejected_rows import is_valid_example, report_rejected_rows
from halo.data.preprocessed.fast_tokenize import _list_column

logger = logging.getLogger(__name__)

# Worker state, installed in the parent before the fork pool spawns: forked
# children inherit it copy-on-write, so nothing big ever crosses a pickle.
_DATASET = None
_PROCESSOR = None
_TEXT_FIELD = None
_PACKER = None
_SEQ_LENGTH = None
_BATCH_ROWS = None
_SHARD_DIR = None

_STEP = 4000


def fused_pack_cache_file_name(dataset: Dataset, config, tokenizer, split_name: str) -> str:
    """The fused bake's deterministic cache name: the two-stage name keys the tokenized split this path never
    materializes, so the key reads the raw input plus every knob the tokenized rows depend on."""
    knobs = kwargs_fingerprint(
        {
            "tokenizer": tokenizer,
            "mode": config.mode,
            "max_length": config.max_length,
            "append_eos": config.append_eos,
            "text_field": config.text_field,
            "tokenizer_backend": config.tokenizer_backend,
        }
    )
    return (
        f"packed_fused_{config.packing_strategy}_{config.max_length}_{rank_stable_dataset_id(dataset)}"
        f"_{knobs}_{split_name}_{_RENDER_LIBRARY_VERSIONS}.arrow"
    )


def _aligned_balanced_bounds(
    dataset: Dataset, text_field: str, workers: int, n: int, align: int
) -> list[tuple[int, int]]:
    """Byte-balanced contiguous bounds snapped to ``align``-row boundaries, so each shard holds whole pack blocks,
    returned heaviest-first: dispatching the longest shard at t=0 shrinks the makespan tail to the lightest's span."""
    lengths = pc.binary_length(dataset.data.column(text_field)).fill_null(0).to_numpy()
    cum = np.concatenate(([0], np.cumsum(lengths.astype(np.int64))))
    tasks = min(workers * 5, max(n // align, 1))
    interior = np.searchsorted(cum, np.linspace(0, cum[-1], tasks + 1)[1:-1], side="left")
    interior = np.clip(np.round(interior / align).astype(np.int64) * align, 0, n)
    cuts = np.unique(np.concatenate(([0], interior, [n])))
    order = np.argsort(-np.diff(cum[cuts]))  # LPT order; each shard's rows still carry their global start
    return [(int(cuts[i]), int(cuts[i + 1])) for i in order]


def _write_stream(path: str, table: pa.Table) -> None:
    with pa.ipc.new_stream(path, table.schema) as writer:
        writer.write_table(table)


def _concat_streams(paths: list[str], out_path: str) -> None:
    tmp_name = out_path + ".tmp"
    with pa.ipc.new_stream(tmp_name, pa.ipc.open_stream(paths[0]).schema) as writer:
        for path in paths:
            with pa.ipc.open_stream(path) as reader:
                writer.write_table(reader.read_all())
    os.replace(tmp_name, out_path)  # a partial cache file can never be read back


def _fused_shard(bounds):
    """Tokenize ``dataset[start:end)``; when every row is valid, pack its whole-block slices too."""
    t0 = time.monotonic()
    start, end = bounds
    table = _DATASET.data.slice(start, end - start)
    texts = table.column(_TEXT_FIELD).to_pylist()
    out_ids, out_mask = [], []
    for i in range(0, len(texts), _STEP):
        batch = _PROCESSOR({_TEXT_FIELD: texts[i : i + _STEP]})
        out_ids.extend(batch["input_ids"])
        out_mask.extend(batch["attention_mask"])
    t1 = time.monotonic()
    valid = [
        is_valid_example({"input_ids": ids, "attention_mask": mask})
        for ids, mask in zip(out_ids, out_mask, strict=True)
    ]
    tok_table = pa.table(
        {
            "input_ids": _list_column(out_ids, pa.int32()),
            "attention_mask": _list_column(out_mask, pa.int8()),
        }
    )
    tok_path = os.path.join(_SHARD_DIR, f"tok-{start:07d}.arrow")
    _write_stream(tok_path, tok_table)
    packed_path = None
    if all(valid):
        documents = tok_table.select(["input_ids"])
        parts = [
            _PACKER(documents.slice(b - start, min(_BATCH_ROWS, end - b)), _SEQ_LENGTH)
            for b in range(start, end, _BATCH_ROWS)
        ]
        packed = pa.concat_tables(parts) if len(parts) > 1 else parts[0]
        packed_path = os.path.join(_SHARD_DIR, f"packed-{start:07d}.arrow")
        _write_stream(packed_path, packed)
    logger.info(
        f"fused shard {start}:{end}: proc {t1 - t0:.2f}s write {time.monotonic() - t1:.2f}s "
        f"packed={packed_path is not None}"
    )
    return start, end, tok_path, packed_path, len(valid) - sum(valid)


def _repack_filtered(
    tok_paths: list[str],
    shard_dir: str,
    n: int,
    n_invalid: int,
    packer,
    batch_rows: int,
    seq_length: int,
    split_name: str,
    cause: str,
    max_length: int,
    num_proc: int | None,
    cache_file_name: str,
) -> Dataset:
    """The two-stage tail on the concatenated tokenized shards: filter, report, pack — the rows ``tokenize_dataset``
    plus ``coordinated_pack`` emit when rows drop."""
    tok_concat = os.path.join(shard_dir, "tokenized.arrow")
    _concat_streams(tok_paths, tok_concat)
    tokenized = Dataset.from_file(tok_concat)
    filtered = tokenized.filter(is_valid_example, num_proc=num_proc)
    if len(filtered) == 0:
        raise ValueError(
            f"Every example in the '{split_name}' split was dropped during tokenization "
            f"({n} → 0). The usual cause is {cause}, not max_length={max_length}. "
            f"Inspect one raw example against the config."
        )
    report_rejected_rows(n, len(filtered), f"tokenization of '{split_name}' (rows over max_length={max_length})")
    documents = (
        filtered.remove_columns("attention_mask") if "attention_mask" in filtered.column_names else filtered
    )
    return pack_map_operation(
        documents,
        packer,
        batch_rows,
        seq_length,
        num_proc=num_proc,
        load_from_cache_file=False,
        cache_file_name=cache_file_name,
    )


def fused_text_pack_operation(
    dataset: Dataset,
    processor,
    text_field: str,
    packer,
    batch_rows: int,
    seq_length: int,
    *,
    split_name: str,
    cause: str,
    num_proc: int | None,
    load_from_cache_file: bool,
    cache_file_name: str,
) -> Dataset:
    """A ``datasets.map``-equivalent fused tokenize+pack into ``cache_file_name`` via forked shard workers."""
    if load_from_cache_file and cache_file_name and os.path.exists(cache_file_name):
        return Dataset.from_file(cache_file_name)
    n = len(dataset)
    if n == 0:
        raise ValueError(f"Cannot pack the {split_name} split: it has no rows.")
    workers = max(1, min(num_proc or 1, n))
    bounds = _aligned_balanced_bounds(dataset, text_field, workers, n, batch_rows)
    with tempfile.TemporaryDirectory(prefix="halo-fused-pack-") as shard_dir:
        global _DATASET, _PROCESSOR, _TEXT_FIELD, _PACKER, _SEQ_LENGTH, _BATCH_ROWS, _SHARD_DIR
        _DATASET, _PROCESSOR, _TEXT_FIELD = dataset, processor, text_field
        _PACKER, _SEQ_LENGTH, _BATCH_ROWS, _SHARD_DIR = packer, seq_length, batch_rows, shard_dir
        results = []
        n_invalid = 0
        tmp = f"{cache_file_name}.tmp-{os.getpid()}"
        writer = None
        done = {}
        cursor = 0

        def consume(res):
            # Append each packed shard to the final file as soon as the contiguous prefix
            # is ready, so the concat overlaps the still-running workers. Optimistic: a
            # rejected row anywhere discards the file and falls into the repack path.
            nonlocal n_invalid, writer, cursor
            n_invalid += res[4]
            done[res[0]] = res
            while cursor in done:
                r = done.pop(cursor)
                results.append(r)
                cursor = r[1]
                if r[3] is not None:
                    with pa.ipc.open_stream(r[3]) as reader:
                        if writer is None:
                            writer = pa.ipc.new_stream(tmp, reader.schema)
                        for batch in reader:
                            writer.write_batch(batch)
                    os.remove(r[3])

        published = False
        try:
            if len(bounds) == 1:
                for b in bounds:
                    consume(_fused_shard(b))
            else:
                ctx = mp.get_context("fork")
                with ctx.Pool(workers) as pool:
                    for res in pool.imap_unordered(_fused_shard, bounds):
                        consume(res)
            if writer is not None:
                writer.close()
                writer = None
            if n_invalid == 0:
                if len(results) != len(bounds) or any(r[3] is None for r in results):
                    raise RuntimeError(
                        f"fused pack consumed {len(results)}/{len(bounds)} shards; refusing to publish"
                    )
                os.replace(tmp, cache_file_name)  # a partial cache file can never be read back
                published = True
        finally:
            if writer is not None:
                writer.close()
            if not published and os.path.exists(tmp):
                os.remove(tmp)
            _DATASET = _PROCESSOR = _TEXT_FIELD = _PACKER = _SEQ_LENGTH = _BATCH_ROWS = _SHARD_DIR = None
        if published:
            return Dataset.from_file(cache_file_name)
        logger.warning(
            f"fused tokenize+pack: {n_invalid}/{n} rejected rows shift the pack-block boundaries; "
            "repacking the filtered tokenized split"
        )
        return _repack_filtered(
            [r[2] for r in results],
            shard_dir,
            n,
            n_invalid,
            packer,
            batch_rows,
            seq_length,
            split_name,
            cause,
            seq_length,
            num_proc,
            cache_file_name,
        )
