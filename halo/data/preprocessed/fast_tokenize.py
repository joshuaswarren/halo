"""Shard-parallel text tokenization that bypasses ``datasets.map`` orchestration.

``Dataset.map(num_proc=N)`` pays per-batch pickle IPC plus a Python->Arrow cast per
writer batch; on this workload that machinery is ~85% of the stage. The fast path
forks one worker per contiguous input shard, runs the shared
:func:`~halo.data.pipeline.text_rows.build_text_batch_processor` on each slice, and
writes per-shard Arrow files that the parent concatenates in order — identical row
values and order, so ``batch_digests`` match the mapped output bit for bit.

Entry point :func:`text_map_operation` satisfies the ``operation_fn`` contract of
:func:`~halo.data.pipeline.coordinated_map.coordinated_dataset_operation`
(``num_proc``/``load_from_cache_file``/``cache_file_name`` kwargs), so the
collective's cache keying, rank-first publishing and follower num_proc division all
apply unchanged.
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

logger = logging.getLogger(__name__)

# Worker state, installed in the parent before the fork pool spawns: forked
# children inherit it copy-on-write, so nothing big ever crosses a pickle.
_DATASET = None
_PROCESSOR = None
_TEXT_FIELD = None
_SHARD_DIR = None


def _balanced_bounds(dataset: Dataset, text_field: str, workers: int, n: int) -> list[tuple[int, int]]:
    """Contiguous row bounds where each shard holds about the same byte volume of text.

    Encode cost tracks document length, not row index, so equal-row shards leave a straggler
    on the shard that drew the long documents. Five byte-balanced shards per worker instead,
    dispatched heaviest-first (LPT): the tail shrinks to the lightest shard's span.
    """
    lengths = pc.binary_length(dataset.data.column(text_field)).fill_null(0).to_numpy()
    cum = np.concatenate(([0], np.cumsum(lengths.astype(np.int64))))
    tasks = min(workers * 5, n)
    interior = np.searchsorted(cum, np.linspace(0, cum[-1], tasks + 1)[1:-1], side="left")
    cuts = np.unique(np.concatenate(([0], interior, [n])))
    order = np.argsort(-np.diff(cum[cuts]))
    return [(int(cuts[i]), int(cuts[i + 1])) for i in order]


def _list_column(rows, item_type):
    """A ``list<item_type>`` column matching the item width datasets' cast infers for it."""
    lens = np.asarray([len(v) for v in rows], dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(lens)))
    values = np.concatenate([np.asarray(v, dtype=np.int64) for v in rows])
    if offsets[-1] < np.iinfo(np.int32).max:
        offsets = offsets.astype(np.int32)
    return pa.ListArray.from_arrays(pa.array(offsets), pa.array(values).cast(item_type))


def _tokenize_shard(bounds):
    """Tokenize ``dataset[start:end)`` into one Arrow IPC file; returns (path, rows)."""
    t0 = time.monotonic()
    start, end = bounds
    table = _DATASET.data.slice(start, end - start)
    texts = table.column(_TEXT_FIELD).to_pylist()
    t1 = time.monotonic()
    out_ids, out_mask = [], []
    step = 4000
    for i in range(0, len(texts), step):
        batch = _PROCESSOR({_TEXT_FIELD: texts[i : i + step]})
        out_ids.extend(batch["input_ids"])
        out_mask.extend(batch["attention_mask"])
    t2 = time.monotonic()
    # datasets' cast infers list<int32> for token ids and list<int8> for the compact mask.
    ids_arr = _list_column(out_ids, pa.int32())
    mask_arr = _list_column(out_mask, pa.int8())
    shard_table = pa.table({"input_ids": ids_arr, "attention_mask": mask_arr})
    path = os.path.join(_SHARD_DIR, f"shard-{start:07d}.arrow")
    t3 = time.monotonic()
    with pa.ipc.new_stream(path, shard_table.schema) as writer:
        writer.write_table(shard_table)
    logger.info(
        f"fast-tok shard {start}:{end}: pylist {t1 - t0:.2f}s proc {t2 - t1:.2f}s "
        f"arrow {t3 - t2:.2f}s write {time.monotonic() - t3:.2f}s"
    )
    return path, len(texts)


def text_map_operation(
    processor,
    dataset: Dataset,
    text_field: str,
    *,
    num_proc: int | None,
    load_from_cache_file: bool,
    cache_file_name: str,
) -> Dataset:
    """A ``datasets.map``-equivalent write into ``cache_file_name`` via forked shard workers."""
    if load_from_cache_file and cache_file_name and os.path.exists(cache_file_name):
        return Dataset.from_file(cache_file_name)
    n = len(dataset)
    if n == 0:
        empty = pa.table(
            {
                "input_ids": pa.ListArray.from_arrays(pa.array([0]), pa.array([], type=pa.int32())),
                "attention_mask": pa.ListArray.from_arrays(pa.array([0]), pa.array([], type=pa.int8())),
            }
        )
        with pa.ipc.new_stream(cache_file_name, empty.schema) as writer:
            writer.write_table(empty)
        return Dataset.from_file(cache_file_name)
    workers = max(1, min(num_proc or 1, n))
    bounds = _balanced_bounds(dataset, text_field, workers, n)
    try:
        with tempfile.TemporaryDirectory(prefix="halo-fast-tok-") as shard_dir:
            global _DATASET, _PROCESSOR, _TEXT_FIELD, _SHARD_DIR
            _DATASET, _PROCESSOR, _TEXT_FIELD, _SHARD_DIR = dataset, processor, text_field, shard_dir
            try:
                if len(bounds) == 1:
                    shards = [_tokenize_shard(b) for b in bounds]
                else:
                    ctx = mp.get_context("fork")
                    with ctx.Pool(workers) as pool:
                        shards = pool.map(_tokenize_shard, bounds)
            finally:
                _DATASET = _PROCESSOR = _TEXT_FIELD = _SHARD_DIR = None
            shards.sort()
            tmp_name = cache_file_name + ".tmp"
            with pa.ipc.new_stream(tmp_name, pa.ipc.open_stream(shards[0][0]).schema) as writer:
                for path, _ in shards:
                    with pa.ipc.open_stream(path) as reader:
                        writer.write_table(reader.read_all())
            os.replace(tmp_name, cache_file_name)  # a partial cache file can never be read back
        return Dataset.from_file(cache_file_name)
    except Exception:
        # Any fast-path surprise falls back to the plain datasets.map the collective would have run.
        logger.warning("fast text tokenization failed; falling back to datasets.map", exc_info=True)
        return dataset.map(
            processor,
            batched=True,
            batch_size=4000,
            num_proc=num_proc,
            load_from_cache_file=load_from_cache_file,
            cache_file_name=cache_file_name,
            remove_columns=list(dataset.column_names),
        )
