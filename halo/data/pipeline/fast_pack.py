"""Shard-parallel BFD packing that bypasses ``datasets.map`` orchestration.

``coordinated_pack`` packs each ``_PACK_BATCH_ROWS``-row document slice through one
``datasets.map`` call per batch, so 100k rows pay ~100 map invocations plus the
per-worker spawn and Arrow file machinery. The packed rows of each slice depend only
on that slice, so contiguous shard ranges pack independently and concatenate to the
same rows in the same order — ``batch_digests`` match the mapped pack bit for bit.

Entry point :func:`pack_map_operation` satisfies the ``operation_fn`` contract of
:func:`~halo.data.pipeline.coordinated_map.coordinated_dataset_operation`
(``num_proc``/``load_from_cache_file``/``cache_file_name`` kwargs), so the
collective's cache keying and rank-first publishing apply unchanged.
"""

import logging
import multiprocessing as mp
import os
import tempfile

import pyarrow as pa
from datasets import Dataset

logger = logging.getLogger(__name__)

# Worker state, installed in the parent before the fork pool spawns: forked
# children inherit it copy-on-write, so nothing big ever crosses a pickle.
_ROWS = None
_PACKER = None
_SEQ_LENGTH = None
_BATCH_ROWS = None
_SHARD_DIR = None


def _pack_shard(starts):
    """Pack every ``batch_rows``-row slice at each start into one Arrow file; returns the path."""
    tables = [_PACKER(_ROWS[start : start + _BATCH_ROWS], _SEQ_LENGTH) for start in starts]
    shard_table = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
    path = os.path.join(_SHARD_DIR, f"pack-{starts[0]:09d}.arrow")
    with pa.ipc.new_stream(path, shard_table.schema) as writer:
        writer.write_table(shard_table)
    return path


def pack_map_operation(
    dataset: Dataset,
    packer,
    batch_rows: int,
    seq_length: int,
    *,
    num_proc: int | None,
    load_from_cache_file: bool,
    cache_file_name: str,
) -> Dataset:
    """A ``datasets.map``-equivalent pack into ``cache_file_name`` via forked shard workers."""
    if load_from_cache_file and cache_file_name and os.path.exists(cache_file_name):
        return Dataset.from_file(cache_file_name)
    starts = list(range(0, len(dataset), batch_rows))
    if not starts:
        raise ValueError("Cannot pack the split: it has no rows.")
    workers = max(1, min(num_proc or 1, len(starts)))
    shards = [
        starts[i * len(starts) // workers : (i + 1) * len(starts) // workers] for i in range(workers)
    ]
    shards = [s for s in shards if s]
    try:
        with tempfile.TemporaryDirectory(prefix="halo-fast-pack-") as shard_dir:
            global _ROWS, _PACKER, _SEQ_LENGTH, _BATCH_ROWS, _SHARD_DIR
            _ROWS, _PACKER, _SEQ_LENGTH, _BATCH_ROWS, _SHARD_DIR = (
                dataset.with_format("arrow"),
                packer,
                seq_length,
                batch_rows,
                shard_dir,
            )
            try:
                if len(shards) == 1:
                    paths = [_pack_shard(s) for s in shards]
                else:
                    ctx = mp.get_context("fork")
                    with ctx.Pool(len(shards)) as pool:
                        paths = pool.map(_pack_shard, shards)
            finally:
                _ROWS = _PACKER = _SEQ_LENGTH = _BATCH_ROWS = _SHARD_DIR = None
            paths.sort()
            tmp_name = cache_file_name + ".tmp"
            with pa.ipc.new_stream(tmp_name, pa.ipc.open_stream(paths[0]).schema) as writer:
                for path in paths:
                    with pa.ipc.open_stream(path) as reader:
                        writer.write_table(reader.read_all())
            os.replace(tmp_name, cache_file_name)  # a partial cache file can never be read back
        return Dataset.from_file(cache_file_name)
    except Exception:
        logger.warning("fast pack failed; the caller falls back to datasets.map", exc_info=True)
        raise
