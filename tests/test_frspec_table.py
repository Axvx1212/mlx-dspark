"""Packaged empirical FR-Spec table (src/mlx_dspark/data/frspec_empirical_v1.npz): format,
integrity, size defaults and the fallback to the stock ranking. Model-free and device-free."""

import numpy as np
import pytest

from mlx_dspark import inkling_turbo as T

V = 200058


@pytest.fixture(autouse=True)
def _fresh_table_cache(monkeypatch):
    for k in ("MLX_DSPARK_FRSPEC_V", "MLX_DSPARK_FRSPEC_TABLE"):
        monkeypatch.delenv(k, raising=False)
    T._frspec_table_cache.clear()
    yield
    T._frspec_table_cache.clear()


def test_packaged_table_decodes_and_matches_its_checksum():
    table = T._load_frspec_table()
    assert table is not None, "the wheel must ship src/mlx_dspark/data/frspec_empirical_v1.npz"
    ids, meta = table
    assert ids.dtype == np.int32 and ids.ndim == 1 and ids.size % 256 == 0
    assert meta["default_v"] % 256 == 0 and 8192 <= meta["default_v"] <= ids.size
    assert np.unique(ids).size == ids.size and ids.min() >= 0 and ids.max() < V
    assert meta["vocab_out"] == V and meta["version"] == 1


def test_table_leads_with_the_pinned_structural_ids():
    ids, meta = T._load_frspec_table()
    head = set(ids[: -(-meta["pinned"] // 256) * 256].tolist())
    assert set(range(256)) <= head                       # byte tokens
    assert set(range(199998, V)) <= head                 # chat / control specials


def test_size_defaults_follow_the_table_and_the_env(monkeypatch):
    _, meta = T._load_frspec_table()
    assert T.frspec_vocab_size() == meta["default_v"]
    monkeypatch.setenv("MLX_DSPARK_FRSPEC_V", "24576")
    assert T.frspec_vocab_size() == 24576
    monkeypatch.setenv("MLX_DSPARK_FRSPEC_V", "1000")
    assert T.frspec_vocab_size() == 8192                 # clamp floor kept
    monkeypatch.delenv("MLX_DSPARK_FRSPEC_V")
    monkeypatch.setenv("MLX_DSPARK_FRSPEC_TABLE", "stock")
    assert T.frspec_table_mode() == "stock" and T.frspec_vocab_size() == 65536


def test_selection_is_the_first_buckets_and_fills_past_the_table():
    ids, _ = T._load_frspec_table()
    stock = np.arange(0, 2 * 131072, 2, dtype=np.int32) % V
    stock = np.unique(stock)
    v = T.frspec_vocab_size()
    sel, source = T._frspec_select_ids(stock[:v], v)
    assert source == "exp15f-empirical-v1" and T.frspec_table_name() == source
    assert np.array_equal(sel, np.sort(ids[:v]))
    big = ids.size + 512
    sel, _ = T._frspec_select_ids(stock[:big], big)
    assert sel.size == big and np.unique(sel).size == big and set(ids.tolist()) <= set(sel.tolist())


def test_missing_or_disabled_table_falls_back_to_the_stock_ranking(monkeypatch):
    stock = np.arange(65536, dtype=np.int32)
    monkeypatch.setenv("MLX_DSPARK_FRSPEC_TABLE", "stock")
    sel, source = T._frspec_select_ids(stock, 65536)
    assert source == "stock" and sel is stock
    monkeypatch.delenv("MLX_DSPARK_FRSPEC_TABLE")
    monkeypatch.setattr(T, "_FRSPEC_TABLE", "does_not_exist.npz")
    T._frspec_table_cache.clear()
    assert T._load_frspec_table() is None
    assert T.frspec_vocab_size() == 65536
    sel, source = T._frspec_select_ids(stock, 65536)
    assert source == "stock" and sel is stock


def test_a_corrupt_table_is_rejected(monkeypatch, tmp_path):
    ids, meta = T._load_frspec_table()
    bad = tmp_path / "data"
    bad.mkdir()
    deltas = np.diff(np.sort(ids.reshape(-1, 256), axis=1), axis=1, prepend=0).astype(np.int32)
    deltas[3, 7] += 1                                    # one changed id -> checksum mismatch
    import json

    np.savez_compressed(bad / "frspec_empirical_v1.npz", rank_deltas=deltas, meta=np.array(json.dumps(meta)))
    monkeypatch.setattr(T, "_FRSPEC_DATA_DIR", str(bad))
    T._frspec_table_cache.clear()
    assert T._load_frspec_table() is None
