"""DFlash prefix caching: the ctx-window holder, the attention append_ctx refactor, and
the restore recipe (preset offsets + window append == the fresh path's single append).

The drafter's ctx state is recoverable from a bounded window of PROJECTED ctx rows
(sliding-window heads attend at most ``window - 1`` of them), which is what
:class:`DFlashCtxWindow` holds through the checkpoint-mode prefix cache. These tests pin:
the holder's ``.k``/``.v``/``trim_to`` contract against prefix_cache's snapshot/restore
machinery, that the ``append_ctx`` extraction is the same math the old inline ``__call__``
computed, and that window-restore + suffix-append reproduces the fresh path's attention —
including the rotation case (restored window + suffix overflowing the sliding window)."""
import mlx.core as mx
import numpy as np

from mlx_dspark.dflash_model import (
    CtxWindowCache,
    DFlashConfig,
    DFlashCtxWindow,
    DFlashDraftModel,
    DFlashGroupedConv,  # noqa: F401  (import guard: same module, same load path)
    skip_ctx,
)
from mlx_dspark.prefix_cache import PrefixCache, _restore, _snapshot


class FakeKV:  # matches tests/test_prefix_cache.py's fake target layer cache
    def __init__(self, offset=0):
        self.offset = offset
        self.state, self.meta_state = (), ()

    def trim(self, n):
        n = min(n, self.offset)
        self.offset -= n
        return n


def _tiny(sliding: int | None = None, layers: int = 2) -> DFlashDraftModel:
    mx.random.seed(7)
    cfg = DFlashConfig(
        hidden_size=32, num_hidden_layers=layers, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, intermediate_size=64, vocab_size=32,
        rms_norm_eps=1e-6, rope_theta=1e4, max_position_embeddings=512, block_size=4,
        target_layer_ids=(0, 1), num_target_layers=2, mask_token_id=3,
        layer_types=("sliding_attention",) * layers if sliding else (),
        sliding_window=sliding,
    )
    import mlx.nn as nn

    model = DFlashDraftModel(cfg)
    model.embed_tokens = nn.Embedding(32, 32)
    model.lm_head = nn.Linear(32, 32, bias=False)
    model.embed_scale = 1.0
    return model


# ---------------------------------------------------------------- window holder

def test_window_set_cap_and_positions():
    w = DFlashCtxWindow(cap=4)
    w.set(mx.arange(7 * 3, dtype=mx.float32).reshape(1, 7, 3), end=10)
    assert (w.start, w.end, w.rows) == (6, 10, 4)          # kept the last 4 of 7 rows
    assert float(w.k[0, 0, 0]) == 3 * 3.0                  # row index 3 of the original 7
    w2 = DFlashCtxWindow(cap=None)                         # unbounded (full-attention head)
    w2.set(mx.zeros((1, 7, 3)), end=7)
    assert (w2.start, w2.end, w2.rows) == (0, 7, 7)


def test_window_trim_partial_noop_and_empty():
    w = DFlashCtxWindow(cap=8)
    w.set(mx.random.normal((1, 6, 3)), end=20)             # covers [14, 20)
    w.trim_to(25)
    assert (w.start, w.end, w.rows) == (14, 20, 6)         # no-op past the end
    w.trim_to(17)
    assert (w.start, w.end, w.rows) == (14, 17, 3)         # partial
    w.trim_to(10)
    assert (w.rows, w.k) == (0, None)                      # too deep -> empty
    assert w.end == 10


def test_window_roundtrips_through_checkpoint_snapshot():
    w = DFlashCtxWindow(cap=8)
    rows = mx.random.normal((1, 5, 3))
    w.set(rows, end=12)
    snap = _snapshot([FakeKV(offset=12)], [w])
    _cache, ctx = _restore(lambda: [FakeKV()], lambda: [DFlashCtxWindow(cap=8)], snap)
    assert (ctx[0].start, ctx[0].end, ctx[0].rows) == (7, 12, 5)
    assert mx.allclose(ctx[0].k, rows).item()
    ctx[0].trim_to(9)                                      # restored copy is independent
    assert w.rows == 5 and ctx[0].rows == 2


def test_window_through_prefix_cache_boundary_and_rung_trim():
    pc = PrefixCache(lambda: [FakeKV()], lambda: [DFlashCtxWindow(cap=8)],
                     min_reuse=2, checkpoint=True)
    prompt = list(range(20))
    live_cache = [FakeKV(offset=16)]
    live_w = DFlashCtxWindow(cap=8)
    live_w.set(mx.random.normal((1, 8, 3)), end=16)
    pc.checkpoint(live_cache, [live_w], 16, prompt)        # boundary at 16
    # boundary hit: longer prompt sharing the first 16 tokens
    _cache, ctx, reuse = pc.acquire(prompt + [99, 98])
    assert reuse == 16
    assert (ctx[0].start, ctx[0].end, ctx[0].rows) == (8, 16, 8)


# ------------------------------------------------- attention refactor equivalence

def _orig_attention_call(attn, x, x_ctx, rope, cache):
    """The attention written out the plain way — append the ctx rows, concatenate the block's
    onto the window, mask by position — the reference the in-place write must match."""
    from mlx_lm.models.base import create_causal_mask

    B, L, _ = x.shape
    S = x_ctx.shape[1]
    if attn.is_sliding:
        keep_ctx = attn.sliding_window - 1
        if keep_ctx < S:
            skip = S - keep_ctx
            x_ctx = x_ctx[:, skip:]
            S = x_ctx.shape[1]
            cache.offset += skip
    queries = attn.q_proj(x)
    ctx_keys = attn.k_proj(x_ctx)
    ctx_values = attn.v_proj(x_ctx)
    prop_keys = attn.k_proj(x)
    prop_values = attn.v_proj(x)
    queries = attn.q_norm(queries.reshape(B, L, attn.n_heads, -1)).transpose(0, 2, 1, 3)
    ctx_keys = attn.k_norm(ctx_keys.reshape(B, S, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3)
    ctx_values = ctx_values.reshape(B, S, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
    prop_keys = attn.k_norm(prop_keys.reshape(B, L, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3)
    prop_values = prop_values.reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
    queries = rope(queries, offset=cache.offset + S)
    ctx_keys = rope(ctx_keys, offset=cache.offset)
    prop_keys = rope(prop_keys, offset=cache.offset + S)
    keys, values = cache.update_and_fetch(ctx_keys, ctx_values)
    ctx_len = keys.shape[2]
    keys = mx.concatenate([keys, prop_keys], axis=2)
    values = mx.concatenate([values, prop_values], axis=2)
    mask = None
    if attn.is_sliding:
        mask = (
            "causal" if ctx_len + L <= attn.sliding_window
            else create_causal_mask(L, offset=ctx_len, window_size=attn.sliding_window)
        )
    output = mx.fast.scaled_dot_product_attention(
        queries, keys, values, scale=attn.scale, mask=mask)
    return attn.o_proj(output.transpose(0, 2, 1, 3).reshape(B, L, -1))


def test_attention_refactor_matches_original_inline_math():
    for sliding, n_ctx in [(None, 10), (16, 10), (16, 40)]:   # full, sliding, sliding+skip
        model = _tiny(sliding=sliding)
        attn = model.layers[0].self_attn
        x = mx.random.normal((1, 4, 32))
        x_ctx = mx.random.normal((1, n_ctx, 32))
        c_new = model.make_cache()[0]
        c_ref = model.make_cache()[0]
        out_new = attn(x, x_ctx, model.rope, c_new)
        out_ref = _orig_attention_call(attn, x, x_ctx, model.rope, c_ref)
        assert np.allclose(np.array(out_new), np.array(out_ref), atol=1e-6), (sliding, n_ctx)
        assert c_new.offset == c_ref.offset


# ------------------------------------------------- restore recipe equivalence

def _forward(model, fused_parts, offsets_start=None, window_rows=None):
    """Run one draft block; optionally pre-restore a projected-row window first."""
    dcache = model.make_cache()
    if window_rows is not None:
        for c in dcache:
            skip_ctx(c, offsets_start)
        model.append_ctx(window_rows, dcache)
    block = mx.array([[1] + [3] * 3])
    return model.forward_hidden(block, fused_parts, dcache, logits_start=1), dcache


def test_window_restore_reproduces_fresh_path():
    """Fresh (whole ctx in the first draft call) vs restore (append window rows at preset
    offsets, then the suffix in the first call) — same retained ctx, same rope positions,
    same block output. Cases: under the window, and overflowing it (rotation on append)."""
    for sliding, n, p in [(16, 12, 8),    # everything fits the window
                          (16, 24, 14),   # window + suffix overflow -> rotation on append
                          (None, 12, 8)]:  # full-attention: unbounded window
        model = _tiny(sliding=sliding)
        fused = mx.random.normal((1, n, 2 * 32))
        fresh, _ = _forward(model, fused)
        cap = (sliding - 1) if sliding else None
        w = DFlashCtxWindow(cap=cap)
        w.set(model.project_ctx(fused[:, :p]), end=p)
        restored, dcache = _forward(model, fused[:, p:],
                                    offsets_start=w.start, window_rows=w.k)
        assert np.allclose(np.array(fresh), np.array(restored), atol=1e-5), (sliding, n, p)
        assert dcache[0].offset == n, (sliding, n, p)


def test_append_ctx_advances_offsets_to_boundary():
    model = _tiny(sliding=16)
    w = DFlashCtxWindow(cap=15)
    w.set(model.project_ctx(mx.random.normal((1, 20, 2 * 32))), end=100)
    dcache = model.make_cache()
    for c in dcache:
        skip_ctx(c, w.start)
    model.append_ctx(w.k, dcache)
    assert all(c.offset == 100 for c in dcache)

def test_trimmed_prefill_accumulator_reproduces_full_path():
    """dflash_generate bounds the prefill fused accumulator to the last (window - 1) rows
    for all-sliding heads (the whole-prompt accumulation held ~30 KB/token at peak-prefill
    RAM). Feeding only the kept tail with cache offsets advanced past the dropped rows —
    the same bump append_ctx's skip logic performs — must reproduce the full-ctx forward:
    same rope positions, same retained rows, same block output."""
    sliding = 16
    keep = sliding - 1
    for n in [20, 47]:                                   # both well past the window
        model = _tiny(sliding=sliding)
        fused = mx.random.normal((1, n, 2 * 32))
        full, dcache_full = _forward(model, fused)

        dropped = n - keep
        dcache_trim = model.make_cache()
        for c in dcache_trim:
            skip_ctx(c, dropped)                         # generate.py's post-trim bump
        block = mx.array([[1] + [3] * 3])
        trimmedout = model.forward_hidden(block, fused[:, dropped:], dcache_trim,
                                          logits_start=1)
        assert np.allclose(np.array(full), np.array(trimmedout), atol=1e-5), n
        assert dcache_trim[0].offset == dcache_full[0].offset == n


# ------------------------------------------- issue #33: offset running ahead of the rows

def _rows(a, b):
    r = mx.arange(a, b, dtype=mx.float32).reshape(1, 1, b - a, 1)
    return r, r


def test_ctx_cache_single_row_append_after_skip_past_window():
    """Issue #33's exact state: a ctx cache whose absolute offset is far past the window while
    the buffer is part-filled (a prefix-cache window trimmed to the shared prefix after a
    memory-guard shed dropped the rungs), then single-row appends (0-accept rounds). mlx-lm's
    rotating cache sized its growth from the absolute offset (``max_size - 30000`` ->
    "Negative dimensions not allowed"); rows must land in order at absolute positions and the
    buffer must grow from the rows it holds."""
    max_size = 15
    c = CtxWindowCache(max_size)
    c.skip(30_000)                                     # restore: window.start
    k, _ = c.update_and_fetch(*_rows(0, 4))            # window rows (4 < max_size)
    assert c.offset == 30_004 and k.shape[2] == 4
    for i in range(4, 20):                             # single rows through the fill + slide
        k, v = c.update_and_fetch(*_rows(i, i + 1))
        assert c.offset == 30_000 + i + 1, i
        held = [int(x) for x in np.array(k).reshape(-1)]            # in order, never padding
        assert held == list(range(max(0, i + 1 - max_size), i + 1)), (i, held)
        assert np.array_equal(np.array(k), np.array(v))


def test_ctx_cache_run_ahead_offset_changes_only_the_coordinates():
    """Single- and multi-row appends on the run-ahead state hold the rows a cache that never
    skipped holds — the skip moves the absolute position and nothing else."""
    c = CtxWindowCache(8)
    c.skip(5000)
    ref = CtxWindowCache(8)
    for a, b in [(0, 3), (3, 4), (4, 10), (10, 11), (11, 12)]:
        k, _ = c.update_and_fetch(*_rows(a, b))
        kr, _ = ref.update_and_fetch(*_rows(a, b))
        assert np.array_equal(np.array(k), np.array(kr)), (a, b)
        assert c.offset == ref.offset + 5000
    got = [int(x) for x in np.array(k).reshape(-1)]
    assert got == list(range(12 - 8, 12)), got            # the last max_size rows, in order


def test_skip_ctx_refuses_an_unbounded_cache_and_is_a_noop_at_zero():
    import pytest
    from mlx_lm.models.cache import KVCache
    for c in (KVCache(), CtxWindowCache()):            # a full-attention layer keeps every row
        skip_ctx(c, 0)
        assert c.offset == 0
        with pytest.raises(ValueError):
            skip_ctx(c, 3)


def test_restore_of_a_trimmed_window_then_one_row_round_matches_skipped_fresh_path():
    """Through the drafter: a window holding FEWER rows than the sliding window but starting
    deep in the context (the trimmed-to-shared-prefix shape), restored, then a 1-row ctx
    append (a 0-accept round). Before the fix the first draft call raised; now it must equal
    a fresh cache skipped ahead by the same amount and fed the same rows."""
    sliding = 16
    model = _tiny(sliding=sliding)
    n = 40
    fused = mx.random.normal((1, n, 2 * 32))
    block = mx.array([[1] + [3] * 3])
    w = DFlashCtxWindow(cap=sliding - 1)
    w.set(model.project_ctx(fused[:, n - 6:n - 1]), end=n - 1)
    assert w.start == n - 6 and w.rows == 5 < sliding - 1
    ref_cache = model.make_cache()
    for c in ref_cache:
        skip_ctx(c, n - 6)
    model.forward_hidden(block, fused[:, n - 6:n - 1], ref_cache, logits_start=1)
    ref = model.forward_hidden(block, fused[:, n - 1:n], ref_cache, logits_start=1)
    restored, dcache = _forward(model, fused[:, n - 1:n],
                                offsets_start=w.start, window_rows=w.k)
    assert np.allclose(np.array(ref), np.array(restored), atol=1e-5)
    assert all(c.offset == n for c in dcache)
    # and the round after that (another single row) still lands in order
    nxt = model.forward_hidden(block, mx.random.normal((1, 1, 2 * 32)), dcache, logits_start=1)
    assert nxt.shape == (1, 3, 32) and all(c.offset == n + 1 for c in dcache)


def test_stream_proj_multichunk_parity_and_window_cleanup(monkeypatch, tmp_path):
    """Full-attention DFlash head (``stream_proj=True``) across multiple prefill chunks with
    ``prefill_marks`` ending at ``len(prompt) - 1``: captures zero-copy ``dcache_snap`` on
    the slot, matches ``greedy_generate`` exactly on cold Turn 1, restored Turn 2 (with zero
    full-prefix ``append_ctx`` recompute!), rung restore, and L2 spill/reload."""
    from test_tree import _tiny_dense, _Tok

    from mlx_dspark import generate as gen
    from mlx_dspark.target import Target

    monkeypatch.setattr(gen, "PREFILL_CHUNK", 5)
    t = Target(_tiny_dense(), tokenizer=None)
    cfg = DFlashConfig(
        hidden_size=t.model.args.hidden_size,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=t.model.args.hidden_size // 2,
        intermediate_size=t.model.args.hidden_size * 2,
        vocab_size=t.model.args.vocab_size,
        rms_norm_eps=1e-6,
        rope_theta=1e4,
        max_position_embeddings=512,
        block_size=4,
        target_layer_ids=(0, 1),
        num_target_layers=2,
        mask_token_id=3,
        layer_types=("sliding_attention", "full_attention"),
        sliding_window=8,
    )
    drafter = DFlashDraftModel(cfg)
    drafter.bind(t.model)
    mx.eval(drafter.parameters())

    orig_append = drafter.append_ctx
    append_rows = []

    def spy_append(h, dcache):
        append_rows.append(int(h.shape[1]))
        orig_append(h, dcache)

    monkeypatch.setattr(drafter, "append_ctx", spy_append)
    pc = PrefixCache(t.make_cache, drafter.make_ctx_cache, min_reuse=4, checkpoint=True,
                     l2_dir=str(tmp_path), max_ram_bytes=1)

    prompt1 = [3 + (i * 7) % 40 for i in range(17)]
    stable1 = len(prompt1) - 1
    marks1 = [8, stable1]
    seen_marks = []

    def on_prefill1(c, x, pos):
        seen_marks.append(pos)
        if pos == stable1:
            pc.checkpoint(c, x, pos, prompt1)
        else:
            pc.rung(c, pos)

    c1, x1, r1 = pc.acquire(prompt1)
    assert r1 == 0
    ref1 = gen.greedy_generate(t, _Tok(), prompt_ids=prompt1, max_new_tokens=16).token_ids
    res1 = gen.dflash_generate(
        t, _Tok(), drafter, prompt_ids=prompt1, cache=c1, ctx_caches=x1, reuse_len=r1,
        max_new_tokens=16, max_draft_tokens=3, prefill_marks=marks1, on_prefill=on_prefill1,
    )
    assert res1.token_ids == ref1
    assert seen_marks == marks1                 # skipped redundant _mark(len(ids))
    assert x1[0].k is None                      # no full-history unprojected window kept
    assert getattr(x1[0], "_dcache_snap", None) is None
    assert getattr(x1[0], "_dcache_provider", None) is None
    dsnap = pc._slots[0].dcache_snap
    assert dsnap is not None and dsnap["end"] == stable1
    assert dsnap["layers"][-1][0].shape[2] == stable1 - 1  # full-attn layer holds [0..pos-1)
    assert len(append_rows) >= 3                # appended incrementally across chunks

    # Turn 2 extends prompt1 -> restores dcache_snap directly (only 1-row tail appended!).
    prompt2 = prompt1 + [11, 13, 17, 19, 23, 29]
    stable2 = len(prompt2) - 1
    seen_marks.clear()
    append_rows.clear()

    def on_prefill2(c, x, pos):
        seen_marks.append(pos)
        if pos == stable2:
            pc.checkpoint(c, x, pos, prompt2)

    c2, x2, r2 = pc.acquire(prompt2)
    assert r2 == stable1
    ref2 = gen.greedy_generate(t, _Tok(), prompt_ids=prompt2, max_new_tokens=16).token_ids
    res2 = gen.dflash_generate(
        t, _Tok(), drafter, prompt_ids=prompt2, cache=c2, ctx_caches=x2, reuse_len=r2,
        max_new_tokens=16, max_draft_tokens=3, prefill_marks=[stable2], on_prefill=on_prefill2,
    )
    assert res2.token_ids == ref2
    assert seen_marks == [stable2]
    assert append_rows[0] == 1                  # ONLY 1-row tail_proj, NOT 16-row prefix!
    assert pc._slots[0].dcache_snap["end"] == stable2

    # Rung restore trims dcache_snap cleanly and matches greedy.
    prompt_r = prompt1[:10] + [2, 4, 6, 8, 10]
    cr, xr, rr = pc.acquire(prompt_r)
    assert rr == 8
    assert xr[0]._dcache_snap["end"] == 8
    ref_r = gen.greedy_generate(t, _Tok(), prompt_ids=prompt_r, max_new_tokens=12).token_ids
    res_r = gen.dflash_generate(
        t, _Tok(), drafter, prompt_ids=prompt_r, cache=cr, ctx_caches=xr, reuse_len=rr,
        max_new_tokens=12, max_draft_tokens=3,
    )
    assert res_r.token_ids == ref_r

    # L2 spill/reload round-trip preserves dcache_snap.
    other = [30 + i for i in range(15)]
    co, xo, _ = pc.acquire(other)
    pc.checkpoint(co, xo, 14, other)
    spilled_slot = next(s for s in pc._slots if s.tokens == prompt2[:stable2])
    assert spilled_slot.spilled and spilled_slot.dcache_snap is None
    c_sp, x_sp, r_sp = pc.acquire(prompt2 + [31, 32])
    assert r_sp == stable2
    assert x_sp[0]._dcache_snap is not None and x_sp[0]._dcache_snap["end"] == stable2
    res_sp = gen.dflash_generate(
        t, _Tok(), drafter, prompt_ids=prompt2 + [31, 32], cache=c_sp, ctx_caches=x_sp,
        reuse_len=r_sp, max_new_tokens=8, max_draft_tokens=3,
    )
    ref_sp = gen.greedy_generate(
        t, _Tok(), prompt_ids=prompt2 + [31, 32], max_new_tokens=8,
    ).token_ids
    assert res_sp.token_ids == ref_sp


def test_checkpoint_frees_old_snapshot_before_copy_and_dflash_ctx_zero_copy(monkeypatch):
    """``checkpoint()`` releases the superseded slot's snapshot before calling ``_snapshot``,
    and ``DFlashCtxWindow`` round-trips zero-copy through ``_snapshot``/``_restore`` while
    ``trim_to()`` stays isolated."""
    from mlx_dspark import prefix_cache as pc_mod

    w = DFlashCtxWindow(cap=None)
    rows = mx.random.normal((1, 12, 4))
    mx.eval(rows)
    w.set(rows, end=12)
    snap = _snapshot([FakeKV(offset=12)], [w])
    # Zero-copy: snapshot retains the exact immutable array reference.
    assert snap[1][0][0] is w.k
    _c, ctx = _restore(lambda: [FakeKV()], lambda: [DFlashCtxWindow(cap=None)], snap)
    assert ctx[0].k is w.k
    ctx[0].trim_to(5)
    assert w.rows == 12 and ctx[0].rows == 5

    # Verify old.snapshot is cleared before _snapshot() runs on extension.
    pc = PrefixCache(lambda: [FakeKV()], lambda: [DFlashCtxWindow(cap=None)],
                     min_reuse=2, checkpoint=True)
    p1 = list(range(10))
    w1 = DFlashCtxWindow(cap=None)
    w1.set(mx.random.normal((1, 8, 4)), end=8)
    pc.checkpoint([FakeKV(offset=8)], [w1], 8, p1)
    old_slot = pc._slots[0]
    old_snap_during_call = []
    real_snap = pc_mod._snapshot

    def spy_snap(cache, ctx):
        old_snap_during_call.append(old_slot.snapshot)
        return real_snap(cache, ctx)

    monkeypatch.setattr(pc_mod, "_snapshot", spy_snap)
    p2 = p1 + [10, 11, 12, 13]
    w2 = DFlashCtxWindow(cap=None)
    w2.set(mx.random.normal((1, 12, 4)), end=12)
    pc.checkpoint([FakeKV(offset=12)], [w2], 12, p2)
    assert old_snap_during_call == [None]
    assert len(pc._slots) == 1 and len(pc._slots[0].tokens) == 12


def test_checkpoint_extension_reclaims_superseded_snapshot_without_gc():
    """Superseded snapshots and rung captures must be freed by CPython refcounting alone
    (no recursive closure cycle in ``_eval_tree`` pinning old arrays until gen-2 GC)."""
    import gc

    from mlx_lm.models.cache import ArraysCache, KVCache

    def mk():
        return [KVCache(), ArraysCache(size=2)]

    def fill(c, n):
        add = n - c[0].offset
        if add > 0:
            k = mx.zeros((1, 4, add, 64), dtype=mx.bfloat16)
            v = mx.zeros((1, 4, add, 64), dtype=mx.bfloat16)
            c[0].update_and_fetch(k, v)
        c[1][0] = mx.zeros((1, 3, 256), dtype=mx.bfloat16)
        c[1][1] = mx.zeros((1, 8, 64, 64), dtype=mx.float32)
        mx.eval([x.state for x in c])

    pc = PrefixCache(mk, lambda: [DFlashCtxWindow(cap=None)], min_reuse=4, checkpoint=True)
    gc.collect()
    mx.clear_cache()
    base_mem = mx.get_active_memory()
    gc.disable()
    try:
        prompt = []
        for step, target_len in enumerate((1024, 2048, 3072)):
            prompt = prompt[:-1] + list(range(step * 10000, step * 10000 + target_len - max(0, len(prompt) - 1)))
            c, x, _ = pc.acquire(prompt)
            fill(c, len(prompt) - 1)
            w = mx.zeros((1, len(prompt) - 1, 1024), dtype=mx.bfloat16)
            mx.eval(w)
            x[0].set(w, end=len(prompt) - 1)
            pc.checkpoint(c, x, len(prompt) - 1, prompt)
            del c, x, w
        mx.synchronize()
        mx.clear_cache()
        active_no_gc = mx.get_active_memory() - base_mem
        expected = pc._slot_ram_bytes(pc._slots[0])
        assert active_no_gc <= expected * 1.15, (
            f"active={active_no_gc} > 1.15 * expected={expected} without GC"
        )
    finally:
        gc.enable()


def test_hybrid_dflash_cached_borrow_vs_disabled_exact_greedy(monkeypatch):
    """End-to-end greedy token-ID parity on a hybrid cache (``KVCache`` + non-trimmable
    ``ArraysCache`` + ``DFlashCtxWindow``): cached path with ``borrow_kv=True`` and
    ``dcache_snap`` matches prefix-cache-disabled ``greedy_generate`` token-for-token."""
    from mlx_lm.models.cache import ArraysCache, KVCache
    from test_tree import _tiny_dense, _Tok

    from mlx_dspark import generate as gen
    from mlx_dspark.target import Target

    monkeypatch.setattr(gen, "PREFILL_CHUNK", 5)
    base_model = _tiny_dense()
    base_target = Target(base_model, tokenizer=None)
    hidden = base_model.args.hidden_size

    class _HybridTarget:
        def __init__(self, inner):
            self._inner = inner
            self.model = inner.model
            self._last_verify_ids = None

        def make_cache(self):
            return [*self._inner.make_cache(), ArraysCache(size=1)]

        def reset_spec(self):
            self._inner.reset_spec()
            self._last_verify_ids = None

        def _step_arr(self, c_arr, ids):
            prev = c_arr[0]
            if prev is None:
                prev = mx.zeros((1, hidden), dtype=mx.float32)
            # Deterministic recurrent update that fails parity if rung/snapshot state drifts.
            inc = mx.sum(ids.astype(mx.float32), axis=1, keepdims=True)
            c_arr[0] = prev + inc

        def prefill(self, ids, cache, tap=None, want_logits=True, head_last_row=False):
            self._step_arr(cache[-1], ids)
            return self._inner.prefill(
                ids, cache[:-1], tap=tap, want_logits=want_logits, head_last_row=head_last_row,
            )

        def plain(self, ids, cache):
            self._step_arr(cache[-1], ids)
            return self._inner.plain(ids, cache[:-1])

        def verify(self, ids, cache, tap=None):
            self._last_verify_ids = ids
            self._step_arr(cache[-1], ids)
            return self._inner.verify(ids, cache[:-1], tap=tap)

        def rollback(self, cache, drop, accepted=None):
            if drop > 0 and self._last_verify_ids is not None:
                rej = self._last_verify_ids[:, -drop:]
                cache[-1][0] = cache[-1][0] - mx.sum(rej.astype(mx.float32), axis=1, keepdims=True)
            self._last_verify_ids = None
            return self._inner.rollback(cache[:-1], drop, accepted)

        def flush_pending(self):
            return self._inner.flush_pending()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    t = _HybridTarget(base_target)
    cfg = DFlashConfig(
        hidden_size=hidden,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=hidden // 2,
        intermediate_size=hidden * 2,
        vocab_size=base_model.args.vocab_size,
        rms_norm_eps=1e-6,
        rope_theta=1e4,
        max_position_embeddings=512,
        block_size=4,
        target_layer_ids=(0, 1),
        num_target_layers=2,
        mask_token_id=3,
        layer_types=("sliding_attention", "full_attention"),
        sliding_window=8,
    )
    drafter = DFlashDraftModel(cfg)
    drafter.bind(t.model)
    mx.eval(drafter.parameters())

    pc = PrefixCache(t.make_cache, drafter.make_ctx_cache, min_reuse=4, checkpoint=True, slots=2)
    prompt1 = [3 + (i * 5) % 40 for i in range(18)]
    prompt2 = prompt1[:17] + [12, 14, 16, 18, 20, 22, 24]
    prompt_rung = prompt1[:8] + [9, 11, 13, 15, 17]

    def _run_cached(prompt, marks):
        stable = len(prompt) - 1
        all_marks = sorted({m for m in marks if m < stable} | {stable})

        def _on_prefill(c, x, pos):
            if pos == stable:
                pc.checkpoint(c, x, pos, prompt, borrow_kv=True)
            else:
                pc.rung(c, pos)

        c, x, r = pc.acquire(prompt)
        res = gen.dflash_generate(
            t, _Tok(), drafter, prompt_ids=prompt, cache=c, ctx_caches=x, reuse_len=r,
            max_new_tokens=16, max_draft_tokens=3, temperature=0.0,
            prefill_marks=all_marks, on_prefill=_on_prefill,
        )
        pc.commit_borrowed(c)
        return res, r

    # Turn 1 (cold), Turn 2 (boundary hit), Turn 3 (rung hit) vs prefix cache disabled.
    res1, r1 = _run_cached(prompt1, [8])
    ref1 = gen.greedy_generate(t, _Tok(), prompt_ids=prompt1, max_new_tokens=16, temperature=0.0)
    assert r1 == 0 and res1.token_ids == ref1.token_ids
    assert all(s.borrowed is None for s in pc._slots)

    res2, r2 = _run_cached(prompt2, [8])
    ref2 = gen.greedy_generate(t, _Tok(), prompt_ids=prompt2, max_new_tokens=16, temperature=0.0)
    assert r2 == len(prompt1) - 1 and res2.token_ids == ref2.token_ids
    assert all(s.borrowed is None for s in pc._slots)

    res_r, rr = _run_cached(prompt_rung, [8])
    ref_r = gen.greedy_generate(
        t, _Tok(), prompt_ids=prompt_rung, max_new_tokens=16, temperature=0.0,
    )
    assert rr == 8 and res_r.token_ids == ref_r.token_ids
    assert all(s.borrowed is None for s in pc._slots)
