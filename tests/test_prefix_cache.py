"""Model-free tests for the prefix-cache manager: LCP reuse, trimming, the min-reuse gate,
bookkeeping (cache holds all-but-last generated token), reuse-eligibility detection, reset."""

from __future__ import annotations

import errno
import os
import shutil
import stat
import subprocess
import sys

import mlx.core as mx
import pytest

from mlx_dspark.prefix_cache import PrefixCache, _lcp, target_cache_reusable


class KVCache:  # name matters: target_cache_reusable whitelists exactly "KVCache"
    def __init__(self, offset=0):
        self.offset = offset

    def trim(self, n):
        n = min(n, self.offset)
        self.offset -= n
        return n


class RotatingKVCache:  # legacy-shaped rotating cache without the mlx-lm rotation
    offset = 0          # machinery (max_size / is_trimmable) — must stay non-reusable

    def trim(self, n):
        return 0


class RealRotatingKVCache:
    """mlx-lm-shaped rotating cache: linear (trimmable) until offset reaches max_size."""

    def __init__(self, offset=0, max_size=512):
        self.offset = offset
        self.max_size = max_size

    def is_trimmable(self):
        return self.offset < self.max_size

    def trim(self, n):
        n = min(self.offset, n)
        self.offset -= n
        return n


# make target_cache_reusable's name check match the real class
RealRotatingKVCache.__name__ = "RotatingKVCache"


class FakeCtx:
    def __init__(self):
        self.k = None
        self.v = None
        self.trimmed_to = None

    def trim_to(self, length):
        self.trimmed_to = length


def _mk_cache():
    return [KVCache(), KVCache()]


def _mk_ctx():
    return [FakeCtx(), FakeCtx()]


def test_lcp():
    assert _lcp([1, 2, 3], [1, 2, 9]) == 2
    assert _lcp([1, 2, 3], [1, 2, 3, 4]) == 3
    assert _lcp([], [1]) == 0
    assert _lcp([5], [6]) == 0


def test_reusable_detection():
    assert target_cache_reusable([KVCache(), KVCache()]) is True
    assert target_cache_reusable([KVCache(), RotatingKVCache()]) is False
    # rotating caches WITH the mlx-lm rotation machinery are structurally reusable
    # (the wrap is caught per-entry at store time)
    assert target_cache_reusable([KVCache(), RealRotatingKVCache()]) is True


def test_wrapped_rotating_cache_is_not_stored():
    pc = PrefixCache(_mk_cache, _mk_ctx, min_reuse=1)
    prompt = list(range(20))
    cache = [RealRotatingKVCache(max_size=16), KVCache()]
    ctx = _mk_ctx()
    cache[0].offset = 16                        # wrapped its window during generation
    cache[1].offset = 21
    pc.store(cache, ctx, prompt, [99, 100])
    assert pc.info()["cached_tokens"] == 0      # refused
    # under the window it stores fine
    cache[0].offset = 10
    pc.store(cache, ctx, prompt, [99, 100])
    assert pc.info()["cached_tokens"] == 21


def test_lru_two_slots_dont_evict_each_other():
    pc = PrefixCache(_mk_cache, _mk_ctx, min_reuse=4, slots=2)
    conv_a = list(range(100, 120))
    conv_b = list(range(200, 220))
    ca, xa, _ = pc.acquire(conv_a)
    for c in ca:
        c.offset = len(conv_a)
    pc.store(ca, xa, conv_a, [1, 2])
    cb, xb, _ = pc.acquire(conv_b)              # different conversation -> fresh caches
    assert cb is not ca
    for c in cb:
        c.offset = len(conv_b)
    pc.store(cb, xb, conv_b, [3, 4])
    # both conversations now hit their own slot
    got_a, _, reuse_a = pc.acquire(conv_a + [1, 130])
    assert got_a is ca and reuse_a == len(conv_a) + 1
    pc.store(got_a, xa, conv_a + [1, 130], [5, 6])
    got_b, _, reuse_b = pc.acquire(conv_b + [3, 230])
    assert got_b is cb and reuse_b == len(conv_b) + 1
    assert pc.hits == 2


def test_lru_eviction_beyond_capacity():
    pc = PrefixCache(_mk_cache, _mk_ctx, min_reuse=4, slots=2)
    convs = [list(range(i * 100, i * 100 + 20)) for i in (1, 2, 3)]
    for conv in convs:
        c, x, _ = pc.acquire(conv)
        for layer in c:
            layer.offset = len(conv)
        pc.store(c, x, conv, [7, 8])
    assert len(pc.info()["slots"]) == 2
    # the oldest conversation was evicted; the two most recent still hit
    _, _, r1 = pc.acquire(convs[0] + [9])
    assert r1 == 0
    _, _, r2 = pc.acquire(convs[2] + [9])
    assert r2 > 0


def test_acquire_empty_is_fresh():
    pc = PrefixCache(_mk_cache, _mk_ctx, min_reuse=4)
    cache, ctx, reuse_len = pc.acquire([1, 2, 3, 4, 5])
    assert reuse_len == 0 and len(cache) == 2 and len(ctx) == 2


def test_store_bookkeeping_and_reuse():
    pc = PrefixCache(_mk_cache, _mk_ctx, min_reuse=4)
    prompt = list(range(1, 11))                 # 10 prompt tokens
    gen = [11, 12, 13]                           # 3 generated
    cache, ctx, _ = pc.acquire(prompt)
    for c in cache:                             # simulate post-generation cache length
        c.offset = len(prompt) + len(gen) - 1   # holds all but the last generated token = 12
    pc.store(cache, ctx, prompt, gen)
    assert pc.info()["cached_tokens"] == 12     # prompt + gen[:-1]

    # a follow-up prompt that diverges after 6 shared tokens -> reuse 6, trim caches to 6
    cache2, ctx2, reuse_len = pc.acquire([1, 2, 3, 4, 5, 6, 50, 51])
    assert reuse_len == 6
    assert cache2 is cache and all(c.offset == 6 for c in cache2)   # trimmed 12 -> 6
    assert all(c.trimmed_to == 6 for c in ctx2)
    assert pc.hits == 1 and pc.reused_tokens == 6


def test_min_reuse_gate():
    pc = PrefixCache(_mk_cache, _mk_ctx, min_reuse=8)
    prompt = list(range(1, 11))
    cache, ctx, _ = pc.acquire(prompt)
    for c in cache:
        c.offset = len(prompt) - 1
    pc.store(cache, ctx, prompt, [99])
    # shares only 3 tokens (< min_reuse 8) -> fresh, no reuse
    _, _, reuse_len = pc.acquire([1, 2, 3, 500, 501, 502])
    assert reuse_len == 0 and pc.hits == 0


def test_reuse_len_capped_below_prompt_len():
    # even an identical prompt keeps >=1 token to prefill (need next-token logits)
    pc = PrefixCache(_mk_cache, _mk_ctx, min_reuse=1)
    prompt = [1, 2, 3, 4, 5]
    cache, ctx, _ = pc.acquire(prompt)
    for c in cache:
        c.offset = len(prompt) - 1
    pc.store(cache, ctx, prompt, [6])           # cached_tokens = [1,2,3,4,5]
    _, _, reuse_len = pc.acquire([1, 2, 3, 4, 5])
    assert reuse_len == 4                        # min(lcp=5, cached=5, len-1=4)


def test_reset_invalidates():
    pc = PrefixCache(_mk_cache, _mk_ctx, min_reuse=1)
    cache, ctx, _ = pc.acquire([1, 2, 3])
    for c in cache:
        c.offset = 2
    pc.store(cache, ctx, [1, 2, 3], [4])
    pc.reset()
    assert pc.info()["cached_tokens"] == 0
    _, _, reuse_len = pc.acquire([1, 2, 3])
    assert reuse_len == 0


def test_store_normalizes_caches_to_the_token_record():
    """A speculative round commits a block at once, so an eos landing mid-block leaves the
    KV cache (and drafter ctx) holding rows for tokens that never made it into token_ids.
    store() must trim back to the record, so the slot holds exactly `slot.tokens`."""
    pc = PrefixCache(_mk_cache, _mk_ctx, min_reuse=1)
    cache, ctx = _mk_cache(), _mk_ctx()
    prompt = [1, 2, 3, 4]
    generated = [5, 6, 7]                 # eos at 7 -> record is prompt + [5, 6]
    # verify wrote 2 extra rows past the record (the block's post-eos tokens)
    for c in cache:
        c.offset = len(prompt) + len(generated) - 1 + 2
    pc.store(cache, ctx, prompt, generated)

    slot = pc._slots[0]
    assert slot.tokens == [1, 2, 3, 4, 5, 6]
    for c in cache:
        assert c.offset == len(slot.tokens)        # was 8, the record claims 6
    for c in ctx:
        assert c.trimmed_to == len(slot.tokens)


def test_store_leaves_an_exact_cache_untouched():
    """The normal case (no eos truncation) is already exact — store must not trim it."""
    pc = PrefixCache(_mk_cache, _mk_ctx, min_reuse=1)
    cache, ctx = _mk_cache(), _mk_ctx()
    prompt, generated = [1, 2, 3], [4, 5]
    for c in cache:
        c.offset = len(prompt) + len(generated) - 1  # == len(record)
    pc.store(cache, ctx, prompt, generated)
    for c in cache:
        assert c.offset == 4


# --- checkpoint mode: reuse for caches that cannot be trimmed back -----------------------


class LinearStateCache:
    """A hybrid-style cache: recurrent state, no trim (mlx-lm's ArraysCache shape)."""

    def __init__(self):
        self.cache = [None, None]
        self.fed = 0

    def feed(self, n):                     # stand-in for a forward advancing the state
        self.fed += n
        self.cache = [f"state@{self.fed}", f"conv@{self.fed}"]

    def is_trimmable(self):
        return False

    @property
    def state(self):
        return self.cache

    @state.setter
    def state(self, v):
        self.cache = list(v)

    @property
    def meta_state(self):
        return ""

    @meta_state.setter
    def meta_state(self, v):
        pass


def _mk_hybrid():
    return [LinearStateCache(), LinearStateCache()]


def test_checkpoint_reuses_only_at_the_exact_boundary():
    pc = PrefixCache(_mk_hybrid, None, min_reuse=4, checkpoint=True)
    assert pc.wants_checkpoint() is True
    prompt = list(range(20))
    cache, _, reuse = pc.acquire(prompt)
    assert reuse == 0                                   # cold
    for c in cache:
        c.feed(len(prompt))
    pc.checkpoint(cache, None, len(prompt), prompt)

    # next turn = same prompt + more -> reuse the whole boundary
    nxt = prompt + [99, 100, 101]
    got, _, reuse = pc.acquire(nxt)
    assert reuse == len(prompt)
    assert got is not cache                             # restored into fresh caches
    assert got[0].state == ["state@20", "conv@20"]      # ...carrying the snapshot's state

    # a prompt that diverges inside the boundary cannot use it at all
    _, _, reuse = pc.acquire(list(range(10)) + [777] * 15)
    assert reuse == 0
    # nor can one that merely shares a shorter prefix (no trimming a recurrent state)
    _, _, reuse = pc.acquire(list(range(15)))
    assert reuse == 0


def test_checkpoint_survives_a_failed_generation():
    """The snapshot is never checked out, so a request that blows up mid-generation
    cannot take the cached prefix with it."""
    pc = PrefixCache(_mk_hybrid, None, min_reuse=4, checkpoint=True)
    prompt = list(range(20))
    cache, _, _ = pc.acquire(prompt)
    for c in cache:
        c.feed(len(prompt))
    pc.checkpoint(cache, None, len(prompt), prompt)
    borrowed, _, reuse = pc.acquire(prompt + [1])
    assert reuse == len(prompt)
    for c in borrowed:                                  # generation mutates its copy...
        c.feed(50)
    again, _, reuse = pc.acquire(prompt + [2])          # ...and the slot is still intact
    assert reuse == len(prompt)
    assert again[0].state == ["state@20", "conv@20"]


def test_checkpoint_is_not_taken_below_min_reuse():
    pc = PrefixCache(_mk_hybrid, None, min_reuse=16, checkpoint=True)
    prompt = list(range(4))
    cache, _, _ = pc.acquire(prompt)
    pc.checkpoint(cache, None, len(prompt), prompt)
    assert pc.info()["cached_tokens"] == 0


def test_checkpoint_off_by_default():
    pc = PrefixCache(_mk_cache, _mk_ctx, min_reuse=4)
    assert pc.wants_checkpoint() is False
    cache, ctx, _ = pc.acquire(list(range(20)))
    pc.checkpoint(cache, ctx, 20, list(range(20)))      # no-op in trim mode
    assert pc.info()["cached_tokens"] == 0


def test_wrapped_rotating_latches_checkpoint_mode_on():
    """gemma-4 at agent prompt sizes wraps its window immediately; before this it simply
    lost prefix caching for the rest of the process. Now the refused store flips it to
    checkpoint mode so the NEXT request snapshots instead."""
    pc = PrefixCache(_mk_cache, _mk_ctx, min_reuse=1)
    prompt = list(range(20))
    cache = [RealRotatingKVCache(max_size=16), KVCache()]
    cache[0].offset = 16                                # wrapped
    cache[1].offset = 21
    assert pc.wants_checkpoint() is False
    pc.store(cache, _mk_ctx(), prompt, [99, 100])
    assert pc.info()["cached_tokens"] == 0              # still refused, as before
    assert pc.wants_checkpoint() is True                # ...but now it will snapshot


def test_checkpoint_restores_ctx_caches_too():
    pc = PrefixCache(_mk_hybrid, _mk_ctx, min_reuse=4, checkpoint=True)
    prompt = list(range(20))
    cache, ctx, _ = pc.acquire(prompt)
    for c in cache:
        c.feed(len(prompt))
    for c in ctx:
        c.k = c.v = None                                # drafter ctx may be empty
    pc.checkpoint(cache, ctx, len(prompt), prompt)
    _, got_ctx, reuse = pc.acquire(prompt + [7])
    assert reuse == len(prompt)
    assert got_ctx is not None and len(got_ctx) == len(ctx)


# --- stable boundary, rungs, anchors: partial checkpoint reuse ---------------------------


class TrimStateCache:
    """A trimmable layer with real state (a hybrid target's attention KVCache stand-in)."""

    def __init__(self):
        self.offset = 0

    def feed(self, n):
        self.offset += n

    def is_trimmable(self):
        return True

    def trim(self, n):
        n = min(n, self.offset)
        self.offset -= n
        return n

    @property
    def state(self):
        return [f"kv@{self.offset}"]

    @state.setter
    def state(self, v):
        self.offset = int(str(v[0]).split("@")[1])

    @property
    def meta_state(self):
        return ""

    @meta_state.setter
    def meta_state(self, v):
        pass


def _mk_mixed():
    return [TrimStateCache(), LinearStateCache()]


def _feed(cache, n):
    for c in cache:
        c.feed(n)


def test_checkpoint_below_boundary_makes_identical_repeat_hit():
    """The server snapshots at the STABLE boundary (>= 1 token below the prompt); a
    byte-identical repeat then reuses it and re-forwards the tail — the issue-#7 turn 2."""
    pc = PrefixCache(_mk_hybrid, None, min_reuse=4, checkpoint=True)
    prompt = list(range(20))
    cache, _, reuse = pc.acquire(prompt)
    assert reuse == 0
    _feed(cache, 19)
    pc.checkpoint(cache, None, 19, prompt)          # stable boundary = n - 1
    got, _, reuse = pc.acquire(list(prompt))        # byte-identical request
    assert reuse == 19
    assert got[0].state == ["state@19", "conv@19"]


def test_rung_partial_reuse_restores_captured_state_and_trims_the_rest():
    pc = PrefixCache(_mk_mixed, None, min_reuse=4, checkpoint=True)
    prompt = list(range(21))
    cache, _, _ = pc.acquire(prompt)
    _feed(cache, 8)
    pc.rung(cache, 8)                               # interior mark mid-prefill
    _feed(cache, 12)                                # ... prefill continues to 20
    pc.checkpoint(cache, None, 20, prompt)
    # a request that diverges at position 10 reuses the deepest rung under the divergence
    fan_out = prompt[:10] + [777] * 15
    got, _, reuse = pc.acquire(fan_out)
    assert reuse == 8
    assert pc.partial_hits == 1
    assert got[1].state == ["state@8", "conv@8"]    # recurrent layer: from the rung
    assert got[0].offset == 8                       # trimmable layer: boundary snapshot trimmed
    # the boundary itself still works for a proper extension
    _, _, reuse = pc.acquire(prompt + [9, 9])
    assert reuse == 20


def test_rung_is_refused_when_an_uncaptured_layer_cannot_trim():
    """A rotating layer that was linear (not captured) at rung time but wrapped by the
    boundary snapshot can't be rolled back to the rung — must miss, not corrupt."""

    class RotStateCache(RealRotatingKVCache):
        @property
        def state(self):
            return [f"rot@{self.offset}"]

        @state.setter
        def state(self, v):
            self.offset = int(str(v[0]).split("@")[1])

        @property
        def meta_state(self):
            return ""

        @meta_state.setter
        def meta_state(self, v):
            pass

        def feed(self, n):
            self.offset += n

    def mk():
        return [RotStateCache(max_size=15), LinearStateCache()]

    pc = PrefixCache(mk, None, min_reuse=4, checkpoint=True)
    prompt = list(range(21))
    cache, _, _ = pc.acquire(prompt)
    _feed(cache, 8)
    pc.rung(cache, 8)                               # rotating still linear -> not captured
    _feed(cache, 12)                                # by 20 it has wrapped (max_size 15)
    pc.checkpoint(cache, None, 20, prompt)
    _, _, reuse = pc.acquire(prompt[:10] + [777] * 15)
    assert reuse == 0                               # refused, fresh caches
    _, _, reuse = pc.acquire(prompt + [9])          # boundary reuse is unaffected
    assert reuse == 20


def test_new_boundary_supersedes_old_slot_into_a_rung():
    """Turn N+1's checkpoint collapses turn N's slot into a rung of the new slot: one slot
    per conversation carrying a ladder of past boundaries."""
    pc = PrefixCache(_mk_mixed, None, min_reuse=4, checkpoint=True)
    t1 = list(range(20))
    cache, _, _ = pc.acquire(t1)
    _feed(cache, 19)
    pc.checkpoint(cache, None, 19, t1)
    t2 = t1 + list(range(100, 120))                 # turn 2 extends turn 1
    cache, _, reuse = pc.acquire(t2)
    assert reuse == 19
    _feed(cache, len(t2) - 1 - reuse)
    pc.checkpoint(cache, None, len(t2) - 1, t2)
    info = pc.info()
    assert len(info["slots"]) == 1                  # old slot collapsed, not evicted
    assert info["slots"][0]["rungs"] == [19]
    # a new session sharing only turn 1's prompt partially reuses at the old boundary
    _, _, reuse = pc.acquire(t1 + [555] * 30)
    assert reuse == 19
    assert pc.partial_hits == 1


def test_anchor_suggested_on_miss_and_heals_the_fan_out():
    pc = PrefixCache(_mk_mixed, None, min_reuse=4, checkpoint=True)
    sys_prefix = list(range(30))
    a = sys_prefix + [100] * 10
    cache, _, _ = pc.acquire(a)
    assert pc.take_anchor() == 0                    # nothing cached yet
    _feed(cache, len(a) - 1)
    pc.checkpoint(cache, None, len(a) - 1, a)
    b = sys_prefix + [200] * 10                     # same system prompt, new user turn
    cache, _, reuse = pc.acquire(b)
    assert reuse == 0                               # miss: no rung at the divergence yet
    anchor = pc.take_anchor()
    assert anchor == len(sys_prefix)                # ...but acquire noticed the shared prefix
    assert pc.take_anchor() == 0                    # one-shot
    _feed(cache, anchor)
    pc.rung(cache, anchor)                          # server marks the anchor during prefill
    _feed(cache, len(b) - 1 - anchor)
    pc.checkpoint(cache, None, len(b) - 1, b)
    c = sys_prefix + [300] * 10                     # third fan-out request now hits the rung
    _, _, reuse = pc.acquire(c)
    assert reuse == len(sys_prefix)
    assert pc.partial_hits == 1


def test_rung_ladder_is_capped():
    pc = PrefixCache(_mk_mixed, None, min_reuse=1, checkpoint=True, max_rungs=3)
    prompt = list(range(50))
    cache, _, _ = pc.acquire(prompt)
    for pos in range(5, 45, 5):
        _feed(cache, pos - (pos - 5))
        pc.rung(cache, pos)
    pc.checkpoint(cache, None, 49, prompt)
    rungs = pc.info()["slots"][0]["rungs"]
    assert len(rungs) == 3
    assert 40 in rungs                              # the spread survives, not just the newest


def test_failed_generation_drops_pending_rungs():
    pc = PrefixCache(_mk_mixed, None, min_reuse=4, checkpoint=True)
    prompt = list(range(20))
    cache, _, _ = pc.acquire(prompt)
    _feed(cache, 8)
    pc.rung(cache, 8)                               # generation dies before checkpoint()
    cache2, _, _ = pc.acquire(list(range(300, 320)))  # next acquire clears the stale rungs
    _feed(cache2, 19)
    pc.checkpoint(cache2, None, 19, list(range(300, 320)))
    assert "rungs" not in pc.info()["slots"][0]


def _fill(pc, n_convs=2):
    convs = [list(range(i * 100, i * 100 + 20)) for i in range(1, n_convs + 1)]
    for conv in convs:
        c, x, _ = pc.acquire(conv)
        for layer in c:
            layer.offset = len(conv)
        pc.store(c, x, conv, [7, 8])
    return convs


def test_shed_warn_drops_rungs_but_keeps_every_slot_and_the_lowest_rungs():
    """The memory guard's WARN action: the rungs go, every conversation keeps its boundary
    checkpoint (dropping one measured as a 36 s re-prefill on a 27B under pressure, for
    0.6 GB) AND its lowest-position rungs: on a long static agent prefix those are the
    anchors every new session restores from, minutes to rebuild (issue #36)."""
    pc = PrefixCache(_mk_cache, _mk_ctx, min_reuse=4, slots=2)
    convs = _fill(pc)
    pc._slots[0].rungs = {8: [], 16: [], 24: [], 32: []}   # newest slot carries a ladder
    out = pc.shed("warn")
    assert out["action"].startswith("rungs dropped") and out["slots_dropped"] == 0
    assert out["rungs_dropped"] == 2
    assert sorted(pc._slots[0].rungs) == [8, 16]          # the lowest two survive
    assert len(pc.info()["slots"]) == 2
    assert pc.acquire(convs[1] + [9])[2] > 0      # both conversations still hit
    assert pc.acquire(convs[0] + [9])[2] > 0
    pc2 = PrefixCache(_mk_cache, _mk_ctx, min_reuse=4, slots=2, warn_keep_rungs=0)
    _fill(pc2)
    pc2._slots[0].rungs = {8: [], 16: []}
    assert pc2.shed("warn")["rungs_dropped"] == 2 and not pc2._slots[0].rungs


def _serve_turn(pc, prompt, marks=(16,)):
    """One request as the server drives a checkpoint-mode PrefixCache: acquire, prefill from
    the reuse point with rungs at ``marks`` (+ the anchor acquire suggested), checkpoint at
    the stable boundary (prompt - 1). Returns the reused length."""
    cache, _, reuse = pc.acquire(prompt)
    for c in cache:                       # LinearStateCache: resync `fed` after a restore
        if isinstance(c, LinearStateCache) and c.cache[0]:
            c.fed = int(str(c.cache[0]).split("@")[1])
    stable = len(prompt) - 1
    todo = set(marks)
    anchor = pc.take_anchor()
    if anchor:
        todo.add(anchor)
    pos = reuse
    for m in sorted(m for m in todo if reuse < m < stable):
        _feed(cache, m - pos)
        pc.rung(cache, m)
        pos = m
    _feed(cache, stable - pos)
    pc.checkpoint(cache, None, stable, prompt)
    return reuse


_GEN = [1, 2]          # the generation-prompt tail the stable boundary leaves out
_USER = [900]          # stands in for "<|im_start|>user\n"


def _agent_turn(pc, first, rounds=2):
    """One agent turn: ``first``, then ``rounds`` tool rounds, each extending the previous
    prompt exactly (as Pi's requests do). Returns the turn's last prompt."""
    p = first
    _serve_turn(pc, p)
    for k in range(rounds):
        p = p[:-1] + list(range(200 + 20 * k, 215 + 20 * k)) + _GEN
        _serve_turn(pc, p)
    return p


def _turn_then_side_request(pc, side_marks=(16,)):
    """A turn, then a one-shot side request that extends it (T3 Code's "Suggest next
    prompt": the transcript + the final answer + its own instruction). Returns the turn's
    last prompt, the final answer and the turn's last boundary."""
    p = _agent_turn(pc, list(range(20)) + list(range(100, 110)) + _GEN)
    last = len(p) - 1
    answer = list(range(300, 308))
    side = p[:-1] + answer + _USER + list(range(950, 970)) + _GEN
    assert _serve_turn(pc, side, marks=side_marks) == last   # folds the turn's slot
    return p, answer, last


def test_warn_after_a_side_request_keeps_the_rung_the_next_turn_restores_from():
    """Live regression (Ornith-1.5-9B, Pi through T3 Code, 16 GB Mac). The side request's
    checkpoint folds the conversation's slot into a rung of its own slot. The real next turn
    extends the conversation, not the side request: it branches right after the final answer
    and can only restore at that folded boundary. A WARN shed that kept only the two lowest
    rungs dropped it, so every turn start fell back to turn 1's boundary and re-prefilled
    every turn since (0.9k, 3.3k, 5.3k tokens at turns 2-4)."""
    pc = PrefixCache(_mk_mixed, None, min_reuse=4, checkpoint=True, slots=6)
    p, answer, last = _turn_then_side_request(pc)
    assert sorted(pc._slots[0].rungs) == [16, 31, 47, last]
    pc.shed("warn")
    nxt = p[:-1] + answer + _USER + list(range(500, 510)) + _GEN   # the real next turn
    assert _serve_turn(pc, nxt) == last           # was 31, turn 1's boundary
    assert pc.partial_hits == 1


def test_warn_keeps_the_folded_boundary_not_a_rung_past_the_branch_point():
    """Keeping the highest rung instead is not enough: a chunk or anchor rung can land in
    the side request's own tail, past where the next turn branches off it."""
    pc = PrefixCache(_mk_mixed, None, min_reuse=4, checkpoint=True, slots=6)
    tail = 63 + 8 + len(_USER) + 4               # inside the side request's instruction
    p, answer, last = _turn_then_side_request(pc, side_marks=(16, tail))
    assert last == 63 and sorted(pc._slots[0].rungs) == [16, 31, 47, last, tail]
    pc.shed("warn")
    assert sorted(pc._slots[0].rungs) == [16, 31, last]
    nxt = p[:-1] + answer + _USER + list(range(500, 510)) + _GEN
    assert _serve_turn(pc, nxt) == last


def test_warn_keeps_the_lowest_rungs_and_the_last_fold_and_frees_the_rest():
    pc = PrefixCache(_mk_mixed, None, min_reuse=4, checkpoint=True, slots=6)
    _agent_turn(pc, list(range(20)) + list(range(100, 110)) + _GEN, rounds=4)
    slot = pc._slots[0]
    assert sorted(slot.rungs) == [16, 31, 47, 63, 79] and slot.last_fold == 79
    out = pc.shed("warn")
    assert sorted(slot.rungs) == slot.rung_positions == [16, 31, 79]
    assert out["rungs_dropped"] == 2
    assert out["action"] == "rungs dropped (lowest 2 + last fold kept), slots kept"
    assert pc.shed("critical")["action"] == "emptied"     # CRITICAL unchanged without L2
    assert pc.info()["slots"] == []
    pc0 = PrefixCache(_mk_mixed, None, min_reuse=4, checkpoint=True, warn_keep_rungs=0)
    _agent_turn(pc0, list(range(20)) + list(range(100, 110)) + _GEN)
    pc0.shed("warn")
    assert pc0._slots[0].rungs == {}             # 0 still frees the whole ladder


def test_rung_cap_never_drops_the_last_fold():
    """A rung just under the folded boundary (an anchor) gives the folded boundary the
    smallest gap, so the cap used to drop it, and a later WARN had nothing to keep."""
    pc = PrefixCache(_mk_mixed, None, min_reuse=4, checkpoint=True, max_rungs=3)
    p1 = list(range(40))
    _serve_turn(pc, p1, marks=(10, 20, 36))      # boundary 39, a rung 3 tokens below it
    _serve_turn(pc, p1[:-1] + list(range(100, 120)) + _GEN)
    slot = pc._slots[0]
    assert slot.last_fold == 39
    assert sorted(slot.rungs) == [20, 36, 39]


def test_shed_critical_empties_everything():
    pc = PrefixCache(_mk_cache, _mk_ctx, min_reuse=4, slots=2)
    convs = _fill(pc)
    out = pc.shed("critical")
    assert out["action"] == "emptied" and out["slots_dropped"] == 2
    assert pc.info()["slots"] == []
    assert pc.acquire(convs[1] + [9])[2] == 0


def test_shed_on_an_empty_cache_is_a_noop():
    pc = PrefixCache(_mk_cache, _mk_ctx, min_reuse=4, slots=2)
    out = pc.shed("warn")
    assert out["slots_dropped"] == 0 and out["prefix_bytes_freed"] == 0
    assert pc.shed("critical")["action"] == "emptied"


def test_partial_hit_inherits_the_ladder_below_the_restore_point():
    """A request restored from a rung checkpoints a slot that carries every rung at or below
    that rung (shared captures). Otherwise, once the LRU evicts the slot that planted a
    static-prefix anchor, every later divergence below it is a cold prefill (issue #36)."""
    pc = PrefixCache(_mk_mixed, None, min_reuse=4, checkpoint=True, slots=2)
    prompt = list(range(40))
    cache, _, _ = pc.acquire(prompt)
    for pos in (8, 16, 24):
        _feed(cache, pos - (cache[0].offset if hasattr(cache[0], "offset") else 0))
        pc.rung(cache, pos)
    pc.checkpoint(cache, None, 30, prompt)
    assert sorted(pc._slots[0].rungs) == [8, 16, 24]
    # conversation B diverges at 20 -> restored from rung 16, checkpoints its own slot
    conv_b = prompt[:20] + [500] * 20
    cache_b, _, reuse = pc.acquire(conv_b)
    assert reuse == 16
    pc.checkpoint(cache_b, None, 36, conv_b)
    slot_b = pc._slots[0]
    assert slot_b.tokens == conv_b[:36]
    assert sorted(slot_b.rungs) == [8, 16]        # inherited; 24 is above the divergence
    assert slot_b.rungs[8] is pc._slots[1].rungs[8]   # shared, not copied
    # conversation C evicts the priming slot; a later divergence at 12 still hits rung 8 via B
    conv_c = list(range(1000, 1040))
    cache_c, _, _ = pc.acquire(conv_c)
    pc.checkpoint(cache_c, None, 36, conv_c)
    assert [len(s.tokens) for s in pc._slots] == [36, 36]
    assert pc.acquire(prompt[:12] + [900] * 20)[2] == 8


def test_short_prompt_does_not_evict_long_slots():
    """Two unrelated short requests must not push two long conversations out of a full
    2-slot LRU (issue #36) — but short prompts still get slots when nothing long is resident,
    so a workload of short conversations keeps its caching."""
    pc = PrefixCache(_mk_cache, _mk_ctx, min_reuse=4, slots=2, min_slot_tokens=64)
    longs = [list(range(i * 1000, i * 1000 + 400)) for i in (1, 2)]
    for conv in longs:
        c, x, _ = pc.acquire(conv)
        for layer in c:
            layer.offset = len(conv)
        pc.store(c, x, conv, [7, 8])
    short = list(range(5000, 5020))
    c, x, _ = pc.acquire(short)
    for layer in c:
        layer.offset = len(short)
    pc.store(c, x, short, [7, 8])
    assert [len(s.tokens) for s in pc._slots] == [401, 401]     # untouched (prompt + 1 gen)
    assert pc.acquire(longs[0] + [9])[2] > 0 and pc.acquire(longs[1] + [9])[2] > 0
    # short-only workload: slots are free, short prompts are cached
    pc2 = PrefixCache(_mk_cache, _mk_ctx, min_reuse=4, slots=2, min_slot_tokens=64)
    c, x, _ = pc2.acquire(short)
    for layer in c:
        layer.offset = len(short)
    pc2.store(c, x, short, [7, 8])
    assert pc2.acquire(short + [9])[2] > 0
    # checkpoint mode takes the same guard
    pc3 = PrefixCache(_mk_hybrid, None, min_reuse=4, checkpoint=True, slots=1,
                      min_slot_tokens=64)
    long_p = list(range(400))
    c, _, _ = pc3.acquire(long_p)
    _feed(c, 399)
    pc3.checkpoint(c, None, 399, long_p)
    c, _, _ = pc3.acquire(short)
    _feed(c, 19)
    pc3.checkpoint(c, None, 19, short)
    assert [len(s.tokens) for s in pc3._slots] == [399]


# -- L2 SSD spill ------------------------------------------------------------------------


class _ArrKV:
    """Trimmable layer with real arrays: a QuantizedKVCache-shaped nested-tuple state and an
    offset riding in meta_state (the pre-0.32 mlx-lm split)."""

    def __init__(self):
        self.offset = 0
        self.q = mx.zeros((1, 1, 1, 4), dtype=mx.uint32)
        self.s = mx.zeros((1, 1, 1, 1), dtype=mx.float16)
        self.b = mx.zeros((1, 1, 1, 1), dtype=mx.float16)

    def is_trimmable(self):
        return True

    def trim(self, n):
        self.offset = max(0, self.offset - n)

    @property
    def state(self):
        return ((self.q, self.s, self.b), (self.q, self.s, self.b))

    @state.setter
    def state(self, v):
        (self.q, self.s, self.b), _ = v

    @property
    def meta_state(self):
        return [self.offset]

    @meta_state.setter
    def meta_state(self, m):
        self.offset = int(m[0])


class _ArrRecurrent:
    """Non-trimmable layer with a real array state (mlx-lm's ArraysCache shape)."""

    def __init__(self):
        self.arr = mx.zeros((2, 4), dtype=mx.float32)

    def is_trimmable(self):
        return False

    @property
    def state(self):
        return [self.arr, None]

    @state.setter
    def state(self, v):
        self.arr = v[0]


def _mk_arr():
    return [_ArrKV(), _ArrRecurrent()]


def _feed_arr(cache, n, conv):
    """Advance by ``n`` tokens of conversation ``conv``. The recurrent state then reads
    ``conv * 1000 + position``, so a restore shows exactly which state came back."""
    kv, rec = cache
    kv.offset += n
    kv.q = mx.full((1, 1, 1, 4), conv, dtype=mx.uint32)
    rec.arr = mx.full((2, 4), float(conv * 1000 + kv.offset), dtype=mx.float32)
    mx.eval(kv.q, rec.arr)


def _state_of(cache) -> int:
    return int(cache[1].arr[0, 0].item())


def _serve_arr(pc, prompt, conv, marks=()):
    """:func:`_serve_turn` for ``_mk_arr`` caches. Returns ``(reuse, restored state)``."""
    cache, _, reuse = pc.acquire(prompt)
    got = _state_of(cache) if reuse else None
    stable = len(prompt) - 1
    for m in sorted(m for m in marks if reuse < m < stable):
        _feed_arr(cache, m - cache[0].offset, conv)
        pc.rung(cache, m)
    _feed_arr(cache, stable - cache[0].offset, conv)
    pc.checkpoint(cache, None, stable, prompt)
    return reuse, got


def _spilling(tmp_path, make_cache=_mk_arr, make_ctx=None, **kw):
    """A cache with a 1-byte RAM budget: every slot but the newest is spilled to SSD."""
    kw = {"min_reuse": 4, "checkpoint": True, "slots": 3, "l2_dir": str(tmp_path / "spill"),
          "max_ram_bytes": 1, "min_slot_tokens": 0, **kw}
    return PrefixCache(make_cache, make_ctx, **kw)


def _spill_files(tmp_path):
    return sorted(p.name for p in (tmp_path / "spill").rglob("*")
                  if p.is_file() and p.name != ".lock")


def _mode(path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


def test_checkpoint_slot_spills_to_ssd_and_restores_boundary_and_rung(tmp_path):
    """Inactive hybrid checkpoint slots spill to l2_dir when RAM exceeds max_ram_bytes,
    freeing RAM while keeping boundary + rung restores exact (including QuantizedKVCache
    nested-tuple states and recurrent array states)."""
    pc = _spilling(tmp_path)
    p1, p2 = list(range(100, 140)), list(range(200, 240))
    _serve_arr(pc, p1, 1, marks=(16,))           # boundary 39, rung 16
    assert pc._slots[0].spilled is False         # the active slot stays in RAM
    _serve_arr(pc, p2, 2)
    assert pc._slots[0].spilled is False and pc._slots[1].spilled is True
    assert pc._slots[1].snapshot is None and pc._slots[1].rungs == {}
    assert pc._slots[1].rung_positions == [16]
    d = pc.info()["spill"]["dir"]
    assert _mode(d) == 0o700
    assert [_mode(os.path.join(d, f)) for f in os.listdir(d) if f != ".lock"] == [0o600]

    # an exact boundary hit reloads p1 from SSD (and deletes its file) and spills p2 instead
    restored, _, reuse = pc.acquire(p1 + [999])
    assert reuse == 39 and restored[0].offset == 39 and _state_of(restored) == 1039
    assert pc._slots[0].tokens == p1[:39] and pc._slots[0].spilled is False
    assert pc._slots[1].tokens == p2[:39] and pc._slots[1].spilled is True
    assert _spill_files(tmp_path) == [f"checkpoint_cache_{pc._slots[1].sid}.safetensors"]

    # a partial (rung) hit on a spilled slot reloads cleanly too
    _serve_arr(pc, list(range(300, 340)), 3)     # pushes p1 back out to SSD
    assert pc._slots[1].tokens == p1[:39] and pc._slots[1].spilled is True
    restored, _, reuse = pc.acquire(p1[:20] + [888] * 10)
    assert reuse == 16 and restored[0].offset == 16 and _state_of(restored) == 1016
    st = pc.info()["spill"]
    assert (st["spills"], st["reloads"], st["spill_failures"], st["reload_failures"]) == (4, 2,
                                                                                          0, 0)
    assert st["spilled_slots"] == 2 and st["bytes_written"] > 0 and st["last_error"] is None

    (tmp_path / "spill" / os.path.basename(d) / "x.safetensors.tmp1").write_bytes(b"partial")
    pc.reset()                                   # every file it wrote, partial ones included
    assert _spill_files(tmp_path) == []
    pc.release()                                 # and its directory
    assert list((tmp_path / "spill").iterdir()) == []


def test_a_failed_spill_write_keeps_the_slot_in_ram_and_never_raises(tmp_path, monkeypatch):
    """Bug: a failed write (disk full, unwritable directory) raised out of acquire(), which
    runs before the server's error handling, so every cached request failed with a 500 until
    the cache was reset. Now the slot stays in RAM, as it would without L2, the partial write
    is removed, and spilling pauses for a minute instead of retrying on every request."""
    import mlx_dspark.prefix_cache as P

    logs, now = [], [0.0]
    pc = _spilling(tmp_path, max_ram_bytes=0, log=logs.append)   # both in RAM to start
    pc._clock = lambda: now[0]
    a, b, c, d = (list(range(k * 100, k * 100 + 40)) for k in (1, 2, 3, 4))
    _serve_arr(pc, a, 1)
    _serve_arr(pc, b, 2)
    real_save = P.mx.save_safetensors
    writes = []

    def enospc(path, *args, **kwargs):
        writes.append(path)
        with open(f"{path}.tmp4242", "wb") as f:     # what an interrupted write leaves
            f.write(b"partial")
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(P.mx, "save_safetensors", enospc)
    pc.max_ram_bytes = 1
    for _ in range(3):                  # the acquire() path: a hit on `a` must spill `b`
        cache, _, reuse = pc.acquire(a + [7])
        assert reuse == 39 and _state_of(cache) == 1039
    assert [(s.tokens, s.spilled) for s in pc._slots] == [(a[:39], False), (b[:39], False)]
    st = pc.info()["spill"]
    assert len(writes) == 1 and st["spill_failures"] == 1 and st["spills"] == 0
    assert "No space left on device" in st["last_error"]
    assert len(logs) == 1 and "SSD spill failed" in logs[0] and "in RAM" in logs[0]
    assert _spill_files(tmp_path) == []                       # the partial write is gone
    assert pc.acquire(b + [7])[2] == 39                       # `b` still serves its prompt

    _serve_arr(pc, c, 3)                # paused: no write attempted, nothing dropped
    assert len(writes) == 1 and [len(s.tokens) for s in pc._slots] == [39, 39, 39]
    now[0] += 61                        # the pause is over, the disk is still full:
    _serve_arr(pc, d, 4)                # the checkpoint() path tries once more, no raise
    assert len(writes) == 2 and pc.info()["spill"]["spill_failures"] == 2 and len(logs) == 1
    assert not any(s.spilled for s in pc._slots) and len(pc._slots) == 3

    monkeypatch.setattr(P.mx, "save_safetensors", real_save)   # the disk has room again
    now[0] += 61
    assert pc.acquire(c + [7])[2] == 39
    assert [s.spilled for s in pc._slots] == [False, True, True]
    assert pc.info()["spill"]["spills"] == 2 and _spill_files(tmp_path) != []

def test_spill_recreates_its_directory_if_something_deleted_it(tmp_path):
    pc = _spilling(tmp_path)
    p1 = list(range(100, 140))
    _serve_arr(pc, p1, 1)
    _serve_arr(pc, list(range(200, 240)), 2)     # spills p1
    d = pc.info()["spill"]["dir"]
    shutil.rmtree(d)                             # a cache cleaner, say
    assert _serve_arr(pc, p1 + [5], 1)[0] == 0   # p1's file went with it: a miss, no raise
    assert pc.info()["spill"]["reload_failures"] == 1
    assert os.path.isdir(d) and _mode(d) == 0o700 and os.path.exists(os.path.join(d, ".lock"))
    assert pc._slots[1].spilled and pc.info()["spill"]["spill_failures"] == 0


def test_a_failed_or_mismatched_reload_is_a_miss(tmp_path):
    logs = []
    pc = _spilling(tmp_path, slots=5, log=logs.append)
    convs = [list(range(k * 100, k * 100 + 40)) for k in (1, 2, 3, 4, 5)]
    for k, conv in enumerate(convs, 1):
        _serve_arr(pc, conv, k)                  # the newest in RAM, the other four spilled

    def path(conv):
        sid = next(s.sid for s in pc._slots if s.tokens == conv[:39])
        return pc._checkpoint_spill_path(sid)

    os.remove(path(convs[0]))                                    # missing
    with open(path(convs[1]), "r+b") as f:                       # corrupt
        f.write(b"\xff" * 64)
    shutil.copyfile(path(convs[3]), path(convs[2]))              # another slot's file
    for conv in convs[:3]:
        assert pc.acquire(conv + [5])[2] == 0
    pc.spill_ident = {**pc.spill_ident, "model": "another/model"}   # not this model's state
    assert pc.acquire(convs[3] + [5])[2] == 0
    assert [s.tokens for s in pc._slots] == [convs[4][:39]]
    assert pc.info()["spill"]["reload_failures"] == 4 and pc.info()["spill"]["reloads"] == 0
    assert _spill_files(tmp_path) == []          # unusable files are removed
    assert logs and all("SSD reload failed" in m for m in logs)
    assert any("ident differs" in m for m in logs) or any("sid differs" in m for m in logs)


def test_two_caches_sharing_a_spill_dir_keep_to_their_own_files(tmp_path):
    """Bug: file names were only the slot id, which restarts at 0 in every process, so a
    second server with the same --prefix-cache-dir overwrote the first one's files and the
    first then reloaded the other's state for its own prompt; and reset() deleted every spill
    file in the directory."""
    A, B = _spilling(tmp_path), _spilling(tmp_path)
    pa, pa2 = list(range(10, 50)), list(range(500, 540))
    pb, pb2 = list(range(900, 940)), list(range(1500, 1540))
    _serve_arr(A, pa, 1)
    _serve_arr(A, pa2, 2)                        # A spills pa as its slot 0
    _serve_arr(B, pb, 3)
    _serve_arr(B, pb2, 4)                        # B spills pb as its slot 0 too
    da, db = A.info()["spill"]["dir"], B.info()["spill"]["dir"]
    assert da != db and os.path.dirname(da) == os.path.dirname(db) == str(tmp_path / "spill")
    assert sorted(os.listdir(da)) == sorted(os.listdir(db)) == [".lock",
                                                                "checkpoint_cache_0.safetensors"]
    B.reset()
    assert os.listdir(db) == [".lock"] and len(os.listdir(da)) == 2
    cache, _, reuse = A.acquire(pa + [7])
    assert reuse == 39 and _state_of(cache) == 1039          # A's own state, not B's
    B.release()
    assert not os.path.exists(db) and os.path.isdir(da)


def test_stale_spill_dirs_of_exited_processes_are_removed_at_startup(tmp_path):
    root = tmp_path / "spill"
    live = _spilling(tmp_path)                   # holds its directory's lock
    d_live = live.info()["spill"]["dir"]
    assert sorted(os.listdir(d_live)) == [".lock"]           # created already locked
    dead_pid = int(subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"],
                                  capture_output=True, text=True, check=True).stdout)
    unlocked = root / f"pc-{os.getpid()}-aaaa"   # a lock nobody holds (e.g. a reused pid)
    unlocked.mkdir()
    (unlocked / ".lock").touch()
    (unlocked / "checkpoint_cache_0.safetensors").write_bytes(b"x")
    (unlocked / "checkpoint_cache_1.safetensors.tmp99").write_bytes(b"x")   # crashed write
    no_lock_dead = root / f"pc-{dead_pid}-bbbb"  # died before taking its lock
    no_lock_dead.mkdir()
    half_made = root / f".pc-{dead_pid}-cccc.new"
    (half_made).mkdir()
    (half_made / ".lock.new").touch()
    overflow = root / "pc-9999999999-ef"         # no such pid can exist
    overflow.mkdir()
    legacy = [root / "checkpoint_cache_0.safetensors",          # an older version's files
              root / "target_cache_3.safetensors.tmp12"]
    for p in legacy:
        p.write_bytes(b"x")
    keep = [root / f"pc-{os.getpid()}-dddd",     # a live process mid-creation (no lock yet)
            root / f"pc-{dead_pid}-eeee",        # a user's folder that matches the pattern
            root / "pc-99999999999999999999-ab", root / "pc-other",
            root / "notes.txt", root / "checkpoint_cache_x.safetensors"]
    keep[0].mkdir()
    keep[1].mkdir()
    (keep[1] / "notes.txt").write_text("mine")
    keep[2].mkdir()
    keep[3].mkdir()
    keep[4].write_text("x")
    keep[5].write_text("x")
    logs = []
    fresh = _spilling(tmp_path, log=logs.append)
    left = {p.name for p in root.iterdir()}
    assert left == {*(p.name for p in keep), os.path.basename(d_live),
                    os.path.basename(fresh.info()["spill"]["dir"])}
    assert (keep[1] / "notes.txt").read_text() == "mine"
    assert any("removed 6 spill dir(s)/file(s)" in m for m in logs)


def test_a_live_process_keeps_its_spill_dir_and_a_killed_one_loses_it(tmp_path):
    """The lock that marks a directory live is held by another process, not just another
    object in this one, and the kernel drops it when that process is killed."""
    import mlx_dspark.prefix_cache as P

    src = os.path.dirname(os.path.dirname(P.__file__))
    code = ("import sys\nfrom mlx_dspark.prefix_cache import PrefixCache\n"
            "pc = PrefixCache(list, None, checkpoint=True, l2_dir=sys.argv[1], max_ram_bytes=1)\n"
            "print(pc.info()['spill']['dir'], flush=True)\nsys.stdin.read()\n")
    child = subprocess.Popen([sys.executable, "-c", code, str(tmp_path / "spill")],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                             env={**os.environ, "PYTHONPATH": src})
    try:
        d_child = child.stdout.readline().strip()
        assert os.path.isdir(d_child)
        _spilling(tmp_path)                      # sweeps: the child's directory is in use
        assert os.path.isdir(d_child)
        child.kill()
        child.wait(timeout=30)
        _spilling(tmp_path)                      # its lock died with it
        assert not os.path.exists(d_child)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=30)
        child.stdin.close()
        child.stdout.close()


def test_a_failed_reload_falls_back_to_another_slot(tmp_path):
    pc = _spilling(tmp_path)
    p = list(range(100, 140))
    _serve_arr(pc, p, 1)                                  # Y: boundary 39
    _serve_arr(pc, p[:20] + list(range(500, 520)), 2, marks=(16,))   # X: rung 16; Y spills
    assert [s.spilled for s in pc._slots] == [False, True]
    os.remove(pc._checkpoint_spill_path(pc._slots[1].sid))
    cache, _, reuse = pc.acquire(p + [5])                 # Y's reload fails: X's rung serves
    assert reuse == 16 and _state_of(cache) == 2016
    assert pc.info()["spill"]["reload_failures"] == 1 and len(pc._slots) == 1


def test_a_log_that_raises_cannot_fail_a_request(tmp_path):
    def broken_log(msg):
        raise BrokenPipeError("stderr closed")

    pc = _spilling(tmp_path, log=broken_log)
    p = list(range(100, 140))
    _serve_arr(pc, p, 1)
    _serve_arr(pc, list(range(200, 240)), 2)
    os.remove(pc._checkpoint_spill_path(pc._slots[1].sid))
    assert pc.acquire(p + [5])[2] == 0 and pc.info()["spill"]["reload_failures"] == 1

def test_a_bad_spill_dir_disables_l2_instead_of_failing(tmp_path):
    (tmp_path / "file").write_text("x")
    logs = []
    pc = PrefixCache(_mk_arr, None, checkpoint=True, l2_dir=str(tmp_path / "file" / "spill"),
                     max_ram_bytes=1, log=logs.append)
    assert pc.l2_dir is None and pc.info()["l2"] is False and "spill" not in pc.info()
    assert logs and "SSD spill disabled" in logs[0]
    _serve_arr(pc, list(range(100, 140)), 1)
    _serve_arr(pc, list(range(200, 240)), 2)
    assert [s.spilled for s in pc._slots] == [False, False]


def test_a_spilled_slot_folded_by_checkpoint_keeps_its_state(tmp_path):
    """A prompt that extends a spilled slot's boundary folds that slot into a rung like any
    other: read back, its state carried over exactly, its file removed."""
    pc = _spilling(tmp_path)
    p = list(range(100, 160))
    _serve_arr(pc, p[:41], 2)                    # B: boundary 40
    _serve_arr(pc, p[:21], 1)                    # A: boundary 20; B is longer, so not folded
    assert [len(s.tokens) for s in pc._slots] == [20, 40] and pc._slots[1].spilled
    reuse, got = _serve_arr(pc, p[:51], 3)       # hits B (reloaded; A spills), folds both
    assert reuse == 40 and got == 2040
    slot = pc._slots[0]
    assert len(pc._slots) == 1 and sorted(slot.rungs) == [20, 40] and slot.last_fold == 40
    assert pc.info()["spill"]["reloads"] == 2 and _spill_files(tmp_path) == []
    cache, _, reuse = pc.acquire(p[:30] + [999] * 10)
    assert reuse == 20 and cache[0].offset == 20 and _state_of(cache) == 1020   # A's state


def test_sheds_while_slots_are_spilled(tmp_path):
    """WARN leaves spilled slots alone (their rungs are on SSD, not in RAM). CRITICAL drops
    the slots in RAM and keeps the spilled ones: they hold no RAM, and a later request
    reloads one instead of re-prefilling. The last fold survives the round trip."""
    pc = _spilling(tmp_path)
    a = list(range(100, 140))
    _serve_arr(pc, a, 1, marks=(8, 16, 24))
    a2 = a[:-1] + list(range(600, 620)) + _GEN
    assert _serve_arr(pc, a2, 1, marks=(48,))[0] == 39          # folds a: last_fold 39
    _serve_arr(pc, list(range(300, 340)), 3)
    _serve_arr(pc, list(range(500, 540)), 5)
    assert [s.spilled for s in pc._slots] == [False, True, True]
    assert pc._slots[2].rung_positions == [8, 16, 24, 39, 48]
    out = pc.shed("warn")
    assert out["rungs_dropped"] == 0 and pc._slots[2].rung_positions == [8, 16, 24, 39, 48]
    out = pc.shed("critical")
    assert out["slots_dropped"] == 1 and out["action"].startswith("emptied")
    assert "2 SSD-spilled slot(s) kept" in out["action"]
    assert [s.spilled for s in pc._slots] == [True, True] and len(_spill_files(tmp_path)) == 2
    cache, _, reuse = pc.acquire(a2[:50] + [999] * 5)           # reloads a2, restores rung 48
    assert reuse == 48 and _state_of(cache) == 1048
    slot = pc._slots[0]
    assert slot.tokens == a2[:60] and slot.last_fold == 39
    pc.shed("warn")
    assert slot.rung_positions == [8, 16, 39]


def _arrays(tree, out=None):
    out = [] if out is None else out
    if isinstance(tree, mx.array):
        out.append(tree)
    elif isinstance(tree, (list, tuple)):
        for x in tree:
            _arrays(x, out)
    return out


def _same_tree(a, b) -> bool:
    """Bit-exact equality of nested state trees: structure, dtypes, shapes, bytes, scalars."""
    if isinstance(a, mx.array):
        return (isinstance(b, mx.array) and a.dtype == b.dtype and a.shape == b.shape
                and (a.size == 0 or mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item()))
    if isinstance(a, (list, tuple)):
        return (type(a) is type(b) and len(a) == len(b)
                and all(_same_tree(x, y) for x, y in zip(a, b)))
    return a == b


def test_spill_round_trips_real_mlx_lm_caches_bit_exact(tmp_path):
    """Ornith's cache stack: 8-bit QuantizedKVCache attention, ArraysCache recurrent layers,
    and a plain KVCache. Snapshot and rungs come back bit for bit, Python values and
    tuple/list structure included, and restores from them land at the right offsets."""
    from mlx_lm.models.cache import ArraysCache, KVCache, QuantizedKVCache

    def mk():
        return [QuantizedKVCache(group_size=64, bits=8), ArraysCache(size=2), KVCache()]

    def feed(cache, n):
        q, a, kv = cache
        k = mx.random.normal((1, 2, n, 64)).astype(mx.bfloat16)
        q.update_and_fetch(k, k)
        kv.update_and_fetch(k, k)
        a[0] = mx.random.normal((1, 3, 32)).astype(mx.bfloat16)
        a[1] = mx.random.normal((1, 2, 16, 16)).astype(mx.float32)
        mx.eval(_arrays([c.state for c in cache]))

    mx.random.seed(0)
    pc = _spilling(tmp_path, make_cache=mk)
    p1 = list(range(100, 200))
    c1, _, _ = pc.acquire(p1)
    feed(c1, 40)
    pc.rung(c1, 40)
    feed(c1, 30)
    pc.checkpoint(c1, None, 70, p1)
    s1 = pc._slots[0]
    ref_snap, ref_rungs = s1.snapshot[0], dict(s1.rungs)
    keys = c1[2].keys[..., :70, :]          # KVCache.state is the whole step buffer + offset
    p2 = list(range(300, 400))
    c2, _, _ = pc.acquire(p2)
    feed(c2, 70)
    pc.checkpoint(c2, None, 70, p2)
    assert s1.spilled and s1.snapshot is None
    assert pc._load_checkpoint_spill(s1)
    assert _same_tree(ref_snap, s1.snapshot[0])
    assert set(ref_rungs) == set(s1.rungs) == {40} and _same_tree(ref_rungs[40], s1.rungs[40])
    restored, _, reuse = pc.acquire(p1)                        # the boundary
    assert reuse == 70 and [restored[0].offset, restored[2].offset] == [70, 70]
    assert _same_tree(restored[0].state, ref_snap[0][0])
    assert mx.array_equal(restored[2].keys[..., :70, :], keys).item()
    restored, _, reuse = pc.acquire(p1[:50] + [7] * 30)        # the rung
    assert reuse == 40 and [restored[0].offset, restored[2].offset] == [40, 40]
    assert _same_tree(restored[1].state, ref_rungs[40][0][1])
    assert mx.array_equal(restored[2].keys[..., :40, :], keys[..., :40, :]).item()


def test_trim_slot_spill_round_trip_and_failed_reload(tmp_path):
    """Trim mode (dense targets) spills through mlx-lm's save_prompt_cache: same manifest
    check, same miss on a missing file."""
    from mlx_lm.models.cache import KVCache

    def mk():
        return [KVCache(), KVCache()]

    pc = _spilling(tmp_path, make_cache=mk, make_ctx=_mk_ctx, checkpoint=False)
    keys = {}

    def run(conv):
        cache, ctx, reuse = pc.acquire(conv)
        k = mx.random.normal((1, 2, len(conv) + 1 - reuse, 64))   # prompt + 1 generated
        for c in cache:
            c.update_and_fetch(k, k)
        ctx[0].k, ctx[0].v = mx.full((3,), conv[0]), mx.full((3,), 1)
        pc.store(cache, ctx, conv, [7, 8])
        keys[conv[0]] = cache[0].keys[..., :41, :]

    convs = [list(range(k * 100, k * 100 + 40)) for k in (1, 2, 3)]
    for conv in convs:
        run(conv)
    assert [s.spilled for s in pc._slots] == [False, True, True]
    d = pc.info()["spill"]["dir"]
    names = sorted(f for f in os.listdir(d) if f != ".lock")
    assert names == ["ctx_cache_0.safetensors", "ctx_cache_1.safetensors",
                     "target_cache_0.safetensors", "target_cache_1.safetensors"]
    assert {_mode(os.path.join(d, f)) for f in names} == {0o600}
    cache, ctx, reuse = pc.acquire(convs[0] + [7, 50, 51])
    assert reuse == 41 and cache[0].offset == 41
    assert mx.array_equal(cache[0].keys[..., :41, :], keys[100]).item()
    assert ctx[0].k.tolist() == [100] * 3 and ctx[0].trimmed_to == 41
    os.remove(os.path.join(d, "target_cache_1.safetensors"))
    assert pc.acquire(convs[1] + [7, 50])[2] == 0
    st = pc.info()["spill"]
    assert st["reloads"] == 1 and st["reload_failures"] == 1
    assert sorted(f for f in os.listdir(d) if f != ".lock") == []


def test_exact_kv_zero_copy_and_rung_trim_mutation_isolation():
    """Exact-trimmed ``KVCache`` snapshots restore zero-copy without mutating the snapshot
    on subsequent appends, including after trimming back to an interior rung."""
    from mlx_lm.models.cache import ArraysCache, KVCache

    def mk():
        return [KVCache(), ArraysCache(size=2)]

    pc = PrefixCache(mk, min_reuse=4, checkpoint=True)
    prompt = list(range(100))
    c, _, _ = pc.acquire(prompt)
    k = mx.arange(40 * 8, dtype=mx.bfloat16).reshape(1, 2, 40, 4)
    c[0].update_and_fetch(k, k)
    c[1][0] = mx.zeros((1, 2, 8), dtype=mx.bfloat16)
    c[1][1] = mx.zeros((1, 2, 4, 4), dtype=mx.float32)
    mx.eval(_arrays([x.state for x in c]))
    pc.rung(c, 40)
    k2 = mx.arange(30 * 8, dtype=mx.bfloat16).reshape(1, 2, 30, 4) + 500
    c[0].update_and_fetch(k2, k2)
    mx.eval(_arrays([x.state for x in c]))
    pc.checkpoint(c, None, 70, prompt)

    slot = pc._slots[0]
    (snap_k, _, snap_off), _ = slot.snapshot[0][0]
    assert snap_off == 70 and int(snap_k.shape[2]) == 70
    saved_copy = mx.array(snap_k)
    mx.eval(saved_copy)

    # Full restore is zero-copy and appending does not touch snap_k.
    r_full, _, reuse_full = pc.acquire(prompt[:70] + [999])
    assert reuse_full == 70 and r_full[0].keys is snap_k
    r_full[0].update_and_fetch(mx.full((1, 2, 1, 4), 777, dtype=mx.bfloat16),
                               mx.full((1, 2, 1, 4), 777, dtype=mx.bfloat16))
    mx.eval(r_full[0].keys)
    assert mx.array_equal(snap_k, saved_copy).item()

    # Rung restore trims exact length so appending does not overwrite snap_k[40:].
    r_rung, _, reuse_rung = pc.acquire(prompt[:50] + [888] * 10)
    assert reuse_rung == 40 and int(r_rung[0].keys.shape[2]) == 40
    r_rung[0].update_and_fetch(mx.full((1, 2, 1, 4), 999, dtype=mx.bfloat16),
                               mx.full((1, 2, 1, 4), 999, dtype=mx.bfloat16))
    mx.eval(r_rung[0].keys)
    assert mx.array_equal(snap_k, saved_copy).item()


def test_borrow_kv_commit_and_abort():
    """``borrow_kv=True`` borrows live ``KVCache`` layers during decode (0 copy at prefill
    end), hides the borrowed slot from ``acquire()``, commits cleanly (handling both <=512
    and >512 decode tails), and drops cleanly on abort."""
    from mlx_lm.models.cache import ArraysCache, KVCache

    def mk():
        return [KVCache(), ArraysCache(size=1)]

    pc = PrefixCache(mk, min_reuse=4, checkpoint=True)
    p1 = list(range(50))
    c1, _, _ = pc.acquire(p1)
    k_p = mx.ones((1, 2, 40, 4), dtype=mx.bfloat16)
    c1[0].update_and_fetch(k_p, k_p)
    c1[1][0] = mx.zeros((1, 2, 4), dtype=mx.bfloat16)
    mx.eval(_arrays([x.state for x in c1]))
    pc.checkpoint(c1, None, 40, p1, borrow_kv=True)
    assert pc._slots[0].borrowed is not None
    assert pc.acquire(p1 + [100])[2] == 0          # hidden while borrowed

    # Simulate decode writing 10 more tokens (tail <= 512).
    c1[0].update_and_fetch(mx.full((1, 2, 10, 4), 2, dtype=mx.bfloat16),
                           mx.full((1, 2, 10, 4), 2, dtype=mx.bfloat16))
    mx.eval(c1[0].keys)
    assert pc.commit_borrowed(c1) is True
    assert pc._slots[0].borrowed is None
    assert c1[0].keys is None and c1[0].offset == 0
    assert int(pc._slots[0].snapshot[0][0][0][0].shape[2]) == 40
    assert pc.acquire(p1[:40] + [200])[2] == 40

    # Long decode tail (> 512) triggers contiguous copy so oversized buffer frees.
    p2 = list(range(1000, 1050))
    c2, _, _ = pc.acquire(p2)
    c2[0].update_and_fetch(mx.ones((1, 2, 40, 4), dtype=mx.bfloat16),
                           mx.ones((1, 2, 40, 4), dtype=mx.bfloat16))
    c2[1][0] = mx.zeros((1, 2, 4), dtype=mx.bfloat16)
    mx.eval(_arrays([x.state for x in c2]))
    pc.checkpoint(c2, None, 40, p2, borrow_kv=True)
    c2[0].update_and_fetch(mx.full((1, 2, 600, 4), 3, dtype=mx.bfloat16),
                           mx.full((1, 2, 600, 4), 3, dtype=mx.bfloat16))
    mx.eval(c2[0].keys)
    assert pc.commit_borrowed(c2) is True
    assert int(pc._slots[0].snapshot[0][0][0][0].shape[2]) == 40

    # Abort drops the borrowed slot cleanly.
    p3 = list(range(2000, 2050))
    c3, _, _ = pc.acquire(p3)
    c3[0].update_and_fetch(mx.ones((1, 2, 40, 4), dtype=mx.bfloat16),
                           mx.ones((1, 2, 40, 4), dtype=mx.bfloat16))
    c3[1][0] = mx.zeros((1, 2, 4), dtype=mx.bfloat16)
    mx.eval(_arrays([x.state for x in c3]))
    pc.checkpoint(c3, None, 40, p3, borrow_kv=True)
    pc.abort_borrowed(c3)
    assert all(s.tokens != p3[:40] for s in pc._slots)


def test_protected_rungs_survive_cap_and_warn_shed():
    """Protected rungs (system boundary + anchor) survive both ``_cap_rungs`` and WARN sheds."""
    from mlx_lm.models.cache import ArraysCache, KVCache

    def mk():
        return [KVCache(), ArraysCache(size=1)]

    pc = PrefixCache(mk, min_reuse=4, checkpoint=True, max_rungs=3, warn_keep_rungs=1)
    prompt = list(range(200))
    c, _, _ = pc.acquire(prompt)
    c[1][0] = mx.zeros((1, 2, 4), dtype=mx.bfloat16)
    for pos in (10, 20, 40, 60, 80, 100):
        k = mx.ones((1, 2, pos - c[0].offset, 4), dtype=mx.bfloat16)
        c[0].update_and_fetch(k, k)
        mx.eval(_arrays([x.state for x in c]))
        pc.rung(c, pos, protected=(pos in (60, 100)))
    k = mx.ones((1, 2, 140 - c[0].offset, 4), dtype=mx.bfloat16)
    c[0].update_and_fetch(k, k)
    mx.eval(_arrays([x.state for x in c]))
    pc.checkpoint(c, None, 140, prompt)
    assert {60, 100}.issubset(set(pc._slots[0].rung_positions))
    assert len(pc._slots[0].rung_positions) == 3

    pc.shed("warn")
    assert {60, 100}.issubset(set(pc._slots[0].rung_positions))


def test_persistent_prefix_cache_across_restart_and_invariants(tmp_path):
    """Persistent static prefixes survive across ``PrefixCache`` instances, reloads, folds,
    ``reset()``, and ``CRITICAL`` sheds; reject ``ident`` mismatch; and enforce LRU cap."""
    from mlx_lm.models.cache import ArraysCache, KVCache

    def mk():
        return [KVCache(), ArraysCache(size=1)]

    pdir = str(tmp_path / "persist")
    pc1 = PrefixCache(
        mk, min_reuse=4, checkpoint=True, slots=2,
        persist_dir=pdir, max_persist_slots=2, min_persist_tokens=16,
        spill_ident={"model": "test/m1", "mode": "dflash"},
    )
    sys_p = list(range(100, 140))
    c1, _, _ = pc1.acquire(sys_p)
    k = mx.arange(32 * 8, dtype=mx.bfloat16).reshape(1, 2, 32, 4)
    c1[0].update_and_fetch(k, k)
    c1[1][0] = mx.full((1, 2, 4), 5, dtype=mx.bfloat16)
    mx.eval(_arrays([x.state for x in c1]))
    assert pc1.can_persist(32, sys_p)
    assert pc1.persist_prefix(c1, None, 32, sys_p)
    assert not pc1.can_persist(32, sys_p)
    key = pc1._persist_key(sys_p[:32])
    mpath = os.path.join(pdir, f"persist_{key}.meta.json")
    spath = os.path.join(pdir, f"persist_{key}.safetensors")
    assert _mode(mpath) == 0o600 and _mode(spath) == 0o600

    # Brand-new PrefixCache instance loads the saved prefix with 0 RAM until matched.
    pc2 = PrefixCache(
        mk, min_reuse=4, checkpoint=True, slots=2,
        persist_dir=pdir, max_persist_slots=2, min_persist_tokens=16,
        spill_ident={"model": "test/m1", "mode": "dflash"},
    )
    assert len(pc2._slots) == 1 and pc2._slots[0].spilled and pc2._slots[0].persistent
    got, _, reuse = pc2.acquire(sys_p[:32] + [999, 1000])
    assert reuse == 32
    assert mx.array_equal(got[0].keys[..., :32, :], k).item()
    assert mx.array_equal(got[1][0], mx.full((1, 2, 4), 5, dtype=mx.bfloat16)).item()
    assert os.path.isfile(mpath) and os.path.isfile(spath)   # NOT deleted on reload!

    # Extending/folding, reset(), and CRITICAL shed must NOT delete persistent files.
    got[0].update_and_fetch(mx.zeros((1, 2, 8, 4), dtype=mx.bfloat16),
                            mx.zeros((1, 2, 8, 4), dtype=mx.bfloat16))
    pc2.checkpoint(got, None, 40, sys_p[:32] + list(range(500, 510)))
    pc2.shed("critical")
    pc2.reset()
    assert os.path.isfile(mpath) and os.path.isfile(spath)

    # Ident mismatch is ignored cleanly.
    pc_wrong = PrefixCache(
        mk, min_reuse=4, checkpoint=True, slots=2,
        persist_dir=pdir, max_persist_slots=2, min_persist_tokens=16,
        spill_ident={"model": "other/m2", "mode": "dflash"},
    )
    assert pc_wrong._slots == []

    # LRU cap (max_persist_slots=2) prunes the oldest entry when a 3rd is persisted.
    import time as _t

    for i in (1, 2):
        _t.sleep(0.02)
        px = list(range(i * 1000, i * 1000 + 32))
        cx, _, _ = pc1.acquire(px)
        cx[0].update_and_fetch(k, k)
        cx[1][0] = mx.zeros((1, 2, 4), dtype=mx.bfloat16)
        mx.eval(_arrays([x.state for x in cx]))
        assert pc1.persist_prefix(cx, None, 32, px)
    metas = [n for n in os.listdir(pdir) if n.endswith(".meta.json")]
    assert len(metas) == 2
    assert not os.path.exists(mpath)


def _tokens_digest(tokens):
    from mlx_dspark.prefix_cache import _tokens_digest as _td

    return _td(tokens)


def test_persistent_prefix_keying_and_byte_cap(tmp_path, monkeypatch):
    """Persistent keys isolate identical token prefixes across model, revisions, drafter,
    quantization, chat template, and format version; ``max_persist_bytes`` strictly caps
    directory bytes (LRU eviction + refusing oversized single entries)."""
    import time as _t

    from mlx_lm.models.cache import ArraysCache, KVCache

    from mlx_dspark import prefix_cache as pc_mod

    def mk():
        return [KVCache(), ArraysCache(size=1)]

    base_ident = {
        "model": "org/m1",
        "target_revision": "hf:rev1",
        "drafter": "org/d1",
        "drafter_revision": "hf:drev1",
        "mode": "dflash",
        "kv_bits": None,
        "target_bits": 0,
        "target_quant": {"bits": 4, "group_size": 64},
        "drafter_quant": {"drafter_bits": 4},
        "chat_template_sha256": "aaa111",
    }
    pdir = str(tmp_path / "persist_keys")
    tokens = list(range(200, 240))
    pc_base = PrefixCache(
        mk, min_reuse=4, checkpoint=True, slots=2,
        persist_dir=pdir, max_persist_slots=16, min_persist_tokens=16,
        persist_ident=base_ident,
    )
    base_key = pc_base._persist_key(tokens[:32])
    k = mx.arange(32 * 8, dtype=mx.bfloat16).reshape(1, 2, 32, 4)
    c, _, _ = pc_base.acquire(tokens)
    c[0].update_and_fetch(k, k)
    c[1][0] = mx.zeros((1, 2, 4), dtype=mx.bfloat16)
    mx.eval(_arrays([x.state for x in c]))
    assert pc_base.persist_prefix(c, None, 32, tokens)

    # Every identity field produces a distinct key and rejects cross-loading.
    mutations = [
        ("model", "org/m2"),
        ("target_revision", "hf:rev2"),
        ("drafter", "org/d2"),
        ("drafter_revision", "hf:drev2"),
        ("kv_bits", 8),
        ("target_bits", 8),
        ("target_quant", {"bits": 8, "group_size": 64}),
        ("drafter_quant", {"drafter_bits": 8}),
        ("chat_template_sha256", "bbb222"),
    ]
    for field, val in mutations:
        alt = {**base_ident, field: val}
        pc_alt = PrefixCache(
            mk, min_reuse=4, checkpoint=True, slots=2,
            persist_dir=pdir, max_persist_slots=16, min_persist_tokens=16,
            persist_ident=alt,
        )
        assert pc_alt._persist_key(tokens[:32]) != base_key, f"{field} did not change key"
        assert pc_alt._slots == [], f"{field} cross-loaded incompatible prefix"

    # Measure one entry's exact on-disk bytes before format bump prunes the old-format entry.
    one_bytes = pc_base._persist_dir_bytes()
    assert one_bytes > 0

    # Format bump changes the key, prevents loading, and prunes older-format files on init.
    monkeypatch.setattr(pc_mod, "_PERSIST_FORMAT", pc_mod._PERSIST_FORMAT + 1)
    pc_fmt = PrefixCache(
        mk, min_reuse=4, checkpoint=True, slots=2,
        persist_dir=pdir, max_persist_slots=16, min_persist_tokens=16,
        persist_ident=base_ident,
    )
    assert pc_fmt._persist_key(tokens[:32]) != base_key
    assert pc_fmt._slots == []
    assert pc_base._persist_dir_bytes() == 0
    monkeypatch.undo()

    # Verify strict byte cap & oversized reject.
    cap_dir = str(tmp_path / "persist_cap")
    pc_small = PrefixCache(
        mk, min_reuse=4, checkpoint=True, slots=2,
        persist_dir=cap_dir, max_persist_slots=10,
        max_persist_bytes=one_bytes - 1, min_persist_tokens=16,
        persist_ident=base_ident,
    )
    assert pc_small.persist_prefix(c, None, 32, tokens) is False
    assert os.listdir(cap_dir) == []

    # Cap holding ~2 entries must evict the oldest when a 3rd is persisted.
    pc_two = PrefixCache(
        mk, min_reuse=4, checkpoint=True, slots=2,
        persist_dir=cap_dir, max_persist_slots=10,
        max_persist_bytes=int(one_bytes * 2.2), min_persist_tokens=16,
        persist_ident=base_ident,
    )
    keys = []
    for i in range(3):
        _t.sleep(0.02)
        px = list(range(500 + i * 100, 540 + i * 100))
        cx, _, _ = pc_two.acquire(px)
        cx[0].update_and_fetch(k, k)
        cx[1][0] = mx.zeros((1, 2, 4), dtype=mx.bfloat16)
        mx.eval(_arrays([x.state for x in cx]))
        assert pc_two.persist_prefix(cx, None, 32, px) is True
        keys.append(pc_two._persist_key(px[:32]))
    assert pc_two._persist_dir_bytes() <= int(one_bytes * 2.2)
    assert not os.path.exists(os.path.join(cap_dir, f"persist_{keys[0]}.meta.json"))
    assert os.path.exists(os.path.join(cap_dir, f"persist_{keys[1]}.meta.json"))
    assert os.path.exists(os.path.join(cap_dir, f"persist_{keys[2]}.meta.json"))
    info = pc_two.info()["persistent"]
    assert info["bytes"] == pc_two._persist_dir_bytes()
    assert info["max_bytes"] == int(one_bytes * 2.2)


def test_persistent_prefix_lru_mtime_on_reload_and_old_format_pruning(tmp_path):
    """Reloading a persistent prefix refreshes its manifest mtime so ``_prune_persist_dir``
    evicts true LRU (not oldest-written FIFO), and old ``_PERSIST_FORMAT`` entries are deleted
    immediately so they cannot consume the byte cap."""
    import json as _json
    import time as _t

    from mlx_lm.models.cache import ArraysCache, KVCache

    from mlx_dspark import prefix_cache as pc_mod

    def mk():
        return [KVCache(), ArraysCache(size=1)]

    ident = {"model": "org/m1", "mode": "dflash", "kv_bits": None}
    pdir = str(tmp_path / "persist_lru")
    k = mx.arange(32 * 8, dtype=mx.bfloat16).reshape(1, 2, 32, 4)

    def _save(pc, seq):
        cx, _, _ = pc.acquire(seq)
        cx[0].update_and_fetch(k, k)
        cx[1][0] = mx.zeros((1, 2, 4), dtype=mx.bfloat16)
        mx.eval(_arrays([x.state for x in cx]))
        assert pc.persist_prefix(cx, None, 32, seq) is True
        return pc._persist_key(seq[:32])

    pc1 = PrefixCache(
        mk, min_reuse=4, checkpoint=True, slots=4,
        persist_dir=pdir, max_persist_slots=2, min_persist_tokens=16,
        persist_ident=ident,
    )
    seq_a = list(range(100, 140))
    seq_b = list(range(200, 240))
    seq_c = list(range(300, 340))
    key_a = _save(pc1, seq_a)
    _t.sleep(0.03)
    key_b = _save(pc1, seq_b)
    mpath_a = os.path.join(pdir, f"persist_{key_a}.meta.json")
    mpath_b = os.path.join(pdir, f"persist_{key_b}.meta.json")
    assert os.path.getmtime(mpath_a) < os.path.getmtime(mpath_b)

    # Fresh instance reloads A -> mtime(A) advances past mtime(B).
    _t.sleep(0.03)
    pc2 = PrefixCache(
        mk, min_reuse=4, checkpoint=True, slots=4,
        persist_dir=pdir, max_persist_slots=2, min_persist_tokens=16,
        persist_ident=ident,
    )
    _, _, reuse = pc2.acquire(seq_a[:32] + [999, 1000])
    assert reuse == 32
    assert os.path.getmtime(mpath_a) > os.path.getmtime(mpath_b)

    # Persisting C must evict B (LRU), keeping A and C.
    _t.sleep(0.03)
    key_c = _save(pc2, seq_c)
    assert os.path.exists(mpath_a)
    assert not os.path.exists(mpath_b)
    assert os.path.exists(os.path.join(pdir, f"persist_{key_c}.meta.json"))

    # Old _PERSIST_FORMAT entry exceeding byte cap is purged on init and frees budget.
    old_dir = str(tmp_path / "persist_old_fmt")
    os.makedirs(old_dir, exist_ok=True)
    old_m = os.path.join(old_dir, "persist_old0000000000000.meta.json")
    old_s = os.path.join(old_dir, "persist_old0000000000000.safetensors")
    with open(old_m, "w", encoding="utf-8") as f:
        _json.dump({"format": pc_mod._PERSIST_FORMAT - 1, "kind": "persistent_checkpoint"}, f)
    with open(old_s, "wb") as f:
        f.write(b"\x00" * 100_000)
    pc3 = PrefixCache(
        mk, min_reuse=4, checkpoint=True, slots=2,
        persist_dir=old_dir, max_persist_slots=4, max_persist_bytes=50_000,
        min_persist_tokens=16, persist_ident=ident,
    )
    assert not os.path.exists(old_m) and not os.path.exists(old_s)
    assert pc3._persist_dir_bytes() == 0
    _save(pc3, seq_a)
    assert pc3._persist_dir_bytes() > 0


def _make_hybrid_slot(pc: PrefixCache, prompt: list[int], rung_pos: int | None = None,
                      *, borrow_kv: bool = False):
    """Populate a deterministic 10k-scale hybrid checkpoint slot (KVCache + ArraysCache)."""
    cache, _, _ = pc.acquire(prompt)
    n = len(prompt)
    # Use small [1, 1, n, 4] KV tensors keyed by token id so trimming bugs show up immediately.
    toks = mx.array(prompt, dtype=mx.float32)
    k = mx.stack([toks, toks + 0.25, toks + 0.5, toks + 0.75], axis=-1).reshape(1, 1, n, 4)
    v = mx.stack([toks * 2.0, toks * 2.0 + 1.0, -toks, toks * 0.5], axis=-1).reshape(1, 1, n, 4)
    if rung_pos is not None:
        cache[0].update_and_fetch(k[:, :, :rung_pos, :], v[:, :, :rung_pos, :])
        cache[1][0] = mx.array([[[float(prompt[rung_pos - 1]), float(rung_pos), 1.0, -1.0]]])
        mx.eval(_arrays([c.state for c in cache]))
        pc.rung(cache, rung_pos, protected=True)
        cache[0].update_and_fetch(k[:, :, rung_pos:, :], v[:, :, rung_pos:, :])
        cache[1][0] = mx.array([[[float(prompt[-1]), float(n), 2.0, -2.0]]])
    else:
        cache[0].update_and_fetch(k, v)
        cache[1][0] = mx.array([[[float(prompt[-1]), float(n), 2.0, -2.0]]])
    mx.eval(_arrays([c.state for c in cache]))
    pc.checkpoint(cache, None, n, prompt, borrow_kv=borrow_kv)
    return k, v


def test_diverged_branch_spills_before_prefill_and_detaches(tmp_path):
    """Branching >8,192 tokens below the index-0 slot while over the RAM budget spills the
    old slot inside acquire() before prefill, detaches strided KV slices, and records timing."""
    from mlx_lm.models.cache import ArraysCache, KVCache

    def mk():
        return [KVCache(), ArraysCache(size=1)]

    pc = PrefixCache(
        mk, min_reuse=16, checkpoint=True, slots=2,
        l2_dir=str(tmp_path / "spill"), max_ram_bytes=1,
    )
    seq_a = list(range(10_000))
    k_ref, _ = _make_hybrid_slot(pc, seq_a, rung_pos=512)
    slot_a = pc._slots[0]
    assert not slot_a.spilled

    # Branch at 512 -> tail is 9,488 > 8,192.
    branch_b = seq_a[:512] + list(range(20_000, 20_064))
    cache, _, reuse = pc.acquire(branch_b)
    assert reuse == 512
    assert slot_a.spilled is True
    assert slot_a.snapshot is None
    assert pc.spill_stats["spills"] == 1
    assert pc.spill_stats["spill_seconds"] >= 0.0
    # Returned slice is detached (exact shape 512) and preserves exact values.
    assert int(cache[0].keys.shape[2]) == 512
    assert int(cache[0].values.shape[2]) == 512
    assert mx.array_equal(cache[0].keys, k_ref[:, :, :512, :]).item()
    assert float(cache[1][0][0, 0, 1].item()) == 512.0


def test_full_miss_spills_oversized_slot_and_skips_small(tmp_path):
    """A full miss (reuse=0) spills an index-0 slot >8,192 tokens when over the RAM budget,
    and leaves a slot with <=8,192 tokens in RAM."""
    from mlx_lm.models.cache import ArraysCache, KVCache

    def mk():
        return [KVCache(), ArraysCache(size=1)]

    pc = PrefixCache(
        mk, min_reuse=16, checkpoint=True, slots=2,
        l2_dir=str(tmp_path / "spill_miss"), max_ram_bytes=1,
    )
    _make_hybrid_slot(pc, list(range(10_000)))
    slot_big = pc._slots[0]
    _, _, reuse = pc.acquire(list(range(50_000, 50_100)))
    assert reuse == 0
    assert slot_big.spilled is True
    assert pc.spill_stats["spills"] == 1

    # Boundary: exactly 8,192 tokens -> tail is 8,192 (NOT > 8,192) -> do NOT spill.
    pc_small = PrefixCache(
        mk, min_reuse=16, checkpoint=True, slots=2,
        l2_dir=str(tmp_path / "spill_miss_small"), max_ram_bytes=1,
    )
    _make_hybrid_slot(pc_small, list(range(8_192)))
    slot_small = pc_small._slots[0]
    _, _, reuse2 = pc_small.acquire(list(range(60_000, 60_100)))
    assert reuse2 == 0
    assert slot_small.spilled is False
    assert pc_small.spill_stats["spills"] == 0


def test_small_branch_does_not_spill(tmp_path):
    """Branching with <=8,192 tokens past the reuse point (including exact 8,192 boundary)
    must NOT trigger a spill."""
    from mlx_lm.models.cache import ArraysCache, KVCache

    def mk():
        return [KVCache(), ArraysCache(size=1)]

    for rung_pos in (2000, 1808):  # tails = 8000, 8192
        pc = PrefixCache(
            mk, min_reuse=16, checkpoint=True, slots=2,
            l2_dir=str(tmp_path / f"spill_sb_{rung_pos}"), max_ram_bytes=1,
        )
        seq_a = list(range(10_000))
        _make_hybrid_slot(pc, seq_a, rung_pos=rung_pos)
        slot_a = pc._slots[0]
        _, _, reuse = pc.acquire(seq_a[:rung_pos] + list(range(30_000, 30_050)))
        assert reuse == rung_pos
        assert slot_a.spilled is False
        assert pc.spill_stats["spills"] == 0


def test_diverged_spill_write_failure_keeps_slot_and_continues(tmp_path, monkeypatch):
    """If spilling an oversized index-0 slot fails on branch or full miss, acquire() still
    returns usable caches and keeps the slot intact in RAM."""
    from mlx_lm.models.cache import ArraysCache, KVCache

    def mk():
        return [KVCache(), ArraysCache(size=1)]

    def _boom(*_a, **_kw):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(mx, "save_safetensors", _boom)

    # Branch failure
    pc_b = PrefixCache(
        mk, min_reuse=16, checkpoint=True, slots=2,
        l2_dir=str(tmp_path / "spill_fail_b"), max_ram_bytes=1,
    )
    seq_a = list(range(10_000))
    k_ref, _ = _make_hybrid_slot(pc_b, seq_a, rung_pos=512)
    slot_a = pc_b._slots[0]
    cache, _, reuse = pc_b.acquire(seq_a[:512] + list(range(40_000, 40_032)))
    assert reuse == 512
    assert slot_a.spilled is False and slot_a.snapshot is not None
    assert pc_b.spill_stats["spill_failures"] == 1
    assert mx.array_equal(cache[0].keys, k_ref[:, :, :512, :]).item()

    # Full-miss failure
    pc_m = PrefixCache(
        mk, min_reuse=16, checkpoint=True, slots=2,
        l2_dir=str(tmp_path / "spill_fail_m"), max_ram_bytes=1,
    )
    _make_hybrid_slot(pc_m, seq_a)
    slot_m = pc_m._slots[0]
    cache_m, _, reuse_m = pc_m.acquire(list(range(70_000, 70_032)))
    assert reuse_m == 0 and len(cache_m) == 2
    assert slot_m.spilled is False and slot_m.snapshot is not None
    assert pc_m.spill_stats["spill_failures"] == 1


def test_return_to_old_chat_after_diverged_spill_matches_greedy(tmp_path):
    """After a branch spills chat A (>8,192 tail) before chat B's prefill, returning to chat A
    reloads it from SSD and produces bit-identical greedy tokens vs fresh uncached prefill."""
    from mlx_lm.models.cache import ArraysCache, KVCache

    from mlx_dspark.generate import greedy_generate

    class _MiniTok:
        eos_token_id = 15
        eos_token_ids = {15}

        def decode(self, ids):
            return " ".join(str(x) for x in ids)

    class _MiniHybridTarget:
        """Tiny deterministic hybrid target mixing a KVCache attention mean and an ArraysCache
        EMA recurrence, so any KV-slice or recurrence-state error flips greedy tokens."""

        vocab = 16
        dim = 4
        # Fixed deterministic projection [vocab, dim] and head [dim, vocab].
        proj = mx.array(
            [[((i * 7 + j * 3) % 11 - 5) / 5.0 for j in range(4)] for i in range(16)],
            dtype=mx.float32,
        )
        head = mx.array(
            [[((i * 5 + j * 11) % 13 - 6) / 6.0 for j in range(16)] for i in range(4)],
            dtype=mx.float32,
        )

        def make_cache(self):
            return [KVCache(), ArraysCache(size=1)]

        def _forward(self, ids_2d, cache):
            x = self.proj[ids_2d]  # [1, L, 4]
            k = x.reshape(1, 1, int(ids_2d.shape[1]), 4)
            v = (x * 0.5 + 0.1).reshape(1, 1, int(ids_2d.shape[1]), 4)
            full_k, full_v = cache[0].update_and_fetch(k, v)
            # Attention-like summary over causal KV prefix using last query.
            scores = mx.sum(k * full_k[:, :, -1:, :], axis=-1)  # [1, 1, L]
            attn_last = mx.mean(full_v, axis=2)  # [1, 1, 4]
            # Recurrence EMA over tokens stored in non-trimmable ArraysCache.
            state = cache[1][0]
            if state is None:
                state = mx.zeros((1, 4), dtype=mx.float32)
            # Vectorized equivalent of h_t = 0.8 * h_{t-1} + 0.2 * x_t over the chunk.
            L = int(ids_2d.shape[1])
            pows = mx.power(0.8, mx.arange(L, 0, -1, dtype=mx.float32))
            rev_pows = mx.power(0.8, mx.arange(L - 1, -1, -1, dtype=mx.float32))
            h_end = state * (0.8 ** L) + 0.2 * mx.sum(x[0] * rev_pows[:, None], axis=0, keepdims=True)
            cache[1][0] = h_end
            del scores, pows
            feat = attn_last[:, 0, :] + h_end  # [1, 4]
            logits = mx.matmul(feat, self.head)[:, None, :]  # [1, 1, 16]
            return logits

        def prefill(self, ids_2d, cache, want_logits=True, **_kw):
            logits = self._forward(ids_2d, cache)
            return (logits if want_logits else None), None

        def plain(self, tok_2d, cache):
            return self._forward(tok_2d, cache)

    target = _MiniHybridTarget()
    tok = _MiniTok()
    pc = PrefixCache(
        target.make_cache, min_reuse=16, checkpoint=True, slots=2,
        l2_dir=str(tmp_path / "spill_greedy"), max_ram_bytes=1,
    )

    chat_a = [(i * 3 + 1) % 14 for i in range(9_000)]
    chat_b = chat_a[:512] + [(i * 5 + 2) % 14 for i in range(64)]
    chat_a_ext = chat_a + [(i * 7 + 3) % 14 for i in range(32)]

    # 1. Prefill chat A (9,000 tokens, rung at 512) and checkpoint.
    ca, _, ra = pc.acquire(chat_a)
    assert ra == 0
    greedy_generate(
        target, tok, "", prompt_ids=chat_a, max_new_tokens=4, cache=ca, reuse_len=ra,
        prefill_marks=[512, 9_000],
        on_prefill=lambda c, x, pos: pc.rung(c, pos, protected=True) if pos == 512 else pc.checkpoint(c, x, pos, chat_a),
    )
    slot_a = pc._slots[0]
    assert len(slot_a.tokens) == 9_000 and not slot_a.spilled

    # 2. Branch chat B (shares 512 tokens, tail 8,488 > 8,192) -> spills chat A in acquire().
    cb, _, rb = pc.acquire(chat_b)
    assert rb == 512
    assert slot_a.spilled is True
    assert pc.spill_stats["spills"] == 1
    greedy_generate(
        target, tok, "", prompt_ids=chat_b, max_new_tokens=4, cache=cb, reuse_len=rb,
        prefill_marks=[len(chat_b)],
        on_prefill=lambda c, x, pos: pc.checkpoint(c, x, pos, chat_b),
    )

    # 3. Return to chat A -> reloads from SSD and generates 16 greedy tokens.
    ca2, _, ra2 = pc.acquire(chat_a_ext)
    assert ra2 == 9_000
    assert pc.spill_stats["reloads"] == 1
    res_cached = greedy_generate(
        target, tok, "", prompt_ids=chat_a_ext, max_new_tokens=16, cache=ca2, reuse_len=ra2,
    )

    # 4. Fresh uncached greedy run must produce identical token IDs.
    res_fresh = greedy_generate(
        target, tok, "", prompt_ids=chat_a_ext, max_new_tokens=16,
    )
    assert res_cached.token_ids == res_fresh.token_ids
    assert pc.spill_stats["reload_seconds"] >= 0.0


def test_persistent_slot_with_rungs_spills_and_reloads_without_keyerror_or_leak(tmp_path):
    """Regression for AUD-002 (F-A01): a persistent slot that acquires rungs and spills to L2
    must reload its rungs cleanly from L2 and remove the L2 spill file (no KeyError/leak)."""
    from mlx_lm.models.cache import ArraysCache, KVCache

    def mk():
        return [KVCache(), ArraysCache(size=1)]

    pdir = str(tmp_path / "persist")
    sdir = str(tmp_path / "spill")
    ident = {"model": "ornith-ai/Ornith-1.5-9B-MLX-4bit", "mode": "dflash"}
    sys_p = list(range(100, 140))

    pc1 = PrefixCache(
        mk, min_reuse=8, checkpoint=True, slots=4,
        persist_dir=pdir, min_persist_tokens=16, spill_ident=ident,
    )
    c1, _, _ = pc1.acquire(sys_p)
    k = mx.arange(32 * 8, dtype=mx.bfloat16).reshape(1, 2, 32, 4)
    c1[0].update_and_fetch(k, k)
    c1[1][0] = mx.full((1, 2, 4), 7, dtype=mx.bfloat16)
    mx.eval(_arrays([x.state for x in c1]))
    assert pc1.persist_prefix(c1, None, 32, sys_p)

    # Fresh cache with BOTH persist_dir and l2_dir + tight max_ram_bytes (Ornith install profile).
    pc2 = PrefixCache(
        mk, min_reuse=8, checkpoint=True, slots=4,
        l2_dir=sdir, max_ram_bytes=1, persist_dir=pdir,
        min_persist_tokens=16, spill_ident=ident,
    )
    got, _, reuse = pc2.acquire(sys_p[:32] + [999, 1000])
    assert reuse == 32
    # Attach an interior rung to the loaded persistent slot at exact boundary.
    pc2.rung(got, 16, protected=True)
    pc2.checkpoint(got, None, 32, sys_p[:32])
    pers_slot = pc2._slots[0]
    assert pers_slot.persistent and 16 in pers_slot.rungs

    # A second conversation pushes the persistent+rungs slot to spill to L2.
    other = list(range(500, 540))
    co, _, _ = pc2.acquire(other)
    co[0].update_and_fetch(k, k)
    co[1][0] = mx.zeros((1, 2, 4), dtype=mx.bfloat16)
    mx.eval(_arrays([x.state for x in co]))
    pc2.checkpoint(co, None, 32, other)
    assert pers_slot.spilled and pers_slot.spill_in_l2
    spill_file = pc2._checkpoint_spill_path(pers_slot.sid)
    assert os.path.isfile(spill_file)

    # Acquire at the rung position (16) -> must reload from L2 cleanly without KeyError or leak!
    got_r, _, reuse_r = pc2.acquire(sys_p[:16] + [777, 778, 779, 780])
    assert reuse_r == 16
    assert int(got_r[0].offset) == 16
    assert not os.path.exists(spill_file)


def test_persistent_slot_survives_critical_shed_and_folded_eviction(tmp_path):
    """Regression for AUD-005 (F-A14): critical shed demotes loaded persistent slots to
    spilled=True instead of dropping them, and folded persistent prefixes reload from
    persist_dir after LRU eviction, critical shed, or reset()."""
    from mlx_lm.models.cache import ArraysCache, KVCache

    def mk():
        return [KVCache(), ArraysCache(size=1)]

    pdir = str(tmp_path / "persist")
    ident = {"model": "ornith-ai/Ornith-1.5-9B-MLX-4bit", "mode": "dflash"}
    sys_p = list(range(100, 140))
    k = mx.arange(32 * 8, dtype=mx.bfloat16).reshape(1, 2, 32, 4)

    pc1 = PrefixCache(
        mk, min_reuse=8, checkpoint=True, slots=2,
        persist_dir=pdir, min_persist_tokens=16, spill_ident=ident,
    )
    c1, _, _ = pc1.acquire(sys_p)
    c1[0].update_and_fetch(k, k)
    c1[1][0] = mx.full((1, 2, 4), 3, dtype=mx.bfloat16)
    mx.eval(_arrays([x.state for x in c1]))
    assert pc1.persist_prefix(c1, None, 32, sys_p)

    # Case 1: loaded persistent slot + critical shed -> demoted to spilled=True, reloads cleanly.
    pc2 = PrefixCache(
        mk, min_reuse=8, checkpoint=True, slots=2,
        persist_dir=pdir, min_persist_tokens=16, spill_ident=ident,
    )
    _, _, r1 = pc2.acquire(sys_p[:32] + [1, 2])
    assert r1 == 32 and not pc2._slots[0].spilled
    shed_out = pc2.shed("critical")
    assert shed_out["prefix_bytes_freed"] > 0
    assert len(pc2._slots) == 1 and pc2._slots[0].spilled and pc2._slots[0].persistent
    _, _, r2 = pc2.acquire(sys_p[:32] + [3, 4])
    assert r2 == 32

    # Case 2: fold persistent slot into a conversation, then evict by LRU & reset() -> still hits!
    got, _, _ = pc2.acquire(sys_p[:32] + [5, 6, 7, 8, 9, 10])
    got[0].update_and_fetch(mx.zeros((1, 2, 6, 4), dtype=mx.bfloat16),
                            mx.zeros((1, 2, 6, 4), dtype=mx.bfloat16))
    pc2.checkpoint(got, None, 38, sys_p[:32] + [5, 6, 7, 8, 9, 10])
    for base in (1000, 2000):
        seq = list(range(base, base + 32))
        cx, _, _ = pc2.acquire(seq)
        cx[0].update_and_fetch(k, k)
        cx[1][0] = mx.zeros((1, 2, 4), dtype=mx.bfloat16)
        mx.eval(_arrays([x.state for x in cx]))
        pc2.checkpoint(cx, None, 32, seq)
    # Folded slot was evicted by LRU; next acquire on sys_p must re-attach & reload from persist_dir.
    _, _, r3 = pc2.acquire(sys_p[:32] + [99, 100])
    assert r3 == 32
    pc2.reset()
    _, _, r4 = pc2.acquire(sys_p[:32] + [101, 102])
    assert r4 == 32


def test_borrowed_kv_ram_bytes_counted_during_decode_and_info_consistent(tmp_path):
    """Regression for AUD-035 (F-A13): borrowed KV bytes must be counted by _slot_ram_bytes
    so _maybe_spill spills older slots immediately during decode, and info() stays consistent."""
    from mlx_lm.models.cache import ArraysCache, KVCache

    def mk():
        return [KVCache(), ArraysCache(size=1)]

    # Each 1024-token [1, 4, 1024, 64] bf16 K+V is 1 MB -> set max_ram_bytes=1.2 MB so 2 slots exceed it.
    pc = PrefixCache(
        mk, min_reuse=8, checkpoint=True, slots=3,
        l2_dir=str(tmp_path / "spill"), max_ram_bytes=1_200_000,
    )
    k = mx.zeros((1, 4, 1024, 64), dtype=mx.bfloat16)
    s1 = list(range(1000, 2024))
    c1, _, _ = pc.acquire(s1)
    c1[0].update_and_fetch(k, k)
    c1[1][0] = mx.zeros((1, 2, 4), dtype=mx.bfloat16)
    mx.eval(_arrays([x.state for x in c1]))
    pc.checkpoint(c1, None, 1024, s1, borrow_kv=False)
    slot1 = pc._slots[0]
    assert not slot1.spilled

    # Second slot borrows KV: _slot_ram_bytes must reflect live KV (~1 MB) so slot1 spills NOW.
    s2 = list(range(3000, 4024))
    c2, _, _ = pc.acquire(s2)
    c2[0].update_and_fetch(k, k)
    c2[1][0] = mx.zeros((1, 2, 4), dtype=mx.bfloat16)
    mx.eval(_arrays([x.state for x in c2]))
    pc.checkpoint(c2, None, 1024, s2, borrow_kv=True)
    slot2 = pc._slots[0]
    assert slot2.borrowed is not None
    assert pc._slot_ram_bytes(slot2) >= 1_000_000
    assert slot1.spilled is True
    info = pc.info()
    assert sum(1 for s in info["slots"] if s["spilled"]) == info["spill"]["spilled_slots"]
    pc.commit_borrowed(c2)


# -- found by tests/test_prefix_cache_stateful.py --------------------------------------------


def _persist_turn(pc, prompt, persist_at=0):
    """One hybrid request (all-zero KV), persisting ``prompt[:persist_at]`` on the way."""
    cache, _, reuse = pc.acquire(prompt)
    at, end = reuse, len(prompt) - 1
    for pos in sorted({p for p in (persist_at, end) if p > reuse}):
        z = mx.zeros((1, 1, pos - at, 4))
        cache[0].update_and_fetch(z, z)
        cache[1][0] = mx.full((1, 1, 4), float(pos))
        if pos == persist_at and pc.can_persist(pos, prompt):
            assert pc.persist_prefix(cache, None, pos, prompt)
        at = pos
    pc.checkpoint(cache, None, end, prompt)
    return reuse


def _persisting(tmp_path, **kw):
    from mlx_lm.models.cache import ArraysCache, KVCache

    return PrefixCache(lambda: [KVCache(), ArraysCache(size=1)], min_reuse=8, checkpoint=True,
                       slots=2, persist_dir=str(tmp_path / "persist"), min_persist_tokens=16,
                       min_slot_tokens=0, log=lambda msg: None, **kw)


def test_a_corrupt_persisted_prefix_is_rewritten_not_retried_forever(tmp_path):
    """A truncated persist file used to stay indexed: every new session failed to load it, paid
    a cold prefill, and never replaced it because the file still existed."""
    system = list(range(100, 140))
    _persist_turn(_persisting(tmp_path), [*system, 1, 2], persist_at=40)
    [path] = (tmp_path / "persist").glob("*.safetensors")
    with open(path, "r+b") as f:
        f.truncate(50)
    pc = _persisting(tmp_path)
    assert pc.acquire([*system, 3, 4])[2] == 0                         # aborted before a rewrite:
    assert not list((tmp_path / "persist").iterdir())                  # the dead files are gone,
    pc = _persisting(tmp_path)                                         # so a restart is clean
    assert not pc._persist_index
    assert _persist_turn(pc, [*system, 3, 4], persist_at=40) == 0      # a miss, and a rewrite
    pc.shed("critical")
    assert _persist_turn(pc, [*system, 5, 6]) == 40


def test_running_out_of_memory_does_not_delete_a_good_persisted_prefix(tmp_path, monkeypatch):
    """MLX raises RuntimeError for a corrupt file and for a failed allocation alike. Only the
    first may cost the file: a restart after the second must still find the prefix."""
    system = list(range(100, 140))
    _persist_turn(_persisting(tmp_path), [*system, 1, 2], persist_at=40)

    def no_memory(*a, **k):
        raise RuntimeError("[metal::malloc] Unable to allocate 490977732 bytes.")

    pc = _persisting(tmp_path)
    with monkeypatch.context() as m:
        m.setattr(mx, "load", no_memory)
        assert pc.acquire([*system, 3, 4])[2] == 0                     # a miss, not an error
    assert len(list((tmp_path / "persist").iterdir())) == 2
    assert _persist_turn(_persisting(tmp_path), [*system, 5, 6]) == 40


@pytest.mark.parametrize("damage,intact", [
    (lambda b: b, True), (lambda b: b[:-1], False), (lambda b: b + b"x", False),
    (lambda b: b[:50], False), (lambda b: b"", False), (lambda b: b"\xff" * len(b), False)])
def test_safetensors_intact(tmp_path, damage, intact):
    from mlx_dspark.prefix_cache import _safetensors_intact

    path = tmp_path / "a.safetensors"
    mx.save_safetensors(str(path), {"a": mx.zeros((8, 8)), "b": mx.zeros((3,), dtype=mx.bfloat16)},
                        metadata={"manifest": "{}"})
    assert _safetensors_intact(str(path))
    path.write_bytes(damage(path.read_bytes()))
    assert _safetensors_intact(str(path)) is intact
    assert not _safetensors_intact(str(tmp_path / "missing.safetensors"))


def test_a_pruned_persistent_slot_does_not_hide_a_shorter_persisted_prefix(tmp_path):
    """max_persist_slots deletes the files under a live disk-backed slot; the request that
    finds out must still get the persisted prefix that is left."""
    system = list(range(100, 140))
    _persist_turn(_persisting(tmp_path, max_persist_slots=1), [*system, 1, 2], persist_at=40)
    pc = _persisting(tmp_path, max_persist_slots=1)                    # re-attaches the 40
    _persist_turn(pc, [*system[:30], *[7] * 9], persist_at=30)         # prunes its files
    pc.shed("critical")
    assert _persist_turn(pc, [*system, 5, 6]) == 30


def test_a_trim_slot_that_lost_only_its_drafter_file_is_a_miss(tmp_path):
    """The target KV alone used to come back as a full hit with an empty drafter context."""
    from mlx_lm.models.cache import KVCache

    from mlx_dspark.model import CtxCache

    pc = PrefixCache(lambda: [KVCache()], lambda: [CtxCache()], min_reuse=4, slots=2,
                     l2_dir=str(tmp_path / "spill"), max_ram_bytes=1, min_slot_tokens=0,
                     log=lambda msg: None)
    for conv in (1, 2):                                                # 2 pushes 1 to SSD
        cache, ctx, _ = pc.acquire([conv] * 20)
        z = mx.zeros((1, 1, 20, 4))
        cache[0].update_and_fetch(z, z)
        ctx[0].append(z, z)
        pc.store(cache, ctx, [conv] * 20, [0])
    [path] = (tmp_path / "spill").rglob("ctx_cache_*.safetensors")
    path.unlink()
    _, _, reuse = pc.acquire([1] * 20 + [5])
    assert reuse == 0 and pc.spill_stats["reload_failures"] == 1
