"""Model-free tests for the prefix-cache manager: LCP reuse, trimming, the min-reuse gate,
bookkeeping (cache holds all-but-last generated token), reuse-eligibility detection, reset."""

from __future__ import annotations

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


def test_checkpoint_slot_spills_to_ssd_and_restores_boundary_and_rung(tmp_path):
    """Inactive hybrid checkpoint slots spill to l2_dir when RAM exceeds max_ram_bytes,
    freeing RAM while keeping boundary + rung restores exact (including QuantizedKVCache
    nested-tuple states and recurrent array states)."""
    import mlx.core as mx

    class _FakeQKV:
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

    class _FakeRecurrent:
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

    def _mk_real_hybrid():
        return [_FakeQKV(), _FakeRecurrent()]

    def _feed_real(cache, n, val):
        cache[0].offset += n
        cache[0].q = mx.full((1, 1, 1, 4), val, dtype=mx.uint32)
        cache[1].arr = mx.full((2, 4), float(val), dtype=mx.float32)
        mx.eval(cache[0].q, cache[1].arr)

    l2 = str(tmp_path / "spill")
    # Tiny 1-byte RAM cap forces every inactive slot (index >= 1) to spill while slot 0 stays hot.
    pc = PrefixCache(_mk_real_hybrid, None, min_reuse=4, checkpoint=True, slots=3,
                     l2_dir=l2, max_ram_bytes=1, min_slot_tokens=0)

    p1 = list(range(100, 140))
    c1, _, _ = pc.acquire(p1)
    _feed_real(c1, 16, 11)
    pc.rung(c1, 16)
    _feed_real(c1, 20, 22)                  # total 36
    pc.checkpoint(c1, None, 36, p1)
    assert pc._slots[0].spilled is False    # active slot stays hot in RAM

    p2 = list(range(200, 240))
    c2, _, _ = pc.acquire(p2)
    _feed_real(c2, 36, 33)
    pc.checkpoint(c2, None, 36, p2)
    assert pc._slots[0].spilled is False    # p2 hot in RAM
    assert pc._slots[1].spilled is True     # p1 spilled to SSD
    assert pc._slots[1].snapshot is None and pc._slots[1].rungs == {}
    assert pc._slots[1].rung_positions == [16]

    # Exact boundary hit reloads p1 from SSD and spills p2 instead.
    restored, _, reuse = pc.acquire(p1 + [999])
    assert reuse == 36
    assert pc._slots[0].tokens == p1[:36] and pc._slots[0].spilled is False
    assert pc._slots[1].tokens == p2[:36] and pc._slots[1].spilled is True
    assert restored[0].offset == 36
    assert mx.array_equal(restored[0].q, c1[0].q).item()
    assert mx.array_equal(restored[1].arr, c1[1].arr).item()

    # Partial rung hit on a spilled slot also reloads cleanly.
    c3, _, _ = pc.acquire(list(range(300, 340)))
    _feed_real(c3, 36, 44)
    pc.checkpoint(c3, None, 36, list(range(300, 340)))
    assert pc._slots[1].tokens == p1[:36] and pc._slots[1].spilled is True
    restored_r, _, reuse_r = pc.acquire(p1[:20] + [888] * 10)
    assert reuse_r == 16
    assert restored_r[0].offset == 16
    assert float(restored_r[1].arr[0, 0].item()) == 11.0

    pc.reset()
    assert list((tmp_path / "spill").glob("*.safetensors")) == []
