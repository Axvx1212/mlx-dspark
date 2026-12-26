"""Property-based state machine for PrefixCache: random interleavings of requests, memory sheds,
SSD spills, disk faults and restarts, checked against a model that knows every token.

The example-based tests in test_prefix_cache.py pin sequences somebody thought of; the bugs that
shipped (AUD-002, AUD-005) needed several features to meet in one particular order. Here the
"target" is a toy whose cache contents spell out the tokens it was fed (KV rows are
``(token, position)``, the recurrent state is a rolling hash), driven through the same calls in
the same order as ``Engine._begin_request`` / ``_generate_impl_inner``. After every step:

  * **exact** - whatever ``acquire`` returns, and whatever a RAM slot or rung holds, is precisely
    what a cold prefill of those tokens would have built;
  * **no lost hits** - with no reset, critical shed or disk fault in between, a prompt extending
    the last checkpoint hits it, one branching at the boundary it folded in hits that, and a
    prefix persisted on disk always hits (also after a shed, an eviction, a reset or a restart);
  * **no leaks, no exceptions** - the spill directory holds only files of slots that need them,
    the slot count and RAM budget hold, and no disk fault raises out of the cache.

Needs ``hypothesis`` (skipped without it). ``MLX_DSPARK_HYPOTHESIS_EXAMPLES=2000`` digs deeper.
"""

from __future__ import annotations

import errno
import glob
import os
import shutil
import tempfile

import numpy as np
import pytest

pytest.importorskip("hypothesis")
pytest.importorskip("mlx_lm")

import mlx.core as mx
from hypothesis import HealthCheck, note, settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    initialize,
    invariant,
    precondition,
    rule,
)
from mlx_lm.models import cache as lm_cache

from mlx_dspark import prefix_cache as pcm
from mlx_dspark.dflash_model import DFlashCtxWindow
from mlx_dspark.model import CtxCache
from mlx_dspark.prefix_cache import PrefixCache

MIN_REUSE = 4
MIN_PERSIST = 6
MAX_PROMPT = 90
CONV_K = 3                      # width of the toy recurrent layer's conv window
DRAFT_WINDOW = 7                # the toy drafter's sliding window
EXAMPLES = int(os.environ.get("MLX_DSPARK_HYPOTHESIS_EXAMPLES", "300"))


class KVCache(lm_cache.KVCache):
    """The real class (its name is what PrefixCache keys on), growing 8 rows at a time so short
    prompts cross reallocation boundaries."""

    step = 8


# -- the toy target: state is a pure, invertible-enough function of the tokens fed ------------


def _rows(toks, start=0):
    """[1, 1, n, 2] rows ``(token, position)`` for ``toks`` beginning at position ``start``."""
    a = np.stack([np.asarray(toks, np.int32), np.arange(start, start + len(toks), dtype=np.int32)],
                 axis=-1)
    return a.reshape(1, 1, len(toks), 2)


def _hash(toks) -> int:
    h = 7
    for t in toks:
        h = (h * 1_000_003 + int(t) + 1) % 2_147_483_647
    return h


def _conv(toks):
    pad = [-1] * CONV_K + [int(t) for t in toks]
    return np.asarray(pad[-CONV_K:], np.int32).reshape(1, CONV_K, 1)


def _np(a):
    return np.array(a)


def _feed(profile, cache, ctx, toks, end):
    """Advance the caches from their current position to ``toks[:end]``."""
    kv = cache[-1]
    start = kv.offset
    if end <= start:
        return
    new = mx.array(_rows(toks[start:end], start))
    kv.update_and_fetch(new, new + 1000)
    if profile["hybrid"]:
        cache[0][0] = mx.array(_conv(toks[:end]))
        cache[0][1] = mx.array([[_hash(toks[:end])]], dtype=mx.int32)
    if profile["ctx"] == "ctx":
        for c in ctx:
            c.append(new, new + 2000)


def _dcache_snap(toks, end):
    """What generate._capture_dcache_snap holds: the drafter's last rows, minus the final
    token, whose projection waits in ``tail_proj``."""
    off = end - 1
    lo = max(0, off - DRAFT_WINDOW)
    r = mx.array(_rows(toks[lo:off], lo)) if off > lo else None
    layer = (r, None if r is None else r + 3000, off, DRAFT_WINDOW)
    return {"end": end, "layers": [layer], "tail_proj": mx.array(_rows(toks[off:end], off))}


def _check_dcache(d, toks, n):
    assert d["end"] == n
    for k, v, off, _ in d["layers"]:
        assert off + (0 if d["tail_proj"] is None else 1) == n
        if k is not None:
            rows = k.shape[2]
            want = _rows(toks[off - rows:off], off - rows)
            assert np.array_equal(_np(k), want), "drafter K rows are another prefix's"
            assert np.array_equal(_np(v), want + 3000), "drafter V rows are another prefix's"
    if d["tail_proj"] is not None:
        assert np.array_equal(_np(d["tail_proj"]), _rows(toks[n - 1:n], n - 1))


def _check_kv(k, v, off, toks, n):
    assert off == n, f"KV offset {off}, token record {n}"
    want = _rows(toks[:n])
    assert np.array_equal(_np(k)[:, :, :n], want), "KV keys are not this prefix's"
    assert np.array_equal(_np(v)[:, :, :n], want + 1000), "KV values are not this prefix's"


def _check_recurrent(state, toks, n):
    conv, h = state[0]
    assert int(h.item()) == _hash(toks[:n]), f"recurrent state is not that of the first {n} tokens"
    assert np.array_equal(_np(conv), _conv(toks[:n])), "conv window is another prefix's"


def _check_live(profile, cache, ctx, toks, n):
    kv = cache[-1]
    _check_kv(kv.keys, kv.values, kv.offset, toks, n)
    if profile["hybrid"]:
        _check_recurrent(cache[0].state, toks, n)
    if profile["ctx"] == "ctx":
        for c in ctx:
            assert c.k.shape[2] == n
            assert np.array_equal(_np(c.k), _rows(toks[:n])), "ctx K rows are another prefix's"
            assert np.array_equal(_np(c.v), _rows(toks[:n]) + 2000)


PROFILES = {
    # Ornith-1.5-9B: hybrid target, DFlash drafter, checkpoint mode
    "ornith": {"hybrid": True, "ctx": "dflash", "checkpoint": True},
    # hybrid target without a drafter
    "hybrid": {"hybrid": True, "ctx": None, "checkpoint": True},
    # dense target with a DSpark drafter: trim mode, store() after every generation
    "dense": {"hybrid": False, "ctx": "ctx", "checkpoint": False},
}


SYSTEM = [2, 0, 1, 1, 0, 2, 2, 1, 0]     # the static prefix every session shares


def _text(style, n):
    """``n`` tokens over a 3-letter alphabet, so unrelated prompts still share prefixes."""
    return [(style * (i + 1)) % 3 for i in range(n)]


EVENT = st.sampled_from(["warn", "critical", "crash", "disk full", "disk freed"])
REQUEST = st.fixed_dictionaries({
    "drop": st.integers(0, 2),                 # tokens of the prompt past the stable boundary
    "rung_every": st.sampled_from([0, 5, 9]),
    "window_rows": st.booleans(),              # DFlash: row window, or drafter-cache snapshot
    "borrow": st.booleans(),
    "replies": st.lists(st.tuples(st.integers(0, 2), st.integers(1, 12)), max_size=2),
    "overshoot": st.integers(0, 3),            # rows a verify round wrote past the record
    "events": st.lists(st.tuples(st.integers(0, 6), EVENT), max_size=1),
})


class PrefixCacheMachine(RuleBasedStateMachine):
    def __init__(self):
        super().__init__()
        self.root = tempfile.mkdtemp(prefix="pc-stateful-")
        self.now = 0.0
        self.disk_full = False
        self.flight = None
        self.history: list[list[int]] = [list(SYSTEM)]     # most recent last
        self._device = mx.default_device()
        mx.set_default_device(mx.cpu)            # tiny arrays: no GPU round trips
        self._tail = pcm._BRANCH_SPILL_MIN_TAIL_TOKENS
        self._save = save = mx.save_safetensors

        def save_safetensors(path, *a, **kw):
            if self.disk_full:
                with open(path, "wb") as f:      # a full disk leaves a partial file behind
                    f.write(b"partial")
                raise OSError(errno.ENOSPC, "No space left on device")
            return save(path, *a, **kw)

        mx.save_safetensors = save_safetensors

    def teardown(self):
        mx.save_safetensors = self._save
        pcm._BRANCH_SPILL_MIN_TAIL_TOKENS = self._tail
        mx.set_default_device(self._device)
        if hasattr(self, "pc") and not getattr(self.pc, "released", False):
            self.pc.release()
        shutil.rmtree(self.root, ignore_errors=True)

    # -- setup -------------------------------------------------------------------------------
    @initialize(profile=st.sampled_from(["ornith", "ornith", "hybrid", "dense"]), slots=st.integers(2, 3),
                budget=st.sampled_from([1, 1, 1, 1500, 0]),
                persist=st.sampled_from([True, True, True, False]),
                max_rungs=st.integers(2, 6), persist_slots=st.integers(1, 3),
                ctx_cap=st.sampled_from([None, 5]), branch_tail=st.sampled_from([6, 8192]))
    def setup(self, profile, slots, budget, persist, max_rungs, persist_slots, ctx_cap,
              branch_tail):
        # 6: diverged spills happen at toy prompt lengths. 8192 (the shipped value): they don't,
        # so a static prefix can sit in RAM while a request misses it.
        pcm._BRANCH_SPILL_MIN_TAIL_TOKENS = branch_tail
        self.p = PROFILES[profile]
        self.kw = {"min_reuse": MIN_REUSE, "checkpoint": self.p["checkpoint"], "slots": slots,
                   "max_rungs": max_rungs, "min_slot_tokens": 0, "max_ram_bytes": budget,
                   "l2_dir": os.path.join(self.root, "l2") if budget else None,
                   "persist_dir": (os.path.join(self.root, "persist")
                                   if persist and self.p["checkpoint"] else None),
                   "min_persist_tokens": MIN_PERSIST, "max_persist_slots": persist_slots,
                   "spill_ident": {"model": "toy"}, "log": lambda msg: None}
        self.ctx_cap = ctx_cap
        self.persisted: set[tuple[int, ...]] = set()   # prefixes known to be on disk
        self.broken: set[tuple[int, ...]] = set()      # ... whose file a fault broke
        self._open()

    def _make_cache(self):
        return ([lm_cache.ArraysCache(size=2)] if self.p["hybrid"] else []) + [KVCache()]

    def _make_ctx(self):
        if self.p["ctx"] == "dflash":
            return [DFlashCtxWindow(self.ctx_cap)]
        return [CtxCache()]

    def _open(self):
        self.pc = PrefixCache(self._make_cache, self._make_ctx if self.p["ctx"] else None,
                              **self.kw)
        self.pc._clock = lambda: self.now
        self.damaged: set[str] = set()           # spill files a fault broke behind its back
        self._forget()

    def _forget(self):
        """Nothing in RAM or L2 is promised any more (persisted prefixes still are)."""
        self.last: list[int] | None = None       # boundary the next extending prompt must hit
        self.fold: tuple[list[int], int] | None = None    # (tokens, folded boundary in them)

    # -- requests -------------------------------------------------------------------------------
    # Whole requests are single rules so that most steps do real work; what can land in the
    # middle of one (a shed between prefill chunks, a full disk, a crash) comes as `events`,
    # each at a drawn step of that request.
    @rule(back=st.integers(0, 2), new=st.integers(1, 14), style=st.integers(0, 2), how=REQUEST)
    def next_turn(self, back, new, style, how):
        """A prompt extending a recent request, reply included: an agent's next turn."""
        self._serve(self.history[-1 - back % len(self.history)] + _text(style, new), **how)

    @rule(base=st.integers(0, 30), cut=st.integers(1, 80), new=st.integers(1, 14),
          style=st.integers(0, 2), how=REQUEST)
    def branch(self, base, cut, new, style, how):
        """A prompt diverging somewhere inside an earlier one: a retry, a side request, a
        compacted history."""
        old = self.history[base % len(self.history)]
        self._serve(old[:1 + cut % len(old)] + _text(style, new), **how)

    @rule(new=st.integers(1, 8), style=st.integers(0, 2), warn=st.booleans(), how=REQUEST)
    def side_request_then_next_turn(self, new, style, warn, how):
        """T3 Code's "suggest next prompt": a one-shot request extends the conversation, then
        the user's real turn branches off right before it (see PrefixCache.shed)."""
        turn = self.history[-1]
        self._serve(turn + _text(style, new), **{**how, "events": []})
        if warn:
            self._disturb("warn")
        self._serve(turn + _text((style + 1) % 3, new), **how)

    @rule(cut=st.integers(0, 3), new=st.integers(0, 20), style=st.integers(0, 2), how=REQUEST)
    def new_session(self, cut, new, style, how):
        """A new conversation on the shared system prompt, on most of it, or just it."""
        self._serve(SYSTEM[:len(SYSTEM) - cut] + _text(style, new), **how)

    @rule(new=st.integers(5, 20), style=st.integers(0, 2), how=REQUEST)
    def unrelated(self, new, style, how):
        """A request that is not on the system prompt at all: a title call, a warm-up ping. It
        pushes the other slots down the LRU without folding any of them."""
        self._serve([1] + _text(style, new), **how)

    @rule(extras=st.lists(st.integers(0, 2), min_size=1, max_size=3), how=REQUEST)
    def just_the_static_prefix(self, extras, how):
        """Checkpoints landing exactly on the static prefix. One with a token to spare loads a
        persistent slot into RAM without folding it; a bare one then hangs this prefill's rungs
        on it (AUD-002 needed both, in that order)."""
        for extra in extras:
            self._serve(SYSTEM + _text(1, extra), **{**how, "drop": extra, "rung_every": 5})

    def _serve(self, prompt, *, drop, rung_every, window_rows, borrow, replies, overshoot,
               events):
        prompt = prompt[:MAX_PROMPT]
        events = list(events)
        self._begin(prompt, drop, rung_every, borrow)
        step = 0
        while self.flight is not None:
            for at, what in list(events):
                if at == step:
                    events.remove((at, what))
                    self._disturb(what)
            if self.flight is None:              # it crashed
                return
            f = self.flight
            if f["marks"]:
                self._prefill_to_next_mark(window_rows)
            elif not f["decoding"]:
                _feed(self.p, f["cache"], f["ctx"], prompt, len(prompt))
                f["decoding"] = True
            elif replies:
                self._decode(_text(*replies[0]))
                replies = replies[1:]
            else:
                self._finish(overshoot)
            step += 1
            self._check_all()

    def _begin(self, prompt, drop, rung_every, borrow):
        """acquire(), then plan the prefill marks the way Engine._begin_request does."""
        floor, why = self._promised(prompt)
        note(f"prompt={prompt} promised={floor} ({why})")
        cache, ctx, reuse = self.pc.acquire(prompt)
        assert reuse == 0 or MIN_REUSE <= reuse < len(prompt)
        assert reuse >= floor, f"lost hit: reused {reuse}, but {why} promised {floor}"
        if reuse:
            _check_live(self.p, cache, ctx, prompt, reuse)
            self._check_window(ctx, prompt, reuse)
        else:
            assert cache[-1].offset == 0 and cache[-1].keys is None
        for toks in self.broken:                # tried and found broken: must be replaceable
            if reuse < len(toks) < len(prompt) and tuple(prompt[:len(toks)]) == toks:
                assert self.pc.can_persist(len(toks), prompt), "a corrupt prefix is never rewritten"
        stable = max(1, len(prompt) - drop)
        system = len(SYSTEM) if prompt[:len(SYSTEM)] == SYSTEM else 0
        marks, protected, persist = set(), set(), set()
        if self.pc.wants_checkpoint():
            anchor = self.pc.take_anchor()
            if rung_every:
                marks.update(range(rung_every, stable, rung_every))
            marks |= {m for m in (anchor, system) if m >= MIN_REUSE}
            marks = {m for m in marks if reuse < m < stable}
            if stable > reuse and stable >= MIN_REUSE:
                marks.add(stable)
            protected = {m for m in (system, anchor) if 0 < m < stable}
            persist = {m for m in (system, anchor) if m >= MIN_PERSIST and m in marks}
        if self.p["ctx"] == "dflash":
            ctx[0].k = None                      # the loop consumes the restored window
            ctx[0]._dcache_snap = None
        self.flight = {"prompt": prompt, "toks": prompt, "cache": cache, "ctx": ctx,
                       "reuse": reuse, "marks": sorted(marks), "stable": stable, "protected": protected,
                       "persist": persist, "borrow": borrow and self.p["hybrid"],
                       "decoding": False}
        self._remember(prompt)

    def _remember(self, toks):
        toks = list(toks[:MAX_PROMPT - 1])
        if toks in self.history:
            self.history.remove(toks)
        self.history.append(toks)                # most recent last

    def _promised(self, prompt):
        """The longest reuse the cache owes this prompt, and which promise it comes from."""
        best = (0, "nothing")
        # A slot whose file broke is only found out when a request picks it, and it can shadow
        # anything as good (a persisted prefix, a checkpoint of the same tokens) for that one
        # request: a cold prefill, never a wrong one. Files the cache itself pruned get no
        # such excuse.
        if any(self._l2_files(s) & self.damaged
               or (s.spilled and not s.spill_in_l2 and tuple(s.tokens) in self.broken)
               for s in self.pc._slots):
            return best

        def offer(n, why):
            nonlocal best
            if MIN_REUSE <= n < len(prompt) and n > best[0]:
                best = (n, why)

        if self.last is not None:
            lcp = pcm._lcp(self.last, prompt)
            if not self.pc.checkpoint_mode:
                offer(min(lcp, len(prompt) - 1), "the stored conversation")
            elif lcp == len(self.last):
                offer(lcp, "the last checkpoint")
        if self.fold is not None:
            toks, b = self.fold
            if pcm._lcp(toks, prompt) >= b:
                offer(b, "the folded boundary")
        for toks in self.persisted:
            if tuple(prompt[:len(toks)]) == toks:
                offer(len(toks), "a persisted prefix")
        return best

    def _check_window(self, ctx, toks, n):
        """The DFlash holder: a restored drafter snapshot, or a row window, for this prefix."""
        if self.p["ctx"] != "dflash":
            return
        snap = getattr(ctx[0], "_dcache_snap", None)
        if snap is not None:
            _check_dcache(snap, toks, n)
        if ctx[0].k is not None:
            assert ctx[0].end == n
            lo = ctx[0].start
            assert np.array_equal(_np(ctx[0].k), _rows(toks[lo:n], lo)[0])

    def _prefill_to_next_mark(self, window_rows):
        """Feed up to the next mark and run the on_prefill hook there, as the loops do."""
        f = self.flight
        pos = f["marks"].pop(0)
        cache, ctx, prompt = f["cache"], f["ctx"], f["prompt"]
        _feed(self.p, cache, ctx, prompt, pos)
        if self.p["ctx"] == "dflash":
            if window_rows:                      # the row-window form (batched / tracked loops)
                ctx[0].set(mx.array(_rows(prompt[:pos])[0]), end=pos)
            else:                                # the drafter-cache snapshot form
                ctx[0].k, ctx[0].v = None, mx.array([pos], dtype=mx.int32)
                ctx[0]._dcache_provider = lambda: _dcache_snap(prompt, pos)
        try:
            self._on_prefill(f, pos)
        finally:
            if self.p["ctx"] == "dflash":
                ctx[0]._dcache_provider = None
                ctx[0].k = None

    def _on_prefill(self, f, pos):
        prompt = f["prompt"]
        if (pos in f["persist"] and self.pc.can_persist(pos, prompt)
                and self.pc.persist_prefix(f["cache"], f["ctx"], pos, prompt)):
            self.persisted.add(tuple(prompt[:pos]))
            self.broken.discard(tuple(prompt[:pos]))
        if pos != f["stable"]:
            self.pc.rung(f["cache"], pos, protected=pos in f["protected"])
            return
        tokens = prompt[:pos]
        prev = self.last
        self.pc.checkpoint(f["cache"], f["ctx"], pos, prompt, borrow_kv=f["borrow"],
                           protected_rungs=f["protected"])
        if prev != tokens:
            # checkpoint() protects the LONGEST boundary it folds in: the last checkpoint,
            # unless this request restored from something deeper
            extends = prev is not None and tokens[:len(prev)] == prev and f["reuse"] <= len(prev)
            self.fold = (tokens, len(prev)) if extends and len(prev) >= MIN_REUSE else None
        self.last = tokens
        self._check_budget()

    def _decode(self, gen):
        """Commit generated tokens into the live caches (they may share buffers with a slot)."""
        f = self.flight
        f["toks"] = f["toks"] + gen
        _feed(self.p, f["cache"], f["ctx"], f["toks"], len(f["toks"]))

    def _finish(self, overshoot):
        """The request completes: commit a borrowed checkpoint, else store() (not for dflash)."""
        f, self.flight = self.flight, None
        cache, ctx, toks = f["cache"], f["ctx"], f["toks"]
        _check_live(self.p, cache, ctx, toks, len(toks))
        committed = self.pc.commit_borrowed(cache)
        if not committed and self.p["ctx"] != "dflash":
            if not self.p["hybrid"]:             # a verify round writes past the record
                extra = toks + [2] * overshoot
                _feed(self.p, cache, ctx, extra, len(extra))
            generated = toks[len(f["prompt"]):] + [0]           # the last one is never fed
            self.pc.store(cache, ctx, f["prompt"], generated)
            if not self.pc.checkpoint_mode:
                self.last = toks if len(toks) >= MIN_REUSE else None
        self._remember(toks)
        self._check_budget()

    # -- the world around it --------------------------------------------------------------------
    @rule(what=st.sampled_from(["warn", "critical", "reset", "disk full", "disk freed",
                                "a minute passes"]))
    def between_requests(self, what):
        self._disturb(what)

    def _disturb(self, what):
        note(f"-- {what}")
        pc = self.pc
        if what == "warn":
            pc.shed("warn")
        elif what == "critical":
            pc.shed("critical")
            assert not any(s.snapshot is not None or s.cache is not None for s in pc._slots)
            self._forget()
        elif what == "crash" and self.flight is not None:
            # the loop raised: Engine drops the borrowed slot and resets the whole cache
            f, self.flight = self.flight, None
            pc.abort_borrowed(f["cache"])
            pc.reset()
            self._forget()
        elif what == "reset":
            pc.reset()
            self._forget()
        elif what in ("disk full", "disk freed"):
            self.disk_full = what == "disk full"
        elif what == "a minute passes":
            self.now += 61.0
        assert len(pc.info()["slots"]) == len(pc._slots)

    @precondition(lambda self: self.pc._spill is not None and self._spill_files())
    @rule(which=st.integers(0, 9), truncate=st.booleans(), come_back=st.booleans(), how=REQUEST)
    def spill_file_is_damaged(self, which, truncate, come_back, how):
        files = sorted(self._spill_files())
        path = os.path.join(self.pc._spill.path, files[which % len(files)])
        if truncate:
            with open(path, "r+b") as f:
                f.truncate(9)
        else:
            os.remove(path)
        name = os.path.basename(path)
        self.damaged.add(name)
        self._forget()
        if come_back:                            # the conversation it belonged to continues
            slot = next(s for s in self.pc._slots if name in self._l2_files(s))
            self._serve(slot.tokens + [1], **how)

    @precondition(lambda self: self.kw["persist_dir"] and self.persisted)
    @rule(which=st.integers(0, 9), truncate=st.booleans())
    def persisted_prefix_is_damaged(self, which, truncate):
        toks = sorted(self.persisted)[which % len(self.persisted)]
        meta, weights = self.pc._persist_paths(self.pc._persist_key(list(toks)))
        if truncate:
            with open(weights, "r+b") as f:
                f.truncate(9)
        else:
            os.remove(meta)
            os.remove(weights)
        self.broken.add(toks)
        self.persisted.discard(toks)
        self._forget()

    @rule(clean=st.booleans())
    def restart(self, clean):
        """A new process on the same directories."""
        if clean:
            self.pc.release()
        self._open()

    # -- invariants -----------------------------------------------------------------------------
    @invariant()
    def _check_all(self):
        """After every rule, and between the steps of a request."""
        if hasattr(self, "pc"):
            self._check_persisted()
            self._check_slots()
            self._check_spill_files()

    def _spill_files(self):
        d = self.pc._spill.path
        return {n for n in os.listdir(d) if n != ".lock"} if os.path.isdir(d) else set()

    def _l2_files(self, slot):
        """The spill files this slot needs on disk right now."""
        if not slot.spill_in_l2:
            return set()
        paths = ([self.pc._checkpoint_spill_path(slot.sid)] if slot.is_checkpoint
                 else self.pc._spill_paths(slot.sid))
        return {os.path.basename(p) for p in paths}

    def _check_budget(self):
        """Right after a checkpoint/commit/store, only the newest slot may exceed the budget."""
        pc = self.pc
        if not pc.max_ram_bytes or pc._spill is None or pc._clock() < pc._spill_paused_until:
            return
        ram = [pc._slot_ram_bytes(s) for s in pc._slots]
        older = [n for n, s in zip(ram[1:], pc._slots[1:]) if s.borrowed is None]
        assert sum(ram) <= pc.max_ram_bytes or not any(older), "over budget with RAM slots left"

    def _check_persisted(self):
        """Pruning to max_persist_slots may drop a prefix; what is left is still promised."""
        if not self.kw["persist_dir"]:
            return
        self.persisted = {t for t in self.persisted
                          if self.pc._persist_files_exist(self.pc._persist_key(list(t)))}
        assert not glob.glob(os.path.join(self.kw["persist_dir"], "*.tmp.*")), "partial file left"
        for key in self.pc._persisted_keys:
            assert key in self.pc._persist_index

    def _check_slots(self):
        pc = self.pc
        assert len(pc._slots) <= pc.max_slots
        assert len({s.sid for s in pc._slots}) == len(pc._slots)
        for s in pc._slots:
            assert s.is_checkpoint or not s.rungs
            if s.spilled:
                assert s.snapshot is None and s.cache is None and not s.rungs
                assert s.spill_in_l2 or s.persistent
                continue
            assert not s.spill_in_l2
            if not s.is_checkpoint:
                _check_live(self.p, s.cache, s.ctx, s.tokens, len(s.tokens))
                continue
            assert s.rung_positions == sorted(s.rungs)
            assert len(s.rungs) <= pc.max_rungs or s.last_fold in s.rungs or s.protected_rungs
            assert s.borrowed is None or (self.flight is not None
                                          and s.borrowed[0] is self.flight["cache"])
            self._check_snapshot(s)

    def _check_snapshot(self, s):
        n = len(s.tokens)
        states, ctx = s.snapshot
        kv_state = states[-1][0]
        if kv_state is pcm._BORROWED_KV:
            live = s.borrowed[0][-1]
            assert live.offset >= n
            kv_state = (live.keys, live.values, n)
        _check_kv(*kv_state, s.tokens, n)
        _check_recurrent(states[0][0], s.tokens, n)
        for r, captured in s.rungs.items():
            assert r < n and [i for i, *_ in captured] == s.nontrim == [0]
            _check_recurrent(captured[0][1], s.tokens, r)
        if s.dcache_snap is not None:
            _check_dcache(s.dcache_snap, s.tokens, n)
        if ctx is not None and ctx[0][0] is not None:
            rows, start = ctx[0][0], int(ctx[0][1][0])
            assert start + rows.shape[1] == n
            assert np.array_equal(_np(rows), _rows(s.tokens[start:], start)[0])

    def _check_spill_files(self):
        if self.pc._spill is None:
            return
        want = set().union(*map(self._l2_files, self.pc._slots))
        have = self._spill_files()
        assert have <= want, f"leaked spill files: {sorted(have - want)}"
        assert want - self.damaged <= have, f"missing spill files: {sorted(want - have)}"


PrefixCacheMachine.TestCase.settings = settings(
    max_examples=EXAMPLES, stateful_step_count=25, deadline=None,
    suppress_health_check=[HealthCheck.too_slow])
test_prefix_cache_state_machine = PrefixCacheMachine.TestCase
