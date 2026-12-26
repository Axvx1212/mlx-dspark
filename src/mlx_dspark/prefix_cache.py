"""Prefix KV caching for the OpenAI server — skip re-prefilling a shared conversation prefix.

A multi-turn request's prompt is (almost) the previous prompt + the assistant's reply + the new
user turn, so the bulk of it was already computed last turn. This keeps the target KV cache (and,
for DSpark, the drafter's context cache) from recent conversations and, on the next request,
reuses the entry with the longest common prefix: trim the caches back to it and prefill only the
new suffix.

Two reuse modes, because "can this cache be rolled back?" and "can this cache be reused?" are
different questions:

  * **trim** (default) — trim the stored caches back to an arbitrary earlier position and
    prefill the rest. Exact for a plain ``KVCache`` (Qwen3). A ``RotatingKVCache`` (Gemma-4's
    sliding-window layers) is linear — identical to a plain cache — until it first wraps at
    ``max_size``; mlx-lm's own ``is_trimmable()`` encodes exactly this.
  * **checkpoint** — snapshot the caches at a **boundary** and reuse them only at exactly
    that length. This needs no rollback at all, so it works for the caches trim mode has to
    refuse: a hybrid target's linear-attention state (recurrent, no trim) and a wrapped
    rotating window. It is exact for the same reason ``Target.rollback`` is: the state after
    k tokens is a function of the first k tokens only, so a snapshot taken there is precisely
    what a cold prefill of that prefix would produce.

    Reuse is all-or-nothing at a snapshot position, so *where* the snapshots sit is the whole
    game. Three kinds of position, all chosen by the server (see ``Engine``):

      - the **stable prompt boundary** — the prompt boundary minus the few trailing
        generation-prompt tokens that do not survive into the next turn's re-rendered
        transcript (Qwen3.6-class templates prefill a ``<think>`` opener that the completed
        turn renders differently; snapshotting at the full boundary made every multi-turn
        request miss by 2–4 tokens). Snapshotting at least one token *below* the prompt
        boundary also makes a byte-identical repeat (regenerate/retry) a hit: the loop
        re-forwards the unstable tail and gets its logits, which a snapshot at the exact
        boundary cannot provide.
      - **rungs** — interior positions (chunk-spaced during prefill, plus the boundaries of
        superseded slots) at which only the *non-trimmable* layer states are kept. The
        trimmable layers (a hybrid's attention KV, the drafter ctx) reuse the slot's full
        snapshot trimmed back to the rung — KV rows are position-local, so that is exact.
        This is what makes reuse *partial* for hybrid/recurrent targets: a request that
        diverges from a cached conversation mid-way (new session on the same system prompt,
        compacted history) reuses the longest rung under the divergence instead of missing
        outright.
      - an **anchor** — when a request misses (or lands on a shallow rung) but shared a long
        prefix with some slot, ``acquire`` remembers that LCP and the server snapshots a rung
        there during this request's prefill, so the *next* request from that fan-out pattern
        hits at the exact divergence point.

Mode is not a user choice: checkpoint is forced on for targets whose caches are not trimmable
at all, and switched on adaptively for a rotating-window target the first time a store is
refused because the window wrapped (so gemma-4 pays the snapshot only once it needs it).
  * **dspark + lookup + baseline modes.** DFlash's drafter keeps its own cache that can't roll
    back, so it isn't reused here.
  * **A small LRU of conversations** (default 2 slots) — so an agent process and a chat window
    hitting the same server don't evict each other every turn. Still not a multi-tenant KV pool.

Losslessness: reuse is lossless to the same standard as the rest of mlx-dspark — the output is a
valid decoding of the target, differing from a cold run only at logit-margin≈0 ties (fp
nondeterminism between chunked and single-pass prefill). An in-flight entry is only re-validated
by ``store()``, so a generation error can never leave a cache desynced from the token record it
claims to represent.

Optional **L2 SSD spill**: when the slots' total RAM exceeds a byte budget, least-recent slots
are serialized to a directory (target KV via mlx-lm's ``save_prompt_cache``, drafter ctx as
safetensors) and dropped from RAM, reloaded on their next reuse. Each ``PrefixCache`` writes
only inside its own subdirectory of ``l2_dir`` (``pc-<pid>-<random>``, mode 0700, files 0600,
held under an ``flock`` for the cache's lifetime), so two servers sharing ``--prefix-cache-dir``
can neither load nor delete each other's files; subdirectories whose owner is gone are removed
at startup. Every file carries a manifest (owner, slot id, token hash, mlx / mlx-lm versions,
plus an optional ``spill_ident`` for the model's identity, which the server doesn't pass yet)
that a reload checks. The SSD tier is best-effort: when a write fails (a full disk, an
unwritable directory) the slot stays in RAM, as it would without L2, and spilling pauses for a
minute; a failed or mismatched reload is a miss. Neither ever raises out of
:meth:`PrefixCache.acquire` / :meth:`PrefixCache.checkpoint`.
"""

from __future__ import annotations

import array
import contextlib
import fcntl
import glob
import hashlib
import json
import os
import re
import secrets
import shutil
import sys
import threading
import time
import weakref

import mlx.core as mx


def _lcp(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _trim_target(cache, to_len: int) -> None:
    for c in cache:
        off = getattr(c, "offset", None)
        if off is None or not hasattr(c, "trim"):
            continue
        n = int(off) - to_len
        if n > 0:
            c.trim(n)


def target_cache_reusable(cache) -> bool:
    """True if every layer cache can, at least while in its linear regime, be rolled back to
    any earlier position: plain ``KVCache`` and ``QuantizedKVCache`` always (both trim by pure
    offset arithmetic); ``RotatingKVCache`` (sliding-window) only counts if it exposes the
    mlx-lm rotation machinery (``max_size``/``is_trimmable``) — its wrap is then caught
    per-entry at store time. Anything else (exotic) is rejected."""
    def ok(c) -> bool:
        name = type(c).__name__
        if not (hasattr(c, "trim") and hasattr(c, "offset")):
            return False
        if name in ("KVCache", "QuantizedKVCache"):
            return True
        if name == "RotatingKVCache":
            return hasattr(c, "max_size") and hasattr(c, "is_trimmable")
        return False

    return all(ok(c) for c in cache)


def _storable(cache) -> bool:
    """A finished generation's cache may only be stored if every layer can still be trimmed
    to an arbitrary earlier position — i.e. no RotatingKVCache has wrapped its window."""
    for c in cache:
        fn = getattr(c, "is_trimmable", None)
        if callable(fn) and not fn():
            return False
    return True


def _layer_trimmable(c) -> bool:
    """Can THIS layer cache be rolled back to an arbitrary earlier position right now?
    mlx-lm's ``is_trimmable()`` where present (ArraysCache/recurrent -> False, wrapped
    RotatingKVCache -> False); otherwise the same structural test ``_trim_target`` uses."""
    fn = getattr(c, "is_trimmable", None)
    if callable(fn):
        return bool(fn())
    return hasattr(c, "trim") and hasattr(c, "offset")


def _cache_ram_bytes(cache) -> int:
    return sum(_tree_bytes(getattr(c, "state", None)) for c in cache)


# -- checkpoint snapshots ---------------------------------------------------------------
#
# A snapshot is (state, meta_state) per layer cache — mlx-lm's own serialization contract,
# the same pair save_prompt_cache/load_prompt_cache round-trips — held as COPIES. The copies
# are load-bearing: a wrapped RotatingKVCache writes its ring in place, so handing out the
# stored arrays would let one request corrupt the snapshot for every later one.
#
# mlx-lm 0.32.0 (ml-explore/mlx-lm#1778) folded meta_state into state — `state` alone now
# round-trips every cache class, scalars included — and removed meta_state. On that version
# meta is None and only state is set back (issue #40: reading c.meta_state crashed every
# checkpoint). Older mlx-lm still splits the scalars out, so they ride in meta.


def _meta(c):
    return getattr(c, "meta_state", None)


def _is_exact_kv_layer(c) -> bool:
    """True for plain ``mlx_lm`` ``KVCache`` layers safe for zero-copy exact-length sharing."""
    return (type(c).__name__ == "KVCache"
            and hasattr(c, "keys") and hasattr(c, "values") and hasattr(c, "offset"))


_BORROWED_KV = object()


def _exact_kv_state(state):
    """Trim spare ``step = 256`` padding from a ``KVCache`` state tuple so it is immutable
    under ``KVCache.update_and_fetch`` (which always reallocates when ``offset + s > len``)."""
    if (isinstance(state, tuple) and len(state) == 3
            and isinstance(state[0], mx.array) and isinstance(state[1], mx.array)
            and isinstance(state[2], int)):
        k, v, off = state
        if off <= 0:
            return (None, None, 0)
        if int(k.shape[2]) > off:
            k = mx.contiguous(k[..., :off, :])
            v = mx.contiguous(v[..., :off, :])
        return (k, v, off)
    return _copy_tree(state)


def _set_state(c, state, meta) -> None:
    if (_is_exact_kv_layer(c) and isinstance(state, tuple) and len(state) == 3
            and isinstance(state[0], mx.array) and isinstance(state[1], mx.array)
            and isinstance(state[2], int)
            and int(state[0].shape[2]) == state[2]
            and int(state[1].shape[2]) == state[2]):
        c.state = state
    else:
        c.state = _copy_tree(state)
    if meta:            # before 0.32 a rotating cache's offset/_idx (and the like) ride here
        c.meta_state = meta


def _copy_tree(v):
    if isinstance(v, mx.array):
        return mx.array(v)
    if isinstance(v, (list, tuple)):
        return type(v)(_copy_tree(x) for x in v)
    return v


def _collect_arrays(v, out: list) -> None:
    if isinstance(v, mx.array):
        out.append(v)
    elif isinstance(v, (list, tuple)):
        for y in v:
            _collect_arrays(y, out)


def _eval_tree(v, out=None):
    """Materialize every mx.array in a copied tree now — a bounded memcpy at capture time
    beats a deferred one that would otherwise land inside a later request's TTFT (and keep
    the source buffers pinned in the meantime)."""
    arrs: list = []
    _collect_arrays(v, arrs)
    if arrs:
        mx.eval(arrs)
    return v


def _is_immutable_ctx(c) -> bool:
    """True for ctx holders whose backing arrays are never mutated in place (safe zero-copy)."""
    return type(c).__name__ == "DFlashCtxWindow"


def _extract_dcache_snap(ctx) -> dict | None:
    if not ctx:
        return None
    holder = ctx[0]
    provider = getattr(holder, "_dcache_provider", None)
    if callable(provider):
        return provider()
    dsnap = getattr(holder, "_dcache_snap", None)
    return dsnap if isinstance(dsnap, dict) else None


def _trim_dcache_snap(dsnap: dict | None, n: int) -> dict | None:
    if not isinstance(dsnap, dict):
        return None
    if n >= int(dsnap.get("end", 0)):
        return dsnap
    trimmed_layers = []
    for k, v, off, max_size in dsnap.get("layers", ()):
        if k is None or not isinstance(k, mx.array):
            trimmed_layers.append((None, None, int(n), max_size))
            continue
        rows = int(k.shape[2])
        start = int(off) - rows
        if n <= start:
            trimmed_layers.append((None, None, int(n), max_size))
        else:
            keep = min(rows, int(n) - start)
            trimmed_layers.append((k[..., :keep, :], v[..., :keep, :], int(n), max_size))
    return {"end": int(n), "layers": trimmed_layers, "tail_proj": None}


def _dcache_snap_bytes(dsnap: dict | None) -> int:
    if not isinstance(dsnap, dict):
        return 0
    total = 0
    for k, v, _, _ in dsnap.get("layers", ()):
        if isinstance(k, mx.array):
            total += k.nbytes
        if isinstance(v, mx.array):
            total += v.nbytes
    tp = dsnap.get("tail_proj")
    if isinstance(tp, mx.array):
        total += tp.nbytes
    return total


def _detach_trimmed_slices(cache, ctx) -> None:
    """Copy strided KV slices into tight buffers so a spilled slot's parent MTLBuffers
    can be freed before prefill starts. Evaluates one layer at a time."""
    for c in cache or ():
        if _is_exact_kv_layer(c) and c.keys is not None and c.values is not None:
            k = mx.contiguous(c.keys)
            v = mx.contiguous(c.values)
            mx.eval(k, v)
            c.keys, c.values = k, v
    if ctx:
        dsnap = getattr(ctx[0], "_dcache_snap", None)
        if isinstance(dsnap, dict) and isinstance(dsnap.get("layers"), list):
            detached = []
            for k, v, off, ms in dsnap["layers"]:
                if isinstance(k, mx.array) and isinstance(v, mx.array):
                    kc = mx.contiguous(k)
                    vc = mx.contiguous(v)
                    mx.eval(kc, vc)
                    detached.append((kc, vc, off, ms))
                else:
                    detached.append((k, v, off, ms))
            dsnap["layers"] = detached


def _cap_protected(positions: set[int]) -> set[int]:
    """Keep at most 2 protected rungs per slot (lowest system boundary + highest anchor)."""
    if len(positions) <= 2:
        return set(positions)
    ordered = sorted(positions)
    return {ordered[0], ordered[-1]}


def _snapshot(cache, ctx, *, borrow_kv: bool = False):
    snap = []
    for c in cache:
        if (borrow_kv and _is_exact_kv_layer(c) and _layer_trimmable(c)
                and getattr(c, "keys", None) is not None):
            snap.append((_BORROWED_KV, _meta(c)))
        elif _is_exact_kv_layer(c) and getattr(c, "keys", None) is not None:
            snap.append((_exact_kv_state(c.state), _meta(c)))
        else:
            snap.append((_copy_tree(c.state), _meta(c)))
    snap_ctx = None if ctx is None else [
        (c.k, c.v) if _is_immutable_ctx(c) else (_copy_tree(c.k), _copy_tree(c.v))
        for c in ctx
    ]
    _eval_tree([s for s, _ in snap])
    if snap_ctx is not None:
        _eval_tree(snap_ctx)
    return snap, snap_ctx


def _rung_capture(cache) -> list[tuple[int, object, object]]:
    """Copies of the NON-trimmable layer states only — everything a later partial restore
    can't get by trimming the slot's full snapshot. ``[(layer_idx, state, meta_state)]``."""
    cap = [(i, _copy_tree(c.state), _meta(c))
           for i, c in enumerate(cache) if not _layer_trimmable(c)]
    _eval_tree([s for _, s, _ in cap])
    return cap


def _tree_bytes(v) -> int:
    if isinstance(v, mx.array):
        return v.nbytes
    if isinstance(v, (list, tuple)):
        return sum(_tree_bytes(x) for x in v)
    return 0


def _rung_ram_bytes(rungs: dict) -> int:
    return sum(_tree_bytes(state) for cap in rungs.values() for _, state, _ in cap)


def _restore(make_cache, make_ctx, snapshot):
    snap, snap_ctx = snapshot
    cache = make_cache()
    for c, (state, meta) in zip(cache, snap):
        _set_state(c, state, meta)
    ctx = None
    if snap_ctx is not None and make_ctx is not None:
        ctx = make_ctx()
        for c, (k, v) in zip(ctx, snap_ctx):
            if _is_immutable_ctx(c):
                c.k, c.v = k, v
            else:
                c.k, c.v = _copy_tree(k), _copy_tree(v)
    return cache, ctx


def _pack_tree(v, prefix: str, arrs: dict[str, mx.array]):
    """Encode nested lists/tuples/mx.arrays/scalars into a JSON descriptor + flat array dict."""
    if isinstance(v, mx.array):
        key = prefix
        arrs[key] = v
        return {"__a__": key}
    if isinstance(v, tuple):
        return {"__t__": [_pack_tree(x, f"{prefix}.{i}", arrs) for i, x in enumerate(v)]}
    if isinstance(v, list):
        return {"__l__": [_pack_tree(x, f"{prefix}.{i}", arrs) for i, x in enumerate(v)]}
    return v


def _unpack_tree(desc, arrs: dict[str, mx.array]):
    if isinstance(desc, dict):
        if "__a__" in desc:
            return arrs[desc["__a__"]]
        if "__t__" in desc:
            return tuple(_unpack_tree(x, arrs) for x in desc["__t__"])
        if "__l__" in desc:
            return [_unpack_tree(x, arrs) for x in desc["__l__"]]
    return desc


def _snapshot_ram_bytes(snapshot) -> int:
    snap, snap_ctx = snapshot
    total = sum(_tree_bytes(state) for state, _ in snap)
    if snap_ctx:
        total += sum(getattr(a, "nbytes", 0) for pair in snap_ctx for a in pair)
    return total


def _tokens_digest(tokens: list[int]) -> str:
    return hashlib.sha256(array.array("q", tokens).tobytes()).hexdigest()


def _pkg_version(name: str) -> str | None:
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:  # noqa: BLE001
        return None


def _default_log(msg: str) -> None:
    print(f"[serve] {msg}", file=sys.stderr, flush=True)


def _safetensors_intact(path: str) -> bool:
    """Whether a safetensors file has a readable header and exactly the bytes it describes."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if n > size - 8:
                return False
            header = json.loads(f.read(n))
        ends = [v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"]
        return size == 8 + n + max(ends, default=0)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


class _SpillMismatch(Exception):
    """A spill file that is readable but is not this slot's (see PrefixCache._spill_header)."""


# -- L2 spill directory -----------------------------------------------------------------
#
# Each PrefixCache gets its own subdirectory, ``pc-<pid>-<hex>``, and holds an exclusive flock
# on the ``.lock`` file inside it for as long as it lives. The kernel drops that lock when the
# process dies (crash, SIGKILL, a SIGTERM that skips close), so a later process can tell a
# stale directory from a live one; a pid alone can't, because pids are reused after a reboot.
# ``.lock`` only ever appears already locked: it is created and locked as ``.lock.new``, then
# renamed. A directory without one (being created, or just recreated by ``ensure``) is judged
# by its pid instead. A sweep removes only directories holding nothing but files this module
# writes, so a user's own folder that happens to match the name pattern is left alone.

_SPILL_DIR_RE = re.compile(r"^\.?pc-(\d{1,10})-[0-9a-f]+(\.new)?$")
_SPILL_FILE_RE = re.compile(r"^(checkpoint|target|ctx)_cache_\d+\.safetensors(\.tmp\d*)?$")
_SPILL_LOCK = ".lock"
_SPILL_FORMAT = 2
_PERSIST_FORMAT = 2
_DEFAULT_MAX_PERSIST_BYTES = 2 * 1024 ** 3
_SPILL_RETRY_S = 60.0               # pause after a failed write (see PrefixCache._maybe_spill)
_BRANCH_SPILL_MIN_TAIL_TOKENS = 8192


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, OverflowError, ValueError):
        return False
    except OSError:                  # EPERM: alive, owned by someone else
        return True
    return True


def _spill_dir_in_use(path: str, pid: int) -> bool:
    """Is a live PrefixCache, in any process, still using this spill subdirectory?"""
    try:
        fd = os.open(os.path.join(path, _SPILL_LOCK), os.O_RDONLY)
    except FileNotFoundError:
        return _pid_alive(pid)       # not locked yet (being created, or died doing so)
    except OSError:
        return True                  # can't tell: leave it alone
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return True                  # held: its owner is alive
    finally:
        os.close(fd)                 # also releases the probe's lock if it got one
    return False


def _only_spill_files(path: str) -> bool:
    """True if ``path`` holds nothing but files a PrefixCache writes there (and the ``._*``
    metadata files macOS adds on exFAT)."""
    for name in os.listdir(path):
        if not (name in (_SPILL_LOCK, _SPILL_LOCK + ".new") or name.startswith("._")
                or _SPILL_FILE_RE.match(name)):
            return False
        if not os.path.isfile(os.path.join(path, name)):
            return False
    return True


def _sweep_stale_spill(root: str) -> int:
    """Remove what exited processes left under ``root``: their spill subdirectories, and the
    spill files an older mlx-dspark wrote straight into ``root`` (exact names only; it never
    removed them on exit). Returns how many entries went. Never raises."""
    removed = 0
    try:
        names = os.listdir(root)
    except OSError:
        return 0
    for name in names:
        path = os.path.join(root, name)
        try:
            if os.path.islink(path):
                continue
            if _SPILL_FILE_RE.match(name) and os.path.isfile(path):
                os.remove(path)
                removed += 1
                continue
            m = _SPILL_DIR_RE.match(name)
            if (m is None or not os.path.isdir(path) or not _only_spill_files(path)
                    or _spill_dir_in_use(path, int(m.group(1)))):
                continue
            shutil.rmtree(path)
            removed += 1
        except Exception:  # noqa: BLE001 — one odd entry must not cost the SSD tier
            continue
    return removed


class _SpillDir:
    """One PrefixCache's private spill subdirectory and the lock that marks it live. It holds
    no reference to the cache, so the finalizer that closes it can't keep the cache (and,
    through its factories, the model) alive."""

    def __init__(self, root: str):
        os.makedirs(root, mode=0o700, exist_ok=True)
        self.swept = _sweep_stale_spill(root)
        name = f"pc-{os.getpid()}-{secrets.token_hex(6)}"
        self.path = os.path.join(root, name)
        self.fd = -1
        tmp = os.path.join(root, f".{name}.new")
        os.mkdir(tmp, 0o700)
        try:
            self._lock(tmp)
            os.rename(tmp, self.path)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)     # never self.path: not ours yet
            if self.fd >= 0:
                os.close(self.fd)
                self.fd = -1
            raise

    def _lock(self, d: str) -> None:
        """Create ``d/.lock`` already locked: lock a ``.lock.new`` first, then rename it, so a
        sweep can never open ``.lock`` in the moment between creating and locking it."""
        new = os.path.join(d, _SPILL_LOCK + ".new")
        fd = os.open(new, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.rename(new, os.path.join(d, _SPILL_LOCK))
        except BaseException:
            os.close(fd)
            raise
        if self.fd >= 0:
            os.close(self.fd)
        self.fd = fd

    def ensure(self) -> None:
        """Recreate the directory, and take its lock again, if something deleted it (a cache
        cleaner sweeping ``~/.cache``). Raises OSError if it can't."""
        if os.path.isdir(self.path):
            return
        os.makedirs(self.path, mode=0o700, exist_ok=True)
        self._lock(self.path)

    def clear(self) -> None:
        """Delete every file this cache wrote, partial ``.tmp`` writes included."""
        with contextlib.suppress(OSError):
            for name in os.listdir(self.path):
                if name != _SPILL_LOCK:
                    with contextlib.suppress(OSError):
                        os.remove(os.path.join(self.path, name))

    def close(self) -> None:
        """Remove the directory and drop the lock. Idempotent."""
        shutil.rmtree(self.path, ignore_errors=True)
        if self.fd >= 0:
            with contextlib.suppress(OSError):
                os.close(self.fd)
            self.fd = -1


class _Slot:
    """One cached conversation: its token record + the caches holding that prefix's KV.

    ``snapshot`` is set instead of ``cache``/``ctx`` for a checkpoint slot — immutable
    state reusable only at exactly ``len(tokens)``, and never checked out (so a failed
    generation cannot invalidate it). A checkpoint slot may also carry ``rungs``: interior
    positions where the non-trimmable layer states were captured, enabling partial reuse
    below the boundary (trimmable layers come from ``snapshot`` trimmed back)."""

    __slots__ = ("borrowed", "cache", "ctx", "dcache_snap", "is_checkpoint", "last_fold",
                 "nontrim", "persist_key", "persistent", "protected_rungs", "rung_positions",
                 "rungs", "sid", "snapshot", "spill_in_l2", "spilled", "tokens")

    def __init__(self, tokens, cache, ctx, sid: int, snapshot=None, rungs=None,
                 nontrim=None, dcache_snap=None, protected_rungs=None,
                 persistent: bool = False, persist_key: str | None = None,
                 borrowed=None, is_checkpoint: bool | None = None):
        self.tokens: list[int] = tokens
        self.cache = cache            # None while spilled to disk, or for a checkpoint slot
        self.ctx = ctx
        self.spilled = False
        self.spill_in_l2 = False      # True when backed by self._spill rather than persist_dir
        self.sid = sid                # unique id -> distinct spill filenames
        self.snapshot = snapshot      # None when trim slot OR while spilled to disk
        self.is_checkpoint: bool = (snapshot is not None) if is_checkpoint is None else is_checkpoint
        self.rungs: dict = rungs or {}   # pos -> [(layer_idx, state, meta_state)]
        self.rung_positions: list[int] = sorted(self.rungs)
        self.nontrim: list[int] = nontrim or []   # layer idxs non-trimmable at snapshot time
        # The longest boundary checkpoint() folded into this slot when it created it: the
        # previous request of the same conversation, now a rung (None if nothing was folded).
        # A WARN shed and the rung cap both keep it; see PrefixCache.shed.
        self.last_fold: int | None = None
        self.dcache_snap: dict | None = dcache_snap
        self.protected_rungs: set[int] = _cap_protected(set(protected_rungs or ()))
        self.persistent: bool = persistent
        self.persist_key: str | None = persist_key
        self.borrowed = borrowed      # None or (live_cache, n_prompt) during decode


def _released(*_args, **_kwargs):
    """Stands in for a released PrefixCache's factories (see :meth:`PrefixCache.release`)."""
    raise RuntimeError("this PrefixCache was released with its engine (Engine.close); "
                       "it can no longer build or restore caches")


class PrefixCache:
    def __init__(self, make_cache, make_ctx=None, *, min_reuse: int = 16,
                 l2_dir: str | None = None, max_ram_bytes: int = 0, slots: int = 2,
                 checkpoint: bool = False, max_rungs: int = 8, warn_keep_rungs: int = 2,
                 min_slot_tokens: int = 1024, spill_ident: dict | None = None,
                 persist_dir: str | None = None, max_persist_slots: int = 4,
                 max_persist_bytes: int = _DEFAULT_MAX_PERSIST_BYTES,
                 persist_ident: dict | None = None,
                 min_persist_tokens: int = 1024, log=None):
        self.make_cache = make_cache          # () -> list[target layer cache]
        self.make_ctx = make_ctx              # () -> list[CtxCache] | None (None for baseline)
        self.min_reuse = max(1, min_reuse)
        self.checkpoint_mode = bool(checkpoint)   # see the module docstring; can latch on
        self.l2_dir = l2_dir                  # the user's dir; None if spill is unavailable
        self.max_ram_bytes = max_ram_bytes    # 0 = never spill (pure in-memory)
        self.max_slots = max(1, slots)
        self.max_rungs = max(1, max_rungs)    # per-slot ladder cap (recurrent state is ~MBs
        #                                       to ~100s of MB per rung on big hybrids)
        self.warn_keep_rungs = max(0, warn_keep_rungs)   # lowest-position rungs a WARN
        #                                                  shed keeps (plus see shed())
        self.min_slot_tokens = max(0, min_slot_tokens)   # see _short_prompt_would_evict_long
        self.hits = 0
        self.partial_hits = 0                 # subset of hits that restored at a rung
        self.reused_tokens = 0
        self._state_lock = threading.RLock()  # guards _slots / spilled state for off-thread info()
        self._slots: list[_Slot] = []         # most-recently-used first
        self._next_sid = 0
        self._pending_rungs: dict = {}        # pos -> capture, staged during this prefill
        self._pending_protected: set[int] = set()
        self._anchor = 0                      # LCP the server should snapshot at (see acquire)
        self._log = log or _default_log
        # L2 spill: written into the manifest of every spill file and checked on reload.
        # `spill_ident` is the caller's (the server's model id / kv-bits / mode).
        self.spill_ident = json.loads(json.dumps(
            {"mlx": getattr(mx, "__version__", None), "mlx_lm": _pkg_version("mlx-lm"),
             **(spill_ident or {})}, sort_keys=True, default=str))
        self._spill_owner = secrets.token_hex(8)
        self.spill_stats = {"spills": 0, "spill_failures": 0, "reloads": 0,
                            "reload_failures": 0, "bytes_written": 0,
                            "spill_seconds": 0.0, "reload_seconds": 0.0}
        self.spill_last_error: str | None = None
        self._spill_logged: set = set()
        self._clock = time.monotonic
        self._spill_paused_until = 0.0        # see _maybe_spill
        self._spill: _SpillDir | None = None
        self._spill_finalizer = None
        self.persist_dir = persist_dir
        self.max_persist_slots = max(1, max_persist_slots)
        self.max_persist_bytes = max(0, int(max_persist_bytes))
        self.min_persist_tokens = max(1, min_persist_tokens)
        self.persist_ident = json.loads(json.dumps(
            {**self.spill_ident, **(persist_ident or {})}, sort_keys=True, default=str))
        self._persisted_keys: set[str] = set()
        self._persist_index: dict[str, tuple[list[int], list[int]]] = {}
        self.persist_reloads = 0
        if l2_dir:
            try:
                self._spill = _SpillDir(l2_dir)
            except Exception as e:  # noqa: BLE001 — a bad --prefix-cache-dir: run without L2
                self._say(f"prefix cache: SSD spill disabled, can't use {l2_dir!r} "
                          f"({type(e).__name__}: {e})")
                self.l2_dir = None
            else:
                # removes the directory when this cache is released, collected or the
                # interpreter exits; a killed process leaves it to the next startup's sweep
                self._spill_finalizer = weakref.finalize(self, self._spill.close)
                if self._spill.swept:
                    self._say(f"prefix cache: removed {self._spill.swept} spill dir(s)/file(s) "
                              f"left by exited processes from {l2_dir}")
        if self.persist_dir:
            self._init_persist_dir()

    # -- public API (engine calls these under its generation lock) --
    def acquire(self, prompt_ids: list[int]):
        """Return ``(cache, ctx, reuse_len)`` for this request — the best-matching slot's
        caches trimmed to the shared prefix, or fresh ones. A trim slot is checked out
        (removed) until ``store()`` re-validates it; checkpoint slots are never checked out
        (every restore is a copy). Also stages the anchor suggestion (:meth:`take_anchor`)
        and drops any rungs a failed previous generation left pending."""
        self._pending_rungs = {}
        self._pending_protected = set()
        while True:                    # again only after dropping a slot whose reload failed
            # inside the loop: a dropped slot may have hidden a shorter persisted prefix. Ends
            # because a persisted entry that fails to load leaves the index.
            if self.checkpoint_mode and self.persist_dir and self._persist_index:
                self._ensure_matching_persistent_slot(prompt_ids)
            best, best_len, best_rung, best_lcp = self._best_match(prompt_ids)
            self._anchor = 0
            if (self.checkpoint_mode and best_lcp >= self.min_reuse
                    and best_lcp - best_len >= self.min_reuse and best_lcp < len(prompt_ids)):
                # a future request from the same fan-out will diverge here too — worth a rung
                self._anchor = best_lcp
            if best is None or best_len < self.min_reuse:
                break
            if best.is_checkpoint:
                if best.spilled and not self._load_checkpoint_spill(best):
                    with self._state_lock:
                        self._slots.remove(best) # its file is unusable: a miss on this slot,
                    self._evict(best)            # but another may still hold a usable prefix
                    continue
                if best_rung is None:
                    cache, ctx = _restore(self.make_cache, self.make_ctx, best.snapshot)
                    if ctx and best.dcache_snap is not None:
                        ctx[0]._dcache_snap = best.dcache_snap
                else:
                    cache, ctx = self._restore_rung(best, best_rung)
                    if cache is None:            # a non-captured layer can't roll back
                        break
                    self.partial_hits += 1
                    # Inherit the ladder at and below the restore point: every rung there is
                    # a valid prefix state of THIS request too, so the slot it checkpoints
                    # carries them (shared, already-evaluated arrays — no RAM beyond the
                    # references; restores copy). Without this a conversation started from a
                    # static-prefix anchor held no rung below its own boundary, so once the
                    # LRU evicted the slot that first planted the anchor, every later
                    # divergence below it (a new day's date line, a memory edit) was a full
                    # cold prefill — issue #36 (@felix-ab): 130–260 s on a 27B hybrid with a
                    # 15–30k static prefix, vs 2–12 s with the ladder inherited.
                    for r, cap in best.rungs.items():
                        if r <= best_rung:
                            self._pending_rungs.setdefault(r, cap)
                    for r in best.protected_rungs:
                        if r <= best_rung:
                            self._pending_protected.add(r)
                with self._state_lock:
                    self._slots.remove(best)
                    self._slots.insert(0, best)      # LRU touch
                if best.persistent and best.persist_key and self.persist_dir:
                    mpath, _ = self._persist_paths(best.persist_key)
                    if os.path.isfile(mpath):
                        with contextlib.suppress(OSError):
                            os.utime(mpath, None)
                self._maybe_spill()
                if best_rung is not None and self._maybe_spill_diverged(best, best_len):
                    _detach_trimmed_slices(cache, ctx)
                    with contextlib.suppress(Exception):
                        mx.clear_cache()
                self.hits += 1
                self.reused_tokens += best_len
                return cache, ctx, best_len
            with self._state_lock:
                self._slots.remove(best)      # in flight; store() re-validates
            cache, ctx = self._materialize(best)
            if cache is None:                 # spill file unusable: the slot is gone
                continue
            _trim_target(cache, best_len)
            if ctx is not None:
                for c in ctx:
                    c.trim_to(best_len)
            self.hits += 1
            self.reused_tokens += best_len
            return cache, ctx, best_len
        self._maybe_spill()
        if self._slots:
            self._maybe_spill_diverged(self._slots[0], 0)
        return self.make_cache(), (self.make_ctx() if self.make_ctx else None), 0

    def _best_match(self, prompt_ids: list[int]):
        """``(slot, reuse_len, rung or None, longest LCP over all slots)`` for this prompt."""
        best, best_len, best_rung, best_lcp = None, 0, None, 0
        for slot in self._slots:
            if slot.borrowed is not None:
                continue
            lcp = _lcp(slot.tokens, prompt_ids)
            best_lcp = max(best_lcp, lcp)
            rung = None
            if slot.is_checkpoint:
                if lcp >= len(slot.tokens) and len(prompt_ids) > len(slot.tokens):
                    reuse = len(slot.tokens)     # the boundary itself
                else:
                    # partial: deepest rung under the divergence point
                    rung = max((r for r in slot.rung_positions
                                if self.min_reuse <= r <= lcp and r < len(prompt_ids)),
                               default=0) or None
                    reuse = rung or 0
            else:
                reuse = max(0, min(lcp, len(slot.tokens), len(prompt_ids) - 1))
            if reuse > best_len:
                best, best_len, best_rung = slot, reuse, rung
        return best, best_len, best_rung, best_lcp

    def wants_checkpoint(self) -> bool:
        """True when the generate loops should call :meth:`checkpoint` after prefill."""
        return self.checkpoint_mode

    def take_anchor(self) -> int:
        """Position the server should add to this request's prefill marks (0 = none): the
        LCP of the request :meth:`acquire` just served against the best-matching slot, when
        that request missed (or only reached a shallow rung). One-shot."""
        a, self._anchor = self._anchor, 0
        return a

    def rung(self, cache, pos: int, *, protected: bool = False) -> None:
        """Stage an interior snapshot at ``pos`` (mid-prefill, caches hold exactly the first
        ``pos`` tokens). Only non-trimmable layer states are captured — the rest of a partial
        restore comes from the owning slot's boundary snapshot, trimmed. Attached to the slot
        :meth:`checkpoint` creates at the end of this prefill."""
        if not self.checkpoint_mode or pos < self.min_reuse:
            return
        self._pending_rungs[pos] = _rung_capture(cache)
        if protected:
            self._pending_protected.add(pos)

    def checkpoint(self, cache, ctx, n_prompt: int, prompt_ids: list[int],
                   *, borrow_kv: bool = False, protected_rungs=None) -> None:
        """Snapshot the caches at ``n_prompt`` — the ``on_prefill`` hook at the stable
        boundary. Only the first ``n_prompt`` tokens are in the caches at this point, by
        construction: the loops split prefill at the server's marks. Absorbs this prefill's
        staged rungs, and collapses any older slot whose boundary this prompt extends into a
        rung of the new slot (one slot per conversation, with a ladder of past boundaries)."""
        pending, self._pending_rungs = self._pending_rungs, {}
        pending_prot, self._pending_protected = self._pending_protected, set()
        if not self.checkpoint_mode or n_prompt < self.min_reuse:
            return
        tokens = list(prompt_ids[:n_prompt])
        rungs = {r: cap for r, cap in pending.items() if self.min_reuse <= r < n_prompt}
        prot_in = {int(r) for r in (protected_rungs or ()) if self.min_reuse <= int(r) < n_prompt}
        prot_in.update(r for r in pending_prot if self.min_reuse <= r < n_prompt)
        for slot in self._slots:                 # already have this exact boundary
            if slot.is_checkpoint and slot.tokens == tokens:
                if not slot.spilled:
                    slot.rungs.update(rungs)
                    if prot_in:
                        slot.protected_rungs = _cap_protected(slot.protected_rungs | prot_in)
                    self._cap_rungs(slot)
                return
        if self._short_prompt_would_evict_long(n_prompt):
            return
        nontrim = [i for i, c in enumerate(cache) if not _layer_trimmable(c)]
        last_fold = None
        olds = [s for s in self._slots
                if s.is_checkpoint and s.borrowed is None and len(s.tokens) < n_prompt
                and tokens[:len(s.tokens)] == s.tokens]
        old = snap = None
        for old in olds:
            # this prompt extends `old`'s boundary: keep its ladder, demote its boundary to
            # a rung (its non-trimmable states are already in its snapshot), free the rest.
            # A spilled `old` is read back first; if that fails it is just dropped.
            if old.spilled and not self._load_checkpoint_spill(old, fold=True):
                with self._state_lock:
                    self._slots.remove(old)
                self._evict(old)
                continue
            for r, cap in old.rungs.items():
                rungs.setdefault(r, cap)
            prot_in.update(r for r in old.protected_rungs if self.min_reuse <= r < n_prompt)
            b = len(old.tokens)
            if b >= self.min_reuse and b not in rungs:
                snap, _ = old.snapshot
                rungs[b] = [(i, snap[i][0], snap[i][1]) for i in old.nontrim]
                snap = None
            if old.persistent and b >= self.min_reuse:
                prot_in.add(b)
            if b in rungs and (last_fold is None or b > last_fold):
                last_fold = b                    # the request this prompt directly extends
            old.snapshot = None
            old.dcache_snap = None
            old.rungs = {}
            with self._state_lock:
                self._slots.remove(old)
            self._evict(old)
        # Drop superseded slots before _snapshot() copies the live cache (avoids 3x peak).
        olds.clear()
        old = snap = None
        dsnap = _extract_dcache_snap(ctx)
        snapshot = _snapshot(cache, ctx, borrow_kv=True) if borrow_kv else _snapshot(cache, ctx)
        borrowed = (
            (cache, int(n_prompt))
            if borrow_kv and any(st is _BORROWED_KV for st, _ in snapshot[0])
            else None
        )
        slot = _Slot(tokens, None, None, self._next_sid, snapshot=snapshot,
                     rungs=rungs, nontrim=nontrim, dcache_snap=dsnap,
                     protected_rungs=prot_in, borrowed=borrowed)
        slot.last_fold = last_fold               # set before _cap_rungs, which protects it
        self._next_sid += 1
        with self._state_lock:
            self._slots.insert(0, slot)
            self._cap_rungs(slot)
            evicted = []
            while len(self._slots) > self.max_slots:
                evicted.append(self._slots.pop())
        for ev in evicted:
            self._evict(ev)
        self._maybe_spill()

    def commit_borrowed(self, cache) -> bool:
        """Finalize a borrowed hybrid ``KVCache`` checkout after decode finishes.

        Trims spare decode rows cleanly (zero-copy when tail <= 512 rows, else contiguous
        copy so long decode tails are freed) and clears the live handle so only the slot owns
        the buffers.
        """
        for slot in list(self._slots):
            if slot.borrowed is None or slot.borrowed[0] is not cache:
                continue
            _, n_prompt = slot.borrowed
            snap, snap_ctx = slot.snapshot
            to_eval = []
            for i, (state, meta) in enumerate(snap):
                if state is not _BORROWED_KV:
                    continue
                if i >= len(cache):
                    with self._state_lock:
                        self._slots.remove(slot)
                    self._evict(slot)
                    return False
                c = cache[i]
                if (c.keys is None or c.values is None
                        or int(c.offset) < n_prompt or int(c.keys.shape[2]) < n_prompt):
                    with self._state_lock:
                        self._slots.remove(slot)
                    self._evict(slot)
                    return False
                k_view = c.keys[..., :n_prompt, :]
                v_view = c.values[..., :n_prompt, :]
                if int(c.keys.shape[2]) - n_prompt > 512:
                    k_exact = mx.contiguous(k_view)
                    v_exact = mx.contiguous(v_view)
                    to_eval.extend((k_exact, v_exact))
                else:
                    k_exact, v_exact = k_view, v_view
                snap[i] = ((k_exact, v_exact, int(n_prompt)), meta)
                c.keys = c.values = None
                c.offset = 0
            if to_eval:
                mx.eval(to_eval)
            slot.snapshot = (snap, snap_ctx)
            slot.borrowed = None
            self._maybe_spill()
            return True
        return False

    def abort_borrowed(self, cache) -> None:
        """Drop any slot borrowing ``cache`` after a failed generation."""
        for slot in list(self._slots):
            if slot.borrowed is not None and slot.borrowed[0] is cache:
                slot.borrowed = None
                with self._state_lock:
                    self._slots.remove(slot)
                self._evict(slot)

    def store(self, cache, ctx, prompt_ids: list[int], token_ids: list[int]) -> None:
        # the cache holds KV for the prompt + every generated token EXCEPT the last (that one is
        # the pending token, not yet fed through the target) — see the generate loops.
        if not _storable(cache):              # e.g. a RotatingKVCache wrapped mid-generation
            # This target's caches can no longer be rolled back to an arbitrary position,
            # so trim-mode reuse is over for it — latch checkpoint mode on and let the next
            # request snapshot at its prompt boundary instead. (Before this, gemma-4 simply
            # lost prefix caching for the rest of the process the first time it wrapped —
            # which at Claude-Code prompt sizes is immediately.)
            self.checkpoint_mode = True
            return
        tokens = list(prompt_ids) + list(token_ids[:-1])
        if tokens and any(_is_exact_kv_layer(c) and c.keys is None and int(c.offset) == 0
                          for c in cache):
            return
        # ...except that a speculative round commits a whole block at once, and the loops stop
        # at an eos landing MID-block: the tokens after it are dropped from token_ids, but the
        # verify forward already wrote their KV rows (and their drafter ctx). So normalize the
        # caches down to the token record before storing, or the slot would claim a prefix
        # shorter than the KV it actually holds. Reuse trims by absolute offset, so the excess
        # was harmless in practice — but it wasted KV and left this class's central invariant
        # (caches hold exactly `slot.tokens`) only accidentally true, which is not something a
        # future reader should have to re-derive. Baseline can't reach this: it commits one
        # token per step, so eos is always the last token appended.
        _trim_target(cache, len(tokens))
        if ctx is not None:
            for c in ctx:
                c.trim_to(len(tokens))
        if self._short_prompt_would_evict_long(len(tokens)):
            return
        slot = _Slot(tokens, cache, ctx, self._next_sid)
        self._next_sid += 1
        with self._state_lock:
            self._slots.insert(0, slot)
            evicted = []
            while len(self._slots) > self.max_slots:
                evicted.append(self._slots.pop())
        for ev in evicted:
            self._evict(ev)
        self._maybe_spill()

    def reset(self) -> None:
        with self._state_lock:
            self._slots = []
        self._pending_rungs = {}
        self._pending_protected = set()
        self._anchor = 0
        self._clear_spill_files()

    def release(self) -> None:
        """Reset AND drop the cache factories, so this object can no longer reach the model.

        ``make_cache`` is the target's bound ``make_cache`` method: anything that still holds
        this cache (a memory guard, a frame local, a library user's variable) kept the whole
        target's weights reachable after the engine that owned it was closed — one stale 27B
        copy per process after the first ``/admin/load`` (PR #42, @azimnb-afk). After this,
        the factories raise instead of silently rebuilding caches for a model that is gone.
        Idempotent; ``Engine.close()`` calls it. Also removes this cache's spill directory."""
        self.reset()
        if self._spill_finalizer is not None:
            self._spill_finalizer()          # _SpillDir.close, at most once
        self._spill = None
        self.make_cache = _released
        self.make_ctx = _released
        self.released = True

    def shed(self, level: str = "warn") -> dict:
        """Give memory back under OS pressure (see :mod:`~mlx_dspark.memory_guard`).

        ``"warn"`` drops rungs (and anything staged) but keeps every slot's boundary
        checkpoint / trim cache, its ``warn_keep_rungs`` lowest-position rungs and its
        ``last_fold`` rung. ``"critical"`` drops every slot held in RAM. Slots spilled to SSD
        stay: they hold no RAM until a request reloads one, and that request would
        otherwise rebuild the same KV with a cold prefill.

        Slots are kept at WARN on purpose: the A/B (NOTES "Memory-pressure guard") measured
        dropping a 27B conversation's checkpoint as a 36 s re-prefill under pressure to free
        0.6 GB, while the allocator-cache clear the guard does alongside freed 1.3 GB for
        nothing. The lowest rungs are kept for the same reason (issue #36): on a long static
        agent prefix they are the anchors every new session restores from (~130 MB each on
        a 27B hybrid, 130-260 s to rebuild), while the per-request rungs above them hold
        most of the ladder's RAM.

        ``last_fold`` is the boundary of the previous request of the slot's conversation,
        which :meth:`checkpoint` turned into a rung: the deepest state that any request
        branching off the slot's last step can restore from. The case that needs it is a
        one-shot side request that extends a conversation, such as T3 Code's "Suggest next
        prompt" (the transcript, the final answer, then its own instruction). Its
        checkpoint folds the conversation's slot into a rung of the side request's slot.
        The user's real next turn extends the conversation but not the side request, so it
        branches right after the final answer and can only restore at that folded boundary
        or below. When WARN kept only the lowest two rungs, every turn start of a Pi session
        on Ornith-1.5-9B fell back to turn 1's boundary and re-prefilled 0.9k, 3.3k and 5.3k
        tokens at turns 2-4; keeping this rung brings that to 0.6k, 0.45k and 0.45k (replaying
        the session's real prompts, with its side requests rebuilt from their logged lengths).
        The highest rung is no substitute: a chunk or anchor rung can sit inside the side
        request's own tail, past the branch point.

        On a hybrid a rung holds only the recurrent layers' state, so it costs the same at
        any depth: ~49 MB on Ornith-1.5-9B, ~130 MB on a 27B. That is at most one rung per
        RAM-resident slot more than the lowest-two rule kept. ``warn_keep_rungs=0`` still
        drops every rung.

        Returns an estimate of the bytes released and what was done, for the guard's log.
        Callers hold the generation thread. A trim slot an in-flight request acquired is not
        in ``_slots`` (acquire removes it; ``store`` re-validates) and checkpoint restores
        are copies, so nothing live is touched.
        """
        before = (sum(self._slot_ram_bytes(s) for s in self._slots)
                  + _rung_ram_bytes(self._pending_rungs))
        slots_before = len(self._slots)
        rungs_before = sum(len(s.rungs) for s in self._slots)
        if level == "critical":
            kept = []
            to_evict = []
            with self._state_lock:
                for s in self._slots:
                    if s.spilled:
                        kept.append(s)
                    elif s.persistent and self._persist_files_exist(s.persist_key):
                        # Demote loaded persistent slot back to zero-RAM disk-backed state
                        # rather than dropping it so the next turn still reloads from persist_dir.
                        s.snapshot = None
                        s.dcache_snap = None
                        s.rungs = {}
                        s.rung_positions = []
                        s.borrowed = None
                        s.spilled = True
                        s.spill_in_l2 = False
                        kept.append(s)
                        if self._spill is not None:
                            self._remove_spill_files(*self._spill_paths(s.sid),
                                                     self._checkpoint_spill_path(s.sid))
                    else:
                        s.borrowed = None
                        to_evict.append(s)
                self._slots = kept
            for s in to_evict:
                self._evict(s)
            self._pending_rungs = {}
            self._pending_protected = set()
            self._anchor = 0
            action = "emptied"
            if kept:
                action += f" (RAM only: {len(kept)} SSD-spilled slot(s) kept)"
        else:
            with self._state_lock:
                for s in self._slots:
                    if s.spilled:
                        continue
                    keep = set(sorted(s.rungs)[:self.warn_keep_rungs])
                    if self.warn_keep_rungs:
                        if s.last_fold in s.rungs:
                            keep.add(s.last_fold)
                        keep.update(_cap_protected({r for r in s.protected_rungs if r in s.rungs}))
                    s.rungs = {r: s.rungs[r] for r in keep}
                    s.rung_positions = sorted(s.rungs)
            self._pending_rungs = {}
            self._pending_protected = set()
            self._anchor = 0
            action = (f"rungs dropped (lowest {self.warn_keep_rungs} + last fold kept), "
                      "slots kept" if self.warn_keep_rungs else "rungs dropped, slots kept")
        after = sum(self._slot_ram_bytes(s) for s in self._slots)
        return {"action": action, "prefix_bytes_freed": max(before - after, 0),
                "slots_dropped": slots_before - len(self._slots),
                "rungs_dropped": rungs_before - sum(len(s.rungs) for s in self._slots)}

    def info(self) -> dict:
        with self._state_lock:
            slots_snap = [
                (len(s.tokens), s.spilled, s.is_checkpoint, s.persistent, list(s.rung_positions))
                for s in self._slots
            ]
            spill_stats = dict(self.spill_stats)
            spill_last_error = self.spill_last_error
            persisted_count = len(self._persisted_keys)
            persist_reloads = self.persist_reloads
        out = {"enabled": True,
               "mode": "checkpoint" if self.checkpoint_mode else "trim",
               "cached_tokens": slots_snap[0][0] if slots_snap else 0,
               "slots": [{"tokens": ntok, "spilled": sp,
                          "kind": "checkpoint" if is_ckpt else "trim",
                          **({"persistent": True} if pers else {}),
                          **({"rungs": rungs} if rungs else {})}
                         for ntok, sp, is_ckpt, pers, rungs in slots_snap],
               "hits": self.hits, "partial_hits": self.partial_hits,
               "reused_tokens": self.reused_tokens,
               "l2": bool(self.l2_dir)}
        spill = self._spill                   # read once: /metrics runs off the MLX thread
        if spill is not None:
            out["spill"] = {"dir": spill.path,
                            "spilled_slots": sum(1 for _, sp, *_ in slots_snap if sp),
                            **spill_stats, "last_error": spill_last_error}
        if self.persist_dir:
            pbytes = self._persist_dir_bytes()
            out["persistent"] = {"dir": self.persist_dir,
                                 "saved": persisted_count,
                                 "reloads": persist_reloads,
                                 "bytes": pbytes,
                                 "gb": round(pbytes / (1024 ** 3), 3),
                                 "max_bytes": self.max_persist_bytes,
                                 "max_gb": round(self.max_persist_bytes / (1024 ** 3), 3)}
        return out

    # -- internals --
    def _restore_rung(self, slot: _Slot, r: int):
        """Fresh caches holding exactly the first ``r`` tokens of ``slot``: captured layers
        from the rung, everything else from the boundary snapshot trimmed back to ``r``
        (exact — KV rows are position-local). Returns ``(None, None)`` if a non-captured
        layer can't be trimmed (e.g. a rotating window that wrapped after the rung)."""
        cache, ctx = _restore(self.make_cache, self.make_ctx, slot.snapshot)
        captured = {i: (st, meta) for i, st, meta in slot.rungs[r]}
        for i, c in enumerate(cache):
            if i in captured:
                _set_state(c, *captured[i])
            elif not _layer_trimmable(c):
                return None, None
        _trim_target(cache, r)
        for c in cache:
            if (_is_exact_kv_layer(c) and c.keys is not None
                    and int(c.keys.shape[2]) > int(c.offset)):
                if int(c.offset) <= 0:
                    c.keys = c.values = None
                else:
                    c.keys = c.keys[..., :int(c.offset), :]
                    c.values = c.values[..., :int(c.offset), :]
        if ctx is not None:
            for c in ctx:
                c.trim_to(r)
            if ctx and slot.dcache_snap is not None:
                ctx[0]._dcache_snap = _trim_dcache_snap(slot.dcache_snap, r)
        return cache, ctx

    def _short_prompt_would_evict_long(self, n_tokens: int) -> bool:
        """True when storing an ``n_tokens`` prompt would evict a slot at least 4x longer
        while ``n_tokens`` is under ``min_slot_tokens``. With a 2-slot LRU, two unrelated
        short requests (a title/summary call, a warm-up ping) otherwise evict two 30k-token
        conversations that cost minutes each to rebuild, to cache prompts that re-prefill in
        a few seconds (issue #36). Only fires when the cache is full AND every resident slot
        is that much longer, so a workload of short conversations keeps caching them."""
        if n_tokens >= self.min_slot_tokens or len(self._slots) < self.max_slots:
            return False
        return all(len(s.tokens) >= 4 * n_tokens for s in self._slots)

    def _cap_rungs(self, slot: _Slot) -> None:
        """Bound the ladder's RAM: drop the rung with the smallest gap to its lower
        neighbor until at most ``max_rungs`` remain (keeps the ladder roughly spread —
        the low rungs near a shared system prompt are the reusable ones). Never drops
        ``slot.last_fold`` or ``slot.protected_rungs`` (capped at 2)."""
        protected = _cap_protected({r for r in slot.protected_rungs if r in slot.rungs})
        while len(slot.rungs) > self.max_rungs:
            pos = sorted(slot.rungs)
            gaps = [(pos[i] - (pos[i - 1] if i else 0), pos[i])
                    for i in range(len(pos))
                    if pos[i] != slot.last_fold and pos[i] not in protected]
            if not gaps:
                break
            slot.rungs.pop(min(gaps)[1])
        slot.rung_positions = sorted(slot.rungs)

    @staticmethod
    def _slot_ram_bytes(s: _Slot) -> int:
        if s.snapshot is not None:
            total = (_snapshot_ram_bytes(s.snapshot) + _rung_ram_bytes(s.rungs)
                     + _dcache_snap_bytes(s.dcache_snap))
            if s.borrowed is not None:
                live_cache, _ = s.borrowed
                snap, _ = s.snapshot
                for i, (state, _) in enumerate(snap):
                    if state is _BORROWED_KV and i < len(live_cache):
                        total += _tree_bytes((getattr(live_cache[i], "keys", None),
                                              getattr(live_cache[i], "values", None)))
            return total
        return _cache_ram_bytes(s.cache) if s.cache is not None else 0

    def _materialize(self, slot: _Slot):
        if slot.cache is not None:
            return slot.cache, slot.ctx
        if slot.spilled and self._spill is not None:
            return self._load_spill(slot)
        return None, None

    def _evict(self, slot: _Slot) -> None:
        slot.borrowed = None
        slot.spill_in_l2 = False
        if self._spill is None:
            return
        # Only removes files under self._spill.path — never touches self.persist_dir.
        self._remove_spill_files(*self._spill_paths(slot.sid),
                                 self._checkpoint_spill_path(slot.sid))

    def _spill_slot(self, slot: _Slot) -> bool:
        if slot.persistent and not slot.rungs and self._persist_files_exist(slot.persist_key):
            with self._state_lock:
                slot.snapshot = None
                slot.dcache_snap = None
                slot.spilled = True
                slot.spill_in_l2 = False
            return True
        if slot.is_checkpoint:
            ok = self._save_checkpoint_spill(slot)
        else:
            ok = self._save_spill(slot)
        if not ok:
            self._spill_paused_until = self._clock() + _SPILL_RETRY_S
            return False
        return True

    def _maybe_spill_diverged(self, slot: _Slot | None, reuse_len: int) -> bool:
        """Spill an oversized index-0 slot before prefill when a request branches well below
        its end (or misses completely) while over the RAM budget."""
        if (slot is None or slot.spilled or slot.borrowed is not None
                or self.max_ram_bytes <= 0 or self._spill is None
                or self._clock() < self._spill_paused_until):
            return False
        if len(slot.tokens) - int(reuse_len) <= _BRANCH_SPILL_MIN_TAIL_TOKENS:
            return False
        total = sum(self._slot_ram_bytes(s) for s in self._slots)
        if total <= self.max_ram_bytes:
            return False
        if not self._spill_slot(slot):
            return False
        with contextlib.suppress(Exception):
            mx.clear_cache()
        return True

    def _maybe_spill(self) -> None:
        """Spill least-recent in-RAM slots to SSD until the RAM total fits the budget. The
        newest slot (index 0) always stays in RAM, so a multi-turn follow-up reuses it
        without a copy while inactive conversations wait on SSD. When a write fails the slot
        stays in RAM, as it would without L2, and spilling pauses for ``_SPILL_RETRY_S``: a
        full disk would otherwise cost a failed multi-hundred-MB write on every request.
        The memory guard still sheds under pressure. Nothing here raises."""
        if (self.max_ram_bytes <= 0 or self._spill is None
                or self._clock() < self._spill_paused_until):
            return
        sizes = {id(s): self._slot_ram_bytes(s) for s in self._slots}
        total = sum(sizes.values())
        freed = False
        for slot in self._slots[:0:-1]:          # least-recent first; a copy, never index 0
            if total <= self.max_ram_bytes:
                break
            nbytes = sizes[id(slot)]
            if slot.spilled or not nbytes or slot.borrowed is not None:
                continue
            if not self._spill_slot(slot):
                break
            total -= nbytes
            freed = True
        if freed:
            with contextlib.suppress(Exception):
                mx.clear_cache()

    # -- L2 SSD spill --
    #
    # Every write and read below catches its own failures: a full disk or a deleted directory
    # must cost one cached conversation, never a request (acquire() runs before the server's
    # error handling). A reload reads into RAM everything it will use and then deletes the
    # file, so nothing still in use depends on a file a later spill, reset or cleaner removes.
    def _spill_paths(self, sid: int) -> tuple[str, str]:
        return (os.path.join(self._spill.path, f"target_cache_{sid}.safetensors"),
                os.path.join(self._spill.path, f"ctx_cache_{sid}.safetensors"))

    def _checkpoint_spill_path(self, sid: int) -> str:
        return os.path.join(self._spill.path, f"checkpoint_cache_{sid}.safetensors")

    def _spill_header(self, slot: _Slot, kind: str) -> dict:
        """What a spill file must say about itself to be reloaded into ``slot``."""
        return {"format": _SPILL_FORMAT, "kind": kind, "owner": self._spill_owner,
                "sid": slot.sid, "n_tokens": len(slot.tokens),
                "tokens_sha256": _tokens_digest(slot.tokens), "ident": self.spill_ident}

    def _check_header(self, manifest: dict, slot: _Slot, kind: str) -> None:
        for key, want in self._spill_header(slot, kind).items():
            if manifest.get(key) != want:
                raise _SpillMismatch(f"spill file is not this slot's ({key} differs)")

    def _remove_spill_files(self, *paths: str, partial: bool = False) -> None:
        for p in paths:
            for q in (p, *(glob.glob(glob.escape(p) + ".tmp*") if partial else ())):
                with contextlib.suppress(OSError):
                    os.remove(q)

    def _spill_failed(self, kind: str, err: BaseException, consequence: str) -> None:
        """Count a failed spill write or reload, and log the first of each kind and type."""
        self.spill_stats[f"{kind}_failures"] += 1
        self.spill_last_error = f"{kind}: {type(err).__name__}: {err}"
        key = (kind, type(err).__name__)
        if key in self._spill_logged:
            return
        self._spill_logged.add(key)
        self._say(f"prefix cache: SSD {kind} failed ({type(err).__name__}: {err}); "
                  f"{consequence}. Repeats are counted in /metrics prefix_cache.spill.")

    def _say(self, msg: str) -> None:
        with contextlib.suppress(Exception):     # a closed stderr must not fail a request
            self._log(msg)

    def _pack_dcache_snap(self, dsnap: dict | None, arrs: dict[str, mx.array]):
        if not isinstance(dsnap, dict):
            return None
        return {
            "end": int(dsnap["end"]),
            "layers": [
                [_pack_tree(k, f"dc.{i}.k", arrs),
                 _pack_tree(v, f"dc.{i}.v", arrs),
                 int(off),
                 ms]
                for i, (k, v, off, ms) in enumerate(dsnap.get("layers", ()))
            ],
            "tail_proj": _pack_tree(dsnap.get("tail_proj"), "dc.tail", arrs),
        }

    def _unpack_dcache_snap(self, desc, arrs: dict[str, mx.array]) -> dict | None:
        if not isinstance(desc, dict):
            return None
        layers = [
            (_unpack_tree(kd, arrs), _unpack_tree(vd, arrs), int(off), ms)
            for kd, vd, off, ms in desc.get("layers", ())
        ]
        tp = _unpack_tree(desc.get("tail_proj"), arrs)
        return {"end": int(desc["end"]), "layers": layers, "tail_proj": tp}

    def _save_checkpoint_spill(self, slot: _Slot) -> bool:
        """Write a checkpoint slot (boundary snapshot + rungs) to its spill file and drop its
        arrays from RAM. On any failure the slot is left as it was (still in RAM), partial
        files are removed, and this returns False. Never raises."""
        path = self._checkpoint_spill_path(slot.sid)
        t0 = self._clock()
        try:
            arrs: dict[str, mx.array] = {}
            snap, snap_ctx = slot.snapshot
            snap_desc = [[_pack_tree(state, f"s.{i}", arrs), meta]
                         for i, (state, meta) in enumerate(snap)]
            ctx_desc = None
            if snap_ctx is not None:
                ctx_desc = [[_pack_tree(k, f"c.{i}.k", arrs), _pack_tree(v, f"c.{i}.v", arrs)]
                            for i, (k, v) in enumerate(snap_ctx)]
            dc_desc = self._pack_dcache_snap(slot.dcache_snap, arrs)
            rungs_desc = {str(pos): [[layer_idx, _pack_tree(state, f"r.{pos}.{layer_idx}", arrs),
                                      meta] for layer_idx, state, meta in cap]
                          for pos, cap in slot.rungs.items()}
            manifest = {**self._spill_header(slot, "checkpoint"), "snap": snap_desc,
                        "ctx": ctx_desc, "dcache_snap": dc_desc, "rungs": rungs_desc,
                        "nontrim": slot.nontrim}
            # safetensors requires at least one tensor; all real checkpoints have tensors,
            # but keep a 1-byte sentinel fallback for degenerate unit-test caches.
            if not arrs:
                arrs["__empty__"] = mx.zeros((1,), dtype=mx.uint8)
            meta = {"manifest": json.dumps(manifest)}
            self._spill.ensure()
            mx.save_safetensors(path, arrs, metadata=meta)
            os.chmod(path, 0o600)
            nbytes = os.path.getsize(path)
        except Exception as e:  # noqa: BLE001
            self._remove_spill_files(path, partial=True)
            self._spill_failed("spill", e, f"keeping that conversation in RAM and pausing "
                               f"spills for {_SPILL_RETRY_S:.0f} s")
            return False
        with self._state_lock:
            slot.rung_positions = sorted(slot.rungs)
            slot.snapshot = None
            slot.dcache_snap = None
            slot.rungs = {}
            slot.spilled = True
            slot.spill_in_l2 = True
            self.spill_stats["spills"] += 1
            self.spill_stats["bytes_written"] += nbytes
            self.spill_stats["spill_seconds"] += max(0.0, self._clock() - t0)
        return True

    def _load_checkpoint_spill(self, slot: _Slot, fold: bool = False) -> bool:
        """Read a spilled checkpoint slot back into RAM and delete its file (except for
        persistent static-prefix entries, which stay on disk across restarts). False if the
        file is missing, unreadable or not this slot's: the caller treats that as a miss
        and drops the slot. Never raises. ``fold``: the slot is about to become rungs of
        another (see :meth:`checkpoint`), so only its rungs and non-trimmable layer states
        are read; the rest of its snapshot is never used."""
        if slot.persistent and not slot.spill_in_l2:
            return self._load_persistent_slot(slot, fold=fold)
        path = self._checkpoint_spill_path(slot.sid)
        t0 = self._clock()
        try:
            arrs, meta = mx.load(path, return_metadata=True)
            manifest = json.loads((meta or {})["manifest"])
            self._check_header(manifest, slot, "checkpoint")
            if sorted(int(p) for p in manifest["rungs"]) != slot.rung_positions:
                raise _SpillMismatch("spill file is not this slot's (rung positions differ)")
            snap = [(_unpack_tree(state_desc, arrs), layer_meta)
                    for state_desc, layer_meta in manifest["snap"]]
            ctx_desc = manifest["ctx"]
            snap_ctx = (None if ctx_desc is None else
                        [(_unpack_tree(k_desc, arrs), _unpack_tree(v_desc, arrs))
                         for k_desc, v_desc in ctx_desc])
            dsnap = (None if fold else self._unpack_dcache_snap(manifest.get("dcache_snap"), arrs))
            rungs = {int(pos_s): [(int(layer_idx), _unpack_tree(state_desc, arrs), layer_meta)
                                  for layer_idx, state_desc, layer_meta in cap_desc]
                     for pos_s, cap_desc in manifest["rungs"].items()}
            # read what will be used now (mx.load is lazy): the file is deleted below
            used = ([snap[i][0] for i in slot.nontrim] if fold
                    else [[s for s, _ in snap], snap_ctx,
                          None if dsnap is None else (
                              [(k, v) for k, v, _, _ in dsnap["layers"]], dsnap["tail_proj"])])
            _eval_tree([used, [[s for _, s, _ in cap] for cap in rungs.values()]])
        except Exception as e:  # noqa: BLE001
            self._remove_spill_files(path)
            self._spill_failed("reload", e, "treating it as a miss")
            return False
        self._remove_spill_files(path)       # in RAM again; a later spill rewrites it
        with self._state_lock:
            slot.snapshot = (snap, snap_ctx)
            slot.dcache_snap = dsnap
            slot.rungs = rungs
            slot.rung_positions = sorted(rungs)
            slot.spilled = False
            slot.spill_in_l2 = False
            self.spill_stats["reloads"] += 1
            self.spill_stats["reload_seconds"] += max(0.0, self._clock() - t0)
        return True

    # -- persistent cross-restart static-prefix cache --
    def _persist_key(self, tokens: list[int]) -> str:
        """Content+environment key binding tokens, format version, and full persist_ident
        (model, revisions, drafter, quantization, chat template, MLX versions)."""
        payload = json.dumps(
            {"format": _PERSIST_FORMAT, "ident": self.persist_ident,
             "tokens_sha256": _tokens_digest(tokens)},
            sort_keys=True, default=str,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    def _persist_dir_bytes(self) -> int:
        if not self.persist_dir or not os.path.isdir(self.persist_dir):
            return 0
        total = 0
        try:
            for name in os.listdir(self.persist_dir):
                if name.startswith("persist_") and (
                        name.endswith(".meta.json") or name.endswith(".safetensors")):
                    with contextlib.suppress(OSError):
                        total += os.path.getsize(os.path.join(self.persist_dir, name))
        except OSError:
            pass
        return total

    def _persist_paths(self, key: str) -> tuple[str, str]:
        return (os.path.join(self.persist_dir, f"persist_{key}.meta.json"),
                os.path.join(self.persist_dir, f"persist_{key}.safetensors"))

    def _persist_files_exist(self, key: str | None) -> bool:
        if not self.persist_dir or not key:
            return False
        mpath, spath = self._persist_paths(key)
        return os.path.isfile(mpath) and os.path.isfile(spath)

    def _init_persist_dir(self) -> None:
        try:
            os.makedirs(self.persist_dir, mode=0o700, exist_ok=True)
            self._prune_persist_dir()
            entries = []
            for name in os.listdir(self.persist_dir):
                if not (name.startswith("persist_") and name.endswith(".meta.json")):
                    continue
                mpath = os.path.join(self.persist_dir, name)
                if not os.path.isfile(mpath):
                    continue
                try:
                    entries.append((os.path.getmtime(mpath), mpath))
                except OSError:
                    continue
            entries.sort(key=lambda t: -t[0])
            loaded_lens = []
            limit = min(self.max_persist_slots, self.max_slots)
            for _, mpath in entries:
                key = os.path.basename(mpath)[len("persist_"):-len(".meta.json")]
                spath = os.path.join(self.persist_dir, f"persist_{key}.safetensors")
                if not os.path.isfile(spath):
                    continue
                try:
                    with open(mpath, encoding="utf-8") as f:
                        manifest = json.load(f)
                    if (manifest.get("format") != _PERSIST_FORMAT
                            or manifest.get("kind") != "persistent_checkpoint"
                            or manifest.get("ident") != self.persist_ident):
                        continue
                    tokens = manifest.get("tokens")
                    if (not isinstance(tokens, list)
                            or len(tokens) < self.min_persist_tokens
                            or _tokens_digest(tokens) != manifest.get("tokens_sha256")
                            or self._persist_key(tokens) != key):
                        continue
                except Exception:  # noqa: BLE001 — skip unreadable entry
                    continue
                self._persisted_keys.add(key)
                nontrim = list(manifest.get("nontrim") or ())
                self._persist_index[key] = (list(tokens), nontrim)
                if len(loaded_lens) < limit:
                    slot = _Slot(tokens, None, None, self._next_sid, snapshot=None,
                                 nontrim=nontrim,
                                 persistent=True, persist_key=key, is_checkpoint=True)
                    slot.spilled = True
                    self._next_sid += 1
                    self._slots.append(slot)
                    loaded_lens.append(len(tokens))
            if loaded_lens:
                self._say(f"prefix cache: loaded {len(loaded_lens)} persistent static "
                          f"prefix(es) from {self.persist_dir} (tokens: {loaded_lens})")
        except Exception as e:  # noqa: BLE001 — optional persistence must never break startup
            self._say(f"prefix cache: persistent cache disabled, can't use "
                      f"{self.persist_dir!r} ({type(e).__name__}: {e})")
            self.persist_dir = None

    def _ensure_matching_persistent_slot(self, prompt_ids: list[int]) -> None:
        """Re-attach a zero-RAM disk-backed persistent slot when a persisted static prefix
        matches ``prompt_ids`` better than any live slot (e.g. after a folded conversation
        slot was LRU-evicted, shed, or reset)."""
        _, cur_best_len, _, _ = self._best_match(prompt_ids)
        best_item = None
        for key, (tokens, nontrim) in list(self._persist_index.items()):
            n = len(tokens)
            if (n <= cur_best_len or n < self.min_reuse or n >= len(prompt_ids)
                    or prompt_ids[:n] != tokens):
                continue
            if not self._persist_files_exist(key):
                self._persisted_keys.discard(key)
                self._persist_index.pop(key, None)
                continue
            if any(s.is_checkpoint and s.tokens == tokens for s in self._slots):
                continue
            if best_item is None or n > len(best_item[1]):
                best_item = (key, tokens, nontrim)
        if best_item is None:
            return
        key, tokens, nontrim = best_item
        slot = _Slot(list(tokens), None, None, self._next_sid, snapshot=None,
                     nontrim=list(nontrim), persistent=True, persist_key=key,
                     is_checkpoint=True)
        slot.spilled = True
        self._next_sid += 1
        with self._state_lock:
            self._slots.append(slot)
            evicted = []
            while len(self._slots) > self.max_slots:
                # Evict the least-recent non-newly-added slot (keep our newly attached slot).
                idx = len(self._slots) - 2 if len(self._slots) >= 2 else 0
                evicted.append(self._slots.pop(idx))
        for ev in evicted:
            self._evict(ev)

    def can_persist(self, pos: int, prompt_ids: list[int]) -> bool:
        """True if ``prompt_ids[:pos]`` qualifies for persistent cross-restart caching and is
        not already saved on disk."""
        if not self.persist_dir or not self.checkpoint_mode or pos < self.min_persist_tokens:
            return False
        if pos > len(prompt_ids):
            return False
        key = self._persist_key(prompt_ids[:pos])
        return key not in self._persisted_keys or not self._persist_files_exist(key)

    def persist_prefix(self, cache, ctx, pos: int, prompt_ids: list[int]) -> bool:
        """Atomically persist a static prefix checkpoint ``prompt_ids[:pos]`` to
        ``persist_dir`` so future restarts skip the cold prefill. Never raises."""
        if not self.persist_dir or not self.checkpoint_mode or pos < self.min_persist_tokens:
            return False
        tokens = list(prompt_ids[:pos])
        sha = _tokens_digest(tokens)
        key = self._persist_key(tokens)
        mpath, spath = self._persist_paths(key)
        tmp_s = os.path.join(self.persist_dir, f"persist_{key}.tmp.{os.getpid()}.safetensors")
        tmp_m = os.path.join(self.persist_dir, f"persist_{key}.tmp.{os.getpid()}.meta.json")
        try:
            snap, snap_ctx = _snapshot(cache, ctx, borrow_kv=False)
            dsnap = _extract_dcache_snap(ctx)
            nontrim = [i for i, c in enumerate(cache) if not _layer_trimmable(c)]
            arrs: dict[str, mx.array] = {}
            snap_desc = [[_pack_tree(state, f"s.{i}", arrs), meta]
                         for i, (state, meta) in enumerate(snap)]
            ctx_desc = None
            if snap_ctx is not None:
                ctx_desc = [[_pack_tree(k, f"c.{i}.k", arrs), _pack_tree(v, f"c.{i}.v", arrs)]
                            for i, (k, v) in enumerate(snap_ctx)]
            dc_desc = self._pack_dcache_snap(dsnap, arrs)
            if not arrs:
                arrs["__empty__"] = mx.zeros((1,), dtype=mx.uint8)
            manifest = {
                "format": _PERSIST_FORMAT,
                "kind": "persistent_checkpoint",
                "n_tokens": len(tokens),
                "tokens_sha256": sha,
                "tokens": tokens,
                "ident": self.persist_ident,
                "snap": snap_desc,
                "ctx": ctx_desc,
                "dcache_snap": dc_desc,
                "nontrim": nontrim,
            }
            os.makedirs(self.persist_dir, mode=0o700, exist_ok=True)
            mx.save_safetensors(tmp_s, arrs)
            os.chmod(tmp_s, 0o600)
            with open(tmp_m, "w", encoding="utf-8") as f:
                json.dump(manifest, f)
            os.chmod(tmp_m, 0o600)
            entry_bytes = os.path.getsize(tmp_s) + os.path.getsize(tmp_m)
            if self.max_persist_bytes > 0 and entry_bytes > self.max_persist_bytes:
                self._remove_spill_files(tmp_s, tmp_m)
                self._say(f"prefix cache: skipped persisting static prefix "
                          f"({entry_bytes / 1e6:.1f} MB exceeds cap "
                          f"{self.max_persist_bytes / 1e6:.1f} MB)")
                return False
            os.replace(tmp_s, spath)
            os.replace(tmp_m, mpath)
            nbytes = os.path.getsize(spath)
            self._persisted_keys.add(key)
            self._persist_index[key] = (list(tokens), list(nontrim))
            self._prune_persist_dir()
            self._say(f"prefix cache: persisted static prefix ({len(tokens)} tok, "
                      f"{nbytes / 1e6:.0f} MB)")
            return True
        except Exception as e:  # noqa: BLE001 — never fail a request on disk errors
            self._remove_spill_files(tmp_s, tmp_m)
            self._spill_failed("spill", e, "continuing without persisting static prefix")
            return False

    def _prune_persist_dir(self) -> None:
        if not self.persist_dir:
            return
        try:
            names = set(os.listdir(self.persist_dir))
            metas = []
            meta_keys = set()
            for name in names:
                if name.startswith("persist_") and name.endswith(".meta.json"):
                    key = name[len("persist_"):-len(".meta.json")]
                    meta_keys.add(key)
                    mpath, spath = self._persist_paths(key)
                    if not os.path.isfile(spath):
                        self._remove_spill_files(mpath)
                        self._persisted_keys.discard(key)
                        self._persist_index.pop(key, None)
                        continue
                    try:
                        with open(mpath, encoding="utf-8") as f:
                            manifest = json.load(f)
                        fmt = manifest.get("format")
                        if (manifest.get("kind") == "persistent_checkpoint"
                                and isinstance(fmt, int) and fmt < _PERSIST_FORMAT):
                            self._remove_spill_files(mpath, spath)
                            self._persisted_keys.discard(key)
                            self._persist_index.pop(key, None)
                            continue
                    except Exception:  # noqa: BLE001 — unreadable manifests don't block pruning
                        pass
                    with contextlib.suppress(OSError):
                        mtime = os.path.getmtime(mpath)
                        sz = os.path.getsize(mpath) + os.path.getsize(spath)
                        metas.append((mtime, key, mpath, spath, sz))
            # Sweep orphaned safetensors files that have no matching metadata manifest.
            for name in names:
                if name.startswith("persist_") and name.endswith(".safetensors") and ".tmp." not in name:
                    key = name[len("persist_"):-len(".safetensors")]
                    if key not in meta_keys:
                        self._remove_spill_files(os.path.join(self.persist_dir, name))
                        self._persisted_keys.discard(key)
                        self._persist_index.pop(key, None)
            metas.sort(key=lambda t: -t[0])
            kept = 0
            total_bytes = 0
            for _, key, mpath, spath, sz in metas:
                over_slots = kept >= self.max_persist_slots
                over_bytes = self.max_persist_bytes > 0 and (total_bytes + sz > self.max_persist_bytes)
                if over_slots or over_bytes:
                    self._remove_spill_files(mpath, spath)
                    self._persisted_keys.discard(key)
                    self._persist_index.pop(key, None)
                else:
                    kept += 1
                    total_bytes += sz
        except OSError:
            pass

    def _load_persistent_slot(self, slot: _Slot, fold: bool = False) -> bool:
        """Load a persistent static-prefix slot WITHOUT deleting its files on disk."""
        if not self.persist_dir or not slot.persist_key:
            return False
        mpath, spath = self._persist_paths(slot.persist_key)
        t0 = self._clock()
        try:
            with open(mpath, encoding="utf-8") as f:
                manifest = json.load(f)
            if (manifest.get("format") != _PERSIST_FORMAT
                    or manifest.get("kind") != "persistent_checkpoint"
                    or manifest.get("ident") != self.persist_ident
                    or manifest.get("n_tokens") != len(slot.tokens)
                    or manifest.get("tokens_sha256") != _tokens_digest(slot.tokens)
                    or self._persist_key(slot.tokens) != slot.persist_key):
                raise _SpillMismatch("persistent prefix manifest mismatch")
            arrs = mx.load(spath)
            snap = [(_unpack_tree(state_desc, arrs), layer_meta)
                    for state_desc, layer_meta in manifest["snap"]]
            ctx_desc = manifest["ctx"]
            snap_ctx = (None if ctx_desc is None else
                        [(_unpack_tree(k_desc, arrs), _unpack_tree(v_desc, arrs))
                         for k_desc, v_desc in ctx_desc])
            dsnap = (None if fold else self._unpack_dcache_snap(manifest.get("dcache_snap"), arrs))
            used = ([snap[i][0] for i in slot.nontrim] if fold
                    else [[s for s, _ in snap], snap_ctx,
                          None if dsnap is None else (
                              [(k, v) for k, v, _, _ in dsnap["layers"]], dsnap["tail_proj"])])
            _eval_tree(used)
        except Exception as e:  # noqa: BLE001
            # Out of the index, so it is not tried again and can_persist() lets the next prefill
            # of this prefix rewrite it; a corrupt file used to cost every session a cold one.
            with self._state_lock:
                self._persisted_keys.discard(slot.persist_key)
                self._persist_index.pop(slot.persist_key, None)
            passing = isinstance(e, (OSError, MemoryError)) or (
                isinstance(e, RuntimeError) and _safetensors_intact(spath))
            if not passing:
                # Bad content: left on disk it would be indexed again by the next start and
                # count against the persist_dir limits. MLX raises RuntimeError for that and for
                # running out of memory alike, so the file itself is asked.
                self._remove_spill_files(mpath, spath)
            self._spill_failed("reload", e, "treating persistent prefix as a miss")
            return False
        with contextlib.suppress(OSError):
            os.utime(mpath, None)
        with self._state_lock:
            slot.snapshot = (snap, snap_ctx)
            slot.dcache_snap = dsnap
            slot.rungs = {}
            slot.rung_positions = []
            slot.spilled = False
            slot.spill_in_l2 = False
            self.persist_reloads += 1
            self.spill_stats["reloads"] += 1
            self.spill_stats["reload_seconds"] += max(0.0, self._clock() - t0)
        return True

    def _save_spill(self, slot: _Slot) -> bool:
        """Trim-mode counterpart of :meth:`_save_checkpoint_spill`, same contract: target KV
        via mlx-lm's ``save_prompt_cache``, drafter ctx as safetensors."""
        tpath, cpath = self._spill_paths(slot.sid)
        t0 = self._clock()
        try:
            from mlx_lm.models.cache import save_prompt_cache

            meta = {"manifest": json.dumps(self._spill_header(slot, "trim"))}
            arrs = {}
            for i, c in enumerate(slot.ctx or ()):
                if c.k is not None:
                    arrs[f"{i}.k"], arrs[f"{i}.v"] = c.k, c.v
            meta["has_ctx"] = "1" if arrs else "0"      # so a reload notices it went missing
            self._spill.ensure()
            save_prompt_cache(tpath, slot.cache, metadata=meta)
            os.chmod(tpath, 0o600)
            nbytes = os.path.getsize(tpath)
            if arrs:
                mx.save_safetensors(cpath, arrs, metadata=meta)
                os.chmod(cpath, 0o600)
                nbytes += os.path.getsize(cpath)
        except Exception as e:  # noqa: BLE001
            self._remove_spill_files(tpath, cpath, partial=True)
            self._spill_failed("spill", e, f"keeping that conversation in RAM and pausing "
                               f"spills for {_SPILL_RETRY_S:.0f} s")
            return False
        with self._state_lock:
            slot.cache = slot.ctx = None
            slot.spilled = True
            slot.spill_in_l2 = True
            self.spill_stats["spills"] += 1
            self.spill_stats["bytes_written"] += nbytes
            self.spill_stats["spill_seconds"] += max(0.0, self._clock() - t0)
        return True

    def _load_spill(self, slot: _Slot):
        """Trim-mode counterpart of :meth:`_load_checkpoint_spill`: ``(cache, ctx)`` back in
        RAM, or ``(None, None)`` (a miss) on any failure. Never raises."""
        tpath, cpath = self._spill_paths(slot.sid)
        t0 = self._clock()
        try:
            from mlx_lm.models.cache import load_prompt_cache

            cache, meta = load_prompt_cache(tpath, return_metadata=True)
            self._check_header(json.loads(meta["manifest"]), slot, "trim")
            ctx = None
            if self.make_ctx is not None:
                ctx = self.make_ctx()
                if meta.get("has_ctx") == "1":
                    arrs, cmeta = mx.load(cpath, return_metadata=True)
                    self._check_header(json.loads(cmeta["manifest"]), slot, "trim")
                    for i, c in enumerate(ctx):
                        if f"{i}.k" in arrs:
                            c.k, c.v = arrs[f"{i}.k"], arrs[f"{i}.v"]
            _eval_tree([[getattr(c, "state", None) for c in cache],
                        [(c.k, c.v) for c in ctx or ()]])
        except Exception as e:  # noqa: BLE001
            self._remove_spill_files(tpath, cpath)
            self._spill_failed("reload", e, "treating it as a miss")
            return None, None
        self._remove_spill_files(tpath, cpath)
        with self._state_lock:
            slot.cache, slot.ctx = cache, ctx     # back in RAM
            slot.spilled = False
            slot.spill_in_l2 = False
            self.spill_stats["reloads"] += 1
            self.spill_stats["reload_seconds"] += max(0.0, self._clock() - t0)
        return cache, ctx

    def _clear_spill_files(self) -> None:
        if self._spill is not None:
            self._spill.clear()
