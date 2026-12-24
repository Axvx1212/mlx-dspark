#!/usr/bin/env python3
"""
Local parallel-aware MLX pool router for T3 Code / Pi / OpenAI / Anthropic clients.

Listens on 127.0.0.1:18128 (default) and dynamically routes requests across all
running `mlx-dspark serve` instances (:18129, :18130, :18131, ...):
  - Auto-discovers any user-owned `mlx-dspark serve` process on any port
  - Routes by requested model ID (supports multiple distinct models & N replicas each)
  - Least-busy + conversation prefix-cache-sticky scheduling so concurrent T3 threads
    fan out across parallel instances while multi-turn chats reuse prefix caches
  - True zero-buffering SSE streaming for OpenAI (/v1/chat/completions, /v1/responses)
    and Anthropic (/v1/messages) APIs
  - Keeps the `inkling-local` provider in ~/.local/share/inkling-t3/agent/models.json in
    sync with the deployed models (merged in place: every other provider and key is kept),
    and, opt-in (MLX_ROUTER_EXTRA_MODELS_JSON, install_router.sh --sync-pi-agent), in Pi's
    own ~/.pi/agent/models.json too
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anyio
import httpx
import uvicorn
from fan_control import FanControl
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

ROUTER_HOST = os.environ.get("MLX_ROUTER_HOST", "127.0.0.1")
ROUTER_PORT = int(os.environ.get("MLX_ROUTER_PORT", "18128"))
PI_MODELS_PATH = Path(
    os.environ.get(
        "MLX_ROUTER_PI_MODELS_JSON",
        str(Path.home() / ".local/share/inkling-t3/agent/models.json"),
    )
)
# Opt-in: more models.json files to merge the `inkling-local` provider into, separated by
# os.pathsep. T3 Code's Pi reads ~/.pi/agent/models.json, which the router leaves alone by
# default; `install_router.sh --sync-pi-agent` sets this to that file. Same merge rules.
EXTRA_MODELS_PATHS = [
    Path(p).expanduser()
    for p in os.environ.get("MLX_ROUTER_EXTRA_MODELS_JSON", "").split(os.pathsep)
    if p.strip()
]
PROVIDER_ID = "inkling-local"
# Hand-added keys (a thinkingLevelMap, say) on inkling-local models that are not deployed right
# now, per synced file, so a model that leaves the catalog gets them back when it returns. The
# router's own state; models.json only ever lists the models being served.
MODEL_EXTRAS_PATH = Path(
    os.environ.get(
        "MLX_ROUTER_MODEL_EXTRAS_JSON",
        str(Path.home() / ".local/share/inkling-mlx/router-model-extras.json"),
    )
)
DISCOVERY_INTERVAL_S = float(os.environ.get("MLX_ROUTER_POLL_S", "1.5"))
SCAN_PORT_START = 18129
SCAN_PORT_END = 18160

HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)


@dataclass
class Backend:
    port: int
    pid: int | None = None
    status: str = "unknown"
    model: str = ""
    mode: str = ""
    drafter: str | None = None
    precision: str | None = None
    context_window: int = 65536
    max_output_tokens: int = 32768
    supports_reasoning: bool = True
    max_batch: int = 1
    reported_active: int = 0
    reported_queued: int = 0
    in_flight: int = 0
    last_used: float = 0.0
    last_ok: float = 0.0
    consecutive_failures: int = 0

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def is_ready(self) -> bool:
        return self.status == "ok" and bool(self.model) and self.consecutive_failures < 2

    @property
    def effective_load(self) -> int:
        return max(self.in_flight, self.reported_active) + self.reported_queued


class PoolState:
    def __init__(self) -> None:
        self.backends: dict[int, Backend] = {}
        self.sticky_affinity: dict[str, tuple[int, float]] = {}  # prefix_key -> (port, ts)
        self.known_models: dict[str, dict[str, Any]] = {}  # model_id -> metadata
        # path -> (provider digest, file stat) at the last sync: skip until either changes
        self.models_json_seen: dict[Path, tuple[str, Any]] = {}
        self.model_extras: dict[str, dict[str, dict[str, Any]]] | None = None  # lazy, see sync
        self.lock = asyncio.Lock()
        self.probe_client: httpx.AsyncClient | None = None
        self.proxy_client: httpx.AsyncClient | None = None
        self._rr_counter = 0

    def discover_candidate_ports(self) -> set[int]:
        """Find all ports from running `mlx-dspark serve` processes (owned by current UID)."""
        ports: set[int] = set()
        uid = os.getuid()
        try:
            out = subprocess.check_output(
                ["/bin/ps", "-u", str(uid), "-o", "pid=,command="],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=1.5,
            )
            for line in out.splitlines():
                if ("mlx-dspark" in line or "mlx_dspark" in line) and " serve" in line:
                    m = re.search(r"--port(?:=|\s+)(\d+)", line)
                    if m:
                        p = int(m.group(1))
                        if p != ROUTER_PORT:
                            ports.add(p)
                    else:
                        ports.add(8080)
        except Exception:
            pass
        # Always probe primary default port + any already-tracked ports
        ports.add(18129)
        ports.update(self.backends.keys())
        return ports

    async def probe_port(self, port: int) -> tuple[int, dict[str, Any] | None]:
        assert self.probe_client is not None
        try:
            resp = await self.probe_client.get(f"http://127.0.0.1:{port}/health", timeout=0.9)
            if resp.status_code == 200:
                return port, resp.json()
        except Exception:
            pass
        return port, None

    async def refresh(self) -> None:
        ports = sorted(self.discover_candidate_ports())
        results = await asyncio.gather(*(self.probe_port(p) for p in ports))
        now = time.monotonic()

        async with self.lock:
            live_ports: set[int] = set()
            for port, health in results:
                if health is None:
                    existing = self.backends.get(port)
                    if existing and existing.in_flight == 0:
                        self.backends.pop(port, None)
                    elif existing:
                        existing.status = "offline"
                    continue

                live_ports.add(port)
                b = self.backends.get(port)
                if b is None:
                    b = Backend(port=port)
                    self.backends[port] = b

                b.status = str(health.get("status") or "unknown")
                b.pid = health.get("pid")
                b.model = str(health.get("model") or "")
                b.mode = str(health.get("mode") or "")
                b.drafter = health.get("drafter")
                turbo = health.get("turbo") or {}
                b.precision = turbo.get("precision") if isinstance(turbo, dict) else None
                b.context_window = int(health.get("context_window") or 65536)
                b.max_output_tokens = int(health.get("max_output_tokens") or 32768)
                b.supports_reasoning = bool(health.get("supports_reasoning_effort", True)) or (
                    health.get("thinking_default") == "on"
                )
                b.max_batch = max(1, int(health.get("max_batch") or 1))
                b.reported_active = max(0, int(health.get("active_requests") or 0))
                b.reported_queued = max(0, int(health.get("queued_requests") or 0))
                if b.status == "ok":
                    b.last_ok = now
                    b.consecutive_failures = 0

            # Drop vanished ports with no active streams
            for p in list(self.backends.keys()):
                if p not in live_ports and self.backends[p].in_flight == 0:
                    self.backends.pop(p, None)

            # Prune stale sticky entries (> 30 min)
            cutoff = now - 1800.0
            self.sticky_affinity = {
                k: v for k, v in self.sticky_affinity.items() if v[1] >= cutoff and v[0] in self.backends
            }

            # Update known deployed models catalog (never clear during brief restarts)
            ready_by_model: dict[str, list[Backend]] = {}
            for b in sorted(self.backends.values(), key=lambda x: x.port):
                if b.is_ready:
                    ready_by_model.setdefault(b.model, []).append(b)

            if ready_by_model:
                new_known: dict[str, dict[str, Any]] = {}
                for model_id, group in ready_by_model.items():
                    rep = group[0]
                    ctx_win = max(x.context_window for x in group)
                    raw_max_out = max(x.max_output_tokens for x in group)
                    new_known[model_id] = {
                        "id": model_id,
                        "mode": rep.mode or "dflash",
                        "precision": rep.precision,
                        "context_window": ctx_win,
                        "max_output_tokens": effective_max_tokens(ctx_win, raw_max_out),
                        "reasoning": any(x.supports_reasoning for x in group),
                        "replicas": len(group),
                        "ports": [x.port for x in group],
                    }
                self.known_models = new_known
                self._sync_pi_models_json_locked()

    def _sync_pi_models_json_locked(self) -> None:
        if not self.known_models:
            return
        provider = inkling_provider(self.known_models)
        digest = hashlib.sha256(json.dumps(provider, sort_keys=True).encode("utf-8")).hexdigest()
        if self.model_extras is None:
            self.model_extras = _load_model_extras(MODEL_EXTRAS_PATH)
        extras_before = json.dumps(self.model_extras, sort_keys=True)
        for path in [PI_MODELS_PATH, *EXTRA_MODELS_PATHS]:
            seen = (digest, _stat_key(path))
            if self.models_json_seen.get(path) == seen:
                continue                      # same catalog, file untouched since last time
            remembered = self.model_extras.setdefault(os.path.realpath(path), {})
            try:
                outcome = sync_models_json(path, PROVIDER_ID, provider, remembered)
            except Exception as e:  # noqa: BLE001 — a sync failure must never stop routing
                outcome = f"failed: {e}"
            # recorded whatever happened: a failure is retried when the catalog or the file
            # changes, not every poll (the log would fill every 1.5 s)
            self.models_json_seen[path] = (digest, _stat_key(path))
            if outcome == "written":
                print(f"[mlx-router] synced {PROVIDER_ID} in {path} with models: "
                      f"{[m['id'] for m in provider['models']]}", flush=True)
            elif outcome != "unchanged":
                print(f"[mlx-router] warn: {PROVIDER_ID} not synced into {path}: {outcome}",
                      file=sys.stderr, flush=True)
        self.model_extras = {k: v for k, v in self.model_extras.items() if v}
        if json.dumps(self.model_extras, sort_keys=True) != extras_before:
            try:
                _write_json_atomic(MODEL_EXTRAS_PATH, self.model_extras)
            except Exception as e:  # noqa: BLE001
                print(f"[mlx-router] warn: could not save {MODEL_EXTRAS_PATH}: {e}",
                      file=sys.stderr, flush=True)

    async def acquire_backend(
        self,
        requested_model: str | None,
        prefix_key: str | None,
        exclude_ports: set[int] | None = None,
    ) -> tuple[Backend | None, str | None]:
        """Select the least-busy matching ready backend (preferring sticky prefix-cache affinity
        when that backend is free) and atomically increment `in_flight`."""
        exclude = exclude_ports or set()
        pinned_port: int | None = None
        clean_model = requested_model

        # Optional explicit port pin syntax: `Inkling-2-Mini@18130`
        if requested_model and "@" in requested_model:
            base, suffix = requested_model.rsplit("@", 1)
            if suffix.isdigit():
                pinned_port = int(suffix)
                clean_model = base

        async with self.lock:
            ready = [b for b in self.backends.values() if b.is_ready and b.port not in exclude]
            if not ready:
                return None, clean_model

            if pinned_port is not None:
                pinned = [b for b in ready if b.port == pinned_port]
                candidates = pinned if pinned else []
            elif clean_model:
                want = clean_model.lower()
                exact = [b for b in ready if b.model.lower() == want]
                if exact:
                    candidates = exact
                else:
                    # Handle legacy/alias model slugs (e.g. inkling-2-mini-atomicchat) when
                    # all deployed replicas serve one Inkling model
                    distinct = {b.model for b in ready}
                    if len(distinct) == 1:
                        candidates = ready
                    else:
                        partial = [b for b in ready if want in b.model.lower() or b.model.lower() in want]
                        candidates = partial if partial else ready
            else:
                candidates = ready

            if not candidates:
                return None, clean_model

            min_load = min(b.effective_load for b in candidates)
            least_busy = [b for b in candidates if b.effective_load == min_load]

            chosen: Backend | None = None
            if prefix_key and prefix_key in self.sticky_affinity:
                sticky_port, _ = self.sticky_affinity[prefix_key]
                for b in least_busy:
                    if b.port == sticky_port:
                        chosen = b
                        break

            if chosen is None:
                # Pick least-recently-used among least-busy replicas for clean fan-out
                least_busy.sort(key=lambda b: (b.last_used, b.port))
                chosen = least_busy[0]

            now = time.monotonic()
            chosen.in_flight += 1
            chosen.last_used = now
            if prefix_key:
                self.sticky_affinity[prefix_key] = (chosen.port, now)
            return chosen, clean_model

    async def release_backend(self, backend: Backend, failed: bool = False) -> None:
        async with self.lock:
            backend.in_flight = max(0, backend.in_flight - 1)
            if failed:
                backend.consecutive_failures += 1
            else:
                backend.consecutive_failures = 0


pool = PoolState()
fans = FanControl()


def inkling_provider(known_models: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The `inkling-local` provider block for Pi's models.json: one entry per deployed model."""
    models_list: list[dict[str, Any]] = []
    for model_id in sorted(known_models):
        info = known_models[model_id]
        mode_tag = (info.get("mode") or "mlx").upper()
        ctx_win = int(info.get("context_window") or 65536)
        models_list.append({
            "id": model_id,
            "name": f"{model_id} (MLX {mode_tag} · Auto Pool)",
            "reasoning": bool(info.get("reasoning", True)),
            "input": ["text"],
            "contextWindow": ctx_win,
            "maxTokens": effective_max_tokens(ctx_win, int(info.get("max_output_tokens") or 32768)),
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        })
    return {
        "baseUrl": f"http://{ROUTER_HOST}:{ROUTER_PORT}",
        "api": "anthropic-messages",
        "apiKey": "mlx-dspark",
        "models": models_list,
    }


# Provider keys a hand edit may own: written only when the file has none (the router does not
# check credentials, so any key works; never clobber one somebody set).
_PROVIDER_DEFAULT_ONLY = frozenset({"apiKey"})


# The keys the router writes on each model entry; anything else on an entry is a hand edit.
_ROUTER_MODEL_KEYS = frozenset({"id", "name", "reasoning", "input", "contextWindow",
                                "maxTokens", "cost"})


def _provider_models(doc: dict[str, Any] | None, provider_id: str) -> dict[str, dict]:
    """``{model id: entry}`` of ``provider_id`` in a parsed models.json (malformed parts and
    entries without a string id are ignored)."""
    providers = (doc or {}).get("providers")
    prov = providers.get(provider_id) if isinstance(providers, dict) else None
    models = prov.get("models") if isinstance(prov, dict) else None
    if not isinstance(models, list):
        return {}
    return {m["id"]: m for m in models if isinstance(m, dict) and isinstance(m.get("id"), str)}


def model_extras(doc: dict[str, Any] | None, provider_id: str) -> dict[str, dict[str, Any]]:
    """The hand-added keys on each of ``provider_id``'s model entries (``{}`` for none)."""
    return {mid: {k: v for k, v in m.items() if k not in _ROUTER_MODEL_KEYS}
            for mid, m in _provider_models(doc, provider_id).items()}


def merge_provider(doc: dict[str, Any] | None, provider_id: str, provider: dict[str, Any],
                   remembered: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """``doc`` (a parsed models.json, or None) with ``provider_id`` brought in line with
    ``provider``, everything else kept: other providers, top-level keys, keys on this provider
    the router does not write, and keys on a served model the router does not write (a
    hand-added ``thinkingLevelMap``, say). The model list itself is the router's: it lists the
    models being served. A served model missing from ``doc`` gets the hand-added keys
    ``remembered`` holds for it (what it carried before it left the catalog). Pure."""
    out = dict(doc or {})
    providers = dict(out.get("providers") or {})
    old = providers.get(provider_id)
    old = old if isinstance(old, dict) else {}
    by_id = _provider_models(doc, provider_id)
    merged = dict(old)
    for key, value in provider.items():
        if key == "models" or (key in _PROVIDER_DEFAULT_ONLY and key in old):
            continue
        merged[key] = value
    models = []
    for m in provider["models"]:
        if m["id"] in by_id:
            models.append({**by_id[m["id"]], **m})
        else:
            extras = (remembered or {}).get(m["id"]) or {}
            models.append({**m, **{k: v for k, v in extras.items()
                                   if k not in _ROUTER_MODEL_KEYS}})
    merged["models"] = models
    providers[provider_id] = merged
    out["providers"] = providers
    return out


def _stat_key(path: Path) -> tuple[int, int, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_ino, st.st_size, st.st_mtime_ns)


def sync_models_json(path: Path, provider_id: str, provider: dict[str, Any],
                     remembered: dict[str, dict[str, Any]] | None = None) -> str:
    """Merge ``provider`` into the models.json at ``path`` (see :func:`merge_provider`).

    ``remembered`` (``{model id: hand-added keys}``, updated in place) is how hand edits
    survive a model switch: it takes in the keys every entry in the file carries now, and
    hands them back to a model that returns to the catalog after being dropped.

    Returns ``"written"``, ``"unchanged"`` (already in line: the file is not touched), or a
    reason it was left alone: a file that is not a JSON object with a ``providers`` object is
    never overwritten, since it may be a hand edit in progress. Writes go through a temp file
    in the same directory and an atomic rename, keep the file's permissions (new files are
    0600: they hold an apiKey), and follow a symlink rather than replacing it."""
    target = Path(os.path.realpath(path))
    try:
        text: str | None = target.read_text(encoding="utf-8")
    except FileNotFoundError:
        text = None
    doc = None
    if text is not None and text.strip():
        try:
            doc = json.loads(text)
        except ValueError as e:
            return f"not valid JSON ({e}); left untouched"
        if not isinstance(doc, dict) or not isinstance(doc.get("providers", {}), dict):
            return "not a models.json object with a 'providers' object; left untouched"
    if remembered is not None:
        for mid, extras in model_extras(doc, provider_id).items():
            if extras:
                remembered[mid] = extras
            else:
                remembered.pop(mid, None)      # its hand edits were removed by hand
    merged = merge_provider(doc, provider_id, provider, remembered)
    if doc is not None and merged == doc:
        return "unchanged"
    _write_json_atomic(target, merged)
    return "written"


def _write_json_atomic(path: Path, obj: Any) -> None:
    """Temp file in the same directory, fsync, rename: a reader sees the old or the new file,
    never half of one. Keeps an existing file's mode; a new file is 0600."""
    target = Path(os.path.realpath(path))
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{target.stem}.", suffix=".json", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        with suppress(OSError):
            os.chmod(tmp, stat.S_IMODE(os.stat(target).st_mode))
        os.replace(tmp, target)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp)
        raise


def _load_model_extras(path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {f: {mid: ex for mid, ex in models.items() if isinstance(ex, dict)}
            for f, models in data.items() if isinstance(models, dict)}


def effective_max_tokens(context_window: int, max_output_tokens: int) -> int:
    """Cap advertised maxTokens below contextWindow so coding agents reserve prompt headroom."""
    ctx = max(1024, int(context_window or 65536))
    raw = max(256, int(max_output_tokens or 32768))
    budget_cap = max(1024, min(16384, ctx // 4))
    return min(raw, budget_cap)


def compute_prefix_key(payload: dict[str, Any] | None) -> str | None:
    """Stable hash of (model + system prompt + first user turn) for prefix-cache affinity."""
    if not isinstance(payload, dict):
        return None
    parts: list[str] = [str(payload.get("model") or "")]
    sys_val = payload.get("system")
    if isinstance(sys_val, str):
        parts.append(sys_val[:512])
    elif isinstance(sys_val, list):
        parts.append(json.dumps(sys_val[:2], sort_keys=True)[:512])

    msgs = payload.get("messages")
    if isinstance(msgs, list) and msgs:
        for m in msgs[:3]:
            if isinstance(m, dict):
                role = str(m.get("role") or "")
                content = m.get("content")
                if isinstance(content, str):
                    parts.append(f"{role}:{content[:512]}")
                elif isinstance(content, list):
                    parts.append(f"{role}:{json.dumps(content[:2], sort_keys=True)[:512]}")
                if role == "user":
                    break
    else:
        # OpenAI /v1/responses payloads carry `instructions` + `input` instead of `messages`.
        instr = payload.get("instructions")
        if isinstance(instr, str) and instr:
            parts.append(f"instructions:{instr[:512]}")
        inp = payload.get("input")
        if isinstance(inp, str) and inp:
            parts.append(f"user:{inp[:512]}")
        elif isinstance(inp, list) and inp:
            for item in inp[:3]:
                if isinstance(item, str):
                    parts.append(f"user:{item[:512]}")
                    break
                if isinstance(item, dict):
                    role = str(item.get("role") or item.get("type") or "")
                    content = item.get("content")
                    if isinstance(content, str):
                        parts.append(f"{role}:{content[:512]}")
                    elif isinstance(content, list):
                        parts.append(f"{role}:{json.dumps(content[:2], sort_keys=True)[:512]}")
                    if role == "user":
                        break
    if len(parts) <= 1:
        return None
    return hashlib.sha256("|".join(parts).encode("utf-8", errors="ignore")).hexdigest()[:20]


def filter_request_headers(headers: Any) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in headers.items():
        if k.lower() not in HOP_BY_HOP_HEADERS:
            out[k] = v
    return out


def filter_response_headers(headers: httpx.Headers, backend_port: int) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in headers.items():
        if k.lower() not in HOP_BY_HOP_HEADERS:
            out[k] = v
    out["X-MLX-Backend-Port"] = str(backend_port)
    return out


async def handle_health(request: Request) -> JSONResponse:
    async with pool.lock:
        backends_list = [
            {
                "port": b.port,
                "pid": b.pid,
                "status": b.status,
                "model": b.model,
                "mode": b.mode,
                "precision": b.precision,
                "context_window": b.context_window,
                "in_flight": b.in_flight,
                "reported_active": b.reported_active,
                "ready": b.is_ready,
            }
            for b in sorted(pool.backends.values(), key=lambda x: x.port)
        ]
        ready_count = sum(1 for b in pool.backends.values() if b.is_ready)
        models = dict(pool.known_models)

    return JSONResponse(
        {
            "status": "ok" if ready_count > 0 else "no_backends",
            "router": "mlx-pool-router",
            "port": ROUTER_PORT,
            "ready_backends": ready_count,
            "fan_control": fans.status,
            "total_backends": len(backends_list),
            "models": models,
            "backends": backends_list,
        }
    )


async def handle_models(request: Request) -> JSONResponse:
    # Ensure fresh view if empty
    if not any(b.is_ready for b in pool.backends.values()):
        await pool.refresh()

    async with pool.lock:
        by_model: dict[str, list[Backend]] = {}
        for b in sorted(pool.backends.values(), key=lambda x: x.port):
            if b.is_ready:
                by_model.setdefault(b.model, []).append(b)

        now_ts = int(time.time())
        data = []
        for model_id, group in sorted(by_model.items()):
            rep = group[0]
            data.append(
                {
                    "id": model_id,
                    "object": "model",
                    "created": now_ts,
                    "owned_by": "mlx-dspark-pool",
                    "display_name": f"{model_id} (mlx-dspark {rep.mode} ×{len(group)})",
                    "x_mlx_pool": {
                        "replicas": len(group),
                        "ports": [b.port for b in group],
                        "mode": rep.mode,
                        "precision": rep.precision,
                        "context_window": max(b.context_window for b in group),
                    },
                }
            )
    return JSONResponse({"object": "list", "data": data})


class _ManagedStreamingResponse(StreamingResponse):
    """StreamingResponse that guarantees upstream httpx response closure and pool backend
    release even if the client disconnects before body_iterator starts or cancels during
    cleanup while pool.lock is contended."""

    def __init__(self, upstream_resp: httpx.Response, backend: Backend, **kwargs: Any) -> None:
        self._upstream_resp = upstream_resp
        self._backend = backend
        self._cleaned = False

        async def _stream():
            failed = False
            try:
                async for chunk in upstream_resp.aiter_raw():
                    if chunk:
                        yield chunk
            except asyncio.CancelledError:
                raise
            except Exception:
                failed = True
                raise
            finally:
                await self.cleanup(failed=failed)

        super().__init__(_stream(), **kwargs)

    async def cleanup(self, *, failed: bool = False) -> None:
        if self._cleaned:
            return
        self._cleaned = True
        with anyio.CancelScope(shield=True):
            try:
                await self._upstream_resp.aclose()
            finally:
                await pool.release_backend(self._backend, failed=failed)

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self.cleanup(failed=False)


async def proxy_request(request: Request) -> Response:
    assert pool.proxy_client is not None
    raw_body = await request.body()
    payload: dict[str, Any] | None = None
    requested_model: str | None = None
    if raw_body:
        try:
            parsed = json.loads(raw_body)
            if isinstance(parsed, dict):
                payload = parsed
                m = parsed.get("model")
                if isinstance(m, str) and m.strip():
                    requested_model = m.strip()
        except Exception:
            pass

    prefix_key = compute_prefix_key(payload)
    path = request.url.path
    query = request.url.query
    suffix = f"{path}?{query}" if query else path
    fwd_headers = filter_request_headers(request.headers)

    # Refresh immediately if no ready backend currently cached
    if not any(b.is_ready for b in pool.backends.values()):
        await pool.refresh()

    tried: set[int] = set()
    last_error: str = "no ready mlx-dspark backends available"

    for _attempt in range(4):
        backend, clean_model = await pool.acquire_backend(requested_model, prefix_key, exclude_ports=tried)
        if backend is None:
            break
        tried.add(backend.port)

        body_to_send = raw_body
        # Rewrite model if stripped `@port` or mapped alias to backend's actual model id
        if payload is not None and clean_model and clean_model != requested_model:
            updated = dict(payload)
            updated["model"] = clean_model
            body_to_send = json.dumps(updated).encode("utf-8")

        target_url = f"{backend.base_url}{suffix}"
        upstream_req = pool.proxy_client.build_request(
            method=request.method,
            url=target_url,
            headers=fwd_headers,
            content=body_to_send,
        )

        try:
            upstream_resp = await pool.proxy_client.send(upstream_req, stream=True)
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError) as e:
            last_error = f"backend :{backend.port} unreachable: {e}"
            with anyio.CancelScope(shield=True):
                await pool.release_backend(backend, failed=True)
            continue
        except Exception as e:
            with anyio.CancelScope(shield=True):
                await pool.release_backend(backend, failed=True)
            return JSONResponse({"error": {"message": f"router error: {e}", "type": "server_error"}}, status_code=502)
        except BaseException:
            with anyio.CancelScope(shield=True):
                await pool.release_backend(backend, failed=False)
            raise

        resp_headers = filter_response_headers(upstream_resp.headers, backend.port)
        media_type = upstream_resp.headers.get("content-type")

        return _ManagedStreamingResponse(
            upstream_resp,
            backend,
            status_code=upstream_resp.status_code,
            headers=resp_headers,
            media_type=media_type,
        )

    return JSONResponse(
        {"error": {"message": last_error, "type": "service_unavailable"}},
        status_code=503,
    )


async def discovery_loop() -> None:
    while True:
        try:
            await pool.refresh()
        except Exception as e:
            print(f"[mlx-router] discovery error: {e}", file=sys.stderr, flush=True)
        await asyncio.sleep(DISCOVERY_INTERVAL_S)


async def fan_loop() -> None:
    while True:
        now = time.monotonic()
        async with pool.lock:
            loaded = sum(b.is_ready and now - b.last_ok < max(8, 3 * DISCOVERY_INTERVAL_S)
                         for b in pool.backends.values())
        await fans.update(loaded)
        await asyncio.sleep(2)


@asynccontextmanager
async def lifespan(_app: Starlette):
    pool.probe_client = httpx.AsyncClient(
        limits=httpx.Limits(max_connections=32, max_keepalive_connections=8),
        timeout=httpx.Timeout(1.0),
    )
    pool.proxy_client = httpx.AsyncClient(
        limits=httpx.Limits(max_connections=128, max_keepalive_connections=32),
        timeout=httpx.Timeout(connect=5.0, read=None, write=60.0, pool=None),
    )
    await pool.refresh()
    task = asyncio.create_task(discovery_loop())
    cooling = asyncio.create_task(fan_loop())
    try:
        yield
    finally:
        cooling.cancel()
        await asyncio.gather(cooling, return_exceptions=True)
        await fans.update(0)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        if pool.probe_client:
            await pool.probe_client.aclose()
        if pool.proxy_client:
            await pool.proxy_client.aclose()


app = Starlette(
    routes=[
        Route("/health", handle_health, methods=["GET"]),
        Route("/v1/models", handle_models, methods=["GET"]),
        Route("/models", handle_models, methods=["GET"]),
        Route("/{path:path}", proxy_request, methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"]),
    ],
    lifespan=lifespan,
)


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=ROUTER_HOST,
        port=ROUTER_PORT,
        log_level="warning",
        access_log=False,
    )
