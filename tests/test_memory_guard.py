"""Model-free tests for the memory-pressure guard: edge detection, the re-arm window, the
idle-vs-generating dispatch (immediate vs round boundary), WARN deferral vs CRITICAL, the shed
accounting, and the /health warning row."""

from __future__ import annotations

from mlx_dspark.memory_guard import MemoryGuard


class _Prefix:
    def __init__(self):
        self.calls = []

    def shed(self, level):
        self.calls.append(level)
        return {"action": f"shed-{level}", "prefix_bytes_freed": 100, "slots_dropped": 1,
                "rungs_dropped": 3}


class _Rig:
    def __init__(self, busy=False):
        self.clock = 1000.0
        self.busy = busy
        self.submitted = []
        self.cleared = 0
        self.logs = []
        self.prefix = _Prefix()
        self.guard = MemoryGuard(
            prefix=self.prefix, submit=self.submitted.append, is_busy=lambda: self.busy,
            poll=lambda: {"label": "normal"}, clock=lambda: self.clock,
            clear_cache=self._clear, allocator_bytes=lambda: 1000 if not self.cleared else 400,
            log=self.logs.append, rearm_s=120.0, defer_s=60.0)

    def _clear(self):
        self.cleared += 1

    def run_submitted(self):
        while self.submitted:
            self.submitted.pop(0)()


def test_rising_edge_sheds_immediately_when_idle():
    rig = _Rig()
    assert rig.guard.observe("normal") is False
    assert rig.guard.observe("warn") is True
    assert len(rig.submitted) == 1                 # idle -> straight onto the MLX thread
    rig.run_submitted()
    assert rig.prefix.calls == ["warn"] and rig.cleared == 1
    info = rig.guard.info()
    assert info["sheds"] == 1 and info["pending"] is None
    assert info["last_shed"]["freed_bytes"] == 600 and info["last_shed"]["action"] == "shed-warn"
    assert "memory guard: pressure WARN" in rig.logs[0]


def test_steady_pressure_does_not_retrigger_and_rearm_window_holds():
    rig = _Rig()
    rig.guard.observe("warn")
    rig.run_submitted()
    assert rig.guard.observe("warn") is False      # steady, not an edge
    rig.guard.observe("normal")
    rig.clock += 30
    assert rig.guard.observe("warn") is False      # a second WARN edge inside the re-arm window
    rig.clock += 100                               # 130 s after the shed, still WARN
    assert rig.guard.observe("warn") is True       # the suppressed rise stayed armed
    rig.run_submitted()
    assert rig.prefix.calls == ["warn", "warn"]
    assert rig.guard.observe("warn") is False      # acted on; steady again


def test_disarms_when_pressure_returns_to_normal():
    rig = _Rig()
    rig.guard.observe("warn")
    rig.run_submitted()
    rig.clock += 10
    rig.guard.observe("normal")
    assert rig.guard.observe("warn") is False      # suppressed (re-arm) and armed
    rig.guard.observe("normal")                    # …then pressure cleared: disarmed
    rig.clock += 200
    assert rig.guard.observe("normal") is False
    assert rig.prefix.calls == ["warn"]


def test_escalation_to_critical_bypasses_the_rearm_window():
    rig = _Rig()
    rig.guard.observe("warn")
    rig.run_submitted()
    rig.clock += 5
    assert rig.guard.observe("critical") is True
    rig.run_submitted()
    assert rig.prefix.calls == ["warn", "critical"]


def test_warn_defers_to_a_round_boundary_after_the_defer_window_while_generating():
    rig = _Rig(busy=True)
    assert rig.guard.observe("warn") is True
    assert rig.submitted == []                     # generating: nothing submitted
    rig.guard.on_round()
    assert rig.prefix.calls == []                  # too early — let the request finish
    rig.clock += 61
    rig.guard.on_round()
    assert rig.prefix.calls == ["warn"] and rig.cleared == 1
    rig.guard.on_round()                           # nothing pending any more
    assert rig.prefix.calls == ["warn"]


def test_critical_takes_the_very_next_round():
    rig = _Rig(busy=True)
    rig.guard.observe("critical")
    rig.guard.on_round()
    assert rig.prefix.calls == ["critical"]


def test_only_critical_may_land_between_prefill_chunks():
    """``on_prefill_chunk`` calls ``on_round(critical_only=True)``: a WARN that has waited out
    ``defer_s`` still must not run there (it would drop the prefill's staged rungs); it runs
    at the next decode round. A CRITICAL runs between chunks as before."""
    rig = _Rig(busy=True)
    rig.guard.observe("warn")
    rig.clock += 61                                # past the defer window
    rig.guard.on_round(critical_only=True)
    assert rig.prefix.calls == [] and rig.guard.info()["pending"] == "warn"
    rig.guard.on_round()                           # first decode round after the prefill
    assert rig.prefix.calls == ["warn"]

    crit = _Rig(busy=True)
    crit.guard.observe("critical")
    crit.guard.on_round(critical_only=True)
    assert crit.prefix.calls == ["critical"]


def test_a_warn_escalated_to_critical_lands_between_prefill_chunks():
    rig = _Rig(busy=True)
    rig.guard.observe("warn")
    rig.guard.on_round(critical_only=True)
    assert rig.prefix.calls == []
    rig.guard.observe("critical")                  # escalation replaces the pending WARN
    rig.guard.on_round(critical_only=True)
    assert rig.prefix.calls == ["critical"]


def test_a_pending_warn_runs_as_soon_as_the_request_ends():
    """``on_idle`` (the engine calls it on the MLX thread after each request) runs a shed that
    waited for the request, without waiting out ``defer_s`` or for another request."""
    rig = _Rig(busy=True)
    rig.guard.observe("warn")
    rig.guard.on_round(critical_only=True)
    rig.guard.on_round()                           # inside defer_s: still waiting
    assert rig.prefix.calls == []
    rig.busy = False
    rig.guard.on_idle()
    assert rig.prefix.calls == ["warn"] and rig.guard.info()["pending"] is None
    rig.guard.on_idle()                            # nothing pending: a no-op
    assert rig.prefix.calls == ["warn"] and rig.submitted == []


def test_a_mid_prefill_warn_keeps_the_staged_rungs_of_a_real_prefix_cache():
    """The review's repro on a real PrefixCache: a new session that diverges inside a long
    agent prefix inherits the rung ladder (staged by ``acquire``). WARN pressure arrives while
    it prefills; the guard's chunk hook must not wipe that ladder."""
    import mlx.core as mx
    from mlx_lm.models.cache import ArraysCache, QuantizedKVCache

    from mlx_dspark.prefix_cache import PrefixCache

    def mk():
        return [QuantizedKVCache(64, 8), ArraysCache(size=2)]

    def feed_to(c, n):
        add = n - c[0].offset
        if add > 0:
            k = mx.zeros((1, 2, add, 64), dtype=mx.bfloat16)
            c[0].update_and_fetch(k, k)
        c[1][0] = mx.zeros((1, 3, 64))
        c[1][1] = mx.full((1, 2, 8, 8), float(n))
        mx.eval([x.state for x in c])

    pc = PrefixCache(mk, None, min_reuse=16, checkpoint=True, slots=6, min_slot_tokens=0)
    clock = [0.0]
    guard = MemoryGuard(prefix=pc, submit=None, is_busy=lambda: True,
                        poll=lambda: {"label": "normal"}, clock=lambda: clock[0],
                        clear_cache=lambda: None, allocator_bytes=lambda: 0,
                        log=lambda *_: None, defer_s=60.0)
    sysp = list(range(5000))                       # long static agent prefix
    a = sysp + list(range(90000, 90500))
    c, _, _ = pc.acquire(a)
    for m in (2000, 4000):
        feed_to(c, m)
        pc.rung(c, m)
    feed_to(c, len(a) - 1)
    pc.checkpoint(c, None, len(a) - 1, a)
    b = sysp[:4500] + list(range(70000, 70800))   # new session diverging inside the prefix
    c, _, reuse = pc.acquire(b)                   # partial hit at rung 4000, inherits ladder
    assert reuse == 4000
    guard.observe("warn")                         # pressure while b prefills
    clock[0] += 61
    guard.on_round(critical_only=True)            # between two of b's prefill chunks
    feed_to(c, len(b) - 1)
    pc.checkpoint(c, None, len(b) - 1, b)
    assert pc.info()["slots"][0]["rungs"] == [2000, 4000]
    guard.on_idle()                               # the request ended: the WARN runs now
    assert guard.info()["sheds"] == 1 and guard.info()["pending"] is None
    assert pc.info()["slots"][0]["rungs"] == [2000, 4000]   # within warn_keep_rungs


def test_pending_does_not_double_shed_when_both_paths_fire():
    rig = _Rig()
    rig.guard.observe("warn")                      # idle -> submitted
    rig.guard.on_round()                           # a round boundary races the submission…
    rig.run_submitted()                            # …and the queued job finds nothing pending
    assert rig.prefix.calls == ["warn"]


def test_unknown_and_normal_levels_never_shed():
    rig = _Rig()
    assert rig.guard.observe("unknown") is False
    assert rig.guard.observe("normal") is False
    assert rig.submitted == []


def test_shed_survives_a_failing_prefix_and_no_prefix():
    rig = _Rig()
    rig.guard.prefix = None
    rig.guard.shed("warn")
    assert rig.cleared == 1

    class Boom:
        def shed(self, level):
            raise RuntimeError("nope")

    rig.guard.prefix = Boom()
    event = rig.guard.shed("critical")
    assert "error" in event and rig.cleared == 2


def test_warning_row_appears_after_a_shed():
    rig = _Rig()
    assert rig.guard.warning() is None
    rig.guard.shed("warn")
    row = rig.guard.warning()
    assert row["code"] == "memory_guard" and "trimmed" in row["message"] and row["action"]
    assert "conversations kept" in row["message"]
    rig.guard.shed("critical")
    msg = rig.guard.warning()["message"]
    # true with or without the L2 spill: a CRITICAL shed keeps only slots already on SSD
    assert "emptied in RAM" in msg and "unless its conversation was spilled to SSD" in msg


def test_polling_thread_feeds_observe(monkeypatch):
    levels = iter(["normal", "warn", "warn"])
    seen = []
    guard = MemoryGuard(poll=lambda: {"label": next(levels, "warn")}, interval_s=0.01,
                        submit=lambda fn: seen.append(fn), is_busy=lambda: False,
                        clear_cache=lambda: None, allocator_bytes=lambda: 0,
                        log=lambda m: None)
    guard.start()
    import time
    deadline = time.time() + 2
    while not seen and time.time() < deadline:
        time.sleep(0.01)
    guard.stop()
    assert len(seen) == 1 and guard.level == "warn"


def test_on_shed_hook_runs_with_the_shed_and_lands_on_the_event():
    calls = []

    def hook(level):
        calls.append(level)
        return {"cpu_split": "suspended"} if len(calls) == 1 else {}

    rig = _Rig()
    rig.guard._on_shed = hook
    assert rig.guard.observe("warn")
    rig.run_submitted()
    assert calls == ["warn"]
    assert rig.guard.events[-1]["cpu_split"] == "suspended"
    assert "CPU co-prefill suspended" in rig.logs[-1]
    assert "CPU co-prefill is off" in rig.guard.warning()["message"]
    rig.clock += 200
    assert rig.guard.observe("critical")
    rig.run_submitted()
    assert calls == ["warn", "critical"]
    assert "cpu_split" not in rig.guard.events[-1]           # second shed: nothing new
    assert "suspended" not in rig.logs[-1]


def test_on_shed_hook_failure_is_recorded_not_raised():
    rig = _Rig()
    rig.guard._on_shed = lambda level: 1 / 0
    assert rig.guard.observe("warn")
    rig.run_submitted()
    assert rig.guard.events[-1]["on_shed_error"].startswith("ZeroDivisionError")
    assert rig.cleared == 1


def test_engine_shed_hook_suspends_cpu_split_once():
    """The Engine's hook flips the process-wide prefill knob (generate.CPU_SPLIT) and keeps
    the config it turned off for /health; a second shed is a no-op; nothing happens when
    co-prefill was already off."""
    from types import SimpleNamespace

    from mlx_dspark import generate as gen
    from mlx_dspark.server import Engine

    saved = gen.CPU_SPLIT
    try:
        cfg = {"min_rows": 512, "fracs": {"512": 0.2}}
        gen.CPU_SPLIT = cfg
        eng = SimpleNamespace(cpu_split=cfg, cpu_split_suspended=None)
        assert Engine._on_memory_shed(eng, "warn") == {"cpu_split": "suspended"}
        assert gen.CPU_SPLIT is None and eng.cpu_split is None
        assert eng.cpu_split_suspended == cfg
        assert Engine._on_memory_shed(eng, "critical") == {}
        off = SimpleNamespace(cpu_split=None, cpu_split_suspended=None)
        assert Engine._on_memory_shed(off, "warn") == {}
        assert off.cpu_split_suspended is None
    finally:
        gen.CPU_SPLIT = saved


def test_engine_shed_hook_releases_ane_scratch_on_warn_and_models_on_critical():
    from types import SimpleNamespace

    from mlx_dspark import generate as gen
    from mlx_dspark.server import Engine

    calls = []

    class _FakeANE:
        def release_scratch(self):
            calls.append("scratch")

        def release_models(self):
            calls.append("models")

        def suspend(self):                 # release_models + refuse to reload (sticky)
            calls.append("suspend")

    saved_ane, saved_cpu = gen.ANE_PREFILL, gen.CPU_SPLIT
    try:
        gen.CPU_SPLIT = None
        gen.ANE_PREFILL = _FakeANE()
        eng = SimpleNamespace(cpu_split=None, cpu_split_suspended=None,
                              ane_prefill=True, ane_prefill_suspended=False)
        assert Engine._on_memory_shed(eng, "warn") == {}
        assert calls == ["scratch"] and gen.ANE_PREFILL is not None and eng.ane_prefill is True
        assert Engine._on_memory_shed(eng, "critical") == {"ane_prefill": "suspended"}
        assert calls == ["scratch", "suspend"]
        assert gen.ANE_PREFILL is None and eng.ane_prefill is False
        assert eng.ane_prefill_suspended is True
    finally:
        gen.ANE_PREFILL, gen.CPU_SPLIT = saved_ane, saved_cpu


def test_maybe_resume_ane_requires_normal_pressure_and_rearm(monkeypatch):
    import time
    from types import SimpleNamespace

    from mlx_dspark import generate as gen
    from mlx_dspark import server as srv

    prepared = []

    class _FakeANE:
        def prepare_for_model(self, model):
            prepared.append(model)
            return True

    fake_ane = _FakeANE()
    now = [1000.0]
    mem = [{"pressure": "normal", "free_percent": 60}]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(srv, "system_memory", lambda: mem[0])
    saved_ane = gen.ANE_PREFILL
    try:
        gen.ANE_PREFILL = None
        eng = SimpleNamespace(
            ane_prefill=False,
            ane_prefill_suspended=True,
            _ane_engine=fake_ane,
            _ane_suspended_at=950.0,
            memory_guard=SimpleNamespace(level="normal", rearm_s=120.0),
            target=SimpleNamespace(model="toy-model"),
        )
        # Inside re-arm window -> stays suspended
        assert srv.Engine._maybe_resume_ane(eng) is False
        assert eng.ane_prefill_suspended is True and gen.ANE_PREFILL is None

        # Past re-arm window, but guard still sees warn -> stays suspended
        now[0] = 1100.0
        eng.memory_guard.level = "warn"
        assert srv.Engine._maybe_resume_ane(eng) is False
        assert eng.ane_prefill_suspended is True

        # Guard normal, but OS free_percent too low -> stays suspended
        eng.memory_guard.level = "normal"
        mem[0] = {"pressure": "normal", "free_percent": 20}
        assert srv.Engine._maybe_resume_ane(eng) is False
        assert eng.ane_prefill_suspended is True

        # Pressure normal, free >= 35%, past rearm_s -> resumes ANE cleanly
        mem[0] = {"pressure": "normal", "free_percent": 50}
        assert srv.Engine._maybe_resume_ane(eng) is True
        assert prepared == ["toy-model"]
        assert gen.ANE_PREFILL is fake_ane
        assert eng.ane_prefill is True
        assert eng.ane_prefill_suspended is False
        assert eng._ane_suspended_at is None
    finally:
        gen.ANE_PREFILL = saved_ane


def test_apply_cache_limit_env_and_auto_sizing(monkeypatch):
    import mlx.core as mx

    from mlx_dspark import load as ld

    calls = []
    monkeypatch.setattr(mx, "set_cache_limit", lambda n: calls.append(n) or 0)

    # Env override disables
    monkeypatch.setenv("MLX_DSPARK_CACHE_LIMIT_MB", "0")
    assert ld.apply_cache_limit() is None and calls == []

    # Env override sets explicit MB
    monkeypatch.setenv("MLX_DSPARK_CACHE_LIMIT_MB", "256")
    assert ld.apply_cache_limit() == 256 * 1024 * 1024
    assert calls[-1] == 256 * 1024 * 1024

    # Auto-sizing by unified memory
    monkeypatch.delenv("MLX_DSPARK_CACHE_LIMIT_MB", raising=False)
    for mem_gb, want_mb in ((16, 256), (24, 512), (32, 1024), (64, 2048)):
        monkeypatch.setattr(mx, "device_info", lambda g=mem_gb: {"memory_size": g * 1024**3})
        got = ld.apply_cache_limit()
        assert got == want_mb * 1024 * 1024
        assert calls[-1] == want_mb * 1024 * 1024


def test_shed_runs_on_shed_before_clear_cache_and_clears_warning_on_ane_resume(monkeypatch):
    """Regression for AUD-032 (F-A10): _on_shed() must run BEFORE _clear_cache() so freed
    ANE/CPU MLX buffers are reclaimed and counted in freed_bytes, and _maybe_resume_ane()
    must clear the stale 'ANE co-prefill is off' warning."""
    import time
    from types import SimpleNamespace

    from mlx_dspark import generate as gen
    from mlx_dspark import server as srv
    from mlx_dspark.memory_guard import MemoryGuard

    order = []
    alloc = [2_000_000_000]
    released_in_hook = [False]

    def on_shed(level):
        order.append(("on_shed", level))
        released_in_hook[0] = True
        return {"ane_prefill": "suspended"}

    def clear_cache():
        order.append("clear_cache")
        if released_in_hook[0]:
            alloc[0] -= 500_000_000

    guard = MemoryGuard(
        prefix=None,
        submit=lambda fn: fn(),
        is_busy=lambda: False,
        on_shed=on_shed,
        allocator_bytes=lambda: alloc[0],
        clear_cache=clear_cache,
        clock=lambda: 100.0,
        log=lambda _m: None,
    )
    ev = guard.shed("critical")
    assert order == [("on_shed", "critical"), "clear_cache"]
    assert ev["freed_bytes"] == 500_000_000
    assert "ANE co-prefill is off" in guard.warning()["message"]

    # Resuming ANE via Engine._maybe_resume_ane clears the stale ANE-off sentence.
    monkeypatch.setattr(time, "monotonic", lambda: 500.0)
    monkeypatch.setattr(srv, "system_memory", lambda: {"pressure": "normal", "free_percent": 60})
    saved_ane = gen.ANE_PREFILL
    try:
        gen.ANE_PREFILL = None
        fake_ane = SimpleNamespace(prepare_for_model=lambda _m: True)
        eng = SimpleNamespace(
            ane_prefill=False,
            ane_prefill_suspended=True,
            _ane_engine=fake_ane,
            _ane_suspended_at=100.0,
            memory_guard=guard,
            target=SimpleNamespace(model="ornith"),
        )
        assert srv.Engine._maybe_resume_ane(eng) is True
        assert "ANE co-prefill is off" not in guard.warning()["message"]
    finally:
        gen.ANE_PREFILL = saved_ane
