"""The router's models.json sync: merge the `inkling-local` provider in place, never clobber.

Every test works on files under a temporary directory; the module's target paths are patched
before any sync runs, so nothing here can touch ~/.local/share/inkling-t3 or ~/.pi.
"""

import asyncio
import json
import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

import mlx_router as R

ROUTER_DIR = Path(__file__).resolve().parent

KNOWN = {
    "Ornith-1.5-9B-MLX-4bit": {"id": "Ornith-1.5-9B-MLX-4bit", "mode": "lookup",
                               "context_window": 65536, "max_output_tokens": 32768,
                               "reasoning": True},
}

# The hand-kept ~/.pi/agent/models.json shape: another provider, and a hand-added
# thinkingLevelMap on the inkling-local model.
PI_DOC = {
    "providers": {
        "cherry-LiteLLM": {"baseUrl": "http://localhost:4001/v1", "api": "openai-completions",
                           "apiKey": "sk-other", "models": [{"id": "codex-gpt-6.1-sol"}]},
        "inkling-local": {
            "baseUrl": "http://127.0.0.1:18128", "api": "anthropic-messages",
            "apiKey": "mlx-dspark",
            "models": [{
                "id": "Ornith-1.5-9B-MLX-4bit",
                "name": "Ornith-1.5-9B-MLX-4bit (MLX LOOKUP · Auto Pool)",
                "reasoning": True,
                "thinkingLevelMap": {"minimal": None, "low": None, "medium": None},
                "input": ["text"], "contextWindow": 65536, "maxTokens": 16384,
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            }],
        },
    },
}


class _TmpFiles(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self._saved = (R.PI_MODELS_PATH, R.EXTRA_MODELS_PATHS, R.MODEL_EXTRAS_PATH)
        R.PI_MODELS_PATH = self.dir / "inkling-t3" / "agent" / "models.json"
        R.EXTRA_MODELS_PATHS = []
        R.MODEL_EXTRAS_PATH = self.dir / "state" / "router-model-extras.json"
        self.addCleanup(self._restore)

    def _restore(self):
        R.PI_MODELS_PATH, R.EXTRA_MODELS_PATHS, R.MODEL_EXTRAS_PATH = self._saved

    def write(self, path, doc, mode=0o644):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(doc if isinstance(doc, str) else json.dumps(doc, indent=2) + "\n")
        os.chmod(path, mode)
        return path


class MergeProviderTests(unittest.TestCase):
    def test_replaces_only_inkling_local_and_keeps_hand_edits(self):
        provider = R.inkling_provider({**KNOWN, "Other-Model": {
            "mode": "dflash", "context_window": 32768, "max_output_tokens": 8192}})
        doc = {**json.loads(json.dumps(PI_DOC)), "schema": 3}
        doc["providers"]["inkling-local"]["apiKey"] = "my-own-key"
        doc["providers"]["inkling-local"]["headers"] = {"x-team": "a"}
        doc["providers"]["inkling-local"]["models"].append({"id": "Gone-Model"})
        before = json.dumps(doc, sort_keys=True)
        out = R.merge_provider(doc, "inkling-local", provider)
        self.assertEqual(json.dumps(doc, sort_keys=True), before)        # input untouched
        self.assertEqual(out["schema"], 3)                                 # top-level key kept
        self.assertEqual(out["providers"]["cherry-LiteLLM"],
                         PI_DOC["providers"]["cherry-LiteLLM"])            # other provider kept
        ink = out["providers"]["inkling-local"]
        self.assertEqual(ink["apiKey"], "my-own-key")                      # never clobbered
        self.assertEqual(ink["headers"], {"x-team": "a"})                  # unknown key kept
        self.assertEqual(ink["baseUrl"], f"http://{R.ROUTER_HOST}:{R.ROUTER_PORT}")
        self.assertEqual([m["id"] for m in ink["models"]],
                         ["Ornith-1.5-9B-MLX-4bit", "Other-Model"])        # Gone-Model dropped
        ornith, other = ink["models"]
        self.assertEqual(ornith["thinkingLevelMap"],
                         {"minimal": None, "low": None, "medium": None})   # hand edit kept
        self.assertEqual(list(ornith)[:4], ["id", "name", "reasoning", "thinkingLevelMap"])
        self.assertEqual(other["contextWindow"], 32768)
        self.assertEqual(other["maxTokens"], R.effective_max_tokens(32768, 8192))
        self.assertNotIn("thinkingLevelMap", other)

    def test_creates_the_provider_in_an_empty_or_missing_document(self):
        provider = R.inkling_provider(KNOWN)
        for doc in (None, {}, {"providers": {}}):
            out = R.merge_provider(doc, "inkling-local", provider)
            self.assertEqual(out["providers"]["inkling-local"], provider)
        self.assertEqual(R.merge_provider(None, "inkling-local", provider)["providers"]
                         ["inkling-local"]["apiKey"], "mlx-dspark")

    def test_the_router_no_longer_publishes_supports_reasoning_effort(self):
        provider = R.inkling_provider({"m": {**KNOWN["Ornith-1.5-9B-MLX-4bit"],
                                             "supports_reasoning_effort": True}})
        self.assertNotIn("supports_reasoning_effort", json.dumps(provider))
        self.assertFalse(hasattr(R.Backend(port=1), "supports_reasoning_effort"))


class SyncModelsJsonTests(_TmpFiles):
    def test_already_in_line_is_not_rewritten(self):
        path = self.write(self.dir / "pi" / "models.json", PI_DOC, mode=0o600)
        before = (path.stat().st_ino, path.stat().st_mtime_ns, path.read_bytes())
        self.assertEqual(R.sync_models_json(path, "inkling-local", R.inkling_provider(KNOWN)),
                         "unchanged")
        self.assertEqual((path.stat().st_ino, path.stat().st_mtime_ns, path.read_bytes()),
                         before)

    def test_a_change_is_merged_atomically_keeping_mode_and_everything_else(self):
        path = self.write(self.dir / "pi" / "models.json", PI_DOC, mode=0o640)
        known = {k: {**v, "context_window": 49152} for k, v in KNOWN.items()}
        self.assertEqual(R.sync_models_json(path, "inkling-local", R.inkling_provider(known)),
                         "written")
        doc = json.loads(path.read_text())
        self.assertEqual(doc["providers"]["cherry-LiteLLM"],
                         PI_DOC["providers"]["cherry-LiteLLM"])
        model = doc["providers"]["inkling-local"]["models"][0]
        self.assertEqual(model["contextWindow"], 49152)
        self.assertEqual(model["maxTokens"], R.effective_max_tokens(49152, 32768))
        self.assertIn("thinkingLevelMap", model)
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o640)
        self.assertEqual(sorted(p.name for p in path.parent.iterdir()), ["models.json"])

    def test_a_new_file_is_private(self):
        path = self.dir / "new" / "models.json"
        self.assertEqual(R.sync_models_json(path, "inkling-local", R.inkling_provider(KNOWN)),
                         "written")
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual(list(json.loads(path.read_text())["providers"]), ["inkling-local"])

    def test_a_file_it_cannot_parse_is_left_alone(self):
        for text in ('{"providers": {"x": ', '["not", "an", "object"]',
                     '{"providers": ["nope"]}'):
            path = self.write(self.dir / "bad" / "models.json", text)
            outcome = R.sync_models_json(path, "inkling-local", R.inkling_provider(KNOWN))
            self.assertIn("left untouched", outcome)
            self.assertEqual(path.read_text(), text)

    def test_a_symlink_is_followed_not_replaced(self):
        real = self.write(self.dir / "dotfiles" / "models.json", {"providers": {}})
        link = self.dir / "pi" / "models.json"
        link.parent.mkdir(parents=True)
        link.symlink_to(real)
        self.assertEqual(R.sync_models_json(link, "inkling-local", R.inkling_provider(KNOWN)),
                         "written")
        self.assertTrue(link.is_symlink())
        self.assertIn("inkling-local", json.loads(real.read_text())["providers"])


class PoolSyncTests(_TmpFiles):
    def test_default_writes_only_the_inkling_t3_file(self):
        pool = R.PoolState()
        pool.known_models = dict(KNOWN)
        pi = self.write(self.dir / "pi" / "agent" / "models.json", PI_DOC)
        pi_before = pi.read_bytes()
        pool._sync_pi_models_json_locked()
        doc = json.loads(R.PI_MODELS_PATH.read_text())
        self.assertEqual([m["id"] for m in doc["providers"]["inkling-local"]["models"]],
                         list(KNOWN))
        self.assertEqual(pi.read_bytes(), pi_before)          # not opted in: never touched

    def test_opt_in_merges_into_pi_too_and_settles(self):
        pi = self.write(self.dir / "pi" / "agent" / "models.json",
                        {**PI_DOC, "providers": {k: v for k, v in PI_DOC["providers"].items()
                                                 if k != "inkling-local"}})
        R.EXTRA_MODELS_PATHS = [pi]
        pool = R.PoolState()
        pool.known_models = dict(KNOWN)
        pool._sync_pi_models_json_locked()
        doc = json.loads(pi.read_text())
        self.assertEqual(sorted(doc["providers"]), ["cherry-LiteLLM", "inkling-local"])
        stamps = [(p.stat().st_ino, p.stat().st_mtime_ns) for p in (R.PI_MODELS_PATH, pi)]
        pool._sync_pi_models_json_locked()                    # nothing changed: no rewrite
        self.assertEqual([(p.stat().st_ino, p.stat().st_mtime_ns)
                          for p in (R.PI_MODELS_PATH, pi)], stamps)
        # a hand edit to another provider survives the next catalog change
        doc["providers"]["cherry-LiteLLM"]["models"].append({"id": "added-by-hand"})
        self.write(pi, doc)
        pool.known_models = {k: {**v, "context_window": 32768} for k, v in KNOWN.items()}
        pool._sync_pi_models_json_locked()
        doc = json.loads(pi.read_text())
        self.assertIn({"id": "added-by-hand"}, doc["providers"]["cherry-LiteLLM"]["models"])
        self.assertEqual(doc["providers"]["inkling-local"]["models"][0]["contextWindow"], 32768)


class ModelSwitchTests(_TmpFiles):
    """Hand edits on an inkling-local model survive it leaving the catalog and coming back."""

    def _switch(self, pool, model_id):
        pool.known_models = {model_id: {"mode": "lookup", "context_window": 65536,
                                        "max_output_tokens": 32768, "reasoning": True}}
        pool._sync_pi_models_json_locked()

    def _models(self, path):
        return json.loads(path.read_text())["providers"]["inkling-local"]["models"]

    def test_a_round_trip_through_another_model_keeps_the_hand_edits(self):
        pi = self.write(self.dir / "pi" / "agent" / "models.json", PI_DOC)
        R.EXTRA_MODELS_PATHS = [pi]
        pool = R.PoolState()
        self._switch(pool, "Ornith-1.5-9B-MLX-4bit")
        self._switch(pool, "Inkling-2-Mini")
        self.assertEqual([m["id"] for m in self._models(pi)], ["Inkling-2-Mini"])
        self.assertNotIn("thinkingLevelMap", self._models(pi)[0])
        self._switch(pool, "Ornith-1.5-9B-MLX-4bit")
        self.assertEqual(self._models(pi)[0]["thinkingLevelMap"],
                         {"minimal": None, "low": None, "medium": None})
        # and across a router restart while the other model is served
        self._switch(pool, "Inkling-2-Mini")
        restarted = R.PoolState()
        self._switch(restarted, "Ornith-1.5-9B-MLX-4bit")
        self.assertIn("thinkingLevelMap", self._models(pi)[0])
        self.assertEqual(stat.S_IMODE(R.MODEL_EXTRAS_PATH.stat().st_mode), 0o600)

    def test_hand_edits_removed_by_hand_stay_removed(self):
        pi = self.write(self.dir / "pi" / "agent" / "models.json", PI_DOC)
        R.EXTRA_MODELS_PATHS = [pi]
        pool = R.PoolState()
        self._switch(pool, "Ornith-1.5-9B-MLX-4bit")
        doc = json.loads(pi.read_text())
        del doc["providers"]["inkling-local"]["models"][0]["thinkingLevelMap"]
        self.write(pi, doc)
        self._switch(pool, "Inkling-2-Mini")
        self._switch(pool, "Ornith-1.5-9B-MLX-4bit")
        self.assertNotIn("thinkingLevelMap", self._models(pi)[0])

    def test_entries_without_a_string_id_do_not_break_the_sync(self):
        doc = json.loads(json.dumps(PI_DOC))
        doc["providers"]["inkling-local"]["models"] += [{"id": ["not", "hashable"]}, {"x": 1}, 7]
        path = self.write(self.dir / "pi" / "models.json", doc)
        self.assertEqual(R.sync_models_json(path, "inkling-local", R.inkling_provider(KNOWN), {}),
                         "written")
        self.assertEqual([m["id"] for m in self._models(path)], ["Ornith-1.5-9B-MLX-4bit"])


class RefreshCatalogTests(_TmpFiles, unittest.IsolatedAsyncioTestCase):
    async def test_refresh_syncs_from_health_without_supports_reasoning_effort(self):
        pool = R.PoolState()
        pool.discover_candidate_ports = lambda: {5}

        async def probe(port):            # no network: a canned /health
            return port, {"status": "ok", "model": "Ornith-1.5-9B-MLX-4bit", "mode": "lookup",
                          "context_window": 65536, "max_output_tokens": 32768,
                          "supports_reasoning_effort": False, "thinking_default": "on"}

        pool.probe_port = probe
        await pool.refresh()
        info = pool.known_models["Ornith-1.5-9B-MLX-4bit"]
        self.assertNotIn("supports_reasoning_effort", info)
        self.assertTrue(info["reasoning"])                     # thinking_default "on"
        doc = json.loads(R.PI_MODELS_PATH.read_text())
        self.assertTrue(doc["providers"]["inkling-local"]["models"][0]["reasoning"])


class InstallRouterTests(unittest.TestCase):
    """install_router.sh --dry-run prints the plist and touches nothing."""

    def _plist(self, *args, env=None, installed=None, check=True):
        import plistlib

        with tempfile.TemporaryDirectory() as home:
            fake_bin = Path(home) / "bin"
            fake_bin.mkdir()
            for tool in ("launchctl", "curl", "cp", "mkdir"):    # must never run on --dry-run
                (fake_bin / tool).write_text("#!/bin/sh\nexit 97\n")
                (fake_bin / tool).chmod(0o755)
            plist_path = Path(home) / "Library" / "LaunchAgents" / "local.inkling-mlx.router.plist"
            if installed is not None:                          # an already-installed router
                plist_path.parent.mkdir(parents=True)
                plist_path.write_bytes(plistlib.dumps(installed))
            before = {p: p.read_bytes() for p in Path(home).rglob("*") if p.is_file()}
            run_env = {"HOME": home, "PATH": f"{fake_bin}:/usr/bin:/bin", **(env or {})}
            proc = subprocess.run(["/bin/bash", str(ROUTER_DIR / "install_router.sh"),
                                   "--dry-run", *args], env=run_env, capture_output=True,
                                  text=True, check=False)
            after = {p: p.read_bytes() for p in Path(home).rglob("*") if p.is_file()}
            self.assertEqual(after, before)                   # wrote nothing, anywhere
            if not check:
                return proc, home
            self.assertEqual(proc.returncode, 0, proc.stderr)
            return plistlib.loads(proc.stdout.encode()), home

    def test_pi_sync_is_off_by_default_and_opt_in_by_flag_or_env(self):
        plist, _ = self._plist()
        self.assertNotIn("MLX_ROUTER_EXTRA_MODELS_JSON", plist["EnvironmentVariables"])
        for args, env in ((("--sync-pi-agent",), None), ((), {"MLX_ROUTER_SYNC_PI_AGENT": "1"}),
                          ((), {"MLX_ROUTER_SYNC_PI_AGENT": "true"})):
            plist, home = self._plist(*args, env=env)
            self.assertEqual(plist["EnvironmentVariables"]["MLX_ROUTER_EXTRA_MODELS_JSON"],
                             f"{home}/.pi/agent/models.json")
        self.assertEqual(plist["Label"], "local.inkling-mlx.router")
        proc, _ = self._plist(env={"MLX_ROUTER_SYNC_PI_AGENT": "maybe"}, check=False)
        self.assertEqual(proc.returncode, 2)

    def test_a_reinstall_keeps_the_installed_choice_unless_told_otherwise(self):
        installed = {"Label": "local.inkling-mlx.router", "EnvironmentVariables": {
            "MLX_ROUTER_EXTRA_MODELS_JSON": "/Users/x/dot files/pi & co/models.json"}}
        plist, _ = self._plist(installed=installed)            # ./scripts/install.sh re-run
        self.assertEqual(plist["EnvironmentVariables"]["MLX_ROUTER_EXTRA_MODELS_JSON"],
                         "/Users/x/dot files/pi & co/models.json")
        for args, env in ((("--no-sync-pi-agent",), None), ((), {"MLX_ROUTER_SYNC_PI_AGENT": "0"})):
            plist, _ = self._plist(*args, env=env, installed=installed)
            self.assertNotIn("MLX_ROUTER_EXTRA_MODELS_JSON", plist["EnvironmentVariables"])


class RouterPrefixAndLeakTests(unittest.TestCase):
    """Regressions for AUD-077 (F-E17) and AUD-020 (F-E04)."""

    def test_compute_prefix_key_supports_responses_api(self):
        k1 = R.compute_prefix_key({
            "model": "Ornith-1.5-9B",
            "instructions": "You are a coding assistant.",
            "input": [{"role": "user", "content": "Fix bug A"}],
        })
        k2 = R.compute_prefix_key({
            "model": "Ornith-1.5-9B",
            "instructions": "You are a coding assistant.",
            "input": [
                {"role": "user", "content": "Fix bug A"},
                {"role": "assistant", "content": "Done"},
                {"role": "user", "content": "Now test it"},
            ],
        })
        k3 = R.compute_prefix_key({
            "model": "Ornith-1.5-9B",
            "input": "Hello world",
        })
        self.assertIsNotNone(k1)
        self.assertEqual(k1, k2)
        self.assertIsNotNone(k3)
        self.assertNotEqual(k1, k3)

    def test_proxy_request_releases_in_flight_on_early_disconnect_and_cancel(self):
        import anyio

        async def _run():
            backend = R.Backend(
                port=18129, status="ok", model="Ornith-1.5-9B", mode="dflash",
                last_ok=R.time.monotonic(),
            )
            orig_backends = dict(R.pool.backends)
            orig_client = R.pool.proxy_client
            closed_count = [0]

            class _FakeResp:
                status_code = 200
                headers = R.httpx.Headers({"content-type": "text/event-stream"})

                async def aiter_raw(self):
                    yield b"data: 1\n\n"
                    await asyncio.sleep(5)

                async def aclose(self):
                    closed_count[0] += 1

            class _FakeClient:
                def __init__(self, mode):
                    self.mode = mode

                def build_request(self, **_kw):
                    return object()

                async def send(self, _req, stream=True):
                    if self.mode == "cancel_send":
                        raise asyncio.CancelledError()
                    return _FakeResp()

            def _make_request():
                scope = {
                    "type": "http", "method": "POST", "path": "/v1/chat/completions",
                    "query_string": b"", "headers": [(b"content-type", b"application/json")],
                }
                body = b'{"model":"Ornith-1.5-9B","messages":[{"role":"user","content":"hi"}]}'
                sent = [False]

                async def recv():
                    if not sent[0]:
                        sent[0] = True
                        return {"type": "http.request", "body": body, "more_body": False}
                    return {"type": "http.disconnect"}

                return R.Request(scope, recv)

            try:
                R.pool.backends = {18129: backend}
                # Case 1: CancelledError during proxy_client.send() must release in_flight.
                R.pool.proxy_client = _FakeClient("cancel_send")
                with self.assertRaises(asyncio.CancelledError):
                    await R.proxy_request(_make_request())
                self.assertEqual(backend.in_flight, 0)

                # Case 2: Early http.disconnect before body_iterator starts must close & release.
                R.pool.proxy_client = _FakeClient("ok")
                resp = await R.proxy_request(_make_request())
                self.assertEqual(backend.in_flight, 1)

                async def early_disconnect():
                    return {"type": "http.disconnect"}

                async def noop_send(_msg):
                    pass

                await resp({"type": "http"}, early_disconnect, noop_send)
                self.assertEqual(backend.in_flight, 0)
                self.assertEqual(closed_count[0], 1)

                # Case 3: Cancelled scope while pool.lock is contended must still release via shield.
                resp2 = await R.proxy_request(_make_request())
                self.assertEqual(backend.in_flight, 1)
                with anyio.CancelScope() as scope:
                    scope.cancel()
                    await resp2.cleanup(failed=False)
                self.assertEqual(backend.in_flight, 0)
                self.assertEqual(closed_count[0], 2)
            finally:
                R.pool.backends = orig_backends
                R.pool.proxy_client = orig_client

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
