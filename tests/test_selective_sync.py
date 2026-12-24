"""Unit tests for the selective upstream sync engine and local Turbo + MLXMonitor invariants."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_sync_module():
    spec = importlib.util.spec_from_file_location(
        "selective_upstream_sync",
        REPO_ROOT / "scripts" / "selective_upstream_sync.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SYNC = _load_sync_module()


class TestSelectiveSyncPolicy(unittest.TestCase):
    def setUp(self):
        self.policy = SYNC.load_policy(REPO_ROOT)

    def test_required_invariants_hold_on_repo(self):
        failures = SYNC.check_invariants(REPO_ROOT, self.policy)
        self.assertEqual(failures, [], f"Local hook invariants broken: {failures}")

    def test_classify_owned_paths_skipped(self):
        for path in (
            "src/mlx_dspark/inkling_turbo.py",
            "src/mlx_dspark/tree_sampling.py",
            "native/turbo_moe/bridge.cpp",
            "apps/MLXMonitor/Sources/MLXMonitor/StatusBarView.swift",
            "scripts/install.sh",
            ".github/workflows/docs.yml",
            "README.md",
        ):
            dec, _ = SYNC.classify_commit(
                "abcdef1234567890",
                [path],
                self.policy,
                allow_commits=set(),
                include_hotpath=False,
                include_non_runtime=False,
            )
            self.assertEqual(dec, "SKIP_OWNED", f"Expected SKIP_OWNED for {path}, got {dec}")

    def test_classify_protected_hotpath_skipped(self):
        for path in (
            "src/mlx_dspark/inkling_fused.py",
            "src/mlx_dspark/inkling_kernels.py",
            "src/mlx_dspark/inkling_cache.py",
            "src/mlx_dspark/dflash_model.py",
            "src/mlx_dspark/skinny_qmm.py",
        ):
            dec, _ = SYNC.classify_commit(
                "1234567890abcdef",
                [path],
                self.policy,
                allow_commits=set(),
                include_hotpath=False,
                include_non_runtime=False,
            )
            self.assertEqual(dec, "SKIP_HOTPATH", f"Expected SKIP_HOTPATH for {path}, got {dec}")

    def test_classify_explicit_allow_overrides_hotpath(self):
        dec, _ = SYNC.classify_commit(
            "6793828abcdef1234",
            ["src/mlx_dspark/inkling_kernels.py"],
            self.policy,
            allow_commits={"6793828"},
            include_hotpath=False,
            include_non_runtime=False,
        )
        self.assertEqual(dec, "TRY_ISOLATED")

    def test_classify_shared_hook_tested(self):
        dec, _ = SYNC.classify_commit(
            "aaaabbbbccccdddd",
            ["src/mlx_dspark/server.py"],
            self.policy,
            allow_commits=set(),
            include_hotpath=False,
            include_non_runtime=False,
        )
        self.assertEqual(dec, "TRY_SHARED")

    SPILL_AND_ANE_HOOK_FILES = (
        "src/mlx_dspark/prefix_cache.py",     # L2 SSD spill of checkpoint slots
        "src/mlx_dspark/memory_guard.py",     # critical-only between prefill chunks, on_idle
        "src/mlx_dspark/calibrate.py",        # turns ANE co-prefill on (apply_ane_prefill)
        "src/mlx_dspark/wide_gemm.py",        # routes prefill GEMMs to ANE; suspend_offload
    )

    def test_spill_and_ane_hook_files_are_shared_and_guarded(self):
        """Upstream is active in these files, so its commits are tried (not skipped as owned),
        but each carries local hooks that a clean cherry-pick must not drop."""
        inv = self.policy["required_invariants"]
        for path in self.SPILL_AND_ANE_HOOK_FILES:
            dec, _ = SYNC.classify_commit(
                "abcdef0123456789", [path], self.policy, allow_commits=set(),
                include_hotpath=False, include_non_runtime=False,
            )
            self.assertEqual(dec, "TRY_SHARED", path)
            self.assertTrue(inv.get(path), f"no required_invariants for {path}")
        for needle in ("class PrefixCache", "def acquire(", "def checkpoint(", "def shed(",
                       "def _save_checkpoint_spill("):
            self.assertIn(needle, inv["src/mlx_dspark/prefix_cache.py"])
        self.assertIn("_ane.release_singleton_models()", inv["src/mlx_dspark/server.py"])
        self.assertIn("def release_singleton_models(", inv["src/mlx_dspark/ane_prefill.py"])

    def test_an_upstream_change_dropping_a_spill_or_guard_hook_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="test-selective-sync-inv-") as td:
            wt = Path(td)
            for rel in self.policy["required_invariants"]:
                dst = wt / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text((REPO_ROOT / rel).read_text())
            self.assertEqual(SYNC.check_invariants(wt, self.policy), [])
            for rel, old, new in (
                ("src/mlx_dspark/prefix_cache.py", "def _save_checkpoint_spill(", "def _spill("),
                ("src/mlx_dspark/memory_guard.py", "def on_idle(", "def drain("),
            ):
                f = wt / rel
                f.write_text(f.read_text().replace(old, new))
            failures = SYNC.check_invariants(wt, self.policy)
        self.assertEqual(len(failures), 2, failures)
        self.assertIn("def _save_checkpoint_spill(", failures[0] + failures[1])
        self.assertIn("def on_idle(", failures[0] + failures[1])

    def test_classify_isolated_runtime_safe(self):
        dec, _ = SYNC.classify_commit(
            "eeeeffff00001111",
            ["src/mlx_dspark/anthropic_api.py", "src/mlx_dspark/telemetry.py"],
            self.policy,
            allow_commits=set(),
            include_hotpath=False,
            include_non_runtime=False,
        )
        self.assertEqual(dec, "TRY_ISOLATED")

    def test_classify_non_runtime_skipped(self):
        dec, _ = SYNC.classify_commit(
            "2222333344445555",
            ["docs/content/start/mac-app.md", "Casks/mlx-dspark.rb"],
            self.policy,
            allow_commits=set(),
            include_hotpath=False,
            include_non_runtime=False,
        )
        self.assertEqual(dec, "SKIP_NON_RUNTIME")

    def test_end_to_end_isolated_cherry_pick_in_temp_repo(self):
        with tempfile.TemporaryDirectory(prefix="test-selective-sync-") as td:
            root = Path(td)
            upstream = root / "upstream"
            local = root / "local"
            upstream.mkdir()

            def g(repo, *args):
                return subprocess.run(
                    ["git", *args], cwd=repo, check=True, text=True, capture_output=True
                )

            g(upstream, "init", "-b", "main")
            g(upstream, "config", "user.name", "Test")
            g(upstream, "config", "user.email", "test@example.com")

            (upstream / "src" / "mlx_dspark").mkdir(parents=True)
            (upstream / "src" / "mlx_dspark" / "telemetry.py").write_text("X = 1\n")
            (upstream / "src" / "mlx_dspark" / "inkling_fused.py").write_text("FUSED = 1\n")
            (upstream / "src" / "mlx_dspark" / "server.py").write_text("HEAD = 1\n\n\nHOOK = 0\n")
            g(upstream, "add", ".")
            g(upstream, "commit", "-m", "base")
            g(upstream, "tag", "v0.21.3")

            # Clone into local and add local policy + hook
            g(root, "clone", str(upstream), str(local))
            g(local, "remote", "rename", "origin", "upstream")
            g(local, "config", "user.name", "Test")
            g(local, "config", "user.email", "test@example.com")
            (local / "src" / "mlx_dspark" / "server.py").write_text("HEAD = 1\n\n\nHOOK = 'LOCAL_TURBO'\n")
            policy = {
                "schema_version": 2,
                "upstream_remote": "upstream",
                "upstream_url": str(upstream),
                "upstream_branch": "main",
                "base_tag": "v0.21.3",
                "local_branch": "main",
                "runtime_prefix": "src/mlx_dspark/",
                "owned_paths": [".local-upgrade-policy.json"],
                "protected_hotpath_files": ["src/mlx_dspark/inkling_fused.py"],
                "shared_hook_files": ["src/mlx_dspark/server.py"],
                "required_invariants": {"src/mlx_dspark/server.py": ["LOCAL_TURBO"]},
                "health_url": "http://127.0.0.1:18129/health",
                "metrics_url": "http://127.0.0.1:18129/metrics",
                "launchd_label": "local.inkling-mlx",
            }
            (local / ".local-upgrade-policy.json").write_text(json.dumps(policy))
            g(local, "add", ".")
            g(local, "commit", "-m", "local: add turbo hook")

            # Add 3 upstream commits: safe isolated, conflicting hook, protected hotpath
            (upstream / "src" / "mlx_dspark" / "telemetry.py").write_text("X = 2\n")
            g(upstream, "commit", "-am", "upstream: safe telemetry fix")

            (upstream / "src" / "mlx_dspark" / "server.py").write_text("HEAD = 1\n\n\nHOOK = 'CONFLICT'\n")
            g(upstream, "commit", "-am", "upstream: conflicting hook edit")

            (upstream / "src" / "mlx_dspark" / "inkling_fused.py").write_text("FUSED = 2\n")
            g(upstream, "commit", "-am", "upstream: hotpath change")

            out_json = root / "res.json"
            rc = SYNC.cmd_upgrade(
                local,
                policy,
                Path(sys.executable),
                apply=True,
                ci_mode=True,
                target_ref="upstream/main",
                allow_commits=set(),
                include_hotpath=False,
                include_non_runtime=False,
                no_restart=True,
                state_path=None,
                log_path=None,
                summary_path=None,
                json_out=out_json,
            )
            self.assertEqual(rc, 0)
            res = json.loads(out_json.read_text())
            self.assertTrue(res["changed"])
            self.assertEqual(len(res["accepted"]), 1)
            statuses = {r["subject"]: r["status"] for r in res["results"]}
            self.assertEqual(statuses["upstream: safe telemetry fix"], "ACCEPT")
            self.assertEqual(statuses["upstream: conflicting hook edit"], "SKIP_CONFLICT")
            self.assertEqual(statuses["upstream: hotpath change"], "SKIP_HOTPATH")
            # Confirm local file states
            self.assertEqual((local / "src" / "mlx_dspark" / "telemetry.py").read_text(), "X = 2\n")
            self.assertIn("LOCAL_TURBO", (local / "src" / "mlx_dspark" / "server.py").read_text())
            self.assertEqual((local / "src" / "mlx_dspark" / "inkling_fused.py").read_text(), "FUSED = 1\n")

    def test_hotpath_commit_already_folded_in_locally_is_subsumed(self):
        """2ebe3ed's case: a local lock commit carried an upstream hot-path change without an
        Upstream-Commit trailer, so the commit kept showing up as SKIP_HOTPATH."""
        with tempfile.TemporaryDirectory(prefix="test-selective-sync-sub-") as td:
            root = Path(td)
            upstream, local = root / "upstream", root / "local"
            upstream.mkdir()

            def g(repo, *args):
                return subprocess.run(
                    ["git", *args], cwd=repo, check=True, text=True, capture_output=True
                )

            g(upstream, "init", "-b", "main")
            g(upstream, "config", "user.name", "Test")
            g(upstream, "config", "user.email", "test@example.com")
            pkg = upstream / "src" / "mlx_dspark"
            pkg.mkdir(parents=True)
            (pkg / "multirow_attn.py").write_text("MAX_SG = 32\n")
            (pkg / "inkling_fused.py").write_text("FUSED = 1\n")
            (upstream / "tests").mkdir()
            (upstream / "tests" / "test_multirow_attn.py").write_text("T = 1\n")
            g(upstream, "add", ".")
            g(upstream, "commit", "-m", "base")
            g(upstream, "tag", "v0.21.3")

            g(root, "clone", str(upstream), str(local))
            g(local, "remote", "rename", "origin", "upstream")
            g(local, "config", "user.name", "Test")
            g(local, "config", "user.email", "test@example.com")
            policy = {
                "schema_version": 2,
                "upstream_remote": "upstream",
                "upstream_url": str(upstream),
                "upstream_branch": "main",
                "base_tag": "v0.21.3",
                "local_branch": "main",
                "runtime_prefix": "src/mlx_dspark/",
                "owned_paths": [".local-upgrade-policy.json"],
                "protected_hotpath_files": [
                    "src/mlx_dspark/multirow_attn.py", "src/mlx_dspark/inkling_fused.py"],
                "shared_hook_files": [],
                "required_invariants": {},
                "health_url": "http://127.0.0.1:18129/health",
                "metrics_url": "http://127.0.0.1:18129/metrics",
                "launchd_label": "local.inkling-mlx",
            }
            (local / ".local-upgrade-policy.json").write_text(json.dumps(policy))
            # the local lock commit folds in upstream's runtime change (no trailer), but its
            # test file differs by a line — only runtime blobs decide subsumption
            (local / "src" / "mlx_dspark" / "multirow_attn.py").write_text("MAX_SG = 14\n")
            (local / "tests" / "test_multirow_attn.py").write_text("T = 2  # local\n")
            g(local, "add", ".")
            g(local, "commit", "-m", "local: lock")

            (upstream / "src" / "mlx_dspark" / "multirow_attn.py").write_text("MAX_SG = 14\n")
            (upstream / "tests" / "test_multirow_attn.py").write_text("T = 2\n")
            g(upstream, "commit", "-am", "upstream: per-width thresholds")
            (upstream / "src" / "mlx_dspark" / "inkling_fused.py").write_text("FUSED = 2\n")
            g(upstream, "commit", "-am", "upstream: real hotpath change")

            state = root / "state.json"
            state.write_text(json.dumps({"applied": {}, "skipped": {}, "last_checked": None,
                                         "last_applied": None}))
            out_json = root / "res.json"
            rc = SYNC.cmd_upgrade(
                local, policy, Path(sys.executable), apply=True, ci_mode=True,
                target_ref="upstream/main", allow_commits=set(), include_hotpath=False,
                include_non_runtime=False, no_restart=True, state_path=state, log_path=None,
                summary_path=None, json_out=out_json,
            )
            self.assertEqual(rc, 0)
            results = json.loads(out_json.read_text())["results"]
            statuses = {r["subject"]: r["status"] for r in results}
            self.assertEqual(statuses["upstream: per-width thresholds"], "SUBSUMED")
            reasons = {r["subject"]: r["reason"] for r in results}
            self.assertIn("tests/test_multirow_attn.py", reasons["upstream: per-width thresholds"])
            self.assertEqual(statuses["upstream: real hotpath change"], "SKIP_HOTPATH")
            st = json.loads(state.read_text())
            sub_sha = g(upstream, "rev-parse", "HEAD~1").stdout.strip()
            self.assertTrue(st["applied"][sub_sha]["subsumed"])
            self.assertNotIn(sub_sha, st["skipped"])
            # nothing in the local tree moved
            self.assertEqual((local / "src" / "mlx_dspark" / "inkling_fused.py").read_text(), "FUSED = 1\n")

    def test_restart_and_verify_server_accepts_ornith_and_gates_inkling_turbo(self):
        """Regression for AUD-018 (F-E01): Ornith-1.5-9B reports turbo=None and must pass
        health verification, while Inkling-2-Mini still requires full Turbo v3 invariants."""
        from unittest import mock

        policy = {
            "launchd_label": "local.inkling-mlx",
            "health_url": "http://127.0.0.1:18129/health",
            "metrics_url": "http://127.0.0.1:18129/metrics",
        }
        fake_ok = subprocess.CompletedProcess([], 0, stdout="", stderr="")

        def _check(health_payload):
            def _fetch(url, timeout=4.0):
                if url.endswith("/health"):
                    return health_payload
                return {"active_requests": 0, "queued_requests": 0}

            with mock.patch.object(SYNC, "run", return_value=fake_ok), \
                 mock.patch.object(SYNC, "fetch_json", side_effect=_fetch), \
                 mock.patch.object(SYNC.time, "sleep", return_value=None):
                return SYNC.restart_and_verify_server(policy, timeout_s=5.0)

        ok_ornith, msg_ornith = _check({
            "status": "ok", "loading": False,
            "model": "ornith-ai/Ornith-1.5-9B-MLX-4bit", "mode": "dflash", "turbo": None,
        })
        self.assertTrue(ok_ornith, msg_ornith)

        ok_ink_bad, msg_ink_bad = _check({
            "status": "ok", "loading": False,
            "model": "thinkingmachines/Inkling-2-Mini", "mode": "dflash", "turbo": None,
        })
        self.assertFalse(ok_ink_bad)
        self.assertIn("turbo.enabled", msg_ink_bad)

        ok_ink_good, msg_ink_good = _check({
            "status": "ok", "loading": False,
            "model": "thinkingmachines/Inkling-2-Mini", "mode": "dflash",
            "turbo": {"enabled": True, "mega_moe": True, "drafter_turbo": True},
        })
        self.assertTrue(ok_ink_good, msg_ink_good)

    def test_verify_worktree_allows_ornith_without_native_so(self):
        """Regression for AUD-018 / AUD-019: verify_worktree must succeed on cmake-less
        Ornith installs (no _inkling_turbo_moe*.so) and when skip_native_import=True."""
        from unittest import mock

        with tempfile.TemporaryDirectory(prefix="test-wt-ornith-") as td:
            root = Path(td)
            repo = root / "repo"
            wt = root / "wt"
            (repo / "src" / "mlx_dspark").mkdir(parents=True)
            (wt / "src" / "mlx_dspark").mkdir(parents=True)
            (wt / "src" / "mlx_dspark" / "__init__.py").write_text("X = 1\n")
            policy = {"required_invariants": {}, "health_url": "http://127.0.0.1:18129/health"}
            fake_smoke = subprocess.CompletedProcess([], 0, stdout="SMOKE_OK\n", stderr="")

            with mock.patch.object(SYNC, "fetch_json", return_value={"model": "ornith-ai/Ornith-1.5-9B-MLX-4bit"}), \
                 mock.patch.object(SYNC, "run", return_value=fake_smoke):
                ok, errs = SYNC.verify_worktree(wt, repo, policy, Path(sys.executable), ci_mode=False)
            self.assertTrue(ok, errs)

            with mock.patch.object(SYNC, "fetch_json", return_value={"model": "thinkingmachines/Inkling-2-Mini"}), \
                 mock.patch.object(SYNC, "run", return_value=fake_smoke):
                ok_ink, errs_ink = SYNC.verify_worktree(wt, repo, policy, Path(sys.executable), ci_mode=False)
            self.assertFalse(ok_ink)
            self.assertIn("missing compiled _inkling_turbo_moe", errs_ink[0])

            # With skip_native_import=True (pending MLX ABI rebuild), worktree gate passes before rebuild.
            with mock.patch.object(SYNC, "fetch_json", return_value={"model": "thinkingmachines/Inkling-2-Mini"}), \
                 mock.patch.object(SYNC, "run", return_value=fake_smoke):
                ok_abi, errs_abi = SYNC.verify_worktree(
                    wt, repo, policy, Path(sys.executable), ci_mode=False, skip_native_import=True,
                )
            self.assertTrue(ok_abi, errs_abi)


if __name__ == "__main__":
    unittest.main()
