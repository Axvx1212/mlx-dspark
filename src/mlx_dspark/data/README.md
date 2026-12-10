# Package data

`frspec_empirical_v1.npz` — FR-Spec draft-shortlist rank for Inkling-2-Mini (200,058-row vocabulary),
read by `inkling_turbo._load_frspec_table()`.

- Content: the measured token rank, cut into 256-id buckets (`rank_deltas`, int32 [B, 256], each
  bucket sorted and delta-encoded) plus a JSON `meta` string (sha256 of the decoded ids, default
  size 49,152, weights, provenance). The shortlist at size V is the first V/256 buckets.
- Ranking: pinned structural ids first (ids < 256, ids >= 199,998, ASCII digit/whitespace/punctuation
  tokens), then weighted per-domain frequency on a license-clean corpus (MIT, Apache-2.0, BSD,
  PSF sources and base-model outputs on build-side prompts; 28.7 M tokens).
- Build record: TPSExperiments `experiments/15-upstream-and-drafter-audit`, run
  `20261210T174220Z-exp15f` (`corpus_manifest.json`, `shortlist_offline_eval.json`).
- Target-verified lossless: every emitted token is verified by the full target model (T=0 greedy trajectories can differ across shortlist tables at near-tied bf16 logits due to tree-verify batch-width numerics). `MLX_DSPARK_FRSPEC_TABLE=stock` restores the stock
  ranking (65,536 rows); a missing or corrupt file falls back to it automatically.
