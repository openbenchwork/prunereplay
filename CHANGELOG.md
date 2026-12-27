# Changelog

## v0.1.0 — 2026-12-27

- Initial release. Pre-registered gate passed (`reports/gate.json`:
  `gate_passed=true`, all S1–S5 passed, no kill criterion triggered).
- Pinned SyneTune LCBench representation at revision
  `995af6f66f6036c038191cd9ee7e7ce844440922` with size/SHA-256 verification
  for six files; imported 256 complete 50-epoch curves for each of 8 named
  tasks (2,048 curves, 102,400 observations).
- Optuna 5.1.0 replay engine supporting `MedianPruner`, `PercentilePruner`,
  `ThresholdPruner` and `NopPruner`; matched direct
  `Trial.report()`/`should_prune()` oracle on 400 sequential scenarios
  (281,947 decisions, 0 mismatches).
- 24 predefined policy configs × 8 tasks × 10 deterministic orders = 1,920
  complete scenario reports with per-scenario resume checkpoints.
- Held-out constrained policy selection (select on orders 0–4, validate on
  orders 5–9): 8/8 tasks qualify (>=15% savings, <=0.5 pp median regret).
- Censoring audit: 100/100 artificially censored studies flagged as lacking
  complete counterfactual evidence; 0 unconditional guarantees.
- Read-only Optuna SQLite study importer (treats `PRUNED` trials as censored)
  and CLI: `version`, `policies`, `replay-lcbench`, `import-study`,
  `audit-study`.
- Tests, packaging (`uv build`), offline/live CI, methodology and findings
  reports.
