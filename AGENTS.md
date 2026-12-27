# AGENTS.md — prunereplay

Project instructions for agents working in this repository.

## What this is

CPU-only replay of real Optuna 5.1.0 pruning policies over recorded LCBench
learning curves. No model training, no weights, no GPU, no paid APIs, no
services/timers/secrets.

## Commands

```bash
uv sync --extra dev
uv run ruff check .
uv run pytest -m "not live"        # offline, fast, zero skips
uv run python experiments/fetch_lcbench.py          # ~98 MB pinned download, SHA verified
uv run pytest -m live                                # requires fetched assets
uv run python experiments/build_reports.py --download --workers 4
uv run python experiments/check_gate.py
uv run python experiments/render_findings.py
uv build
```

## Layout and invariants

- `GATE.md` is the pre-registered gate copied verbatim from the proposal. Do
  not weaken or edit its criteria. Criteria are checked by
  `experiments/check_gate.py` -> `reports/gate.json`.
- `src/prunereplay/dataset.py` pins the SyneTune LCBench revision and SHA-256 of
  all six files. Raw assets belong in ignored `.runtime/lcbench_synetune/`
  only; never commit them, caches, or checkpoints.
- `optuna==5.1.0` is pinned; the replay engine and the direct oracle must use
  real Optuna trial lifecycles, not reimplemented pruning heuristics.
- Reports under `reports/` are generated evidence. Do not hand-edit numbers;
  regenerate with the `experiments/` scripts. Outputs are deterministic
  (canonical JSON, no timestamps), and CI verifies `git diff --exit-code`.
- Censored/pruned histories must never receive an unconditional recommendation.
  Optuna SQLite `PRUNED` trials are censored even though `trial_values` stores
  the last intermediate value.
- Sweep checkpoints live under `.runtime/checkpoints/sweep/` and replace files
  atomically; keep resume behavior intact.
- Any change to policy configs (24 total) or task list (8 named LCBench tasks)
  changes the pre-registered counts; do not change them to fit results.

## Tests

Offline tests (`-m "not live"`) must run with no network and no LCBench asset
download. Live tests (`-m live`) use the pinned real assets and are run in CI's
live job after SHA verification. Keep both passing; no skips on the primary
path.
