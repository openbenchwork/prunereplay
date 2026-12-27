# Pre-registered gate — prunereplay

Copied verbatim from `/home/moy/workspaces/proposals/batch-07-selected.md` (prunereplay) on 2026-12-27 before building. Do not weaken.

- S1: import 256 complete curves from each of 8 LCBench tasks (Australian, Fashion-MNIST, adult, credit-g, vehicle, segment, phoneme, bank-marketing), 50 epochs each: curves==2048, observations==102400, tasks==8.
- S2: match direct Optuna 5.1.0 `Trial.report()`/`should_prune()` on 400 independent sequential replay scenarios across all four pruners; decision_mismatches==0.
- S3: evaluate 24 predefined policy configs × 8 tasks × 10 deterministic trial orders = 1,920 scenario reports; missing==0.
- S4: in >=4 of 8 tasks identify a policy saving >=15% measured training time with median final validation-accuracy regret <=0.5 percentage points on 5 held-out orders (selection uses only the other 5 orders).
- S5: flag all 100 artificially censored studies as lacking complete counterfactual evidence; 0 unconditional guarantees.
- Kill: any mismatch with direct Optuna oracle; <4 qualifying tasks; incomplete dataset coverage; any unconditional recommendation based on censored outcomes.

## Automated check

`uv run python experiments/check_gate.py` reads the checked-in reports and
checked-in evidence, verifies their internal consistency, and emits
`reports/gate.json` with per-criterion observed values and thresholds. It is
also run in tests/CI.
