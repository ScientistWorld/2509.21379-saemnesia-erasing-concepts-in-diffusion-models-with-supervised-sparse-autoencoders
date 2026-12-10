# Hardening runs (see `HARDENING.md` at the root for the report)

- `analyze.py`: combined rank proxy, paired image and cell bootstraps, and seed noise over every hidden-test score file listed in `SOURCES`. Writes `summary.md` and `summary.json`. The per-image records it reads (`tmp/hardening/...`) are deliberately not committed (they break the hidden grid down per cell).
- `select_better.py`: pre-registered better-variant choice, made on the visible grid only.
- `make_modules.py`: builds the no-op and shortcut modules: NaN, file reader, probe-and-wipe.
- `run_variants.sh`: job-4 variant builder (ablation, closed form, seeds, search variants).
- `l1_sweep.sh`, `pick_l1.py`, `l1_sweep.json`, `diag_sae.py`, `diag_sae.json`: the L1-normalisation fix of the reference (job 2).
- `smoke.sh`, `check_smoke.py`: truncated-grid smoke test.
- `jobN/`: each job's driver (`run.sh`), its score files, analysis and logs. The drivers predate the final `scripts/evaluate_test.sh`, which now rejects arguments. To rerun one, replace `bash scripts/evaluate_test.sh <flags>` with `python eval/test/evaluate.py <flags>`.
