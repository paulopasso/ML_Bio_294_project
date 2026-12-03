# How to regenerate every number and figure in the deliverables

Branch `latent-knob`. Interpreter `.venv/bin/python`. All paths relative to the
repo root. **`main` is untouched and nothing was pushed.**

---

## The short version

```bash
.venv/bin/python scripts/coord_results_table.py   # -> RESULTS-table.md
.venv/bin/python scripts/coord_fig_ladder.py      # -> figures/fig5_suppression.png   THE figure
.venv/bin/python scripts/coord_fig_tradeoff.py    # -> figures/fig4_tradeoff.png
.venv/bin/python scripts/coord_fig_retraction.py  # -> figures/fig3_retraction.png
.venv/bin/python scripts/coord_figures.py         # -> figures/fig1,fig2  (SUPERSEDED, stamped)
```

None of these refold or regenerate anything. They read parquets and finish in
seconds. **The expensive artifacts — ESMFold refolds and LD1 samples — are
checkpointed in `results/` and are not reproduced by the above.**

---

## Conventions, because mixing them produced a false result once

- **Bootstrap:** percentile, 4000 draws, seed 0, unless a script says otherwise.
- **Paired vs unpaired.** *Paired* = the arms share parent backbones (B1 vs
  B1+MPNN; any "same backbone" contrast). *Unpaired* = the arms sit on
  different parents **by construction** (B1+MPNN vs MPNN-on-B0). Both are
  legitimate; **prefer paired where it exists**, and never hold a shared
  baseline fixed while bootstrapping a ratio against it — that understates the
  interval and is how a non-significant contrast was once reported as
  significant.
- **Side-chain treatment is NOT matched.** Generated arms carry
  `refiner == "faspr"`; `crystal` and `afdb` carry `refiner == "none"` only,
  having their own native side chains. **Filtering to `faspr` alone silently
  drops both natural references.** This bug happened; the figure scripts now
  select `(refiner == "faspr") | (arm in {crystal, afdb})`.
- **Join on `(spec, stage, seed)`, never on arm name.** The name `bb0.1_lat1`
  collides across stages — it holds both the canonical bank and an unrelated
  exploratory cell.
- **Reproducibility of generation is keyed on the QUADRUPLE
  `(spec, seed, n, thread count)`**, not the triple. Thread count changes float
  reduction order. Banks were generated at `OMP_NUM_THREADS=8`.

---

## Which artifact backs which claim

| claim | script | artifact |
|---|---|---|
| the five-statistic ordering | `coord_results_table.py` | `results/a5_b4.parquet` |
| the permutation nulls | `coord_fig_ladder.py` | `results/a5_null.parquet` |
| usable yield, scTM, natural anchor | — | `results/a2_designability.parquet` |
| adversary nulls, 0/40 | — | `results/a2_adv_designability.parquet` |
| frozen joint metric (`a7-1.0`) | — | `results/a7_metric_frozen.json`, `a7_*.parquet` |
| natural-calibrated geometry gate | `coord_yield_u3.py` | `results/a6_u3_bounds.json` |
| cost denominators | `coord_cost_yield.py` | `results/a2_*.parquet` |
| parent provenance, scale-up | — | `results/a3_parents.parquet` (see `bank` column) |

**`results/a3_parents.parquet` rows do NOT all live in the same npz.** Address
a parent as **`(row.bank, row.npz_key_X, row["index"])`**, caching banks by
path. `max_abs_diff_vs_canonical` carries the bit-identity check (0.0 means the
row reproduces the canonical bank exactly); `sha256_16` is per-protein
provenance.

---

## What is NOT reproducible from this repo

- **ESMFold refolds** (~604 of them, CPU fp32, ~30 s each). Checkpointed in the
  `a2_*` parquets. Re-running costs ~5 CPU-hours.
- **LD1 samples.** Checkpointed in `results/correction_samples.npz` (canonical,
  n=30/arm) and `results/a3_samples.npz` (scaled, suffixed `_SCALED`/`_EQ8`).
- **Model weights.** Not in the repo; see `README.md` on `main` for checkpoint
  SHA-256s.

## Figures that are deliberately wrong

`figures/fig1_frontier.png` and `fig2_usable_yield.png` plot the **retracted**
framing and carry a visible SUPERSEDED banner. They are kept because the
reversals are part of the result. **Do not quote them.**
