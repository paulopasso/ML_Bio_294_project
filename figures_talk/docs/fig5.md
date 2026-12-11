# Figure 5 — The chemistry / co-designability trade-off

**Claim.** The chemistry gain from the latent-temperature knob is real and
survives every level of conditioning on folding quality — and it is paid for in
usable yield, steeply and monotonically.

## Source
| | |
|---|---|
| script | `figs/fig5_tradeoff.py` |
| designability | `results/a2_designability.parquet` |
| chemistry | `results/a3_noise_sweep.parquet` |
| right panel | imports `scripts/a5_chemgain.py` directly — `load()`, `pop_masks()`, `quality_matched()` are **reused, not reimplemented** |
| sidecar | `fig5_chemistry_codesignability_tradeoff.json` |

## Co-designability, defined exactly
**scTM_indexed ≥ 0.80 AND mean pLDDT ≥ 70** — both required — computed on the
model's **own co-generated sequence** (not ProteinMPNN) refolded with
`facebook/esmfold_v1`. scTM is indexed, i.e. normalised by the generated chain's
length. There is **no diversity clause** in this number.

MPNN-redesigned arms (`B4_mpnn`, `mpnn_highnoise`, `mpnn_etaz1.5`) and
`rep_hyd6` are **excluded**: they change the sequence, so they are not points on
an η_z curve.

## The trade-off
| η_z | co-designability | 95% CI (seed-clustered) | n | seeds | surf_ratio | 95% CI | n |
|---|---|---|---|---|---|---|---|
| 0.1 | **92%** | [86, 97] | 100 | 10 | 0.155 | [0.121, 0.191] | 46 |
| 1.0 | **53%** | [43, 62] | 100 | 10 | 0.489 | [0.439, 0.539] | 38 |
| 1.5 | **20%** | [10, 30] | 30 | 3 | 0.669 | [0.592, 0.743] | 16 |

Natural references on the chemistry axis: crystal 0.595, AFDB 0.646.
Fisher exact for 92/100 vs 53/100: **p = 4.49 × 10⁻¹⁰**.

## The companion panel: does the gain survive conditioning?
Statistic is `apolar_pr`, per-residue exposed apolar (C+S) area, on
**ESMFold-refolded** structures throughout.

| population | gain (Å²/residue) | 95% CI | n |
|---|---|---|---|
| all refolded | +6.68 | [5.32, 8.06] | 90 vs 100 |
| usable only (U1 & U2) | +3.44 | [2.62, 4.23] | 83 vs 53 |
| matched top 53% by quality | +4.08 | [3.30, 4.86] | 48 vs 54 |
| **quality-matched pairs** | **+2.90** | [1.52, 4.23] | **24 pairs** |

All four exclude zero.

## Matching methodology
Greedy 1-to-1 nearest-neighbour on (scTM_indexed, pLDDT) standardised over the
**pooled usable set**, taken in ascending distance, no reuse, **caliper 0.5 sd**.

- **24 matched pairs.**
- Largest accepted distance **0.4971 sd** — the caliper was **binding**, not
  slack.
- Balance after matching: scTM 0.9676 vs 0.9663; pLDDT 83.68 vs 83.36
  (before: 0.9743 vs 0.9419 and 86.21 vs 80.43). See figure A5.

## Limitations, stated plainly
- The quality-matched estimate rests on **24 pairs**, not on 100 proteins.
  Quote it with its n.
- Fewer than half of each usable arm finds a match, so the matched set is the
  **better-folding tail** of the knob arm. Matching removes the
  selection-intensity confound and introduces a matching-selection one in its
  place. That is why all four populations are shown, not just the last.
- η_z = 1.5 has only 3 seeds and 30 structures.
- Chemistry and designability are measured on the **same banks** but are not
  paired structure-by-structure in the left panel.

## Provenance
Our own experiment throughout. The paper reports designability at default
settings only.
