# Figure 6 — chemistry versus foldability

Two separate files. 6a is the trade-off curve; 6b is the one number that
survives conditioning.

---

## 6a — `fig6a_tradeoff.png` / `.pdf` / `.json`

**Script** `figs2/fig6a_tradeoff.py` (simplification of `figs/fig5_tradeoff.py`,
left panel, with the chemistry selection corrected — see *Correction* below).

**Takeaway (one sentence).** Turning the latent sampling temperature up moves
the model's surface chemistry from far below natural toward natural, and pays
for it with a collapse in predicted co-designability, 92% → 53% → 20%.

### Sources
| quantity | file | dataset origin |
| --- | --- | --- |
| co-designability | `results/a2_designability.parquet` | ESMFold **REFOLDED** predictions of generated backbones |
| surface chemistry | `results/a3_noise_sweep.parquet` | **GENERATED** structures |
| natural references | `results/a6_reproduce.parquet` (`sr_rsa`) | PDB crystal (n = 90) and AFDB (n = 90) |

### Points plotted
| η_z | co-designability [95% CI] | n structures / seeds | surf_ratio [95% CI] | chemistry arm, stage, n |
| --- | --- | --- | --- | --- |
| 0.1 | 0.920 [0.860, 0.970] | 100 / 10 | 0.1607 [0.1163, 0.2071] | `bb0.1_lat0.1`, canonical, 30 |
| 1.0 | 0.530 [0.430, 0.620] | 100 / 10 | 0.4871 [0.4274, 0.5435] | `bb0.1_lat1`, canonical, 30 |
| 1.5 | 0.200 [0.100, 0.300] | 30 / 3 | 0.5792 [0.5124, 0.6464] | `bb0.1_lat1.5_FINAL`, final, 30 |

Natural references: crystal **0.5920** (n = 90), AFDB **0.6496** (n = 90).

### Metric definitions
- **surf_ratio** — surface hydrophobic enrichment, exposure defined by
  **RSA > 0.5**. NON-MONOTONE: random placement drives it to 1.0, natural
  proteins sit at 0.59–0.65, and the model sits LOW (0.16 at η_z = 0.1). The
  model UNDER-exposes hydrophobics; more latent noise pushes exposure UP toward
  nature. Several repo write-ups state this backwards.
- **Computational co-designability** — `scTM_indexed ≥ 0.80` AND
  `mean pLDDT ≥ 70`, both required, on the model's own co-generated sequence
  refolded with `facebook/esmfold_v1`. It is a **prediction**. Nothing was
  expressed in a lab and no experimental folding was measured.

### Experimental unit, filtering, statistics
- Yield axis: unit = generated structure, clustered by generation seed.
  Seed-clustered bootstrap, 4000 resamples (`figs/style.py cluster_boot`).
- Chemistry axis: unit = generated protein. i.i.d. bootstrap over proteins,
  4000 resamples.
- MPNN-redesigned arms (`B4_mpnn`, `mpnn_highnoise`, `mpnn_etaz1.5`) and
  `rep_hyd6` are excluded: they change the sequence, so they are not points on
  an η_z curve.

### Correction made to the inherited pipeline (important)
`figs/fig5_tradeoff.py` selected chemistry with
`bb_noise == 0.1 and not arm.contains("PILOT|FINAL")`. That filter

1. does not exclude `stage == "exploratory"`, so it pooled the canonical bank
   with single-seed tuning runs — `scripts/a3_parents.py` states explicitly
   that no arm's proteins may be pooled across stages;
2. does not restrict length, so the η_z = 1.5 point mixed L = 128 with L = 200;
3. excluded `bb0.1_lat1.5_FINAL`, which `scripts/a3_parents.py:155` aliases to
   `etaz1.5_a3bank` — i.e. it is the *same 30 structures* whose
   co-designability is on the y axis.

Corrected: one stage, L = 128, seeds 0/1/2, n = 30 for all three points.

| η_z | old surf_ratio (n) | new surf_ratio (n) |
| --- | --- | --- |
| 0.1 | 0.1547 (46) | **0.1607** (30) |
| 1.0 | 0.4890 (38) | **0.4871** (30) |
| 1.5 | 0.6691 (16) | **0.5792** (30) |

The η_z = 1.5 point moves materially: it no longer sits *past* AFDB, it sits
just *below* the crystal reference. The qualitative message is unchanged.

### Limitations a reviewer could raise
- **The y axis is a prediction, not an experiment.** ESMFold scTM/pLDDT is a
  proxy for foldability. Nothing was expressed.
- **The two axes are measured on different structure sets for η_z 0.1 and
  1.0.** Chemistry comes from the 30 canonical-bank structures (seeds 0–2);
  yield from all 100 (seeds 0–9), which spans two banks. For η_z = 1.5 the two
  axes are on the same 30 structures.
- **Three points is not a curve.** We interpolate nothing; the line is a guide
  between measured points only.
- **No canonical η_z = 1.5 arm exists.** Its point uses the `final` stage
  (frozen-config run at canonical footing). That is the matched choice, but it
  is a different stage label from the other two.
- **The natural reference set is longer than the generated set** (mean L ≈ 155
  AFDB / 166 crystal vs L = 128 generated). The n = 30 reference set in
  `results/a5_proteins.parquet` gives 0.5946 / 0.6457, which agrees closely,
  so the choice does not matter here — but the repo holds three incompatible
  crystal/AFDB pairs and the talk should use one.
- η_z = 1.5 rests on only 3 seeds; its co-designability CI [10%, 30%] is wide.
- **Cross-figure consistency check.** Figure 4b's "La-Proteina default" bar is
  0.1906 [0.1522, 0.2318] on 80 proteins from `knob_samples.npz` (stock LD1,
  400 steps, L 64–300). 6a's η_z = 0.1 point is 0.1607 [0.1163, 0.2071] on the
  30 canonical L = 128 proteins. Same metric and same natural references, but
  different banks and different length ranges, so the two default values do
  not coincide. Their intervals overlap heavily. If the talk shows both, say
  which bank each is.

---

## 6b — `fig6b_quality_matched.png` / `.pdf` / `.json`

**Script** `figs2/fig6b_quality_matched.py`. Imports `load()`, `pop_masks()`
and `quality_matched()` from `scripts/a5_chemgain.py`; nothing is
reimplemented.

**Takeaway (one sentence).** The η_z 1.0 chemistry advantage is not an artefact
of better-folding survivors: on 24 proteins matched one-to-one on folding
quality it is still +2.90 Å² per residue [+1.52, +4.23].

### Sources
`results/a5_canonical.parquet` (run `allseeds`) joined to
`results/a2_designability.parquet`. All rows are **ESMFold-REFOLDED**
structures (`side == "refold"`).

### Rows plotted
| population | Δ (η_z 1.0 − 0.1) | 95% CI | n |
| --- | --- | --- | --- |
| **matched on folding quality** | **+2.90 Å²/res** | [+1.52, +4.23] | 24 matched pairs |
| no conditioning (all refolded) | +6.68 Å²/res | [+5.32, +8.06] | 90 vs 100 proteins |

Balance after matching: scTM 0.9676 (η_z 0.1) vs 0.9663 (η_z 1.0);
pLDDT 83.68 vs 83.36.

### Metric definition — read this before comparing to 6a
`apolar_pr = hpatch_total / L`: per-residue exposed apolar (**C + S**) **atom**
area in Å². Exposure is **per-atom SASA > 0**
(`scripts/a5_hpatch.py: hpatch_from_atoms`, `min_atom_sasa = 0.0`). There is
**no RSA threshold** in this statistic. It is therefore a different exposure
definition from 6a's `surf_ratio` (RSA > 0.5) and from the repo's RSA ≥ 0.25
columns (`exp_hyd_sasa`, `n_exposed_hyd`, `largest_patch`, `n_patches_ge3`).
Only one metric appears in this panel; no thresholds are mixed.

### Controls and method
- **Matching.** 1-to-1 greedy nearest-neighbour on (`scTM_indexed`, `pLDDT`)
  standardised over the pooled usable set, ascending distance, no reuse,
  caliper 0.5 sd. Paired i.i.d. bootstrap over the 24 pairs, 4000 resamples.
- **Loose row.** Unpaired two-sample i.i.d. bootstrap over proteins.
- **Dropped from the old four-population figure** (still in
  `scripts/a5_chemgain.py`, and in the sidecar JSON): "usable only (U1&U2)"
  +3.44 [+2.62, +4.23], and "matched top 53% by quality" +4.08 [+3.30, +4.86].
  Both are positive; showing the loosest and the strictest brackets them.

### Limitations a reviewer could raise
- **The caliper was binding** (largest distance used 0.4971 sd against a 0.5 sd
  caliper) and only 24 of the 53 usable η_z 1.0 proteins matched. The matched
  set is therefore the better-folding tail of the knob arm, not a random
  sample of it.
- **Matching is on two observables only** (scTM, pLDDT). Any folding-quality
  dimension they miss is not balanced.
- **The effect shrinks by more than half** under conditioning, +6.68 → +2.90.
  The direction survives; the magnitude does not.
- **Both arms sit below the natural anchor**, so "more exposed apolar area" is
  movement *toward* natural here. That would stop being true past the anchor —
  `scripts/a5_chemgain.py` applies this admissibility rule explicitly.
- The pairs are proteins, not seeds. `scripts/a5_chemgain.py` argues the
  seed-clustered interval is the honest one for unpaired contrasts; the matched
  contrast has no seed-paired analogue here.
