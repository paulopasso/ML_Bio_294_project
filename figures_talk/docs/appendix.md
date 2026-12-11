# Appendix figures A1–A6

Script: `figs/appendix.py` · sidecar: `appendix_figures.json`

---

## A1 — Steering success by residue type
**Source** `results/steering.parquet`, dose 6, direction arm.
**Unit** residue × transition case, clustered by protein.
Bars are 95% protein-clustered bootstraps, omitted where a type has fewer than
two distinct proteins. Counts shown per bar are cases and distinct proteins.
Overall 92.73%. Per-type rates vary and the small-n types carry wide or absent
intervals — do not read a ranking off this panel.

## A2 — Identity preservation vs dose
**Source** as A1, both arms, all 7 doses.
Measured **independently of rotamer success**: the fraction of edits where the
decoded amino acid is unchanged, whether or not the target was reached. The
steering direction holds identity near 1.0 to dose 6 (96.5%) and degrades at
dose 8 (86.8%); the matched-norm random direction destroys identity far faster
(52.9% at dose 6, 39.7% at dose 8). Identity and conformation share the
high-precision latent dimensions, which is why this is the binding constraint.

## A3 — Clash rate vs dose
**Source** as A1.
Fraction of cases with ≥ 1 new heavy-atom contact < 2.5 Å to a non-adjacent
residue. This is the term that turns the 92.7% headline into the 61.5% joint
rate in Figure 2, and it is why dose 8 is not the operating point.

## A4 — scTM and pLDDT across sampling temperatures
**Source** `results/a2_designability.parquet`, arms `B0_default`,
`highnoise_global_1.0`, `etaz1.5_a3bank`.
Violin plus every individual structure, with the two co-designability
thresholds drawn. Shows that the yield loss in Figure 5 is a genuine
distributional shift, not a handful of outliers crossing a line, and that the
pLDDT distribution degrades faster than scTM.

## A5 — Folding-quality matching diagnostics
**Source** `scripts/a5_chemgain.py::quality_matched`, reused directly.
Before matching the arms are visibly imbalanced (scTM 0.9743 vs 0.9419;
pLDDT 86.21 vs 80.43 over 83 and 53 usable structures). After matching, 24 pairs
with scTM 0.9676 vs 0.9663 and pLDDT 83.68 vs 83.36 — near-exact balance.
Largest accepted distance 0.4971 sd against a 0.5 caliper: **the caliper was
binding.** This panel is the honest companion to Figure 5's last row: matching
works, and it costs more than half of each arm.

## A6 — Sensitivity of the chemistry measurements
**Left** mean relative solvent accessibility vs η_z, against both natural
references. Compactness is **flat** across the knob (0.273 → 0.289) while every
chemistry metric moves, so the chemistry effect is not a compactness artefact.
Generated structures sit near crystal (0.284) and well below AFDB.

**Right** surface hydrophobic enrichment recomputed at five RSA exposure
thresholds (0.20–0.50), per residue, from `results/a5_residues.parquet`.

| threshold | η_z = 0.1 | η_z = 1.0 | crystal |
|---|---|---|---|
| 0.20 | 0.368 | 0.628 | 0.673 |
| 0.25 | 0.332 | 0.598 | 0.632 |
| 0.30 | 0.261 | 0.588 | 0.611 |
| 0.40 | 0.257 | 0.583 | 0.564 |
| 0.50 | 0.195 | 0.513 | 0.592 |

**The ordering is stable at every threshold.** The 0.25 cut used throughout is
not load-bearing; the conclusion is not threshold-dependent. Absolute values do
drift, so quote the threshold whenever quoting a number.

## Shared limitations
All appendix panels inherit the limitations of their parent figures: AFDB
inputs with modelled side chains, no sequence-identity declustering on the
steering sets, 8–30 proteins on the chemistry arms, and 3–14 independent
clusters on several intervals.
