# Talk figure set v2 — 12-minute oral presentation, ML audience

Every figure is a separate PNG (400 dpi, opaque white) + vector PDF, with a JSON
sidecar holding every plotted number. Scripts in `figs2/`, per-figure provenance
in `docs/`, number disputes resolved in `DISCREPANCIES.md`.

Palette: `#70AD47` primary, muted dark orange for side chains and physical
constraints, gray for baselines and controls, no blue. Conceptual panels are
tinted `#FAF7F2` and marked `SCHEMATIC`; measured panels are pure white.

## The figures, and the one sentence each is for

| file | one-sentence takeaway |
|---|---|
| `fig1a_dose_response` | Editing the latent in the residue's own backbone frame flips the target rotamer in 93% of held-out cases, while the identical procedure without canonicalisation is indistinguishable from a random edit. |
| `fig1b_criteria_at_dose6` | The 93% survives requiring identity preservation (91%), and falls to 61% once we also demand a completely clash-free structure. |
| `fig2_what_is_a_rotamer` | A rotamer is one dihedral: rotating χ₁ moves a side-chain atom 4.3 Å while the backbone and residue identity do not move at all. |
| `fig3_canonicalisation` | The latent stores geometry in whatever global frame the protein happens to sit in, so rotamer classes overlap in the raw code and separate once each residue is read in its own N–Cα–C frame. |
| `fig4a_hydrophobic_intuition` | Greasy residues bury in the core, real proteins still leave some on the surface, and La-Proteina over-segregates — burying more than nature does. |
| `fig4b_enrichment_bars` | La-Proteina's surface is three times less hydrophobic than any real protein's (0.19 vs 0.59 crystal, 0.65 AFDB). |
| `fig5_why_temperature` | η = 1 is the noise level the score correction assumes; we had been sampling at η = 0.1, which injects a tenth of that variance. |
| `fig6a_tradeoff` | Raising latent noise buys measured chemical realism and pays for it in predicted folding quality — 92% → 20% co-designability from η_z 0.1 to 1.5. |
| `fig6b_quality_matched` | The chemistry gain is not an artefact of comparing badly-folded structures: it survives 1-to-1 folding-quality matching at +2.9 Å²/residue. |
| `fig7a_bottleneck_schematic` | Two explanations for the chemical deficit — the autoencoder cannot represent good side chains, or the sampler does not produce them — and the round-trip test that separates them. |
| `fig7b_paired_eight` | Freezing the backbone and sequence and optimising only torsions improves surface chemistry in 7 of 8 proteins. |
| `fig7c_retention` | About 80% of that improvement survives an encode/decode round trip, so the autoencoder can represent it and the bottleneck is sampling, not capacity. |

## Suggested order in the talk

Setup: fig2 (what a rotamer is) → fig3 (why the frame matters) → fig1a/1b (control works).
Problem: fig4a (intuition) → fig4b (the measurement).
Interventions: fig5 (why temperature) → fig6a (trade-off) → fig6b (it survives matching).
Diagnosis: fig7a (the two hypotheses) → fig7b → fig7c (it is sampling, not capacity).

## Experimental units and populations, at a glance

| figure | population | unit | n |
|---|---|---|---|
| 1a, 1b | held-out AFDB, disjoint from the 375 direction-fitting proteins | protein | 509 cases / 480 residues / 80 proteins |
| 2 | one deposited crystal structure (10EI) | — | 1 residue, 3 constructed states |
| 3 right | AFDB direction-fitting set | residue | 390 SER in 375 proteins |
| 4b | generated / crystal / AFDB | protein | 80 / 90 / 90 |
| 6a | generated, three η_z banks | protein (chemistry), seed (yield) | 30 each / 100,100,30 over 10,10,3 seeds |
| 6b | ESMFold-**refolded** | protein | 24 matched pairs (90 vs 100 unconditioned) |
| 7b, 7c | generated, side-chain optimised | protein | 8 |

## Limitations worth pre-empting in the talk

**On the steering result (fig 1).**
- Dose 6 was chosen after seeing the dose-response. Stated on the figure.
- Dose is measured in each arm's own source-cloud standard deviation, and
  `sd_raw` ≈ 2.3 × `sd_can`. So the raw arm takes a longer absolute latent step
  at the same nominal dose. Cross-representation comparisons of collateral
  damage (identity, backbone, clashes) are therefore not clean; the verdict
  rests only on each arm against its own matched-norm random control.
- The clash criterion is an absolute atom-pair count, not a delta. The baseline
  is near zero (98.8% of unedited reconstructions pass), and 99.3% of the
  dose-6 count is newly introduced, but the number is still an absolute count.
- The population is natural held-out AFDB structures. The canonicalised-vs-raw
  comparison on *generated* proteins is a separate, smaller result (96 cases,
  32 LD1 samples) and is not superseded by this run.
- χ₁ only. Nothing here speaks to χ₂ and beyond.

**On the chemistry result (figs 4, 6).**
- `surf_ratio` is **non-monotone**: random placement drives it to 1.0, and both
  natural references sit *below* that. It must be read as distance from natural,
  never as higher-is-better. The null line is on fig4b for this reason.
- Exposure thresholds are not uniform across the project's metrics
  (RSA > 0.5, RSA ≥ 0.25, and a virtual-Cβ neighbour-count rule all appear).
  Each figure uses one and names it. See `DISCREPANCIES.md` §6.
- Co-designability is a *predicted* quantity from ESMFold, not an experimental
  one. Nothing in this work was expressed or measured in a lab.
- Chemistry on generated structures and chemistry on refolded structures are
  different measurements and are never plotted on the same axis.
- The three natural reference pairs in the repo disagree (n=90/90, n=30/30,
  n=8). Figures 4b and 6a use the n=90 pair; fig7b necessarily uses its own
  8 proteins and says so on the axis.

**On the bottleneck result (fig 7).**
- Eight proteins. Every interval rests on eight clusters.
- Encoding uses the deterministic posterior mean. This does **not** establish
  equivalent retention under stochastic posterior sampling.
- The re-encoding control is +0.020 [0.000, 0.055], p = 0.19, and per protein it
  is 0.0184, 0.1394, 0, 0, 0, 0, 0, 0 — one protein of eight carries it.
- The paired gain's mean (+0.195) is pulled by one protein that moved
  0.170 → 0.756; the median is +0.133. Both are reported.
- Arm T's objective saturates at its own target cap in all 16 rows, so the
  "best of two initialisations" selection is a tie-break that always returns
  init 0. The reported numbers are init 0, not a genuine best-of-two.

**General.**
- Results from the La-Proteina paper (arXiv 2507.09466) are not mixed with ours;
  every number in this set is our own measurement unless a doc says otherwise.
- No PyMOL on the build machine: molecular panels are matplotlib. Figure 3 of
  the v1 set wrote its structures to PDB so they can be re-rendered unchanged.
