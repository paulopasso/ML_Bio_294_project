# Figure 2 — Rotamer steering dose–response

**Claim.** Editing a single residue's 8-d latent along a difference-of-means
direction sets its χ₁ rotamer, with the Cα trace held exactly fixed. The effect
is absent for a magnitude-matched random direction, and absent without
canonicalisation.

## Source
| | |
|---|---|
| script | `figs/fig2_dose_response.py` |
| main panel | `results/steering.parquet` (`scripts/part_b.py`) |
| right panel | `results/knob_chi1.parquet` (`scripts/knob_chi1.py`) |
| sidecar | `fig2_steering_dose_response.json` |

## Dataset origin
Main panel: **AFDB**, 80 proteins held out from the 375 used to fit the
directions. Right panel: **La-Proteina generated** structures (LD1, unconditional).

## Sample sizes and units
- **509 residue × transition cases**, in **480 unique residues**, from
  **80 proteins**, measured at each of 7 doses in both arms.
- Transitions: m→t 3,206 · t→m 2,030 · m→p 1,232 · p→m 658 rows across all
  doses and arms.
- The **protein is the cluster**. Residues within a protein are not independent,
  so every interval is a protein-clustered bootstrap (4,000 draws).
- Right panel is a **pilot**: 9 cases (canonicalised) and 18 (raw), from 2
  generated samples each. Too few clusters to bootstrap; no interval is drawn.

## Metric definitions
Three nested criteria:
- **S1** target rotamer reached — `new_state == target`
- **S2** S1 **and** decoded identity unchanged
- **S3** S2 **and** zero new steric clashes (`clash_count` < 2.5 Å heavy-atom
  contacts to non-adjacent residues)

Dose is in **standard deviations of the source-class latent cloud** projected on
the steering direction, so it is scale-free across residue types.

## Controls
A random unit direction in the same 8-d space, applied at the **same norm** at
every dose, drawn per residue from an independent RNG stream.

## Results at the operating point (dose 6)
| criterion | rate | 95% CI (protein-clustered) |
|---|---|---|
| S1 target reached | **92.73%** | [90.55, 94.81] |
| S2 + identity kept | 91.36% | [88.89, 93.73] |
| **S3 + no new clash** | **61.49%** | [57.50, 65.69] |
| random direction, S1 | 7.66% | [5.38, 10.16] |

Generated proteins, S1 at dose 6: **canonicalised 100% (9 cases)** vs
**not canonicalised 33.3% (18 cases)**.

## Important caveats
- **The operating point was chosen after inspecting this curve.** It is not
  pre-registered, and the figure says so on its face.
- **The headline 92.7% is a marginal rate.** Requiring no new clash as well
  drops it to **61.5%**. Quote S3 when the question is whether the edit produces
  a usable structure.
- "Held out" means held out from the *direction fit*. All 80 proteins are still
  on La-Proteina's training-ID list, so this is not an off-distribution test.
- Dose 8 is worse than dose 6 on every criterion — the edit overshoots.
- The right-hand panel is 2 samples per arm. It is directionally consistent with
  the mechanism but carries no interval and should not be quoted as a rate.

## Provenance
Our own experiment, in full.
