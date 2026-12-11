# Figure 4 — Chemical realism vs latent sampling temperature

**Claim.** Raising the latent-channel Langevin noise moves four independently
defined chemistry metrics monotonically from far below the natural references
to at or past them.

## Source
| | |
|---|---|
| script | `figs/fig4_temperature.py` |
| A (SAP) | `results/a5_sap.parquet`, `refiner == none` |
| B, C | `results/a3_noise_sweep.parquet`, `bb_noise == 0.1` |
| D | `results/a5_canonical.parquet`; references `results/a5_b4.parquet` |
| references | `results/a5_proteins.parquet`, `refiner == none` |
| sidecar | `fig4_chemistry_vs_temperature.json` |

## The knob, exactly
`model.local_latents.simulation_step_params.sc_scale_noise` — the Langevin noise
scale η_z on the **latent** channel of the SDE sampler. It is *not* a softmax
temperature and *not* the backbone noise.

**Held fixed in every arm plotted:** backbone noise
`bb_ca.sc_scale_noise = 0.1`, L = 128, nsteps = 400, `guidance_w = 1.0`
(guidance off), unconditional LD1 checkpoint, AE1 autoencoder.

## Dataset origin
Generated structures from LD1. References are **PDB X-ray** (`crystal`,
resolution < 2.0 Å, single protein entity, 32–512 residues, n = 30) and **AFDB**
(n = 30), drawn and plotted **separately** — they disagree, and that is
information.

## Sample sizes
| panel | η_z coverage | n per temperature |
|---|---|---|
| A SAP | 0.1, 0.5, 1.0 | 8 |
| B apolar area | 0.1, 0.5, 1.0, 1.5, 2.0 | 46 / 8 / 38 / 16 / 8 |
| C patch | same as B | same as B |
| D weighted enrichment | 0.1, 1.0 only | 120 / 100 |

η_z = 1.5 and 2.0 were **never measured for SAP**; the panel says so rather than
interpolating.

## Metric definitions
- **SAP_max** — max over residues of the 10 Å neighbourhood sum of
  (side-chain SASA / per-type reference SASA) × Black–Mould hydrophobicity,
  centred so 0 is neutral. Higher = stronger aggregation-prone patch.
- **Exposed apolar area** — summed Shrake–Rupley SASA (1.4 Å probe) of
  hydrophobic residues at RSA > 0.25. **Absolute**, not normalised by
  composition or length.
- **Largest hydrophobic patch** — residues in the largest single-linkage cluster
  of hydrophobics with RSA ≥ 0.25 and Cβ–Cβ ≤ 8 Å.
- **Weighted surface enrichment** (`wsurf_ratio`) — mean(w | exposed) / mean(w),
  w = per-residue hydrophobicity weighted by exposed side-chain area.
  **Composition-normalised.**

## Generated vs refolded
Panels A–C are measured on **generated** structures. Panel D shows generated and
**ESMFold-refolded** side by side; only η_z = 0.1 and 1.0 were ever refolded.

## Critical caveat on direction
`wsurf_ratio` is **not higher-is-better**. Random placement drives it to **1.0**;
crystals sit at **0.656**, AFDB at **0.784**. It must be read as *distance from
natural*. The shuffled-sequence null scores **1.0034**, which is further from 0
than either natural — this metric has a known no-information point rather than a
monotone scale, and the figure draws that line.

The same caution applies to B and C: at η_z ≥ 1.5 the generated structures
**overshoot past crystal** on both.

## Limitations
- n = 8 per temperature in panel A, and 8–16 at the high temperatures in B/C.
- Unequal n across temperatures (the sweep was not balanced).
- Crystal and AFDB differ substantially on every metric; "natural" is a band,
  not a point.

## Provenance
Our own experiment. The La-Proteina paper
([arXiv:2507.09466](https://arxiv.org/abs/2507.09466)) **never varies this
parameter** — it is left at its default throughout.
