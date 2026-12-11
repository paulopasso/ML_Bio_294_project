# Figures for the La-Proteina presentation

Twelve figures, each exported as a **400 dpi PNG** (opaque white background,
safe to paste straight into PowerPoint) and a **vector PDF** with selectable
text. Every figure has a JSON sidecar carrying the exact numbers plotted, and a
Markdown file in `docs/` documenting sources, sample sizes, metric definitions,
controls, statistics and limitations.

## Main figures
| file | what it shows |
|---|---|
| `fig1_latent_rotamer_organisation` | rotamer structure in the latent, before vs after canonicalisation |
| `fig2_steering_dose_response` | dose–response with three nested success criteria and random controls |
| `fig3_molecular_steering` | three real interventions, with before/after PDBs in `fig3_structures/` |
| `fig4_chemistry_vs_temperature` | four chemistry metrics vs latent temperature, against crystal and AFDB |
| `fig5_chemistry_codesignability_tradeoff` | the yield cost, and whether the gain survives conditioning |
| `fig6_sidechain_and_autoencoder` | direct side-chain optimisation and how much the autoencoder retains |

## Appendix
`figA1_success_by_residue_type` · `figA2_identity_vs_dose` ·
`figA3_clash_vs_dose` · `figA4_scTM_plddt_by_temperature` ·
`figA5_quality_matching_diagnostics` · `figA6_chemistry_sensitivity`

## Regenerating
```bash
cd <repo root>
python3 figs/fig1_latent_organisation.py  <outdir>
python3 figs/fig2_dose_response.py        <outdir>
python3 figs/fig3_molecular.py            <outdir>   # re-runs 3 encoder/decoder passes
python3 figs/fig4_temperature.py          <outdir>
python3 figs/fig5_tradeoff.py             <outdir>
python3 figs/fig6_sidechain.py            <outdir>
python3 figs/appendix.py                  <outdir>
```
Shared style and the bootstrap helpers live in `figs/style.py`.

## Provenance
**Everything here is our own experimental work.** Nothing is taken from the
La-Proteina paper ([arXiv:2507.09466](https://arxiv.org/abs/2507.09466)). Where
the paper is relevant it is as a *contrast*: it never varies the latent
sampling temperature, never probes the latent for rotamer content, and reports
designability at default settings only. The AFDB filters (length 32–512, mean
pLDDT ≥ 80) and the model checkpoints are the paper's; the measurements are not.

## Datasets, in one place
| name | origin | n | filters |
|---|---|---|---|
| direction-fitting set | **AFDB** | 375 proteins | from La-Proteina's training-ID list; length 32–512, mean pLDDT ≥ 80 |
| steering evaluation set | **AFDB** | 80 proteins, 480 residues, 509 cases | disjoint from the above (asserted) |
| crystal reference | **PDB X-ray** | 30–60 | resolution < 2.0 Å, single protein entity, 32–512 residues, random draw from the qualifying pool |
| AFDB reference | **AFDB** | 30 | as above |
| generated banks | **LD1 unconditional** | 8–120 per arm | L = 128, 400 SDE steps, backbone noise 0.1, guidance off |
| chemistry optimisation set | generated, η_z = 1.0 | **8 proteins** | backbone frozen |

**No sequence-identity declustering** was applied to the AFDB sets. The only
place non-redundancy is enforced is the 12-structure refolding gate
(pairwise identity < 0.40, achieved max 0.297).

## Design
White background · primary `#70AD47` · secondary muted dark orange `#B5651D`
for side-chain atoms and physical constraints · gray `#8C8C8C` for baselines
and controls · no blue anywhere · horizontal gridlines only.

## Known gaps, not fabricated
- SAP was never measured at η_z = 1.5 or 2.0.
- Only η_z = 0.1 and 1.0 were ever refolded, so Figure 4D has two points.
- `wsurf_ratio` is non-monotone (random placement = 1.0); it is a
  distance-from-natural metric, and the figures mark the null.
- The dose-6 operating point was chosen after inspecting the dose–response.
