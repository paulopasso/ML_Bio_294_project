# What does a shared frame buy?

Aligning each observed residue made a linear rotamer edit effective, and a smaller local-frame autoencoder retained sub-ångström reconstruction with higher error, but the compact flows tested did not reproduce the sequence–structure agreement of held-out fragments.

## Evidence map

| Claim | Source and check | Scope |
|---|---|---|
| The published analysis motivates a directional test | Geffner et al., ICLR 2026, Fig. 8 and pp. 9–10 | t-SNE and perturbation locality, no PCA claim |
| Rotation changes codes and alignment changes readout | a7dd1d7, scripts/equivariance.py, results/equivariance.csv, scripts/canonicalise.py, results/canonicalised.parquet and canonicalisation.csv | Eight proteins for drift. Five protein folds for probes. |
| Targeting survives a within-frame random control | d76cc7a, scripts/part_b_frames.py and results/steering_frames* | Use the matched study, original residue template, protein-level resampling. |
| The smaller autoencoder trades accuracy for parameter count | a7dd1d7, PREREG-ae2.md, PLAN-ae2-campaign.md, results/ae2/n0_* and eval_{AE1_full_split,FRESH_final_ema} | Single pilot seed, weight selection, no matched final global arm. Full autoencoder counts. |
| Compact flows miss the refolding control | a7dd1d7, results/a2_designability.parquet, results/ae2/*flow.jsonl, scripts/a2_refold.py | 30 per group. Larger model scored at 50k only. |
| Generated traces have unusually variable spacing | Saved coordinate arrays in a7dd1d7, computed by figures.py. Integration check in campaign notes. | Descriptive, no causal attribution. |

The plots and calculations read Git objects directly. Run `python paper/figures.py` from this repository with numpy, pandas, pyarrow, matplotlib and scikit-learn installed. Run `cd paper && latexmk -pdf -interaction=nonstopmode report.tex` to compile the paper. The included plots allow compilation without the data repository. The template comes from https://media.neurips.cc/Conferences/NeurIPS2019/Styles/neurips_2019.sty.

No working-tree experiment outputs are inputs. The trained model checkpoints and training cache are separate from this report. The script recomputes descriptive analyses, not inference or training.

## Checks added for this draft

- Refit the grouped classifier and compare it with the modal state per amino acid learned in each training fold. Inspect all 17 types, including the two exceptions.
- Recount the matched edits directly from d76cc7a. The 509 cases give 472 target hits, 465 hits with identity and 313 hits with identity and no clash. The confidence intervals come from the paired and pooled tables at the same revision.
- Use the raw validation columns in both n0 logs at 10,000 steps to assess sensitivity to moving-average weight selection.
- Measure trace spacing on the 30 samples per group used in the refolding comparison. Compute the standard deviation inside each chain before averaging it.
- Restrict the ProteinMPNN comparison to the same 13 backbones with four completed predictions each. The committed table contains 55 redesign rows, including three for an incomplete fourteenth backbone. This supersedes the comparison to all 30 original sequences in the campaign notes.
