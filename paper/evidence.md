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

## Revision checks

Run python paper/checks.py with SciPy and the packages listed above. All added analyses are retrospective. No AE1 weights were updated and no new chains were generated.

### Identity and class weighting

The same five protein folds, standardized latent features and logistic regression are used in all ten comparisons. Type indicators are unscaled. The 63.6% result uses unweighted logistic regression on type. The previous 63.5% rule used each training fold's most frequent state with a deterministic tie break. These are distinct estimators.

For the original class-balanced, code-only comparison, the deposited classifier called 502 of 515 valines trans. It was right on 415 of 426 actual trans examples. The aligned classifier was right on 278. Its threonine trans calls increased from 5 to 162 against 17 actual examples. Allowing type-specific intercepts improved both scores. Adding type also refits the shared coefficients, so these results do not isolate the intercept as a causal mechanism.

### Editing

The 40-example cutoff applies to both ends of a directed transition within one type. Four allowed directions for each of 17 types give 68 candidates, of which 36 across 16 types qualify. The gain compares aligned fitted and aligned random hits at k = 6. It ranges from 68.4 to 100 points across residue types. Every tested type-transition pair has a positive gain, but the smallest pair contains only two observations. The 86.7 point sensitivity check excludes the five largest pairs by case count before pooling.

In d76cc7a, scripts/part_b_frames.py draws a fresh normalized Gaussian direction for each case and frame and reuses it across strengths. For independent random draws, conditional on the cases and the fitted directions, Hoeffding's two-sided bound at one strength is sqrt(log(2/0.05)/(2*509)) = 0.06020. The paper rounds the bound outward. It bounds random-control sampling error for one pooled rate. It does not give simultaneous coverage or an interval over new proteins.

### Compact models

The 200k label in the original plot was the budget. The best validation loss was at 190k and the trainer saves the best model separately from its resume state. See scripts/ae2_flow_train.py, PLAN-ae2-campaign.md and results/ae2/FRESHFLOW_flow.jsonl. BIG34_flow.jsonl ends at 250k. No corresponding 250k refolds appear in the committed table.

The 2,902-chain evaluation times come from eval_secs in the two JSON records. The evaluator forces AE1 to CPU and permits different devices for AE2. Do not infer a matched speed ratio or peak memory from those files. Weight memory assumes four bytes per parameter.

The default LD1 comparison uses B0_default under the same own-sequence, residue-indexed C-alpha score at length 128. These are independently generated chains. Its seed-level counts range from 7 to 10 passes out of 10. The 64-chain geometry check uses results/ae2/flow_eval.jsonl with distances converted from nm to angstroms. It matches validation lengths up to 128 and does not record the sampled noise seed or exact checkpoint step. It cannot establish seed replication.

The correlations use each chain once within each compact group. Both radius and RMSD depend on spatial scale. No intervention establishes the proportion explained by spacing. The first 13 complete redesign groups have similar original median error to the remaining 17, but the groups were not randomized.

## Supplementary evidence

Run `python paper/appendix_checks.py` from the repository root to rebuild `types.pdf` and `learning.pdf` and check the tables against the saved results. Paths below refer to the indicated Git snapshot. No new model inference is required.

| Appendix | Records | Interpretation |
|---|---|---|
| A. Rotation and code projections | `a7dd1d7` · `results/pose_cost.csv`, `pose_jitter.csv`, `code_rank.csv` and `scripts/jacobian.py` | Bin-edge distance is the shortest distance to a multiple of 120 degrees. Group medians use 3,894 sites with a defined first torsion. Local atomic sensitivity and identity accuracy measure different properties. |
| B. Matched probes | `a7dd1d7` · `results/burial_control.csv`, `angle_control.csv`, `scripts/burial_control.py`, `laprot/probes.py`, `laprot/features.py` | Match complete cases within each target. Use the within-type permutation column for the burial control. The experimental panel tests prediction only. |
| C. Editing | `d76cc7a` · `results/steering_frames.parquet` | Count targets, joint successes and zero-clash joint successes separately. The isoleucine exclusion is a retrospective decomposition of the curve. |
| D. Frame-dependent directions | `1124dec` · `results/hb/hb6_dls_wide.parquet`, `hb8_wide_analysis.json`, `hb10_floor.parquet`, `hb12_floor_analysis.json`, `hb11_place.parquet`, `hb13_place_analysis.json` | The stored hit_strict flag here requires identity and the requested state only. For the flooring comparison use pooled proportions from the underlying records. The placement ratio is the exposed hydrophobic fraction divided by the whole-chain fraction. |
| E. Training and sampling | `a7dd1d7` · `results/ae2/FRESH_local.jsonl`, `eval_AE1_full_split.json`, `eval_FRESH_final_raw.json`, `eval_FRESH_final_ema.json`, `FRESHFLOW_flow.jsonl`, `BIG34_flow.jsonl` and `PLAN-ae2-campaign.md` | The single-seed Euler sweep is transcribed from the campaign notes, lines 1778–1795. It is separate from the two refolding checkpoints. |

From the paper directory run `latexmk -pdf -interaction=nonstopmode report.tex submission.tex`. The full report includes the linked appendix and its references. The shorter version has eight main pages and only the references they cite.
