# Interpreting the latent space of La-Proteina

[Conference report with appendix](https://github.com/paulopasso/ML_Bio_294_project/blob/draft/paper/report.pdf) · [Short paper](https://github.com/paulopasso/ML_Bio_294_project/blob/draft/paper/submission.pdf) · [Reproduction guide](docs/reproduction.md)

[La-Proteina](https://arxiv.org/abs/2507.09466) represents each residue with its
Cα position and eight latent coordinates. We asked whether a change to those
coordinates could move a side chain into a chosen rotamer state across proteins.
The encoder and decoder stayed frozen during the probe and editing experiments.

## Findings

Aligning each protein to the backbone of the residue being studied made its
first side-chain angle easier to predict. On 5,625 residues, a linear classifier
identified the correct χ₁ state in [73.9% of aligned examples versus 47.7% in
the deposited frame](results/canonicalisation.csv).

The two editing studies used different structures, target states and controls.

| Study | Comparison | Evidence |
| --- | --- | --- |
| Predicted structures from the AlphaFold database | At strength 6, the fitted direction reached the target χ₁ state in 92.7% of 509 cases across 80 proteins. A random direction of equal length reached it in 7.7%. | [Analysis](docs/representation.md#rotamer-editing-on-afdb-structures) · [Results by transition](results/steering_summary.csv) |
| Experimental X-ray structures | At strength 4.92, 98.3% of 174 leucines across 67 chains reached the target joint χ₁ and χ₂ state while retaining identity in the aligned frame. The corresponding rate in the global frame was 5.2%. | [Study report](reports/FINAL.md) · [Results by strength](results/summary/headline.csv) |

Reaching a target angle does not establish that the edited side chain fits its
surroundings. In the X-ray comparison, [76.4% of edited sites had a steric
clash](reports/FINAL.md), compared with 7.9% after unedited reconstruction.
The two studies used different clash definitions.

## Repository guide

| Material | Where to find it |
| --- | --- |
| Rotation, reconstruction and prediction controls | [Representation analysis](docs/representation.md) |
| How the code represents identity and side-chain geometry | [Follow-up study](reports/FINAL_PART_B.md) · [Individual experiments](reports/) |
| Measurements and figures | [Summary tables](results/summary/) · [All results](results/) · [Figures](figures/) |
| Analysis code | [Representation](laprot/) · [X-ray experiments](latentrot/) · [Scripts](scripts/) · [Aggregation](analysis/) |
| AE2 autoencoder | [Checkpoint and evaluation history](checkpoints/ae2/) · [Weights (182 MiB)](checkpoints/ae2/FRESH_local.pt) |
| Environment and model | [Dependencies](env/requirements.lock) · [Checkpoint and API notes](docs/API_NOTES.md) · [Upstream implementation](https://github.com/NVIDIA-BioNeMo/la-proteina) |

The paper and its figure sources are on the [draft branch](https://github.com/paulopasso/ML_Bio_294_project/tree/draft/paper).
The compact-model experiments discussed there are on the
[ae2-34m-generator branch](https://github.com/paulopasso/ML_Bio_294_project/tree/ae2-34m-generator).
