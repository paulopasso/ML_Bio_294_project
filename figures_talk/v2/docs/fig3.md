# fig3 — "Why does canonicalization help?"

Script: `figs2/fig3_canonicalisation.py`
Outputs: `figures_talk/v2/fig3_canonicalisation.{png,pdf,json}`

Two halves separated by a visible vertical rule. The left half is tinted
`#FAF7F2`, has no axes and is marked `SCHEMATIC`. The right half is pure
white with real axes and is labelled `Measured.` in its footnote. Nothing is
mixed within a panel.

## LEFT HALF — schematic, no data

Hand-set 2-D coordinates for a generic residue (N, CA, C, CB, CG) and two
invented "protein" outlines (a smooth random closed curve, fixed seed). It
shows (i) the same local conformation sitting in two differently oriented
global contexts, so the same side chain carries different coordinates, and
(ii) both copies after being rotated into their own N–CA–C frames, landing on
identical coordinates before re-encoding. No numbers appear in this half; in
particular, no fake coordinate values are printed.

## RIGHT HALF — measured

### Source files and scripts

- Data: `results/canonicalised.parquet`, written by `scripts/canonicalise.py`.
- Disjointness check: `results/steering.parquet`.
- Pipeline and selection rule reused verbatim from
  `figs/fig1_latent_organisation.py` (same `pca2`, same column blocks, same
  centroid-separation definition, same assertion).

### Dataset origin

AFDB (AlphaFold DB) **predicted** structures in `data/structures/*.pdb` —
natural protein sequences, predicted coordinates. Not crystal, not generated,
not refolded. `scripts/canonicalise.py` filters to chain length 40–320 and
per-residue pLDDT >= 70.

Each row carries the same residue encoded twice by the La-Proteina
autoencoder `AE1_ucond_512.ckpt` (posterior mean, deterministic):

- `raw0..raw7` — latent from one encoder pass over the protein in its
  deposited global frame;
- `can0..can7` — latent from a second pass over the same structure rigidly
  rotated so the residue's N–CA–C frame is the identity
  (`laprot.canonical.canonical_latents`).

### Sample sizes and experimental unit

- Fitting set: **375 proteins, 5625 residues** total.
- Experimental unit for this figure: **one residue** (one latent vector).
- Plotted: **SER, n = 390** residues — m 101 / t 87 / p 202.
- Evaluation set (`results/steering.parquet`): 80 proteins. The script
  **asserts** `set(fit.pid) & set(ev.pid)` is empty; it is (recomputed, 0
  overlap).

### Selection rule (documented, and fixed before looking)

Representative residue type = `argmax` over `aa3` of
`min(count(p), count(t), count(m))` — the type with the best-balanced
three-class support, so the PCA is not dominated by one class. On this set
that is **SER**. This is the rule already used and documented by
`figs/fig1_latent_organisation.py`; it was not re-chosen after seeing the
panels.

### Metric definitions

- Axes: plain PCA (SVD on column-centred data) of the 8-dimensional
  per-residue latent, separately for the `raw*` and `can*` blocks. Percentages
  are explained-variance ratios of PC1 and PC2 within that block.
- "m -> t centroid separation": Euclidean distance between the m-class and
  t-class mean positions **in that panel's own 2-D PCA plane**. It is a
  descriptive scale-dependent quantity, not a test statistic.
- chi1 classes: Dunbrack bins via `laprot.features.rotamer_state` —
  t: chi1 >= 120 or chi1 < -120; p: 0 <= chi1 < 120; m: -120 <= chi1 < 0.

### Numbers plotted (all recomputed by this script, not retyped)

| panel | PC1 var. | PC2 var. | m->t centroid separation |
|---|---|---|---|
| Raw latent | 39.3% | 20.7% | 0.072 |
| After canonicalisation | 42.7% | 25.6% | 1.593 |

These reproduce the established values exactly.

### Controls

The raw panel is the control for the canonicalised panel: same residues, same
proteins, same rows, same encoder, same PCA code. The only difference is
whether the structure was rotated into the residue's local frame before
encoding. Nothing is re-sampled between the two blocks.

### Statistical method

None, deliberately. No test, no interval. The two panels are a descriptive
side-by-side of the same 390 points under two encodings; the separation
numbers are reported as descriptive distances. A reviewer asking for a p-value
should be told there is no resampling scheme here that would make one
meaningful at the residue level without clustering by protein.

## One-sentence takeaway

In the raw latent the three chi1 rotamer classes sit on top of each other
(centroid separation 0.072); after rotating each residue into its own N–CA–C
frame and re-encoding, they separate (1.593).

## Limitations a reviewer could raise

- **Separations are not scale-free.** The raw and canonicalised latents are
  different embeddings, so 0.072 vs 1.593 is not a ratio of comparable units.
  The honest reading is the picture (overlap vs separation), with the numbers
  as a summary of it. A scale-invariant statistic (e.g. a silhouette or a
  normalised between/within ratio) is not computed here and is not claimed.
- **One residue type.** SER was chosen by a balance rule, not at random, and
  it is a small side chain with a single chi angle. The figure does not show
  that the effect holds for every type.
- **2-D projection.** The clouds are shown in the top-2 PCs, which carry
  60.0% (raw) and 68.3% (canonicalised) of the variance; overlap in the
  projection is not identical to overlap in 8-D.
- **Unbalanced classes** (p 202 vs t 87) affect the PCA directions.
- **Predicted, not experimental, structures**, with a pLDDT >= 70 filter;
  chi1 values are AlphaFold's, not observed density.
- The left half is a cartoon. A protein is not a blob and the schematic
  residue is not a real amino acid.
