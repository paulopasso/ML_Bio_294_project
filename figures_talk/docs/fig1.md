# Figure 1 — Rotamer organisation in latent space

**Claim.** La-Proteina's per-residue latent does encode χ₁ rotamer state, but only
after the residue-local frame is removed. Before canonicalisation the three
rotamer classes are superimposed; after it they separate.

## Source
| | |
|---|---|
| script | `figs/fig1_latent_organisation.py` |
| data | `results/canonicalised.parquet` (written by `scripts/part_a.py`) |
| model | `checkpoints/AE1_ucond_512.ckpt`, encoder posterior **mean** (deterministic) |
| sidecar | `fig1_latent_rotamer_organisation.json` |

## Dataset origin
**AFDB** — AlphaFold DB predicted structures, drawn from La-Proteina's own
published training-ID list (`data/AFDB_IDs-512.txt`, 344,507 entries), filtered
with the paper's own criteria (App. C.1): length 32–512, mean pLDDT ≥ 80.
**Not the PDB, not X-ray, and with no sequence-identity declustering.**

## Sample sizes and units
- 375 direction-fitting proteins, 5,625 residues with a defined χ₁.
- Representative type **SER**: n = 390 (m 101 · t 87 · p 202).
- Experimental unit for any inference drawn from this panel is the **protein**,
  not the residue.
- The 80 evaluation proteins used in Figures 2–3 are **disjoint**; the script
  asserts this (`assert not (set(fit.pid) & set(ev.pid))`).

## Selection rule for the representative amino acid
`argmax over aa3 of min(count(p), count(t), count(m))` — fixed in advance so the
PCA cannot be dominated by one class. SER wins (min class = 87). This is a rule,
not a choice of the prettiest panel.

## Metric definitions
- **Raw latent** `raw0..raw7`: the 8-d posterior mean as the encoder emits it.
- **Canonicalised latent** `can0..can7`: the structure is translated so the
  residue's Cα is at the origin and rotated into its own backbone frame
  (Gram–Schmidt on N, CA, C), then **re-encoded**. One encoder pass per residue.
- **χ₁ classes** (Dunbrack bins, as `laprot.features.rotamer_state`):
  `t` if χ₁ ≥ 120° or χ₁ < −120°; `p` if 0° ≤ χ₁ < 120°; `m` if −120° ≤ χ₁ < 0°.
- **Steering direction**: difference of class means, unit-normalised.

## Statistics
PCA is descriptive here; no test is performed and none should be read in. The
quoted explained variance is of the 8-d latent, not of rotamer state.

| panel | PC1 | PC2 | cumulative | m→t centroid separation |
|---|---|---|---|---|
| before canonicalisation | 39.3% | 20.7% | 60.0% | **0.072** |
| after canonicalisation | 42.7% | 25.6% | 68.3% | **1.593** |

## What this supports
That the latent is **frame-entangled**, and that removing the frame makes
rotamer state linearly legible. The 22× increase in centroid separation is the
quantitative form of the visual.

## Limitations
- One amino-acid type is shown. Per-type behaviour varies (see A1).
- PCA is a 2-d shadow of an 8-d space; separation in the plane is sufficient
  evidence of separation, never of its absence.
- Posterior **means** are plotted. The flow model trains on posterior *samples*
  (`z_latent`), which are noisier. This figure therefore shows the cleanest
  version of the geometry, not the one the generator sees.
- AFDB side chains are **modelled, not observed**.

## Provenance
Our own experiment. Not from the La-Proteina paper
([arXiv:2507.09466](https://arxiv.org/abs/2507.09466)), which neither probes nor
canonicalises the latent.
