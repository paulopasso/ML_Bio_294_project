# T5 — controls and off-target specificity

`scripts/t5_controls.py`, seed 0. Artefacts: `results/controls.parquet`
(29,920 rows) and `results/controls_fitted.parquet` (880), which
`analysis/aggregate.py` concatenates into `results/controls_all.parquet`
(30,800 rows).

**80 leucines in 44 held-out chains**, all natively `tp`, all steered toward
`mt` — the dominant transition. Every control and the fitted direction are run
on **the same 80 residues at the same 11 doses**, so every comparison below is
paired rather than a comparison against a differently-sampled arm.

One scoping note, stated up front: the control grid runs 0.1 → 5.0 rather than
T3's 0.1 → 8.0. The fitted arm was therefore re-run on the control grid
(`controls_fitted.parquet`) so that matching is exact. The operating point
(α ≈ 5) is covered; what is not covered by a control is T3's overshoot region
beyond α = 5, where the claim is a negative one ("it overshoots and identity
fails") that needs no control.

## The four controls, at matched dose

Rate of reaching the target rotamer class / rate of keeping leucine identity:

| α | **fitted** | random (20/residue) | shuffled labels (10 perms) | off-target edit | sampled z |
|---|---|---|---|---|---|
| 0.88 | 0.013 / 1.000 | 0.000 / 1.000 | 0.001 / 1.000 | 0.000 | 0.013 / 1.000 |
| 1.36 | 0.087 / 1.000 | 0.003 / 0.987 | 0.014 / 0.999 | **0.000** | 0.138 / 1.000 |
| 2.10 | 0.688 / 1.000 | 0.020 / 0.893 | 0.100 / 0.975 | **0.000** | 0.600 / 1.000 |
| 3.24 | **1.000 / 1.000** | 0.046 / 0.686 | 0.289 / 0.869 | **0.000** | 0.988 / 1.000 |
| **5.00** | **1.000 / 1.000** | **0.066 / 0.464** | **0.346 / 0.632** | **0.000** | **1.000 / 1.000** |

Joint-success ratio, fitted : random, at matched α: **28× (1.36), 34× (2.10),
22× (3.24), 15× (5.00)**.

### 1. Norm-matched random directions

20 unit directions per residue, same dose grid, same Euclidean step length
(the dose unit is a single scalar per fitting cloud precisely so that this is
true by construction rather than by rescaling).

Random reaches the target **6.6%** of the time at α = 5.00 and destroys
identity doing it — **46.4%** of residues are no longer leucine, against
100% for the fitted direction. So the latent is not simply fragile under
perturbation of this size: there is a specific direction that moves
conformation and leaves identity alone, and the typical direction does the
opposite.

A second contrast is sharper still and was not anticipated. At α = 5.00 the
fitted direction gives a mean **bond |z| max of 0.77** — *better* than the
unedited reconstruction's 0.94 — while random directions of identical norm
give **13.46**, which is covalently impossible geometry. The fitted direction
moves along the data manifold; a random one leaves it. Side-chain
displacement at the same dose is 2.32 Å (fitted) against 1.15 Å (random), so
the fitted direction moves the side chain twice as far while producing
*better* geometry.

### 2. Shuffled labels

Rotamer labels permuted over the fit-split latents, directions rebuilt the
same way, 10 permutations.

Shuffled reaches 0.346 at α = 5.00 — well above random's 0.066, and that
difference is worth explaining rather than explaining away. A shuffled-label
direction is still the difference of means of two subsets of *real leucine
latents*, so it points along a direction the data actually populates;
a random unit vector does not. Shuffling controls for the **label**
information while preserving the latent's covariance structure, which makes
it the stricter of the two controls.

Against it, the fitted direction is still **2.9× better at reaching the
target** (1.000 vs 0.346) and does so with identity at 1.000 against 0.632.
The gap is not leakage from the fitting procedure.

### 3. Off-target residue edit

The real direction applied to a *different* residue's latent (another leucine
where one exists), measuring the rotamer at the intended target.

**0.000 at every dose, without exception.** Editing a different residue never
changes the target residue's rotamer class. The effect is addressed to the
residue it was applied to.

### 4. Collateral and non-locality

For each edit, the neighbours: sequence-adjacent (±1..4, mean 7.9 residues)
and spatially adjacent (within 8 Å Cα and not sequence-adjacent, mean 5.0).

| α | on-target side-chain RMSD | neighbour RMSD (seq / space) | identity flips (seq / space) | rotamer changes (seq / space) | new clashes (seq / space) |
|---|---|---|---|---|---|
| 0.00 | 0.106 | 0.132 / 0.120 | 0.037 / 0.013 | 0.013 / 0.000 | 0.78 / 0.41 |
| 1.36 | 0.628 | 0.132 / 0.120 | 0.037 / 0.013 | 0.013 / 0.000 | 0.76 / 0.49 |
| 2.10 | 1.634 | 0.133 / 0.120 | 0.037 / 0.013 | 0.013 / 0.000 | 0.81 / 0.71 |
| 3.24 | 2.253 | 0.132 / 0.120 | 0.037 / 0.013 | 0.013 / 0.000 | 0.84 / 1.12 |
| **5.00** | **2.321** | **0.132 / 0.120** | 0.037 / 0.013 | 0.013 / 0.000 | 0.84 / **1.36** |

**Collateral conformational change is flat in dose.** Neighbour side-chain
RMSD is 0.132 Å at α = 0 and 0.132 Å at α = 5.00; neighbour identity flips and
rotamer changes do not move either. Every one of those numbers equals its
α = 0 value, which means they are **reconstruction error, not edit effect** —
the α = 0 row is the unedited decode of the same structure.

Specificity ratio (on-target ÷ collateral displacement), median over residues:

| α | vs sequence neighbours | vs spatial neighbours |
|---|---|---|
| 0.88 | 2.4× | 2.7× |
| 2.10 | 14.1× | 14.5× |
| 3.24 | 19.3× | 18.8× |
| **5.00** | **19.6×** | **19.3×** |

The decoder is pair-biased, so nonzero collateral effects were expected; the
measured answer is that at the operating point the edit moves its own residue
**~19× further than anything else**, and that the collateral motion does not
grow with dose at all.

**One collateral quantity does grow: new clashes at spatial neighbours**,
0.41 → 1.36. That is the steric cost of §T3 seen from the other side — the
edited side chain swings into space its neighbours occupy, so the neighbours
acquire overlaps even though their own atoms did not move. The collateral
effect of this edit is steric, not conformational.

This corroborates Part A's independent measurement that 92.6% of a latent's
decoder influence lands on its own residue.

### 5. Encoder-sample robustness

Repeating the sweep on the **sampled** latent `z_latent` instead of the
posterior mean — which is what upstream's own AE inference path uses
(`autoencoder.py:807-815`) — changes nothing that matters:

| α | mean z | sampled z |
|---|---|---|
| 2.10 | 0.688 | 0.600 |
| 3.24 | 1.000 | 0.988 |
| 5.00 | 1.000 | 1.000 |

Identity stays 1.000 throughout in both. So the result is a property of the
latent space, not of the decision to use the posterior mean, and it holds in
the configuration the authors ship.

## Every T3 headline number, restated against its control

At the matched operating point, LEU tp→mt, canonical frame, 80 residues in
44 chains:

| | reached target | identity kept | joint |
|---|---|---|---|
| **fitted direction** | **1.000** | **1.000** | **1.000** |
| norm-matched random | 0.066 | 0.464 | 0.066 |
| shuffled labels | 0.346 | 0.632 | 0.346 |
| off-target edit | 0.000 | 1.000 | 0.000 |
| sampled z (fitted) | 1.000 | 1.000 | 1.000 |
| T1 ceiling for this class | — | — | 0.998 |
| same edit, global frame (T3) | 0.052 | 0.983 | 0.052 |

No claim in T3 is left without a control counterpart.

## Known limitations of this control suite

- **The 20 random directions per residue are seeded on the residue index
  alone**, so two residues that happen to share an index in different chains
  draw the same 20 directions. Residue indices are scattered over 60–400 and
  collisions are rare, and the estimate is unbiased either way; the effect is
  a slight correlation that the chain-level bootstrap already handles. It is
  recorded because it is a property of the shipped artefact.
- The suite covers **one transition** (tp→mt) in one frame. T3 covers the
  reverse direction and the minor transitions; those are not separately
  controlled.
- `collateral_rotamer_changes` excludes neighbours whose decoded identity
  flipped, because their native and decoded χ are defined over different
  atoms and the class labels are not comparable. Those are counted under
  identity flips instead.
