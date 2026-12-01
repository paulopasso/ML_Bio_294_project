# T1 — rotamer labelling and the unedited reconstruction ceiling

`scripts/t1_ceiling.py` over all 200 held-out chains (seed 0).
Artefacts: `results/ceiling.parquet` (6,632 residues, JSON sidecar with the
checkpoint SHA256 and config), `cache/latents/*.npz`.
Dataset selection and the training-set exclusion: [T1_dataset.md](T1_dataset.md).

This is the most important table in the project. Every success rate in T3 is
read against it, because an edit cannot be credited with reaching a rotamer
class the autoencoder cannot round-trip into without any editing at all.

## The χ implementation is cross-validated twice

`scripts/t1_validate_chi.py`, 200 χ angles across 10 chains:

| second opinion | worst disagreement |
|---|---|
| an independent normals-based dihedral, no shared code | **2.8 × 10⁻¹⁴ °** |
| `mdtraj.compute_dihedrals`, a different library | **5.7 × 10⁻⁴ °** |

Both inside the 10⁻³ ° tolerance the plan asks for.

Worth recording how this check earned its keep: the first version of the
independent implementation omitted the IUPAC leading minus sign and returned
−φ. Because the comparison also tolerates a 180° offset (for the π-periodic
χ angles that are folded), a sign error does not appear as a constant
discrepancy but as |2φ| — which looked like a plausible 80–90° bug in the
*main* implementation. mdtraj agreeing to 6 × 10⁻⁴° is what identified which
of the two was wrong.

## The rotamer library is validated against the data

`latentrot/constants.py` holds the penultimate-rotamer-library modes by hand,
so they are checked against the circular mean of each class in the native
structures rather than trusted:

| | library (χ1, χ2) | measured | \|Δ\| | n |
|---|---|---|---|---|
| LEU mt | (−65, 175) | (−65.5, 174.3) | 0.5, 0.7 | 2,072 |
| LEU tp | (−177, 65) | (−178.7, 62.1) | 1.7, 2.9 | 993 |
| LEU mp | (−85, 65) | (−83.7, 64.4) | 1.3, 0.6 | 107 |
| LEU tt | (−172, 145) | (−172.8, 154.0) | 0.8, **9.0** | 74 |
| LEU pp | (62, 80) | (57.6, 81.6) | 4.4, 1.6 | 27 |
| VAL t / m / p | 175 / −60 / 63 | 175.6 / −61.7 / 64.2 | 0.6 / 1.7 / 1.2 | 1,990 / 487 / 176 |
| MET mt / mm / tt / tp / pt | — | — | ≤ 5.5, ≤ 2.3 | 198 / 148 / 101 / 59 / 41 |

Every mode is within 5.5° in χ1 and 9.0° in χ2 (worst: LEU `tt` χ2 at n=74).
Class frequencies also reproduce the published populations — LEU mt 61.1% and
tp 29.3% here against Lovell's ~59% and ~29% — so the labeller is measuring
rotamers and not an artefact of this dataset.

## The class histogram is as the plan predicted

LEU, 3,389 residues: **mt 61.1%** dominates, **tp 29.3%** is the main minority
state, then outlier 3.4%, mp 3.2%, tt 2.2%, pp 0.8%.

## The ceiling, per native rotamer class

Encode the native structure, decode with the latent **unmodified**.

### LEU (n = 3,389 in 200 chains)

| native class | n | round-trips to its own class | identity kept | χ1 MAE | χ2 MAE | side-chain RMSD | decoded as outlier |
|---|---|---|---|---|---|---|---|
| mt | 2,072 | **0.998** | 1.000 | 2.48° | 3.55° | 0.115 Å | 0.001 |
| tp | 993 | **0.997** | 1.000 | 2.55° | 4.56° | 0.104 Å | 0.001 |
| tt | 74 | **1.000** | 1.000 | 3.07° | 3.59° | 0.114 Å | 0.000 |
| mp | 107 | **0.963** | 1.000 | 3.64° | 4.91° | 0.145 Å | 0.037 |
| pp | 27 | **0.926** | 1.000 | 10.13° | 10.28° | 0.235 Å | 0.037 |
| outlier | 116 | **0.681** | 1.000 | 10.49° | 25.74° | 0.371 Å | 0.681 |

### VAL (n = 2,660) and MET (n = 583)

| | class | n | round-trip | χ1 MAE |
|---|---|---|---|---|
| VAL | t | 1,990 | 0.998 | 3.59° |
| | m | 487 | 0.996 | 3.58° |
| | p | 176 | 0.989 | 4.25° |
| | outlier | 7 | 0.286 | 13.69° |
| MET | mt | 198 | 0.995 | 4.82° |
| | mm | 148 | 0.993 | 2.84° |
| | tt | 101 | 1.000 | 4.81° |
| | tp | 59 | 1.000 | 3.82° |
| | pt | 41 | 0.976 | 6.67° |
| | outlier | 36 | 0.750 | 18.37° |

**Identity recovery is 1.0000 for every class of every type**, with a mean
native-identity logit margin of 16.5 and a minimum of 5.5. So the identity
gate T3 has to clear is not limited by the autoencoder: any identity loss
under editing is caused by the edit.

### What this means for T3

The plan says to flag prominently any class round-tripping under ~70%. One
does: **`outlier`, at 0.681 for LEU** (0.750 MET, 0.286 VAL). Three
consequences, and the first is a result in its own right:

1. **The decoder regularises toward canonical rotamers.** 32% of leucines that
   are natively between wells come back *in* a well — 11 as mp, 10 as mt, 9 as
   tp, 6 as tt. This is the conditional-mean behaviour the plan predicts from
   a factorized unit-variance Gaussian atom head, and it is visible with no
   editing whatsoever. It also sets the direction of the bias: the decoder
   prefers canonical states, so an edit that *produces* smearing is working
   against the decoder, not with it.
2. **`outlier` is therefore not used as a steering target** in T3 (it is
   always recorded as an outcome). It is not a conformational state but the
   absence of one, and its ceiling is low enough that a success rate toward it
   would mostly measure decoder capacity.
3. **Every canonical class has a ceiling of 0.93–1.00**, so for the
   transitions that matter the ratio-to-ceiling correction is small and the
   raw rate is close to the corrected one. That is a convenience, not an
   assumption: both are reported everywhere.

Two further asymmetries that T3 and T6 must not be read without:

- **pp is barely represented and badly reconstructed** (n=27, χ1 MAE 10.1°).
  Any pp-involving transition is reported but carries no weight.
- **Reconstruction quality tracks burial and secondary structure.** LEU
  round-trip is 0.990 buried vs **0.971 exposed**, and χ1 MAE 2.58° vs 3.75°.
  Helix 0.988 / 2.31°, sheet 0.983 / 3.37°, coil 0.982 / 3.52°. The exposed
  and coil strata start from a slightly lower ceiling, which is exactly the
  kind of gradient that can masquerade as a transfer failure in T6's matrix.

## Reference distributions (T4 step 6)

LEU, computed with the T4 functions on the same residues. `analysis/baselines.py`,
full table in `results/summary/baselines.csv`.

| metric | native | reconstruction |
|---|---|---|
| clashes per residue (overlap > 0.4 Å) | **0.124** | **0.089** |
| fraction of residues with ≥ 1 clash | 0.117 | 0.079 |
| largest vdW overlap (Å) | 0.256 | 0.256 |
| bond \|z\| max / mean (Engh–Huber) | — | 1.21 / 0.48 |
| angle \|z\| max / mean | — | 1.25 / 0.52 |
| backbone N/C/O RMSD (Å) | 0 by definition | 0.090 |
| Cβ deviation (Å) | 0 by definition | 0.073 |
| side-chain RMSD (Å) | 0 by definition | 0.122 |
| \|Δφ\| / \|Δψ\| (°) | 0 by definition | 3.78 / 3.38 |
| Cβ chirality correct | 1.000 | **1.000** |

The clash row is the one to keep in mind for the rest of the project: **the
unedited reconstruction clashes slightly less than the deposited crystal
structure** (0.089 vs 0.124 per residue). A conditional-mean decoder smooths
sterics. So "the edited structure has few clashes" is not evidence of
physical plausibility, and conversely a clash rate that merely returns to the
native level is not a defect. Both baselines are carried into every T3 and T5
table for this reason.

Geometry is good but not perfect at the tails: bond \|z\| has a p95 of 2.76
and a maximum of 44.1, so a handful of reconstructions already contain a
covalently impossible bond before any edit. That tail is the control against
which T3's geometry degradation has to be judged.

## Out-of-distribution cost

These chains are X-ray structures and the autoencoder trained only on AFDB
models with mean pLDDT ≥ 80. The cost is visible and modest: χ1 MAE 2.88° for
LEU here against 2.15° measured on 250 AFDB chains in Part A, side-chain RMSD
0.122 Å against 0.067 Å. Sequence recovery is unaffected (1.0000 on residues
with a modelled side chain).
