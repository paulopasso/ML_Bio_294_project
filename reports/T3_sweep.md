# T3 — the steering sweep

`scripts/t3_sweep.py`, seed 0. Artefacts: `results/sweep.parquet`
(32,886 rows; 174 leucines in 67 **held-out** chains; 21 doses),
`results/sweep_minor.parquet`, `results/sweep_fit.parquet`.

Directions were fitted on the 121 fit chains and applied here to the 79 test
chains, so **every number below is already a cross-protein transfer result**.
Controls are in [T5_controls.md](T5_controls.md); no claim here is licensed
without them.

The main sweep covers the **mt ↔ tp** transition, which is 90.4% of all
leucines; the minor transitions are run separately at lower resolution.

## The headline

LEU, canonical frame, `d_raw_mean`, 174 residues in 67 chains. Chain-level
bootstrap CIs are in `results/summary/headline.csv`.

| α | reached target | identity kept | **joint** | ÷ T1 ceiling |
|---|---|---|---|---|
| 0.00 | 0.000 | 1.000 | 0.000 | — |
| 1.14 | 0.023 | 1.000 | 0.023 | 0.023 |
| 1.86 | 0.218 | 1.000 | 0.218 | 0.219 |
| 3.02 | 0.724 | 1.000 | 0.724 | 0.726 |
| **4.92** | **0.983** | **1.000** | **0.983** | **0.985** |
| 8.00 | 0.563 | 0.736 | 0.563 | 0.564 |

The T1 ceiling for the target classes is 0.997 (tp) and 0.998 (mt), so the
ratio-to-ceiling correction is negligible here and the raw rate is honest.

**At α ≈ 4.9 the rotamer flips 98.3% of the time and identity survives
100% of the time.** Identity is not merely mostly preserved at the operating
point — not one of 174 residues changed amino acid.

That last point deserves care, because T2 proved there is **no** direction
that leaves identity exactly invariant (the 19 identity logit contrasts have
rank 8 in 8 dimensions). Both are true: the edit does move the identity
logits, and the native-identity margin — mean 16.5 logits (T1) — is large
enough to absorb the movement entirely at this dose. Linear non-separability
and practical identity preservation are compatible, and the distinction is
the main thing this sweep clarifies.

The curve is **non-monotonic**: past α ≈ 5 the edit overshoots, carrying the
side chain out of the target well and taking identity down to 0.736 at α = 8.
Reporting a single α would hide that entirely.

## The frame is the whole story

| α | canonical | global |
|---|---|---|
| 3.02 | 0.724 | 0.017 |
| **4.92** | **0.983** | **0.052** |
| 8.00 | 0.563 | 0.109 |

Same residues, same latent, same direction family, same dose, same decoder —
**19× apart at the operating point**. In the global frame the edit essentially
never works, and what little it achieves comes at a cost to identity
(0.862 at α = 8).

This is the mechanism T2 measured, showing up in decoded structures: in the
global frame the class-conditional means are separated by only 0.23–0.63 in
latent units against 1.4–2.8 canonical, so the rotamer "direction" there is a
short move between almost completely overlapping clouds. A null result in the
global frame would have been easy to obtain and easy to misread as "the latent
does not encode steerable conformation".

## The direction families, compared

Joint success, canonical frame:

| family | α=1.86 | α=3.02 | α=4.92 | α=8.00 | identity at α=4.92 |
|---|---|---|---|---|---|
| **`d_raw_mean`** | 0.218 | 0.724 | **0.983** | 0.563 | **1.000** |
| `d_raw_logit` | 0.155 | 0.356 | 0.339 | 0.339 | 0.339 |
| `d_soft` w=0.1 | 0.144 | 0.598 | 0.672 | 0.201 | — |
| `d_soft` w=1 | 0.023 | 0.236 | 0.420 | 0.109 | 0.994 |
| `d_soft` w=10 | 0.006 | 0.046 | 0.247 | 0.115 | — |
| `d_soft` w=100 | 0.006 | 0.023 | 0.224 | 0.115 | — |
| `d_orth` | — | — | — | — | **does not exist** (T2: null space is empty) |

Two findings here, and the second is a clean negative:

1. **The difference of class means beats the logistic boundary normal
   decisively** (0.983 vs 0.339). `d_raw_logit` also destroys identity —
   0.339 at α=4.92 — which makes sense: a boundary normal is the direction
   that most changes a *classifier's* decision, and in a latent where
   identity and conformation share all eight dimensions, that is also a
   direction that disturbs identity. The displacement between clouds is what
   you want when the goal is to move a side chain to where the target
   population actually lives.

2. **The soft identity constraint is unnecessary and actively harmful.**
   Success falls monotonically with the penalty weight — 0.672, 0.420, 0.247,
   0.224 — while identity at the operating point was *already* 1.000 without
   it. The penalty is paying a large conformational price to protect
   something that was not at risk. T2 predicted the price (the cosine with
   the rotamer axis falls from 1.00 to 0.34 as w grows) but could not have
   predicted that the protection was worthless; only decoding could.

   This is worth stating plainly because the plan's contingency pointed at
   `d_soft` as the replacement for the impossible `d_orth`. The replacement
   turns out not to be needed: the margin does the job that no linear
   projection could.

## Flip or smear?

The plan asks specifically whether mass accumulates *between* wells rather
than transferring between them — the predicted failure mode of a
conditional-mean decoder. It does, transiently, and the transient is
measurable.

| α | reached | decoded as `outlier` | mean distance to nearest well |
|---|---|---|---|
| 0.00 | 0.000 | 0.000 | 7.8° |
| 1.14 | 0.023 | 0.052 | 11.9° |
| **1.86** | 0.218 | **0.098** | **17.1°** |
| 3.02 | 0.724 | 0.086 | 16.4° |
| 4.92 | 0.983 | 0.017 | 10.5° |
| 8.00 | 0.563 | **0.167** | **24.8°** |

Mid-transition, around α = 1.9–3.0, about **9% of side chains sit in no
rotamer well at all** and the population's mean distance from the nearest
well more than doubles (7.8° → 17.1°). So the smearing is real. But it is a
**transient of the dose sweep, not the endpoint**: by α = 4.9 the outlier rate
is back down to 1.7% and the distance to 10.5°, barely above the unedited
reconstruction's 7.8°.

The second rise at α = 8 is different in kind — that is overshoot past the
target well, not failure to arrive.

Two things make this readable that a class-rate table alone would not: the
`outlier` class is kept rather than folded into its nearest neighbour, and
the continuous `mode_dist` is reported beside it. F3 shows the same thing as
χ1/χ2 densities.

## What the edit costs

At the α = 4.92 operating point, against both reference columns:

| | native | reconstruction (α=0) | **edit at α=4.92** |
|---|---|---|---|
| clashes per residue | 0.124 | 0.089 | **2.310** |
| residues with ≥1 clash | 0.117 | 0.079 | **0.764** |
| largest vdW overlap (Å) | 0.256 | 0.256 | 0.756 |
| bond \|z\| max (Engh–Huber) | — | 1.21 | 2.56 |
| angle \|z\| max | — | 1.25 | 2.13 |
| backbone N/C/O RMSD (Å) | 0 | 0.090 | **0.128** |
| Cβ deviation (Å) | 0 | 0.073 | **0.125** |
| \|Δφ\| / \|Δψ\| (°) | 0 | 3.8 / 3.4 | 4.8 / 5.4 |
| Cβ chirality correct | 1.000 | 1.000 | **1.000** |
| side-chain RMSD vs native (Å) | 0 | 0.122 | 2.302 |

**The honest cost is steric.** Clashes go from 0.089 per residue to 2.310 —
19× the native rate, with 76% of edited residues carrying at least one
serious overlap. The decoder places a side chain in the target rotamer well
without regard for what is already occupying that space, which is exactly
what a per-residue conditional mean with no packing term would do.

Covalent geometry degrades but does not break: bond \|z\| max roughly doubles
over the reconstruction. Notably it is **worst mid-transition**, not at the
endpoint — 5.50 at α=1.86 and 5.78 at α=3.02 against 2.56 at α=4.92, with the
fraction of residues carrying a bond more than 4σ from ideal peaking at 0.44
around α=3.0 and falling to 0.17 at the operating point. The same smearing
that shows up as `outlier` labels shows up as strained bonds: the intermediate
states are not merely ambiguous, they are geometrically poor. Cβ chirality is
correct for every residue at every dose.

**The backbone is not fixed, only Cα is.** N/C/O move 0.128 Å and Cβ 0.125 Å
at the operating point — small, about 1.4× the reconstruction's own
displacement, but not zero. Cα invariance is asserted per call and held
everywhere (the metric raises if it does not).

## Forced-sequence ablation

The plan asks whether the edit moved the side chain or moved the identity and
let the side chain follow. T0 established that this can be answered exactly
rather than approximately: the decoder's coordinate and identity heads are
independent linear maps off one trunk, so pinning the sequence re-selects
atom37 slots over **unchanged** coordinates.

Confirmed numerically here: over 3,654 paired rows the free and forced decodes
give χ1 agreeing to **0.00 × 10⁰ degrees** — bit-identical, not merely close.

| α | reached (free) | reached (forced) | identity (free) | bond \|z\| max free / forced |
|---|---|---|---|---|
| 1.14 – 4.92 | identical | identical | 1.000 | identical |
| 8.00 | 0.563 | 0.569 | 0.736 | 8.90 / 12.62 |

Below α = 8 the two conditions are **identical in every metric**, because no
identity flipped and the atom masks are therefore the same (166 of 3,654
edit rows flipped identity, all of them at α = 8 or at the extreme negative
doses). The ablation can only differ where identity moves, and at the
operating point identity does not move.

Where it does differ, the result is informative: forcing LEU onto a decode the
model read as something else gives **worse** covalent geometry (bond \|z\| max
12.62 against 8.90), not better. So the identity flips at α = 8 are not a
labelling artefact — the atoms genuinely rearranged into a different residue's
shape, and insisting on leucine slots exposes that.

**Conclusion: the edit moves the side chain.** At the operating point there is
no identity change for the conformational change to be a consequence of.

## Direction of the edit

Negative doses reach the target class **0.000 of the time at every negative
α**, in both frames and for every direction family. The direction is signed
the way it claims, and moving away from the target cloud does not accidentally
produce target-class rotamers. Identity also degrades on the negative side
(0.661 at α = −8), so large perturbations in an unhelpful direction behave
like the random control rather than like the fitted one.

## Per transition

| transition | residues | α=1.86 | α=3.02 | α=4.92 | α=8.00 |
|---|---|---|---|---|---|
| tp → mt | 59 | 0.525 | **1.000** | **1.000** | **1.000** |
| mt → tp | 115 | 0.061 | 0.583 | 0.974 | 0.339 |

Steering **into** the dominant state is markedly easier than out of it:
tp → mt saturates at α = 3.0 and never overshoots, while mt → tp needs
α ≈ 4.9 and then degrades. mt is 61% of leucines and the lower-energy
rotamer, so the decoder's prior is aligned with the edit in one direction and
opposed to it in the other. This asymmetry is invisible in the pooled curve
and is a caution against reading a single aggregate rate as a property of
"the direction".

## Operating point

**α ≈ 4.9**, where the joint rate is 0.983 with identity at 1.000 and bond
geometry near its local best. The cost at that point is 2.3 clashes per
residue against a native baseline of 0.124, and that cost — not identity, and
not the rotamer rate — is what limits the usefulness of this edit.
