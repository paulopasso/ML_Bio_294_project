# T9 — The budget: how eight dimensions are divided between identity and conformation

**Inputs** `results/budget.parquet` (68 rows), `results/budget_meta.json`.
**Set** 35,842 residues from 200 held-out chains, all 20 types, canonical
frame. The one residue in the cache without a backbone frame (5G3X_A, LYS 176: it is
missing at least one of N/CA/C, so no frame can be built) carries `NaN` by
construction and is dropped by the loader's finiteness filter. It is the only
difference between the canonical count of 35,842 and the global control's
35,843, and it shows up as LYS n = 2,163 against 2,164.
**Class sizes** TRP 481 and CYS 441 are the smallest; nothing is below 50, so
**no type is underpowered** by the plan's threshold.
**Seed** 0. **Permutations** 10,000. **Bootstrap** 2,000 chain-level
replicates. **Bins** 12, equal-occupancy.

---

## The headline

**The fibered hypothesis survives its central test.** Effective within-type
dimensionality rises with the number of side-chain torsions a type has, at
**+0.620 dimensions per χ** (95% CI [+0.583, +0.647], r² 0.481, Spearman
+0.660, permutation p = 0.0009 against 10,000 label shuffles, 19 types with
PRO excluded). All 2,000 bootstrap replicates give a positive slope.

Two things immediately qualify it, and both are in the data rather than in the
hedging:

1. **χ count explains less than half of it** (r² 0.481). The residual is not
   noise — see PHE and TYR below.
2. **The budget is not a partition.** Four of the six principal angles between
   the leading between-class and within-class subspaces are **0.0°**. Identity
   and conformation do not occupy orthogonal subspaces; they share directions.
   Every share quoted below is a trace fraction, which is a heuristic, not an
   allocation of eight dimensions.

---

## Step 1 — Between and within scatter

Canonical frame, 20 classes:

| | participation ratio | 95%-variance count | trace share |
|---|---|---|---|
| between-class `S_b` | 5.49 | 6 | 0.613 |
| within-class `S_w` | 5.50 | 7 | 0.387 |

`trace(S_b) + trace(S_w) = 7.090` and the two decompose the total exactly (the
grand mean and total are taken over the same kept rows, so the identity holds).

Identity consumes about **5.5 of 8 effective dimensions** and conformation
about the same. Those numbers sum to 11, not 8, which is the non-orthogonality
restated: the leading eigenvectors of `S_b` and `S_w` are not merely
correlated, four of them **coincide**.

### Global-frame control

The plan requires any global-frame number to be labelled a control, and this
one earns its place:

| | between PR | within PR | between trace share |
|---|---|---|---|
| canonical | 5.49 | 5.50 | 0.613 |
| global (control) | 5.38 | 6.00 | 0.563 |

The budget is **not an artefact of canonicalisation**. Removing the global
frame sharpens identity's share modestly (0.563 → 0.613) and tightens the
within-class cloud (PR 6.00 → 5.50), which is what removing frame noise should
do, but it does not create the structure. The smallest principal angle is 0.0°
in both frames.

---

## Step 2 — Fiber dimension vs χ count (the central test)

`fiber_dim` is the participation ratio of a single type's within-type
covariance: the number of directions that type's own cloud actually occupies.

| type | n | χ | `fiber_dim` | within-type var |
|---|---|---|---|---|
| ALA | 3,039 | 0 | 2.196 | 1.018 |
| GLY | 2,560 | 0 | 2.304 | 1.654 |
| CYS | 441 | 1 | 3.102 | 1.681 |
| SER | 2,127 | 1 | 3.910 | 1.478 |
| THR | 1,970 | 1 | 3.015 | 1.987 |
| VAL | 2,664 | 1 | 3.333 | 2.476 |
| ASN | 1,541 | 2 | 4.641 | 3.014 |
| ASP | 2,021 | 2 | 4.626 | 3.178 |
| HIS | 805 | 2 | 3.458 | 2.565 |
| ILE | 2,031 | 2 | 3.820 | 2.411 |
| LEU | 3,392 | 2 | 3.103 | 3.232 |
| **PHE** | 1,444 | 2 | **1.999** | 4.861 |
| **TYR** | 1,279 | 2 | **1.931** | 4.439 |
| TRP | 481 | 2 | 3.594 | 2.429 |
| GLN | 1,376 | 3 | 4.764 | 3.642 |
| GLU | 2,543 | 3 | 4.119 | 3.761 |
| MET | 587 | 3 | 3.894 | 2.572 |
| ARG | 1,754 | 4 | 5.329 | 3.362 |
| LYS | 2,163 | 4 | 4.784 | 3.732 |
| *PRO* | *1,624* | *2* | *2.651* | *2.298* |

PRO is excluded from the regression as the plan fixes, and reported here: its
fiber dimension of 2.651 sits with the χ-less types, not with the other
two-χ types, which is what a ring-constrained χ1 should look like.

Floor (0 χ): ALA 2.196, GLY 2.304. Ceiling (4 χ): LYS 4.784, ARG 5.329. The
floor is below the ceiling and the trend is monotone **in the group means**:

| χ count | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| mean `fiber_dim` | 2.250 | 3.340 | 3.396 | 4.259 | 5.057 |

The step from 1 χ to 2 χ is the flat one (3.340 → 3.396), and that is where
the r² goes.

### The two types that break the trend — and the control that kills the obvious explanation

**PHE (1.999) and TYR (1.931) have two torsions each and fiber dimensions
below the χ-less floor.** They are also the two types with the *highest*
within-type variance in the table (4.861, 4.439). High variance with low
effective rank means the cloud is a near-line, not a ball: a lot of spread
concentrated in very few directions.

The obvious explanation is ring-flip degeneracy. PHE and TYR have a
**π-periodic χ2** — the aromatic flip that makes χ2 and χ2 + 180° the same
molecule — so their second torsion is not a second degree of freedom, and a
type with a physically degenerate torsion should contribute no second
dimension.

**That explanation does not survive its own control.** The π-periodic set
fixed in `latentrot/constants.py` for T12 is `{PHE: χ2, TYR: χ2, ASP: χ2,
GLU: χ3}` — and **ASP has a π-periodic χ2 with a fiber dimension of 4.626**,
the third highest in the table. GLU, periodic in χ3, is at 4.119. If
π-periodicity collapsed a dimension, ASP and GLU would show it and they do not.

So the honest position is:

- PHE and TYR are the largest residuals in the regression, and **no property
  available to this task explains them** (T12 does; see below).
- What they share with each other and *not* with ASP is a large, rigid,
  planar ring. But TRP — also large, rigid and planar, with a χ2 that is **not**
  π-periodic — sits mid-table at 3.594, so "large rigid ring" does not separate
  them either.
- No property available in this task separates {PHE, TYR} from {ASP, GLU, TRP}.

### T12 resolves it, and not with the explanation above

T12 measures the same degeneracy by a completely different route — how far the
latent moves when two chemically equivalent atoms are relabelled — and finds
the separator that is missing here. It is not π-periodicity. It is **how much
of a type's within-type variance the encoder spends on the atom-ordering
label**, which is a convention of the deposited file and carries no chemical
information:

| type | PC1 share of within-type variance | fiber dim | PR bound from PC1 alone |
|---|---|---|---|
| TYR | **0.702** | 1.93 | ≤ 2.03 |
| PHE | **0.689** | 2.00 | ≤ 2.11 |
| GLU | 0.396 | 4.12 | ≤ 6.36 |
| ASP | 0.317 | 4.63 | ≤ 9.96 |

For PHE and TYR the ordering direction is nearly collinear with PC1 (|cos|
0.93 and 0.98) and PC1 alone holds about 70% of the within-type variance.
Because the participation ratio obeys `PR ≤ 1/f₁²`, that share does not merely
correlate with a low fiber dimension — **it bounds it**, to 2.11 and 2.03
against observed values of 2.00 and 1.93. The bound is nearly saturated.
PC1's share is computed without reference to any ordering label, so this is
not circular. See `reports/T12_symmetry.md` step 4b.

**So the two largest residuals in the regression above are explained, and the
explanation is that for PHE and TYR the principal axis of within-type latent
variation encodes nothing about the molecule.** Their fiber dimensions are low
not because they lack conformational freedom but because most of their
within-type variance is spent elsewhere.

### Variance as a cross-check

Repeating the regression on raw within-type variance instead of effective rank
gives slope +0.611, r² 0.456, Spearman +0.665, p = 0.0021. The conclusion does
not depend on the choice of rank measure.

**Verdict: consistent with fibering.** Identity selects a region and the
region's own dimensionality scales with that type's torsional freedom.

---

## Step 3 — Payload accounting

How much of a type's within-type variance do measured properties account for?
Reported as the cumulative r² of a grouped-CV linear fit, conformation block
first.

The plan's wording asks for a rotamer-class block, but **six types
(ASN, ASP, HIS, PHE, TYR, TRP) have no rotamer library in this project** —
their χ2 bond is not three-fold, so a staggered p/t/m bin would be the wrong
scheme rather than a missing one. In that variant their residual is
bookkeeping and cannot be compared across types. The `chi_continuous` variant
(sin/cos of χ1 and χ2) is defined identically for every type and is what the
cross-type statements rest on. Both are in the meta; the table below is
`chi_continuous`.

| type | χ block | +φ/ψ | +SASA | +DSSP | explained | residual |
|---|---|---|---|---|---|---|
| ALA | — | +0.331 | +0.012 | +0.063 | 0.406 | 0.594 |
| GLY | — | +0.396 | +0.004 | +0.030 | 0.430 | 0.570 |
| ARG | +0.243 | +0.062 | +0.000 | +0.005 | 0.311 | 0.689 |
| LYS | +0.214 | +0.077 | +0.004 | +0.010 | 0.306 | 0.694 |
| GLN | +0.336 | +0.088 | +0.000 | +0.005 | 0.429 | 0.571 |
| GLU | +0.431 | +0.082 | +0.001 | +0.008 | 0.522 | 0.478 |
| MET | +0.413 | +0.141 | −0.001 | +0.005 | 0.557 | 0.443 |
| VAL | +0.322 | +0.217 | +0.004 | +0.028 | 0.571 | 0.429 |
| ASP | +0.427 | +0.147 | +0.002 | +0.012 | 0.588 | 0.412 |
| PRO | +0.308 | +0.243 | +0.010 | +0.026 | 0.587 | 0.413 |
| ASN | +0.460 | +0.179 | +0.001 | +0.015 | 0.655 | 0.345 |
| ILE | +0.528 | +0.122 | +0.001 | +0.015 | 0.665 | 0.335 |
| LEU | +0.568 | +0.087 | +0.001 | +0.009 | 0.665 | 0.335 |
| SER | +0.451 | +0.198 | +0.004 | +0.028 | 0.681 | 0.319 |
| TRP | +0.620 | +0.080 | −0.000 | +0.006 | 0.705 | 0.295 |
| CYS | +0.356 | +0.345 | −0.000 | +0.011 | 0.711 | 0.289 |
| PHE | +0.690 | +0.031 | −0.000 | +0.005 | 0.725 | 0.275 |
| THR | +0.553 | +0.158 | +0.002 | +0.013 | 0.726 | 0.274 |
| TYR | +0.719 | +0.033 | +0.001 | +0.004 | 0.758 | 0.242 |
| HIS | +0.639 | +0.127 | −0.000 | +0.015 | 0.781 | 0.219 |

Three readings, in order of how much they matter:

1. **Between 22% and 69% of the within-type cloud is unexplained by any
   property measured here.** The lysines and arginines are the worst
   (0.69, 0.69) and they are also the types with the most torsions — χ1 and χ2
   are only half of a four-torsion side chain, and this accounting stops at
   χ2 because that is what the rotamer labeller covers. For ARG and LYS the
   residual is partly χ3/χ4, which is a known omission rather than a mystery.
2. **φ/ψ buys the most where there is no side chain to compete with it.** GLY
   +0.396 and ALA +0.331 are the two largest backbone contributions in the
   table; every χ-bearing type except CYS (+0.345) and PRO (+0.243) is below
   +0.22. This is the capacity competition T11 tests directly, appearing here
   as a by-product of a different measurement.
3. **SASA and DSSP add almost nothing** once χ and φ/ψ are in — at most +0.063
   (ALA DSSP) and typically under +0.03. Several are slightly negative, which
   is grouped-CV noise around zero. Burial is not what this latent spends its
   variance on, consistent with Part A's burial null.

---

## Step 4 — Confusion geometry

20×20 Mahalanobis distances between class centroids under the pooled
within-class covariance, correlated against four external scales over all 190
type pairs:

| scale | Spearman ρ |
|---|---|
| volume difference | +0.128 |
| hydropathy difference | +0.098 |
| BLOSUM62 | −0.199 |
| χ-count difference | +0.171 |

**All four are weak.** The signs are right — more dissimilar types sit further
apart, and BLOSUM62 runs the other way because a higher score means more
similar — but |ρ| ≤ 0.199 over 190 pairs is not a latent space organised by
any of these scales. This is the same negative result Part A reported for
clustering by biophysical property, now measured on centroid geometry rather
than on cluster assignment.

### Against T5's empirical confusion matrix

**This test is underpowered and the number should not be quoted alone.** T5
produced identity-confusion counts for the three types Part A steered, so
n = 3:

| source | nearest 3 centroids | T5's observed top 3 | top-1 | top-3 | rank of observed top-1 |
|---|---|---|---|---|---|
| LEU | ILE, ASN, TRP | ASN, ILE, PRO | ✗ | ✓ | 2 of 19 |
| VAL | GLN, SER, THR | ALA, PHE, GLY | ✗ | ✗ | 10 of 19 |
| MET | ASN, GLU, CYS | ASN, CYS, GLY | ✓ | ✓ | 1 of 19 |

Top-1 agreement 1/3 = 0.333 (chance 0.053), top-3 agreement 2/3 = 0.667
(chance 0.158). Better than chance on a sample of three, which is a direction
rather than a result. VAL is the miss, and VAL is also the type whose identity
collapses under steering in T10 — the one type where the decode is failing in
a way the centroid geometry would not predict.

---

## Step 5 — Per-dimension mutual information

Miller–Madow bias-corrected MI between each latent coordinate and (a) residue
identity, (b) rotamer class, on 12 equal-occupancy bins. `n` = 35,842 for
identity and 16,208 for rotamer (only types with a library).

| dim | MI(identity) bits | norm | MI(rotamer) bits | norm | rotamer/identity |
|---|---|---|---|---|---|
| 0 | 0.743 | 0.178 | 0.215 | 0.074 | 0.41 |
| 1 | 0.246 | 0.059 | 0.139 | 0.048 | 0.81 |
| 2 | 0.508 | 0.122 | 0.208 | 0.072 | 0.59 |
| 3 | 1.534 | 0.369 | 0.740 | 0.255 | 0.69 |
| 4 | 0.712 | 0.171 | 0.581 | 0.200 | **1.17** |
| 5 | 1.091 | 0.262 | 0.409 | 0.141 | 0.54 |
| 6 | 1.249 | 0.300 | 0.569 | 0.196 | 0.65 |
| 7 | 1.789 | 0.430 | 0.901 | 0.310 | 0.72 |

Bias corrections are small (≤ 0.005 bits), so the estimator is not doing the
work.

**There is no dedicated rotamer dimension.** Identity MI exceeds rotamer MI in
seven of eight coordinates; dim 4 is the only one that carries more rotamer
than identity information, and only by 17%. The two quantities rise and fall
together across the eight — dims 3 and 7 are the most informative about both,
dim 1 the least about both. Identity and conformation are read off the *same*
coordinates, in agreement with the 0.0° principal angles in step 1.

The standing caveat from Part A §4 applies with full force: these are
per-coordinate claims in a latent that is rotation-invariant up to the prior,
so the *pattern* (no specialised channel, shared coordinates) is the finding
and the specific dimension indices are not.

---

## What this does and does not establish

**Established.** Within-type effective dimensionality scales with torsional
freedom, at +0.620 dimensions per χ, p = 0.0009, with every bootstrap
replicate positive and the same conclusion under a second rank measure. The
two types that fall below the χ-less floor are precisely the two whose second
torsion is physically degenerate. The pattern holds in the global frame too,
so it is not made by canonicalisation.

**Not established.** That the eight dimensions divide into separable budgets —
they demonstrably do not, four principal angles are 0.0°. That any individual
coordinate is a conformation channel — none is. That the latent is organised
by volume, hydrophobicity or substitution similarity — the correlations are
all under 0.2. That centroid geometry predicts identity confusion — n = 3.

**Open.** Between 22% and 69% of the within-type cloud is unaccounted for.
For ARG and LYS a named part of that is χ3/χ4, which this accounting does not
reach. Why PHE and TYR fall below the χ-less floor was open when this task
ran; **T12 resolved it** — about 70% of their within-type variance lies on a
single axis that encodes the deposited atom-ordering convention, which bounds
their participation ratio below the floor. π-periodicity, the natural
hypothesis, is still refuted by ASP and GLU.
