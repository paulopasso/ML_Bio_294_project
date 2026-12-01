# T6 — transfer, stratification, and the confound checks

Artefacts: `results/transfer.parquet` (7,704 rows), `results/transfer_strata.json`,
`results/novelty.json`, `results/sweep_VAL.parquet`, `results/sweep_MET.parquet`,
`results/sweep_fit.parquet`, and the summary CSVs under `results/summary/`.
Figure: `figures/F6_transfer_{light,dark}.{pdf,png}`.

## 1. Cross-protein transfer: no penalty at all

Directions are fitted on 121 chains and applied to 79 disjoint ones, so the
whole of T3 is already out-of-domain. Steering the *fitting* chains gives the
in-domain comparison.

Joint success, LEU mt↔tp, canonical frame, `d_raw_mean`:

| α | in-domain (89 residues, 61 chains) | out-of-domain (174 residues, 67 chains) |
|---|---|---|
| 1.86 | 0.124 [0.063, 0.186] | 0.218 [0.164, 0.277] |
| 3.02 | 0.640 [0.552, 0.721] | 0.724 [0.663, 0.788] |
| **4.92** | **0.966 [0.925, 1.000]** | **0.983 [0.955, 1.000]** |
| 8.00 | 0.506 [0.405, 0.611] | 0.563 [0.484, 0.645] |

Out-of-domain is **not worse than in-domain** — the small differences favour
the held-out set and the intervals overlap throughout. Per transition at
α = 4.92: mt→tp 0.956 in / 0.974 out, tp→mt 1.000 / 1.000.

There is no overfitting to the fitting chains to speak of. A direction built
from 121 proteins is a property of the latent space, not of those proteins.

## 2. Stratified transfer: the confound check comes back clean

This is the check the plan flags as decisive: a direction fitted on exposed
leucines that fails on buried ones would suggest the probe learned "exposed
leucines tend to be tp" rather than a conformational axis.

Direction fitted inside one burial stratum, tested in all three
(tp→mt, canonical, 214 held-out residues in 65 chains, balanced across
test strata):

**At the operating dose, α = 5.00 — every cell:**

| fitted on ↓ / tested on → | buried | exposed | intermediate |
|---|---|---|---|
| buried (n=1,146) | **1.00** | **1.00** | **1.00** |
| exposed (n=296) | **1.00** | **1.00** | **1.00** |
| intermediate (n=559) | **1.00** | **1.00** | **1.00** |
| all (n=2,001) | **1.00** | **1.00** | **1.00** |

**At α = 2.86**, before saturation: every cell 0.981–1.000.

The matrix is **uniform, not off-diagonal**. A direction fitted on 296
exposed leucines works perfectly on buried ones. The burial confound the plan
warned about is not present.

The directions themselves say the same thing more directly — pairwise cosine
between stratum-specific directions:

| | buried | exposed | intermediate | all |
|---|---|---|---|---|
| buried | 1.0000 | 0.9965 | 0.9988 | 0.9999 |
| exposed | | 1.0000 | 0.9958 | 0.9973 |
| intermediate | | | 1.0000 | 0.9994 |

These are not three similar directions; they are one direction measured three
times.

### The one piece of structure, and why it is not transfer

At the half-maximum dose (α = 1.64) the matrix does show **row** structure:
exposed-fitted directions score 0.41–0.46 everywhere, buried-fitted 0.26–0.34
everywhere. That is a row effect, not a diagonal effect — the exposed-fitted
direction is better on *buried* test residues too — so it cannot be a
stratum-matching effect.

It is dose calibration. Each stratum direction carries its own dose scale:

| stratum | n | dose scale | ‖μ_dst − μ_src‖ | α needed |
|---|---|---|---|---|
| buried | 1,146 | 0.5454 | 2.605 | 4.78 |
| exposed | 296 | 0.6048 | 2.478 | **4.10** |
| intermediate | 559 | 0.5437 | 2.547 | 4.69 |
| all | 2,001 | 0.5564 | 2.573 | 4.62 |

The exposed stratum has a wider latent spread and a slightly shorter distance
to cover, so at any fixed α it is further along its own transition. By
α ≥ 2.86 everything saturates and the difference disappears.

## 3. Residue generalisation: the plan's expectation inverts

The plan nominates VAL as "a clean three-state χ1 positive control" and MET
as "a hard high-entropy case". The measurement puts them the other way round.

Canonical frame, `d_raw_mean`, held-out chains:

| | best α | reached | identity | joint | ÷ ceiling |
|---|---|---|---|---|---|
| **LEU** mt↔tp (174 res) | 4.92 | 0.983 | **1.000** | 0.983 | 0.985 |
| **MET** (118 res, 4 transitions) | 3.02 | 0.948 | **1.000** | 0.948 | 0.952 |
| **VAL** (149 res, 4 transitions) | 4.92 | 0.515 | **0.556** | 0.515 | 0.518 |

MET — three χ angles, five classes, the high-entropy case — steers almost as
well as leucine and with perfect identity retention. VAL — three states, one
χ angle, the supposed easy case — is the only type where identity fails.

Broken out by transition, the aggregate is hiding an asymmetry:

| | n | best α | reached | identity |
|---|---|---|---|---|
| VAL m→t | 23 | 1.86 | **1.000** | **1.000** |
| VAL p→t | 5 | 1.86 | **1.000** | **1.000** |
| VAL t→p | 121 | 4.92 | 0.909 | 0.983 |
| VAL t→m | 121 | 3.02 | 0.702 | **0.818** |
| MET mm→mt | 39 | 3.02 | 1.000 | 1.000 |
| MET tt→mt | 23 | 3.02 | 1.000 | 1.000 |
| MET mt→tt | 56 | 3.02 | 0.929 | 1.000 |
| MET mt→mm | 56 | 3.02 | 0.911 | 1.000 |

**Steering into a dominant state is easy; steering out of one is hard.** VAL's
`t` state is 75% of all valines, and both VAL transitions that start from `t`
are the ones that struggle, while both that end in `t` are perfect at a dose
of 1.86. Leucine shows the same asymmetry in milder form (tp→mt saturates at
α = 3.0, mt→tp needs 4.9).

**The failure mode is residue-size specific.** When a VAL edit breaks
identity, the decoder reads the result as **ALA (106 rows) or GLY (83)** —
the edit has shrunk the side chain out of existence. VAL has only CB, CG1 and
CG2, so there is little structural room between "valine in another rotamer"
and "a smaller residue". MET's failures decode as ASN/LYS/GLU instead, and
MET's cost is steric rather than identity: 3.3–5.3 clashes per residue against
leucine's 2.3, because a long side chain sweeps a larger volume.

**The T2 probe predicted this ordering.** Canonical-frame balanced accuracy
was LEU 0.909, MET 0.923, **VAL 0.750** — VAL was already the least linearly
separable of the three, despite having the fewest classes. Probe accuracy and
steering success agree across residue types, which is reassuring given that
probing and intervention can easily disagree.

So the leucine conclusion is **not** residue-specific, but it is not universal
either: it holds for LEU and MET across all tested transitions, and for VAL
only when steering toward its dominant rotamer.

## 4. Protein length and novelty

### Length

Joint success at α = 3.02 (chosen below saturation so differences can show),
LEU canonical `d_raw_mean`:

| chain length | joint | n residues (chains) |
|---|---|---|
| 61–100 | 0.562 [0.385, 0.733] | 16 (9) |
| 100–150 | 0.688 [0.543, 0.818] | 32 (17) |
| 150–200 | 0.870 [0.750, 1.000] | 23 (14) |
| 200–300 | 0.753 [0.681, 0.828] | 73 (18) |
| 300–377 | 0.667 [0.471, 0.867] | 30 (9) |

No systematic trend; every interval overlaps every other. The shortest bin is
lowest and the 150–200 bin highest, which is not a monotone relationship and
is within noise at these sample sizes.

### Novelty

The plan asks for success against sequence identity to the nearest training
chain. Rather than run an alignment search against 344,507 AFDB sequences —
which would give a bound from a subsample — each held-out chain's **UniRef50
cluster** is checked against both published training ID lists. That is a
curated homology test, exact at the 50% identity level.

- **79 held-out chains. 3 have any UniRef50 cluster-mate in the training
  lists** (4YNO_A: 6 of 625 cluster members; 1I2T_A: 7 of 1,690; 5GKV_A: 1 of
  125). 2 chains have no UniProt cross-reference at all. No cluster hit the
  5,000-member fetch cap, and no query errored.
- Joint success at α = 3.02: **0.727 [0.665, 0.786]** for chains with no
  training homolog versus **0.667 [0.500, 1.000]** for the three that have
  one.

No memorisation signal: the homolog-bearing chains do not score higher, and
with 3 chains the comparison is weak anyway. The stronger statement is the
first one — the held-out set is essentially homolog-free at 50% identity, so
the T3 result is not being carried by proteins the autoencoder has seen
relatives of.

Note this check uses the **union** of `AFDB_IDs-512.txt` and
`AFDB_IDs-896.txt` (47.3M accessions). Against the 512 list alone the answer
is 0 of 79; the wider list is used because the released checkpoint was
fine-tuned from an earlier run whose length range the config does not record.
