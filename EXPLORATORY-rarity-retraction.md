# Section 1 re-audit: the rarity-grading claim does not survive

Branch `latent-knob`. Audits `EXPLORATORY-overidealisation.md`, whose headline
was "LD1 drops the rare tail of the (residue type x burial) distribution,
**graded by training frequency**, Spearman rho = +0.821."

**That claim is retracted.** The statistic is mathematically induced by the
definition of rarity. What survives is a simpler and still consequential
statement.

---

## 1. The statistic was induced by its own construction

rho was computed between `retention = gen_surf / afdb_surf` and `afdb_surf`.
The x-variable sits in the denominator of y. Last round I checked one null --
"if generated surface exposure were constant or noisy, rho would be
*negative*" -- and concluded the positive sign ruled out an artifact. That
checked the wrong null. There are two:

| null model | retention | induced rho |
|---|---|---|
| **M1** constant *absolute* deficit, `gen = afdb - d` | `1 - d/afdb` | **increasing in afdb** |
| M2 constant *relative* rate, `gen = r * afdb` | `r`, flat | ~0 |

M1 has **no rarity dependence whatsoever** and yet produces a strong positive
rho. It is the null I failed to test.

### Synthetic calibration with known suppression levels

| generating process | induced rho |
|---|---|
| **M1, constant absolute shift d = 0.14, no rarity term** | **+0.902 [+0.772, +0.973]** |
| M2, constant relative rate r = 0.45 | -0.006 [-0.505, +0.498] |
| true rarity grading (retention proportional to frequency) | +0.936 [+0.841, +0.983] |
| **OBSERVED** | **+0.821** |

The observed value lies **inside M1's interval**, and below it. The statistic
cannot distinguish rarity-graded suppression from a uniform absolute shift.

### The data say the shift is the better model

- absolute deficit: mean **0.1248**, sd 0.0692
- **rho(absolute deficit, afdb frequency) = -0.238, p = 0.358** -- no trend
- free linear fit `gen = 1.134 * afdb - 0.162`, slope bootstrap CI
  **[1.015, 1.377]**, which **contains M1's predicted 1.0 and excludes M2's
  0.632**
- SSE: M1 **0.0765**, M2 0.1355

### Independent splits (rarity from one AFDB half, denominator from the other)

| trial | rho(retention, rarity) | rho(**absolute deficit**, rarity) |
|---|---|---|
| 0 | +0.743 (p = 0.0006) | -0.039 (p = 0.881) |
| 1 | +0.841 (p < 0.0001) | -0.301 (p = 0.240) |
| 2 | +0.828 (p < 0.0001) | -0.120 (p = 0.646) |

Splitting does not rescue it, because the artifact is structural, not a
shared-denominator sampling effect. The absolute deficit shows **no** rarity
trend on independent data. With n = 17 types this is also underpowered to
detect a weak true grading, so the honest verdict is **unsupported**, not
"proven absent."

---

## 2. What survives, restated correctly

> LD1 reduces **every** residue type's surface-exposure probability by roughly
> a constant **~0.125 in absolute terms**. Because hydrophobic types start
> lowest (AFDB 0.13-0.15), a constant subtraction nearly annihilates them --
> VAL retains **2.8%** of its natural surface exposure -- while common surface
> types lose about a quarter (LYS 0.529 -> 0.397).

The *consequence* (rare configurations are relatively decimated) is unchanged
and is what drives the patch collapse. The *mechanism* ("suppression is graded
by training frequency", i.e. a mode-dropping signature) is **not supported**.
This matters for the paper: the mode-dropping framing was the most novel
claim, and it is the one that fails.

MET remains an unexplained outlier in the other direction (deficit -0.089,
retention 1.29).

---

## 3. The surface deficit itself is robust (independent of all this)

Composition-normalised surface-hydrophobic rate, `P(hyd | RSA > cut)` divided
by the arm's own hydrophobic fraction:

| hydrophobic set | RSA cut | experimental | afdb | generated | exp/gen |
|---|---|---|---|---|---|
| canonical | 0.4 | 0.5846 | 0.6795 | 0.2033 | 2.87x |
| canonical | 0.5 | 0.5900 | 0.6489 | 0.1900 | 3.11x |
| canonical | 0.6 | 0.6123 | 0.6714 | 0.1978 | 3.09x |
| strict (no PRO/CYS/ALA) | 0.4 | 0.4116 | 0.5909 | 0.1354 | 3.04x |
| strict | 0.5 | 0.3441 | 0.5606 | 0.1240 | 2.78x |
| strict | 0.6 | 0.2807 | 0.5751 | 0.1381 | 2.03x |
| Kyte-Doolittle > 1.8 | 0.4 | 0.4766 | 0.6202 | 0.1326 | 3.59x |
| Kyte-Doolittle > 1.8 | 0.5 | 0.4626 | 0.5841 | 0.1237 | 3.74x |
| Kyte-Doolittle > 1.8 | 0.6 | 0.4349 | 0.6135 | 0.1375 | 3.16x |

**2.0-3.7x across every definition and threshold**, and against AFDB
(the correct reference) 0.56-0.68 vs 0.12-0.20 throughout. Note crystal and
AFDB diverge under the strict set at cut 0.6 (0.281 vs 0.575), consistent with
crystal-interface and packing effects on real surfaces; AFDB is the reference
that matters since it is LD1's training distribution.

## 4. Patch detection independently reproduced

Synthetic cases with known answers, **5/5 pass**, including the cutoff edge:

| case | expected | got |
|---|---|---|
| 3 collinear points 5 A apart | [3] | [3] |
| two clusters 40 A apart | [2, 2] | [2, 2] |
| four points > 8 A apart | [1,1,1,1] | [1,1,1,1] |
| chain at **exactly** 8.0 A (inclusive) | [3] | [3] |
| chain at 8.01 A | [1,1,1] | [1,1,1] |

My hand-rolled BFS agrees with an independent `scipy.sparse.csgraph.
connected_components` implementation on **25/25** real generated proteins
(mean largest patch 1.440 both).

---

## 5. Status of the four claims after this audit

| claim | status |
|---|---|
| surface-hydrophobic deficit, composition-normalised, 2-4x | **confirmed**, all definitions |
| surface hydrophobic patch collapse (0.39 vs 2.06 / 3.09) | **confirmed**, independently reimplemented |
| assignment (~89%) not backbone (~7%) | still standing; section 2 tests it harder |
| late-trajectory emergence (t ~ 0.65-0.80) | still standing |
| **suppression graded by training rarity (rho = 0.821)** | **RETRACTED -- mathematically induced** |

---

# Section 2: backbone vs identity assignment, via a fixed-backbone designer

`scripts/exp_fixed_backbone.py`. The previous round's counterfactual transplant
claimed assignment ~89% / backbone ~7%. **That was wrong**, and this corrects
it. The transplant moved an *aggregate* assignment curve between arms, which
ignores that the backbone constrains which positions can host a hydrophobic
side chain at all. The honest test is to put a different, established designer
on the *same* backbones. ProteinMPNN (Dauparas et al. 2022, MIT, vendored at
`vendor/proteinmpnn/`) is the field standard.

Burial here must be identity-independent or the comparison is circular, so it
is the **CB neighbour count within 10 A** -- purely geometric -- rather than
RSA. That is a different definition from everywhere else in this project,
hence gate G1.

**Gate G2 passes**: MPNN sequence recovery 0.488 (crystal), 0.391 (AFDB),
0.544 (generated) against ~0.05 chance.
**Gate G1 passes**: on native sequences the geometric measure reproduces the
RSA-based ordering -- crystal 0.6051, AFDB 0.6588, generated 0.2206.

| backbone | native seq | MPNN T=0.1 | MPNN T=0.3 |
|---|---|---|---|
| crystal | 0.6051 | **0.6122** | 0.5928 |
| afdb | 0.6588 | **0.7665** | 0.7540 |
| generated | 0.2206 | **0.3908** | 0.4235 |

## The counter-hypothesis is refuted

The control that could have sunk the whole finding: ProteinMPNN is widely
noted to favour charged, polar surfaces, so if **MPNN on crystal backbones**
were itself far below native crystal, surface-hydrophobic suppression would be
generic to sequence design and not an LD1 defect.

It is not. MPNN reproduces native crystal almost exactly (0.6122 vs 0.6051)
and *exceeds* native on AFDB (0.7665 vs 0.6588). **Surface-hydrophobic
suppression is not a generic property of sequence-design models.**

## Both causes are real, and the backbone is the larger one

Decomposing the 0.2206 -> 0.6122 gap, and robust across four burial
definitions:

| burial definition | LD1 native | MPNN/LD1 bb | MPNN/crystal bb | % assignment | % backbone |
|---|---|---|---|---|---|
| tercile | 0.2206 | 0.3908 | 0.6122 | 43.4% | 56.6% |
| nbr < 12 | 0.2060 | 0.3937 | 0.6197 | 45.4% | 54.6% |
| nbr < 15 | 0.2660 | 0.4140 | 0.6281 | 40.9% | 59.1% |
| nbr < 18 | 0.4451 | 0.5613 | 0.6990 | 45.8% | 54.2% |

**~41-46% is identity assignment** -- recoverable by swapping in a better
designer on LD1's own backbone. **~54-59% persists even with a field-standard
designer on that same backbone**, so LD1's backbones are themselves partly
unable to host surface hydrophobics. The earlier 89/7 claim is **retracted**.

A side observation that cuts the same way: MPNN recovers **LD1's own sequences
at 0.544**, higher than it recovers crystal sequences (0.488). LD1's sequences
are unusually predictable from backbone alone -- an idealisation signature in
its own right.

## The residual backbone term is not compactness

| arm | Rg/L^0.38 | mean CB neighbours | L |
|---|---|---|---|
| crystal | 2.332 | 16.01 | 166 |
| afdb | 2.762 | 14.25 | 156 |
| generated | **2.141** | 16.21 | 140 |

Generated backbones are more compact, so compactness is the obvious
explanation for the residual. It does not hold. In the overlapping
Rg/L^0.38 window [2.030, 2.250] -- which contains **all 40** generated
proteins and 21 crystals -- MPNN still reads **0.6032 on crystal backbones vs
0.3908 on generated**, essentially the unmatched gap.

Matching introduced no detectable selection bias: matched crystal native is
0.5925 [0.5325, 0.6483] against 0.6051 [0.5609, 0.6476] unmatched. AFDB could
not be matched (only 4 proteins fall in the window) and is excluded from this
comparison.

Pearson(Rg/L^0.38, MPNN ratio) = **+0.430** across all backbones, so
compactness does carry some real signal -- expanded backbones admit more
surface hydrophobics -- but it does not account for the residual. Whatever
makes LD1's backbones inhospitable to surface hydrophobics is a property of
their local surface geometry, not their overall compactness, and is **not yet
identified**.

---

# Section 4: are the suppressed configurations functional?

`scripts/exp_functional_sites.py`. 123 raw PDB entries re-fetched for the
**same** crystal population used throughout, now with ligands and all chains
retained (`data/crystal_raw/`). 38 have a second chain, 58 a biologically
relevant ligand.

Functional site = heavy atom within 4.5 A of a HETATM group that is not water,
not on an explicit crystallisation-additive blacklist, and has >= 6 heavy
atoms (BioLiP-style relevance filter); or within 5.0 A of a different protein
chain. Burial is monomer RSA on the analysed chain, as everywhere else.

**Gate G1 passes**: buried P(hyd) = 0.5920 [0.5800, 0.6041] against exposed
0.25-0.37, the correct known sign.

## H1 is supported: exposed hydrophobics are enriched at functional sites

| set | P(hydrophobic) |
|---|---|
| buried | 0.5920 |
| **exposed, functional** | **0.3700** |
| exposed, non-functional | 0.2594 |

Paired within protein: **+0.1106 [+0.0724, +0.1488]**, odds ratio
**2.385 [1.918, 2.925]** over 70 proteins. Both annotation classes drive it
independently, which rules out either one being an artifact:

| functional class | odds ratio | n |
|---|---|---|
| ligand pocket | **2.605 [1.894, 3.440]** | 49 |
| inter-chain interface | **2.461 [1.834, 3.233]** | 36 |

So exposed hydrophobics are **not** merely surface imperfections. The
counter-hypothesis (that suppressing them is good design) is refuted as a
blanket claim.

## But most individual patches are unannotated -- the honest complication

| patches of >= 3 exposed hydrophobics | count | share |
|---|---|---|
| touching a functional annotation | 77 | **30.2%** |
| touching none | 178 | **69.8%** |

mean size: functional **5.88** residues vs non-functional **3.99**.

70% of natural exposed hydrophobic patches carry no functional annotation, so
the population LD1 suppresses is a **mixture**, not a purely functional one.
That bound is loose in the generous direction: these deposits contain only the
ligands and chains that happened to be crystallised, 85 of 123 entries are
monomeric as deposited, and 65 carry no relevant ligand, so an unannotated
patch may well bind a partner absent from the entry. "Touching none" is an
**upper** bound on undesirable patches, not an estimate of them.

## The sharp result: LD1 cannot make functional-SIZED patches

Functional patches average 5.88 residues, so size is the discriminator.
Fraction of proteins whose largest exposed hydrophobic patch reaches a size:

| arm | >= 3 | >= 5 | **>= 6** | >= 8 |
|---|---|---|---|---|
| experimental | 0.867 | 0.478 | **0.378 [0.278, 0.478]** | 0.144 |
| afdb | 0.944 | 0.744 | **0.656 [0.556, 0.756]** | 0.467 |
| generated | 0.263 | 0.075 | **0.025 [0.000, 0.062]** | 0.025 |

**2.5% of LD1 proteins -- 2 of 80 -- reach functional patch size, against
37.8% of crystals and 65.6% of AFDB.** A 15-26x deficit, and it lands
precisely on the size class that carries function. LD1's suppression is
indiscriminate, so it removes the functional minority along with the rest.

## What this does and does not establish

**Does**: the configurations LD1 suppresses are enriched ~2.4-2.6x for
annotated function, at both ligand pockets and protein interfaces; and LD1
essentially never produces a patch of the size at which function is observed.
That is a capacity deficit measured on recognised structural annotations.

**Does not**: show reduced biological function. No binding, catalysis or
affinity was measured, and per the brief a structural proxy cannot carry that
claim.

**SCOPE LIMIT, which materially bounds the whole finding**: the only
La-Proteina checkpoint available here is **unconditional**
(`LD1_ucond_notri_512`). The vendored repo does contain four motif-scaffolding
inference configs, but they require motif-conditioned checkpoints we do not
have, so **conditional functional design was not evaluated**. A deficit in
unconditional samples does not by itself show inability to produce functional
sites when properly conditioned -- which is how the model would actually be
used for design. This is the single largest gap in the argument.
