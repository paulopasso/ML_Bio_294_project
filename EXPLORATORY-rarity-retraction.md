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

---

# Sections 3 & 5: the mechanism is intentional, and the fix is already shipped

## The literature closes the question section 3 asked

Section 3 asked whether the phenomenon "resembles mode dropping, excessive
confidence, or an intentional consequence of the model's design objectives."
A targeted search answers it: **intentional**.

The noise-scale/diversity tradeoff is established practice in protein
generative models, and La-Proteina's own family documents it.
[Proteina](https://arxiv.org/html/2503.00710) reports that lowering the noise
scale "often reduces the diversity of the generated results, oversampling the
model's main modes", and ships gamma = 0.5 (0.35 for the long-chain model).
[SPID](https://arxiv.org/html/2510.03095) notes a noise scale of 1 is standard
for image models but gives "significantly lower designability for protein
structures", with designability peaking near 0.45 and diversity near 0.8.
[Ambient Protein Diffusion](https://www.biorxiv.org/content/biorxiv/early/2025/07/05/2025.07.03.663105.full.pdf)
sweeps gamma explicitly for the same tradeoff, and
[Inference-Time Compute Scaling for Flow Matching](https://arxiv.org/html/2510.17786v1)
adds noise search on FoldFlow2.

The checkpoint here ships `local_latents.sc_scale_noise = 0.1`. That is a
deliberate low-temperature choice to maximise designability, taken in full
knowledge that it costs diversity. **The suppression is a consequence of a
design decision, not a bug and not unintended mode collapse.**

So the correct framing of this project's contribution is narrower than hoped:
the *knob* is known, and raising it is not a contribution. What was not
previously characterised is the *specific structural consequence* of that
setting -- which configurations it removes, and that they are the ones
carrying annotated function.

## Section 5: the sweep (`scripts/exp_correction_noise.py`, `exp_correction_power.py`)

Arms at matched seeds, latents-only noise override, all four validity gates
binding. `guidance_w` was **not** swept: this checkpoint is unconditional,
`guidance_w = 1.0` means guidance off, and the config marks autoguidance "not
supported for now".

First pass at n = 10 per arm, every arm passing V1-V4:

| arm | P(>=6) | patch>=3 | surf_ratio | ca_sd | clash |
|---|---|---|---|---|---|
| baseline (0.1) | 0.000 | 0.200 | 0.1630 | 0.023 | 0.037 |
| noise_global 0.3 | 0.100 | 0.500 | 0.1867 | 0.023 | 0.028 |
| noise_global 0.6 | 0.100 | 0.900 | 0.3431 | 0.026 | 0.048 |
| noise_global 1.0 | 0.100 | 1.500 | 0.4568 | 0.030 | 0.023 |
| **noise_window 0.6** | 0.000 | **0.000** | 0.1559 | 0.022 | 0.035 |
| **noise_window 1.5** | 0.000 | **0.000** | 0.2329 | 0.023 | 0.045 |
| mpnn_redesign | 0.300 | 1.900 | 0.5831 | 0.023 | 0.037 |

### My targeted correction failed, and the simple knob beat it

The whole point of dating the emergence to t in [0.65, 0.80] was to intervene
there specifically. Both window arms produce **zero** patches of >= 3, worse
than baseline. Injecting additive latent noise in that window is not the same
operation as the model's calibrated score-based noise, and the remaining 20%
of steps re-contract whatever the perturbation achieved. **The one-line global
knob outperforms the targeted intervention I designed.**

### The pre-registered gate failed for a reason that was my fault

Baseline P(largest >= 6) is exactly 0/10, so at n = 10 every arm's bootstrap
lower bound is 0.000 and cannot exclude a zero baseline. Fisher's exact agreed
(3/10 vs 0/10, p ~ 0.21). That is a **defect in my pre-registration** -- a
rare-event proportion tested against a zero baseline is unreachable at that n
-- not a property of the arms. Extended the two favoured arms to n = 30 over 3
matched seeds, with a revised primary test fixed before running: Fisher exact,
Bonferroni alpha = 0.025.

| arm | n | P(>=6) | k/n | patch>=3 | surf_ratio | gates | Fisher p |
|---|---|---|---|---|---|---|---|
| baseline | 30 | 0.000 | 0/30 | 0.167 | 0.1607 [0.1169, 0.2056] | PASS | -- |
| **noise_global 1.0** | 30 | **0.200 [0.067, 0.333]** | **6/30** | **1.467** | **0.4871 [0.4278, 0.5428]** | PASS | **0.0237 SUCCESS** |
| mpnn_redesign | 30 | 0.100 [0.000, 0.233] | 3/30 | 1.400 | 0.5277 [0.4094, 0.6509] | PASS | 0.2373 n.s. |

References: crystal 0.378, AFDB 0.656.

Raising the model's own latent noise scale from 0.1 to 1.0 moves
P(functional-size patch) from **0/30 to 6/30** and surf_ratio by
**+0.3263 [+0.2512, +0.3996]**, with every geometric validity gate passing.

Two honest qualifications:
- **p = 0.0237 only just clears the corrected 0.025 bar.** One fewer success
  flips it. This is a suggestive result, not a settled one.
- **MPNN's n = 10 estimate of 0.300 regressed to 0.100 at n = 30**, which is
  precisely why the power extension was needed and a reminder not to read the
  first pass's point estimates.

### The limitation that bounds the correction claim

My validity gates are **covalent geometry and clashes only** (CA-CA sd,
non-bonded contacts, Rg, mean RSA). I did **not** measure **designability** --
self-consistency TM-score from refolding with ESMFold or AlphaFold -- which is
the field-standard metric and precisely the one the literature above says
degrades as noise rises. No refolding model is available in this environment.

So "recovers surface diversity at no cost to validity" is true **only for
covalent geometry and steric clashes**, and the literature predicts a
designability cost that I cannot rule out. That gap must be closed before any
of this is a usable recommendation. The brief's requirement that a correction
preserve "overall sample quality" is therefore **not verified**.

Note also the hard ceiling from section 2: ~57% of the gap survives a
field-standard designer on LD1's own backbone, so no sequence-level
intervention can close it, and the MPNN arm's limit was predictable.
