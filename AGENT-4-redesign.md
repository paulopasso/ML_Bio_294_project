# Agent 4 — selective & constrained redesign (overnight primary method)

Branch `latent-knob`. Namespace `scripts/a4_*`, `results/a4_*`.
Deadline 09:00 PST 2026-12-03; stop launching 08:15.

**Scoring label, non-negotiable (overnight protocol section 1):** after any
sequence redesign, scTM measures **fixed-backbone designability of a new
sequence on LD1's backbone**. It is NOT La-Proteina's all-atom
co-designability. Column headings are never shared between the two.

## 0. PRE-REGISTERED PREDICTIONS — written before any arm was run

Committed before the first redesign. The point of registering is that a null
or a reversal counts against me and stays in the record.

### Frozen configuration

| item | value | provenance |
|---|---|---|
| parent backbones | `baseline` (B0) and `noise_global_1.0` (high-noise), seeds 0/1/2, n=10 each | the canonical bank `results/correction_samples.npz`, protocol section 4 |
| identity-free burial | virtual CB from N/CA/C, neighbours within **10.0 A**, **cut <= 17** | reproduces Agent 5's `nbr_exposed_frac` 0.577 on B0 n=30 to 4 dp |
| patch linkage | CB-CB **<= 8.0 A**, single linkage | Agent 5 / coordinator |
| hydrophobic set | ALA VAL LEU ILE MET PHE TRP PRO CYS | project-wide |
| MPNN | `v_48_020`, T=0.1, seed 0, batch 1 | matches Agent 2's frozen B4 config |
| packing | FASPR in mutant mode (`-s`), with the identity assertion | `a5_sap.faspr_with_seq` |
| pilot | **n=10, seed 0 only** | overnight protocol section 3 |

Reference values I am predicting against (Agent 5 `results/a5_b4.parquet`,
identity-free, n=30 unless noted):

| arm | largest_patch_free | surf_ratio_free |
|---|---|---|
| B0 default LD1 | 3.967 | 0.379 |
| B4 = MPNN on B0 backbones | 6.833 | 0.528 |
| high-noise LD1 | 7.667 | 0.652 |
| crystal | 11.100 | 0.695 |
| AFDB | 16.200 | 0.805 |

And designability (Agent 2, `results/a2_designability.parquet`, scTM_indexed):
B0 0.932, high-noise 0.778, B4 0.964, **`mpnn_highnoise` 0.971 (n=38)**.

### P0 — does MPNN probability predict folding at all? (costs zero refolds)

The coordinator's caution, tested rather than assumed. I predict:

- **P0a** at the **per-protein** level, mean MPNN conditional log-prob of LD1's
  own sequence correlates **positively** with that protein's existing scTM,
  Spearman **rho > 0.3** and significant across the 60 already-refolded
  B0+high-noise proteins. Both quantities measure sequence-backbone
  compatibility, so a null here would be surprising and would undercut arm C's
  whole premise.
- **P0b** at the **per-position** level, the positions MPNN supports least will
  be disproportionately **EXPOSED** (identity-free burial above the cut), not
  buried. Registered as a directional claim: mean neighbour count of the
  bottom-decile-probability positions is **lower** than the protein mean.

**P0b is the predicted central tension of this whole method.** The positions
MPNN wants to change and the positions carrying the surface-hydrophobic
diversity are, I predict, *the same positions*. If so, arm C's repair set and
arm C's protected set fight each other, and C cannot both repair what MPNN
dislikes and preserve what makes the protein diverse. I am registering this
before measuring it because it predicts C's failure for a specific reason.

### P1 — arm A, full redesign (the baseline to beat)

Designability is already measured at 0.971, so the open half is diversity.

- **P1a** MPNN redesign on high-noise backbones **gives up most of the noise
  diversity advantage**: `largest_patch_free` lands in **[6.0, 7.5]**, i.e. at
  or below high-noise LD1's 7.667 and near B4's 6.833. `surf_ratio_free` in
  **[0.50, 0.60]**, versus high-noise 0.652.
- **P1b** If instead it lands **>= 7.0 with scTM 0.97**, plain full redesign
  already wins and arms B-E are unnecessary. I am registering this branch
  explicitly so that "the simple baseline won" is a pre-committed outcome and
  not a retreat.

### P2 — arm B, patch-preserving redesign

- **P2a THE TAUTOLOGY WARNING.** Fixing identities at the exposed-hydrophobic
  patch positions preserves the patch metric **by construction**, because those
  are the very residues the metric counts. `largest_patch_free >= 7.0` in arm B
  is therefore **not evidence of anything** and I will not report it as a win.
  The honest metrics for B are scTM, the U1-U5 usable yield, and the patch
  metric *relative to how much was pinned*.
- **P2b** scTM for B falls **between** un-redesigned high-noise (0.778) and
  full redesign (0.971), predicted **0.88-0.94**, because B forces MPNN to keep
  the exposed hydrophobics it most wants to remove.
- **P2c** **chemical-class preservation beats exact-identity preservation**:
  higher scTM at essentially the same patch metric, because the class
  constraint lets MPNN swap a poorly-fitting TRP for a well-fitting VAL while
  keeping the position hydrophobic. Registered as a strict inequality on scTM.

### P3 — arm C, selective repair

I am **pessimistic** and registering it as such.

- **P3a** at matched mutation count **and** matched protected set,
  MPNN-probability-selected positions beat random positions on scTM at a
  **10%** budget by **> 0.02**; the advantage **shrinks** as the budget grows
  and is **< 0.01 at 40%**, because at 40% every method approaches full
  redesign and position selection stops mattering.
- **P3b** diversity decays **monotonically** with mutation budget.
- **P3c** **C will not dominate A.** A already reaches scTM 0.971; for C to win
  it must beat that while holding a higher patch metric, and by P0b the
  positions it must repair are the positions carrying the diversity. I predict
  the Pareto frontier is **A and B only, with C tying at best**. If C ties, the
  "prefer simplicity" rule applies and I will say the complexity is unjustified.

### P4 — THE PROJECT-DECIDING QUESTION: are high-noise parents necessary?

Does high-noise generation contribute anything constrained redesign of
low-noise backbones could not?

- **P4** I predict **the noise knob will look unnecessary.** The evidence is
  already in the frozen numbers: on *identical* B0 backbones, MPNN alone lifts
  the identity-free patch metric from 3.967 to **6.833**, while the entire
  high-noise knob reaches **7.667** — and it pays 0.932 -> 0.778 scTM for that
  0.83. I predict constrained redesign on B0 parents reaches **7.0-7.5**,
  within **0.7 patch** of anything the noise knob achieves, while keeping B0's
  designability. If that holds, the honest conclusion is that the noise knob is
  **not needed**, and I will state it plainly even though the knob is this
  project's proposed novelty.

### What would falsify my pessimism

A high-noise parent arm that is **simultaneously** scTM >= 0.95 and
`largest_patch_free` >= 8.0 (above un-redesigned high-noise, which no arm has
yet beaten) with H-bonds within 10% of its matched control. I do not expect to
see it.

---

## 1. PIVOT (coordinator, ~01:00) — the premise was refuted

Agent 5 measured full MPNN redesign on high-noise parents (commits `c5a73fe`,
`2f54e4c`) and found the **opposite** of this method's premise: full redesign
*improves* the chemistry (identity-free largest patch **10.37** vs crystal
11.10, 66.1% of the gap closed, SAP *falling* to 0.465 from 0.590) at
scTM_indexed **0.965**, 98.3% above 0.8, usable yield 20/30.

So there is nothing for selective repair to protect, and I am **not** building
the budget sweep. Recorded as a clean negative with its mechanism: **on
high-noise backbones LD1's own sequence is the weak component, not the thing
worth preserving.** Predictions P1-P4 above are superseded; P0 survives as
mechanism. My registered pessimism in P3c ("C will not dominate A") was
right, but for a stronger reason than I gave — not that repair fights itself,
but that there is nothing worth repairing toward.

## 2. PRE-REGISTERED PREDICTIONS — control 1, is it MPNN specifically?

Registered before running. Arms, all on **high-noise parents**
(`noise_global_1.0`, seeds 0/1/2, n=10 each = 30 proteins), all FASPR-packed
with the identity assertion:

| arm | sequence |
|---|---|
| `mpnn` | MPNN's output (reference; Agent 5 measured 10.37) |
| `rand_comp` | MPNN's output **permuted uniformly over positions** — identical AA counts, random placement |
| `rand_class` | MPNN's output **permuted within hydrophobic/polar class** — identical counts AND identical per-position class |
| `ld1` | LD1's own sequence (= unredesigned parent, already measured at 7.667) |

### Two predictions I derive ANALYTICALLY, before measuring

The identity-free patch metric is
`sel_free = hydrophobic(seq) & (virtual_CB_neighbours <= 17)`, clustered by
CB-CB <= 8 A. Burial comes from the backbone alone. **Therefore the metric is
a function of the hydrophobic/polar BINARY PATTERN and the backbone, and of
nothing else.** Two consequences follow without running anything:

- **C1a (deductive).** `rand_class` preserves the per-position hydrophobic/polar
  class exactly, so its `hyd` mask is bit-identical to MPNN's, so
  **`largest_patch_free` and `surf_ratio_free` must come out BIT-IDENTICAL to
  `mpnn`.** Any difference is a pipeline bug, not a result. This makes
  `rand_class` an uninformative control *for the headline metric* and a useful
  one for the SASA-, SAP- and H-bond-based metrics, which do depend on identity.
- **C1b (deductive).** Under a uniform permutation, hydrophobicity becomes
  independent of burial, so
  `surf_ratio_free = hyd[exposed].mean()/hyd.mean()` has expectation **exactly
  1.0**. Crystal is **0.695** and AFDB **0.805**. So **`rand_comp` will
  OVERSHOOT both natural references** on the headline diversity metric.

### C1c — the prediction that matters, and it threatens our headline

- **C1c** `rand_comp`'s `largest_patch_free` will **exceed crystal's 11.10**,
  and I expect it to **exceed MPNN's 10.37**. Mechanism: single-linkage at 8 A
  percolates. Once hydrophobics are scattered uniformly instead of buried, the
  exposed shell of a compact 128-mer becomes one connected component. **If this
  holds, "fraction of the gap to natural closed" is the wrong summary
  statistic** — the metric is optimised at the natural value, not maximised,
  and a random sequence beats nature on it. The honest summary would be
  **|deviation from natural|**, under which MPNN's 10.37 (|0.73| from crystal)
  is excellent and a random sequence is bad *in the other direction*.

### C1d — what I expect actually separates MPNN from random

- **C1d** `rand_comp` will be **physically and foldably bad**: H-bonds per
  residue well below MPNN's, SAP_max above MPNN's 0.465 and plausibly outside
  the natural range [0.143, 1.433], buried-unsatisfied-polars up. So the
  quantity that distinguishes MPNN from a shuffle is **not** the patch metric
  but the physical and designability metrics.

**Predicted overall conclusion, registered:** MPNN *is* specifically required,
but **the identity-free patch metric alone cannot demonstrate that**, because
that metric is maximised by randomness. The defensible headline is therefore
**joint and must stay joint**: MPNN reaches near-natural surface chemistry
*while remaining foldable and non-aggregating*; a composition-matched shuffle
races past natural on chemistry while failing physics. If `rand_comp` instead
comes out *below* MPNN on patch_free, I am wrong about percolation, the metric
is better behaved than I think, and the headline is stronger than I am
predicting.

### Refold policy for this control

The diversity and physics half needs **zero refolds**. I will request refolds
for `rand_comp` **only if** it matches MPNN on the patch metric, since that is
the branch where designability becomes the deciding evidence — and that is
exactly the C1d test. Budget request in that case: n=10, seed 0, 10 refolds.

## 3. CONTROL 1 RESULT — MPNN *is* required, but the headline metric cannot show it

n=30 high-noise parents (`noise_global_1.0`, seeds 0/1/2), 3 independent
shuffles per protein averaged, all FASPR-packed with the sequence assertion.
`scripts/a4_resequence.py`, `results/a4_resequence.parquet`.

**Independent reproduction first:** my pipeline gives `mpnn` patch_free
**10.3667** and `ld1` **7.6667** against Agent 5's 10.37 and 7.667. The
headline arm reproduces exactly in a separately written scorer.

| arm | patch_free | surf_ratio_free | clash/res | clash30 | H-bonds | SAP_max | unsat | ident to MPNN | gates |
|---|---|---|---|---|---|---|---|---|---|
| `ld1` (parent) | 7.667 | 0.652 | 0.0083 | 0.799 | 0.357 | 0.590 | 0.084 | 0.385 | **ALL PASS** |
| `mpnn` | **10.367** | 0.657 | **0.0086** | 0.757 | 0.322 | **0.465** | **0.071** | 1.000 | **ALL PASS** |
| `rand_class` | **10.367** | 0.657 | **0.1305** | 1.232 | 0.289 | 0.818 | 0.090 | 0.214 | **FAIL V2'** |
| `rand_comp` | **17.478** | **0.996** | **0.1370** | 1.327 | 0.406 | 1.131 | 0.135 | 0.114 | **FAIL V2'** |

Natural references: crystal patch_free 11.100 / surf_ratio_free 0.695, AFDB
16.200 / 0.805, `clash30` natural p99 0.801, SAP_max natural [0.143, 1.433].

### All four registered predictions confirmed

- **C1a (deduction) CONFIRMED.** `rand_class` is bit-identical to `mpnn` on
  every identity-free metric: max |difference| **0.000e+00** for patch_free,
  hyd_frac and n_exposed_hyd_free, 1.1e-16 for surf_ratio_free. As registered,
  this is a property of the metric, not a result.
- **C1b (deduction) CONFIRMED.** `rand_comp` surf_ratio_free **0.9958**
  [0.9451, 1.0130] against the predicted 1.000 — overshooting crystal's 0.695
  and AFDB's 0.805.
- **C1c CONFIRMED.** `rand_comp` patch_free **17.478** > crystal 11.100 >
  `mpnn` 10.367.
- **C1d CONFIRMED.** Physics, not the patch metric, separates MPNN from the
  shuffles.

### Finding 1 — "fraction of the gap closed" is maximised by randomness

With baseline B0 = 3.967 and crystal = 11.100:

| arm | patch_free | "gap closed" | **|deviation from crystal|** |
|---|---|---|---|
| `ld1` | 7.667 | 51.9% | 3.433 |
| `mpnn` | 10.367 | 89.7% | **0.733** |
| `rand_class` | 10.367 | 89.7% | **0.733** |
| `rand_comp` | 17.478 | **189.4%** | 6.378 |

**A uniform shuffle "closes" 189% of the gap.** Any fraction-of-gap-closed
statistic is therefore maximised by destroying the sequence, and it cannot be
the headline number — not at 66.1%, not at 89.7%, not at any baseline choice.
The metric has an **optimum at the natural value, not a maximum**, so the
defensible summary is **|deviation from natural|**, under which MPNN (0.733)
ranks first and a random sequence ranks last *by overshooting*.

(Note for Agent 5: I get 89.7% where the commit message says 66.1%, which is a
baseline/reference choice rather than a disagreement about the measurement —
patch_free itself reproduces exactly. The point above is independent of which
baseline is used.)

### Finding 2 — the decisive paired contrast, and it rescues the headline

`rand_class` vs `mpnn` is as clean as a control gets: **identical backbone,
identical composition, identical per-position hydrophobic/polar pattern.** Only
the choice of *which* hydrophobic and *which* polar sits at each position
differs. Paired over the same 30 proteins:

| | difference (rand_class - mpnn) | 95% CI |
|---|---|---|
| clash/res | **+0.1219 (15.2x)** | [+0.0961, +0.1532] |
| SAP_max | **+0.3535** | [+0.2728, +0.4286] |
| buried unsat polars | +0.0197 | [+0.0100, +0.0295] |
| H-bonds/res | -0.0328 | [-0.0602, -0.0010] |

**Proteins failing the V2' clash gate: `mpnn` 1/30, `rand_class` 21/30,
`rand_comp` 21/30, `ld1` 0/30.**

So ProteinMPNN's contribution is **not** choosing where the hydrophobics go —
a within-class shuffle keeps that exactly and scores identically on the
headline metric. Its contribution is choosing **which residue** goes at each
position so that the side chains actually pack. That is a real, specific,
measurable mechanism, and nothing else in the comparison supplies it.

### What this does to the headline

**Survives, with its justification replaced.**

- **Weakened:** the diversity gain cannot be claimed from the identity-free
  patch metric alone. That metric is blind to a within-class shuffle (ties
  exactly) and actively rewards a uniform shuffle (17.5 vs nature's 11.1).
- **Strengthened:** MPNN is the only resequencing tested that reaches
  near-natural surface chemistry **and** passes every gate — and it is the only
  arm whose SAP_max (**0.465**) is *below the unredesigned parent's* (0.590),
  i.e. it reduces predicted aggregation propensity while raising the patch
  metric ~35%. Both shuffles move SAP the wrong way (0.818, 1.131).

**The claim must stay joint and must be stated as a joint claim**: MPNN
resequencing of high-noise LD1 backbones lands closest to natural surface
chemistry *while* keeping clashes at parent level, SAP below parent, and
designability at scTM 0.965. Any one of those numbers alone is gameable by a
shuffle.

### Refold request: NONE

Pre-registered policy was to request refolds for `rand_comp` only if it matched
MPNN on the patch metric. It does not match — it **overshoots** — and both
shuffles already fail the V2' physical gate at 21/30, so they are rejected
before designability is consulted. **Zero refolds spent on control 1**, and
none requested. The 20-refold pilot allocation is free for other use.

## 4. CONTROL 2 — does MPNN probability predict folding? **No, not usefully**

`scripts/a4_mpnnprob.py`, `results/a4_mpnnprob.parquet` (+ `_pos`). 120
proteins, zero refolds — MPNN conditional log p(s_i | rest of sequence,
backbone) at 4.6 s/protein on backbones Agent 2 had already refolded.

### P0a — confirmed in the uninformative form, REFUTED in the form that matters

| set | sequence | n | mean log-prob | scTM | Spearman rho | p |
|---|---|---|---|---|---|---|
| `B0_default` | LD1 | 30 | -1.044 | 0.932 | **-0.067** | 0.72 |
| `highnoise_global_1.0` | LD1 | 30 | -1.727 | 0.778 | +0.340 | 0.066 |
| `B4_mpnn` | MPNN | 30 | -0.725 | 0.964 | **-0.151** | 0.43 |
| `mpnn_highnoise` | MPNN | 30 | -0.759 | 0.958 | +0.226 | 0.23 |
| **POOLED** | both | 120 | -1.064 | 0.908 | **+0.523** | **8.5e-10** |
| POOLED, LD1 only | LD1 | 60 | -1.386 | 0.855 | +0.609 | 2.5e-07 |

I registered "rho > 0.3, positive, significant". The **pooled** number
(0.523, p = 8.5e-10) satisfies that and **is not the honest test.** Within
every single comparable set the correlation is **not significant, and in two of
the four it is negative.** The pooled correlation is entirely a *between-arm*
effect: arms with better sequences have both higher log-prob and higher scTM,
so aggregating across them manufactures a correlation that does not exist
inside any of them.

**So: MPNN probability does not predict folding among comparable proteins.**
Scored against my own registration, this is a **refutation** — I take the
within-arm rows as the result and the pooled row as an artifact of
aggregation, and I am recording it that way rather than quoting the 0.523.

This independently vindicates the coordinator's caution ("do not assume low
MPNN probability means poor folding") and supplies a **second, independent**
reason arm C was unsound, beyond Agent 5's refutation of its premise: even if
there had been something worth preserving, MPNN probability could not have
identified which positions to repair.

### P0b — CONFIRMED, and it explains why resequencing works here

| set | seq | nbr(all) | nbr(worst decile) | exposed frac (all) | exposed frac (worst) | rho(logp, nbr) | log-prob exposed | buried | gap |
|---|---|---|---|---|---|---|---|---|---|
| `B0_default` | LD1 | 16.48 | 15.81 | 0.577 | 0.613 | +0.350 | -1.205 | -0.824 | -0.380 |
| `highnoise` | LD1 | 16.55 | 16.29 | 0.577 | 0.626 | +0.299 | **-1.988** | -1.372 | **-0.616** |
| `B4_mpnn` | MPNN | 16.48 | 14.35 | 0.577 | 0.726 | +0.416 | -0.869 | -0.529 | -0.340 |
| `mpnn_highnoise` | MPNN | 16.55 | 14.57 | 0.577 | 0.721 | +0.375 | -0.902 | -0.563 | -0.339 |

The badly supported positions are **exposed**, in every arm: worst-decile
neighbour count below the protein mean, rho(log-prob, burial) **+0.30 to
+0.42**, and exposed positions score 0.34-0.62 log units below buried ones.

**This is the mechanism for the whole headline.** High-noise LD1 sequences are
globally the worst supported (-1.727 against B0's -1.044) **and** carry by far
the largest exposed-versus-buried penalty (**-0.616**). MPNN resequencing lifts
support to -0.759 and flattens that penalty to -0.339. So the residues LD1 gets
*most* wrong at high latent noise are precisely the **exposed** ones — the very
residues selective repair was designed to protect. That is why there was
nothing worth preserving, stated as a measured property of the sequences rather
than inferred from an outcome.

## 5. CONTROL 3 — is the patch gain PLACEMENT, or COUNT plus percolation?

Not requested; I ran it because control 1 made it unavoidable. If a uniform
shuffle reaches 17.5, the metric rewards *having more* exposed hydrophobics,
so the headline gain needs decomposing. `scripts/a4_percolation.py`,
`results/a4_percolation.parquet`.

A **conditional randomisation** holding fixed, per protein: the backbone, the
identity-free exposed set, and the **number** of exposed hydrophobics. Only
placement is randomised (400 draws each).

| parent | arm | exposed hyd | observed patch | count-matched null | null sd | z | percentile |
|---|---|---|---|---|---|---|---|
| high | LD1 | 21.90 | 7.667 | 6.256 | 2.143 | +0.61 | 65.0% |
| high | MPNN | 24.50 | **10.367** | **8.131** | 2.756 | +0.98 | 72.0% |
| B0 | LD1 | 10.77 | 3.967 | 2.923 | 0.999 | +1.08 | 70.4% |
| B0 | MPNN | 17.73 | 6.833 | 5.128 | 1.782 | +1.15 | 75.7% |

**The decomposition:**

| parent | observed MPNN gain | gain from COUNT alone, random placement | share explained by count |
|---|---|---|---|
| high-noise | +2.700 (7.667 -> 10.367) | **+1.875** | **69.5%** |
| B0 | +2.867 (3.967 -> 6.833) | **+2.204** | **76.9%** |

**About 70-77% of MPNN's identity-free patch gain is reproduced by simply
using more hydrophobic residues and scattering them at random.** MPNN raises
the exposed-hydrophobic count 21.90 -> 24.50 on high-noise parents and 10.77
-> 17.73 on B0 parents; single-linkage at 8 A then amplifies that into a
larger "patch" because adding nodes to a fixed surface merges components. The
rising fraction-in-largest-cluster across arms (34% LD1-high, 41% MPNN-high,
48% uniform shuffle) is the percolation signature.

Real sequences **do** cluster above their own count-matched null — MPNN-high
+2.236 (Wilcoxon p = 0.0037), LD1-high +1.411 (p = 0.029), MPNN-B0 +1.706
(p = 0.00095), LD1-B0 +1.043 (p = 0.0015) — so genuine placement structure
exists. But it is a 65th-76th-percentile effect and accounts for only **23-31%**
of the headline gain, and **LD1's own sequences cluster above null too**, at a
similar z. MPNN is not adding a qualitatively new kind of surface
organisation; it is adding hydrophobics and clustering them slightly better.

This is consistent with the protocol's established fact that "composition is
solved by both methods; placement by neither" — and it **quantifies** it:
placement contributes under a third of the patch-metric movement.

## 6. VERDICT — the headline metric should not be the headline

Three independent demonstrations, from three different directions, that
identity-free `largest_patch_free` cannot carry this project's claim:

1. **It is blind to a within-class shuffle.** `rand_class` scores
   bit-identically to MPNN (max difference 0.000e+00) while clashing **15.2x**
   more and failing V2' in 21/30 proteins against MPNN's 1/30.
2. **It is maximised by randomness.** A uniform composition-matched shuffle
   reaches 17.478 against nature's 11.100 — "189.4% of the gap closed".
   Fraction-of-gap-closed is therefore the wrong summary at any baseline;
   **|deviation from natural|** ranks the arms correctly (MPNN 0.733,
   LD1 3.433, shuffle 6.378).
3. **Most of its movement is composition, not placement.** 69.5-76.9% of
   MPNN's gain is reproduced by a count-matched random placement.

**What survives, and it is still a real result.** On high-noise backbones,
MPNN resequencing is the only intervention tested that is simultaneously
closest to natural surface chemistry (|dev| 0.733), lowest in predicted
aggregation (SAP_max **0.465**, *below* the unredesigned parent's 0.590),
clash-free at parent level (0.0086, 1/30 failing V2'), and designable
(scTM_indexed 0.965). Every one of those four numbers is individually gameable
by a shuffle; **the conjunction is not.** The claim must be stated as a
conjunction, and the mechanism is specific and measured: MPNN chooses *which*
residue packs at each position (control 1), and it repairs exactly the
**exposed** positions LD1 gets most wrong at high latent noise (control 2).

**Recommendation to Agent 7 (joint metric).** Controls 1 and 3 are exactly the
"synthetic counterexamples designed to fool each candidate metric" the protocol
asks for in section 6, except measured rather than synthetic. Any joint metric
should be required to rank `rand_comp` and `rand_class` **below** `mpnn`
despite their equal or higher patch_free. They are in
`results/a4_resequence.parquet` with full physics columns. A metric that
rewards "fraction of the gap to natural closed" will rank a random sequence
first.

---

## 7. TASK 1 — independent replication of the strict-set reversal

### DISCLOSURE, before any prediction: my independence here is PARTIAL

The coordinator asked me not to read Agent 5's or Agent 6's code first. **I
have already read `a5_b4.py`, and controls 1-3 above import
`nbr_counts`, `patches_from` and `virtual_cb` from it.** So those results are
*not* independent implementations and I have not claimed they were — they were
written to reproduce Agent 5's pipeline, and they did (patch_free 10.3667 vs
10.37).

For this task I am writing **every component fresh** in
`scripts/a4_strictset.py`: my own virtual-CB construction, my own neighbour
count, my own single-linkage clustering, my own alphabets, importing nothing
from any other agent's module. Two honest caveats on what "fresh" can mean:

- The virtual-CB formula is a **published constant** (trRosetta/AlphaFold), so
  having seen it in `a5_b4.py` cannot bias it; I take it from the definition.
- Single-linkage clustering and a neighbour-count cut have essentially one
  correct implementation each, so agreement there is weak evidence of
  independence. **The real independence is in the alphabets and the
  aggregation**, which I have *not* seen: I have read neither Agent 5's
  strict-set code nor Agent 6's analysis, and I do not know which six residues
  their strict set contains.

I will therefore test **several** candidate strict sets rather than guess
theirs, and report the whole family.

### Pre-registered predictions for Task 1

The claim under test: under a 9-residue hydrophobic set the combination arm
beats B4 by **+3.100**; under a strict 6-residue set it **loses by -0.167**.
MPNN puts **14.3% ALA** on high-noise backbones vs 9.5% on default and 7.8% in
crystals.

My own 9-set numbers, already measured: combination 10.367, B4 6.833,
difference **+3.534** (I use `mpnn_i=0`; Agent 5's +3.100 probably reflects
best-of-2 or both replicates, so these are consistent).

- **S1 — the gap will shrink sharply.** Removing ALA strips more patch members
  from the combination arm than from B4. Arithmetic from my own measurements:
  at 14.3% ALA in a 128-mer with 57.7% of positions exposed, ~10.6 exposed ALA
  leave the combination's 24.5 exposed hydrophobics (-> ~13.9); at 9.5%, ~7.0
  leave B4's 17.73 (-> ~10.7). Feeding those counts into the percolation curve
  I measured in control 3 (m=14 -> ~3.5, m=11 -> ~2.8) predicts a gap of
  **about +0.5**, down from +3.5.
- **S2 — I explicitly decline to predict the SIGN, and that is the point.** The
  predicted magnitude (~0.5) is far below the between-protein sd of the patch
  metric (**~2.1**, measured in control 3). At n=30 the sign is therefore not
  predictable, and **-0.167 is exactly the kind of number this metric produces
  by noise.** My registered claim is the interval, not the direction:
  **|difference| < 1.0 under the strict set, with a 95% CI containing 0.**
- **S3 — the methodological consequence, registered now so it is not
  hindsight.** If S1 and S2 hold, then the retraction is **justified**, but
  *not* because the strict set reverses the result — rather because the
  headline's sign is **alphabet-dependent at a magnitude smaller than its own
  noise.** Under that reading neither +3.100 nor -0.167 should be quoted as a
  direction, and the honest statement is that the metric cannot resolve the
  comparison at this n. A reversal that is itself inside the noise is not
  evidence *for* the opposite conclusion; it is evidence that the instrument
  is too blunt.
- **S4 — the weighted metric will be better behaved.** A hydrophobicity-
  weighted patch should be more stable across reasonable scale choices than
  either binary alphabet, because the binary sets have a **cliff** at the
  ALA boundary (ALA in or out changes ~10 members per protein) whereas a
  weighted metric gives ALA a small weight and no cliff exists. Registered
  prediction: across weighting scales the combination-vs-B4 difference will
  keep a **consistent sign**, where across binary alphabets it does not.
  Agent 6's complication — **crystals carry 22.8% ALA in their own largest
  patch** — is an argument against excluding ALA outright and *for* weighting,
  which is the position I am registering.

### 7.1 RESULT — the reversal reproduces, but it is a VANISHING, not a reversal

`scripts/a4_strictset.py`, `results/a4_strictset.parquet`. Nothing imported
from `a5_*`/`a6_*`.

**My from-scratch burial agrees with the frozen calibration exactly:**
exposed_frac **0.5768** on both parent sets, nbr_mean 16.478 (B0) / 16.549
(high) against Agent 5's 16.477 / 16.549. So the two implementations agree on
the identity-free half of the metric to three decimals.

**Composition reproduces the claim:** MPNN puts **15.05% ALA** on high-noise
parents vs **9.51%** on default (claim: 14.3% vs 9.5%; crystals 7.8%). LD1's
own sequences: 9.01% high, 4.97% B0.

| alphabet | size | combination | B4 | difference | 95% CI | sd | verdict |
|---|---|---|---|---|---|---|---|
| `S9_project` AVLIMFWPC | 9 | 10.367 | 6.833 | **+3.533** | [+1.066, +6.233] | 5.13 | combo wins |
| `S8_noCYS` | 8 | 10.367 | 6.833 | +3.533 | [+1.066, +6.233] | 5.13 | combo wins |
| `S8_noPRO` | 8 | 7.900 | 5.767 | +2.133 | [+0.333, +3.900] | 3.56 | combo wins |
| `S8_AVLIMFWY` | 8 | 8.233 | 6.267 | +1.967 | [+0.200, +3.733] | 3.57 | combo wins |
| `S6_AVLIMF` | 6 | 7.833 | 5.767 | +2.067 | [+0.267, +3.867] | 3.57 | combo wins |
| **`S8_noALA`** | 8 | 4.833 | 4.967 | **-0.133** | [-1.400, +1.133] | 2.49 | **zero in CI** |
| `S6_VLIMFW` | 6 | 3.833 | 4.200 | -0.367 | [-1.433, +0.667] | 2.06 | **zero in CI** |
| `S5_VLIMF` | 5 | 3.800 | 4.200 | -0.400 | [-1.467, +0.633] | 2.04 | **zero in CI** |
| `S7_VLIMFWY` | 7 | 4.167 | 4.567 | -0.400 | [-1.567, +0.733] | 2.29 | **zero in CI** |

**It reproduces.** `S8_noALA` gives **-0.133** against the reported **-0.167**
— a match within noise, from an independent implementation.

**And it is entirely ALA.** Dropping CYS alone: no change. Dropping PRO alone:
still +2.133. Dropping **ALA alone**: +3.533 -> -0.133, the whole effect.
Every strict set that excludes ALA sits in [-0.40, -0.13]; every set that
includes it wins. The alphabet question *is* the ALA question.

**My predictions:**
- **S1 CONFIRMED.** Predicted the gap shrinks to "about +0.5" from the ALA
  arithmetic and the control-3 percolation curve; measured -0.13 to -0.40.
  Magnitude right, landed just the other side of zero.
- **S2 CONFIRMED, and it is the substantive point.** I declined to predict the
  sign because the predicted magnitude was far below the metric's own sd. Every
  strict-set |difference| is **< 0.41** against an sd of **2.0-2.5**, and
  **every strict-set CI contains zero.** So this is **not a reversal — it is a
  vanishing.** Under the 9-set the effect is real (CI excludes zero); under
  strict sets there is **no detectable difference in either direction**.
- **S3 CONFIRMED.** The retraction stands, but **-0.167 must not be quoted as
  a direction**, and neither must my -0.133. A number inside its own noise is
  not evidence for the opposite conclusion; it is evidence the instrument
  cannot resolve the comparison at n=30.
- **S4 REFUTED.** I predicted weighted selection would be sign-consistent where
  binary alphabets are not. **Both are inconsistent**: binary signs
  [+,-,+,-,-,+,-,+,+], weighted signs [+,+,+,+,+,-,+,-,-]. Weighting does not
  remove the instability, it **moves it from the alphabet to the threshold** —
  at threshold 1.0 every scale excludes ALA anyway and reproduces the no-ALA
  case. The sensitivity is irreducible: every scheme must place ALA somewhere.

### 7.2 The better mechanism — the combination's patches are ALA-PADDED

`scripts/a4_alapad.py`. Composition of the largest patch itself, which is what
Agent 6's 22.8%-ALA complication actually bears on:

| parent | arm | patch size | **%ALA in patch** | %PRO/GLY | KD mass | **KD per residue** | Eisenberg/res |
|---|---|---|---|---|---|---|---|
| crystals (Agent 6) | — | 11.10 | **22.8** | — | — | — | — |
| high | LD1 | 7.67 | 19.8 | 7.6 | 21.58 | 2.82 | 0.907 |
| **high** | **MPNN (combination)** | **10.37** | **35.7** | 14.5 | 21.68 | **2.23** | 0.786 |
| B0 | LD1 | 3.97 | 1.2 | 10.9 | 12.48 | 2.95 | 0.969 |
| **B0** | **MPNN (B4)** | **6.83** | **20.7** | 8.8 | 18.31 | **2.90** | 0.937 |

**The combination's patch is 35.7% ALA against crystals' 22.8% and B4's 20.7%
— and it is the least hydrophobic per residue of any arm (KD 2.23 vs 2.82-2.95).
It builds bigger patches out of smaller residues.**

Combination minus B4, bootstrapped:

| quantity | difference | 95% CI | |
|---|---|---|---|
| patch **size** (count) | +3.533 | [+0.999, +6.167] | **excludes 0** |
| **Kyte-Doolittle mass** | +3.367 | [-1.890, +8.653] | **includes 0** |
| Eisenberg mass | +1.701 | [+0.010, +3.476] | excludes 0, *barely* |
| %ALA in patch | +0.151 | [+0.003, +0.289] | excludes 0 |

**This is the cleanest justification for the retraction, and it is neither of
the two numbers on offer.** Not "+3.100 under the 9-set" and not "-0.167 under
a strict 6-set. Rather: the combination's patch-count advantage is substantially
ALA padding, and on a hydrophobicity-weighted mass — which handles ALA
correctly instead of excluding it — the advantage is **not significant** (KD)
or **marginal** (Eisenberg, lower bound 0.010).

This also resolves Agent 6's complication properly. **Excluding ALA is wrong**
(crystals carry 22.8% of it in their own patches) **and counting it as a full
member is also wrong** (the combination carries 35.7%). Weighting is the right
treatment in principle — and when applied, the effect dissolves rather than
flipping sign. So S4 is refuted as I stated it, while the underlying intuition
survives in a different form: weighting does not stabilise the *sign*, but it
does show the advantage was never robust.

### 7.3 What I would tell the coordinator

1. **The retraction is correct.** Verified independently, from scratch.
2. **But its stated reason is wrong.** The strict set does not show the
   combination losing; it shows **nothing**, with every CI spanning zero.
   Quoting -0.167 as a loss repeats in the opposite direction the same error
   that inflated the original claim.
3. **The defensible reason is ALA padding**: patches 35.7% ALA vs 22.8% natural,
   lowest per-residue hydrophobicity of any arm, and no significant advantage
   on Kyte-Doolittle-weighted mass.
4. **Do not expect a weighted patch metric to rescue this** (for Agent 7): I
   tested three published scales at three thresholds and the sign is not
   stable. Weighting moves the arbitrary choice rather than removing it. What
   weighting *does* give is an honest null instead of a spurious direction.

---

## 8. Selective repair — a pre-registered method abandoned on evidence

Recorded as a negative result, as the coordinator asked, with the mechanism.

**What was proposed.** Full redesign was thought to destroy the unusual
chemical environments responsible for a high-noise sample's diversity.
Selective repair would identify positions poorly supported by the backbone via
MPNN's conditional probabilities, redesign only those, and protect the
surface-hydrophobic patches. Budgets 5/10/20/40%, matched random-position
controls, iterative rounds.

**Pre-registered** in commits `f882004` (predictions P0-P4, with the frozen
configuration) and `5426998`. Spend on it: the feasibility work and controls
below. **Refolds consumed: zero.**

**Why it was abandoned — two independent reasons, both measured.**

1. **There was nothing to protect** (Agent 5, commits `c5a73fe`, `2f54e4c`).
   Full MPNN redesign on high-noise parents *improves* the chemistry rather
   than destroying it. The premise was not merely unsupported, it was
   backwards. My registered **P3c** ("C will not dominate A") was right, but
   for a weaker reason than the truth: I expected repair to fight itself, not
   that there was nothing worth repairing toward.
2. **Even with something to protect, the selector could not have found it**
   (my control 2, section 4). Per-position MPNN log-probability **does not
   predict scTM** among comparable proteins: rho **-0.067** on B0, **-0.151**
   on B4, +0.340 and +0.226 on the high-noise arms, **none significant**. The
   only positive signal is a pooled between-arm artifact. Arm C's position
   selector was therefore uninformative about folding, independently of
   whether its premise held.

**The mechanism, stated as a measured property.** On high-noise backbones
LD1's own sequence is the **weak component**, not the asset. It is the worst
supported of any arm (mean conditional log-prob **-1.727** vs B0's -1.044) and
carries the largest exposed-versus-buried support penalty (**-0.616**, vs
-0.34 after redesign). The residues LD1 gets *most* wrong at high latent noise
are precisely the **exposed** ones — the residues selective repair was designed
to preserve. Protecting them would, on this evidence, have made the structures
worse.

**What the registration bought.** P0b was registered as "the central tension
of this method" before any of it ran, and it is the finding that explains the
abandonment. The prediction was that the positions MPNN dislikes and the
positions carrying the diversity are the same positions. That was **confirmed**
— and once Agent 5 showed the diversity was not worth preserving, the same fact
became the reason the method had no target rather than the reason it would be
difficult.

---

## 9. PRE-REGISTERED PREDICTIONS — negative ALA bias, and MPNN temperature

Registered before either experiment ran. Both use the existing 30-backbone
banks: no generation. **One sequence per backbone** (`num_seq_per_target 1`),
so rows are independent and single-draw is the estimator.

Implementation note on scale: MPNN applies `bias_AAs/temperature` inside the
softmax, so at T=0.1 a nominal bias of -1.0 is **-10 logits** — near-total
suppression. The documented example in MPNN's own help is `{A: -1.1}`. I
therefore run **two strengths, -0.5 and -1.0**, so the conclusion does not
hinge on one arbitrary setting.

### Experiment 1 — negative alanine bias on high-noise backbones

- **E1a** ALA drops from **15.05%** to **below crystal's 7.8%** (a bias at this
  effective strength overshoots rather than lands on nature).
- **E1b** `largest_patch_free` **falls substantially**, into **[4.5, 7.5]** —
  at or below the unredesigned parent's **7.667**, and far below the
  combination's **10.367**. Mechanism: MPNN used ALA to *hedge* at exposed
  positions on ambiguous high-noise backbones. Forbid it and MPNN must commit;
  at an exposed position the committed choice is **polar**, not a large
  hydrophobic, because exposed backbone geometry does not support burying a big
  side chain. So the padding is removed and nothing replaces it inside the
  hydrophobic alphabet.
- **E1c** the **KD-weighted mass will not improve** over the unbiased run. It
  already showed no significant gain (+3.367 [-1.890, +8.653]), and the
  residues the bias removes are precisely the **low-weight** ones. Predicted
  pattern: **count falls, mass roughly flat.**
- **E1d — the headline prediction: the retraction is FINAL.** I predict the
  patch gain does **not** survive a bias that removes the ALA padding.
  Registered as a prediction of failure; if the gain survives I am wrong and
  the result is rehabilitated on better footing, which I would report as such.
- **E1e** designability falls modestly, scTM **0.93-0.96** against 0.965,
  since MPNN is constrained away from its preferred residue.

### Experiment 2 — MPNN sampling temperature on B0 (default) backbones

**Flagged honestly: E2a and E2b are near-deductive from my own control 1, not
free predictions.** Control 1 showed a uniform permutation of MPNN's
composition gives patch_free **17.478**. Raising MPNN's temperature drives its
output toward its marginal and away from the backbone-optimal choice, i.e.
toward that shuffle. So:

- **E2a (near-deductive)** `largest_patch_free` rises **monotonically** with
  MPNN temperature on B0 backbones, from 6.833 at T=0.1.
- **E2b (near-deductive)** by **T = 0.3-0.5** it **reaches or exceeds the
  combination's 10.367** on *default-noise* backbones.
- **E2c — the substantive prediction.** ALA fraction **also rises** with
  temperature, so high-temperature B0 sequences will show **the same ALA
  padding** as the combination. If so, **both knobs are the same knob**: add
  entropy, lose designability, gain apparent surface diversity through a metric
  that rewards scattering small hydrophobics. That is a mechanistic unification,
  not a coincidence.
- **E2d** scTM falls monotonically with temperature.
- **E2e — the brief's question, answered.** I predict **the latent-noise knob
  is unnecessary.** B0 backbones start at scTM 0.932 against high-noise 0.778,
  so the MPNN-temperature frontier on B0 should **match or dominate** the
  latent-noise frontier at equal chemistry. Registered against this project's
  own proposed novelty, as P4 was.

### What would falsify the unification

If patch_free rises with MPNN temperature while **ALA fraction stays flat**,
then temperature and latent noise act by different mechanisms and E2c is wrong.
If patch_free on B0 **saturates below 10.367** at every temperature that keeps
scTM above 0.8, the latent-noise knob buys something real and E2e is wrong.

---

## 10. Independent confirmation of the HYD6 interaction that revived the method

Zero new compute: this falls out of the task-1 data (`a4_strictset.parquet`),
which uses my own from-scratch burial and clustering. **Paired on identical
backbones**, MPNN minus LD1, n=30 each, 20k-sample bootstrap:

| parent | metric | LD1 | MPNN | difference | 95% CI | p |
|---|---|---|---|---|---|---|
| **default** | **HYD6** (VLIMFW) | 3.333 | 4.200 | **+0.867** | [+0.367, +1.433] | **0.0005** |
| **high-noise** | **HYD6** (VLIMFW) | 4.967 | 3.833 | **-1.133** | [-1.967, -0.333] | **0.0064** |
| default | HYD9 (AVLIMFWPC) | 3.967 | 6.833 | +2.867 | [+1.633, +4.300] | <0.0001 |
| high-noise | HYD9 (AVLIMFWPC) | 7.667 | 10.367 | +2.700 | [+0.367, +5.400] | 0.0233 |

Agent 6 reports default **+0.700** [+0.250, +1.217] p=0.0047 and high-noise
**-1.100** [-1.767, -0.450] p=0.0048. **My independent implementation
reproduces both signs, both significances, and both magnitudes to within
0.17.** The CIs are non-overlapping in mine as in theirs. The interaction is
real.

**And the two rows together are the ALA-padding result in one line.** On
high-noise parents MPNN simultaneously **gains +2.700 HYD9** and **loses -1.133
HYD6** on the *same* backbones with the *same* sequences. The only residues in
HYD9 but not HYD6 are A, P, C — and C is 0.39%. So the entire HYD9 gain is
alanine and proline arriving while **genuine hydrophobic patch is leaving**.
That is a cleaner statement of section 7.2's finding than the mass-weighted
version, and it is why HYD6 is the right verification target for the revived
method and HYD9 is not.

It also closes the loop with my control 2: the residues LD1 gets most wrong at
high latent noise are the **exposed** ones (log-prob penalty -0.616, vs -0.34
after redesign), so redesign must touch them — and Agent 6's -1.133 is the
price of touching them. Two independent measurements, from opposite directions,
of the same fact.

**Correction to my own section 1.** I wrote there that "on high-noise
backbones LD1's own sequence is the weak component, not the thing worth
preserving." That is now **half wrong, and the half that is wrong matters**:
LD1's sequence is indeed the weak component *globally* (worse log-prob, worse
physics, worse designability), but on high-noise parents it holds **more
genuine HYD6 patch than MPNN's replacement does** (4.967 vs 3.833). So there
*is* something to preserve, it is specifically the exposed HYD6 residues, and
my abandonment of selective repair in commit `492d2bc` was premature. The
reason I missed it is recorded plainly: I evaluated the premise with the HYD9
alphabet, which the alanine padding makes blind to exactly this effect.

---

## 12. The natural HYD6 reference — computed, because it did not exist

`scripts/a4_hyd6ref.py`, `results/a4_hyd6ref.parquet`. 60 crystals, own
implementation. Every published reference so far is for **HYD9** (crystal
11.100), which the alanine padding makes uninformative about HYD6. The revived
premise needs to know whether LD1's 4.967 is **good**, not merely higher than
MPNN's 3.833.

**HYD6 patch does not depend on chain length** (slope -0.0088 patch/residue,
Spearman rho -0.058, **p = 0.66**), so length matching is unnecessary and the
full n=60 set is the right reference:

| reference set | n | mean L | **HYD6 mean** | 95% CI | **median** |
|---|---|---|---|---|---|
| all crystals | 60 | 205 | **5.850** | [4.667, 7.217] | **4.0** |
| L in [100,160] | 13 | 138 | 5.000 | [3.615, 6.538] | 4.0 |
| L in [100,200] | 21 | 152 | 4.952 | [3.810, 6.143] | 4.0 |

Our arms: LD1/high **4.967**, MPNN/high **3.833**, MPNN/B0 **4.200**,
LD1/B0 **3.333**.

### The reference does establish a direction — and it is NOT the one HYD9 told us

Against the full-set mean (5.850), **LD1 at high latent noise is the only arm
inside the natural CI**; both MPNN arms fall below [4.667, 7.217]. Under
|deviation from natural|, the summary my control 1 established as the correct
one, the ranking **inverts** relative to the HYD9 story:

| arm | HYD6 | |dev from 5.850| |
|---|---|---|
| **LD1 / high-noise** | 4.967 | **0.883** |
| MPNN / B0 (B4) | 4.200 | 1.650 |
| MPNN / high-noise | 3.833 | 2.017 |
| LD1 / B0 | 3.333 | 2.517 |

**On the alanine-free metric, the latent-noise knob with no redesign at all is
the closest arm to natural surface chemistry, and every redesign moves away
from it.** That is the exact opposite of the HYD9 conclusion, and it is the
strongest result for the noise knob anywhere in this project. It also finally
states the real trade in a metric that is not gameable: **high-noise LD1 has
near-natural surface chemistry and broken foldability** (scTM 0.778, 53%
confident), and MPNN buys the foldability by spending the chemistry.

### But I must flag how weak this reference is, in three ways

1. **It is strongly right-skewed**: every length window has **median 4.0**
   against a mean of 5.0-6.8. Under the **median**, MPNN/B0 (4.200) is the
   closest arm and LD1/high is second. **Which arm looks best depends on
   whether you use the mean or the median.** I am reporting both rather than
   choosing the one that favours a conclusion.
2. **The CI is wide enough to contain almost everything.** On the length-matched
   set [3.615, 6.538], **all three** of LD1/high, MPNN/high and MPNN/B0 fall
   inside. The full set excludes the MPNN arms, but only just.
3. **n is small for a reference** (60 crystals, 13 length-matched) and the
   burial cut of 17 was calibrated at L=128 while crystals average L=205
   (crystal exposed_frac 0.591 vs our 0.577 — close, so the cut transfers, but
   it was not calibrated for them).

**Honest summary: the natural HYD6 reference is too imprecise to rank our arms
confidently, but it is precise enough to say that LD1-at-high-noise is not
anomalous and that MPNN's -1.133 moves away from the natural mean.** Whether
"more HYD6" is better is therefore **established in direction and not in
magnitude**. That is the input the revived premise needed and did not have.

## 13. PRE-REGISTERED PREDICTIONS — the revived selective-repair arm

Protect the **exposed HYD6** residues on high-noise backbones, redesign
everything else with full MPNN, one sequence per backbone, same 30
(seed, index) parents. Matched control: **random-position protection at
exactly matched counts**. Protected set size, measured: **14.90 of 128
residues = 11.6%** (range 5-23).

### R1 — HYD6 retention is a TAUTOLOGY, deductively, and cannot be the target

The protected set *is* `LD1_HYD6 AND exposed`. Burial is identity-free and the
backbone is fixed, so `exposed` is unchanged by redesign. Fixing those
positions keeps their residues, so the post-redesign selected set is a
**superset** of the protected set, and the largest single-linkage cluster of a
superset is **>= that of the subset**. Therefore:

> **HYD6 patch >= 4.967 with probability 1, and HYD6 retention is 100% by
> construction.**

This is the same structure as my C1a deduction. **So "verification target:
HYD6 retention" cannot be evidence of merit** — it is a *correctness check*
(anything below 4.967 is a bug, most likely MPNN silently ignoring the fixed
positions, which is exactly what the coordinator asked me to verify). I am
registering this before running so that a guaranteed result is not later
reported as a finding. **The real question is what the protection COSTS.**

### R2 — the cost, and it should be large

The protected positions are the **worst-supported positions in the protein**:
my control 2 measured exposed positions at a -0.616 log-prob penalty on
high-noise parents, the largest of any arm. Protection forces MPNN to accept
exactly those. Predictions:

- **R2a** scTM falls from full redesign's **0.965** to **0.88-0.94** — above
  the unredesigned parent's 0.778 but clearly below full redesign.
- **R2b** clashes rise above full redesign's 0.0086/residue but stay under the
  V2' limit of 0.10, landing in **[0.01, 0.05]**.
- **R2c** usable yield (U1-U5) falls below full redesign's 20/30.

### R3 — the matched random control, and the direction is the informative part

- **R3** HYD6 protection costs **MORE** scTM than protecting the same number
  of random positions, because the HYD6-exposed set is specifically the set
  MPNN most wants to change. Registered as a strict inequality. If random
  protection costs the *same*, then the cost is "mutating fewer residues" and
  the choice of positions is doing nothing — which would make the method
  pointless even though its HYD6 number is guaranteed.

### R4 — does it buy anything PHYSICAL? My honest expectation: NO

The coordinator asked which way I lean. I lean negative, for four reasons, and
I am registering the specific one that would change my mind.

- **R4a** The headroom is **small**: the ceiling on protection's HYD6 gain over
  full redesign is **+1.133** patch units (4.967 vs 3.833), and the natural
  reference's own CI is **[4.667, 7.217]** — wider than the effect.
- **R4b** My control 3 showed **70-77%** of patch-metric movement is
  composition rather than placement, and protection works by *reimporting LD1's
  composition* at 11.6% of positions. So I expect HYD6 to move (guaranteed) and
  **nothing physical to move with it**.
- **R4c** Experiment 1 is direct evidence for this: the alanine bias changed
  HYD9 by -4.000 and moved HYD6 by **-0.133 (CI spanning zero)**. HYD6 is
  *stiff* — it barely responds to a large intervention. Protection pins it by
  force rather than improving the sequence's tendency to produce it.
- **R4d** Under the **median** natural reference (4.0), preserving LD1's 4.967
  moves **away** from nature, not toward it. So even the sign of the benefit is
  reference-dependent.

**What would change my mind:** HYD6 patch rising above 4.967 (i.e. MPNN
*adding* HYD6 at unprotected positions on top of the guaranteed floor) while
scTM stays above 0.95 and clash stays at full-redesign level. That would mean
protection changed MPNN's behaviour elsewhere rather than merely freezing 12%
of the sequence, and it is a result I would not be able to explain away.

---

## 14. EXPERIMENT 2 — MPNN temperature does NOT substitute for the noise knob

`scripts/a4_biastemp.py --exp 2`, `results/a4_biastemp_e2.parquet`. n=30 B0
backbones per temperature, one MPNN draw each.

| arm | %ALA | hyd_frac | **HYD9 patch** | **HYD6 patch** | KD/res |
|---|---|---|---|---|---|
| B0, T=0.1 | 8.98 | 0.438 | 6.033 | 3.967 | 2.90 |
| B0, T=0.2 | 9.66 | 0.442 | 7.300 | 3.900 | 2.53 |
| B0, T=0.3 | 9.79 | 0.449 | 6.333 | 3.933 | 2.62 |
| B0, T=0.5 | 9.43 | 0.442 | 6.733 | 4.100 | 2.63 |
| **high-noise, T=0.1** | **13.31** | **0.481** | **8.867** | 3.900 | 2.46 |

**Nothing moves with temperature.** Spearman rho against T: HYD9 **+0.026
(p=0.78)**, HYD6 +0.034 (p=0.71), %ALA +0.088 (p=0.34), hyd_frac +0.106
(p=0.25). Every contrast against T=0.1 **includes zero**.

**The parent backbone does move it.** high-noise vs B0 at matched T=0.1:
HYD9 **+2.833 [+1.000, +4.800] excludes zero**, %ALA **+0.043 [+0.005,
+0.082] excludes zero**.

### This is a genuine null, not a too-narrow sweep — I checked

The obvious objection is that T=0.1-0.5 barely changes the sequence. It does:

| arm | identity to the T=0.1 draw | composition entropy |
|---|---|---|
| B0, T=0.1 | 1.000 | 2.536 nats |
| B0, T=0.2 | 0.696 | 2.578 |
| B0, T=0.3 | 0.665 | 2.616 |
| B0, T=0.5 | **0.573** | **2.693** |

**43% of residues changed and the composition entropy rose, yet the surface
chemistry did not budge.** The null is about temperature, not about the sweep.

### All four of my registered predictions are REFUTED, and I had the evidence to know better

**E2a, E2b, E2c and E2e are wrong.** No monotone rise; never approaches
10.367; ALA does not rise with temperature; and **the latent-noise knob is
NOT unnecessary** — it does something MPNN temperature cannot reproduce.

**Where my reasoning failed, and it is instructive.** I called E2a/E2b
"near-deductive" from control 1: a uniform permutation of MPNN's composition
gives patch_free 17.478, so raising temperature should walk the metric toward
it. **I chose the wrong limit.** Control 1 had *two* shuffles, and the right
analogue of temperature is the other one:

- `rand_comp` (uniform permutation) destroys the coupling between residue
  identity and burial -> patch_free 17.478.
- `rand_class` (permutation **within** hydrophobic/polar class) preserves that
  coupling -> patch metrics **bit-identical to MPNN**.

**MPNN temperature behaves like `rand_class`, not like `rand_comp`.** At every
temperature MPNN still samples from a *backbone-conditioned* distribution, so
the hydrophobic/polar pattern keeps tracking burial; temperature only perturbs
*which* residue fills a slot whose class the backbone already decided. That is
precisely why `hyd_frac` is pinned at 0.438-0.449 across the sweep. **Control 1
therefore predicted this null and I drew the opposite conclusion from my own
data.** Labelling the prediction "near-deductive" made it worse, not better: I
attached extra confidence to the step that was wrong.

### The brief's question, answered — against my prediction

> *"whether high-noise generation contributes anything that could not be
> obtained by constrained redesign of low-noise backbones"*

**It does.** Changing La-Proteina's latent noise moves surface chemistry
(+2.833 HYD9, +0.043 ALA fraction, both excluding zero) in a way that changing
MPNN's own temperature across a 5x range does not, despite the latter changing
43% of the sequence. The two knobs are **not** the same knob — my registered
E2c unification claim is false. They act on different things: latent noise
changes **where the backbone puts burial**, temperature changes **which residue
fills a slot**.

Together with section 12, the noise knob comes out of tonight **better** than I
predicted at every turn: it is the only arm inside the natural HYD6 CI, and it
is not substitutable by MPNN temperature. Its cost remains foldability
(scTM 0.778, 53% confident), which is the trade the project should report.

---

## 15. SELECTIVE REPAIR RESULT — it clears the corrected target, and my own lean was wrong

`scripts/a4_repair.py`, `results/a4_repair.parquet`. n=30 high-noise parents,
one MPNN draw per backbone, three random-control replicates averaged per
protein, FASPR-packed with the sequence assertion.

### VERIFICATION — the check the brief asked for and this project had never done

> **3129 protected positions checked residue-by-residue. 0 violations. PASS.**

ProteinMPNN honours `--fixed_positions_jsonl` exactly. This is an assertion in
the code, not a flag read back from MPNN.

| arm | n protected | ident to parent | **HYD6** | HYD9 | %ALA | hyd_frac | clash | H-bonds | SAP_max |
|---|---|---|---|---|---|---|---|---|---|
| `rep_full` (unprotected MPNN) | 0 | 0.379 | 4.133 | 9.133 | 14.32 | 0.488 | 0.0094 | 0.3188 | 0.446 |
| **`rep_hyd6`** (the method) | 14.9 | 0.474 | **5.700** | 9.200 | **9.87** | 0.496 | **0.0078** | 0.3029 | **0.621** |
| `rep_rexp` (matched count + exposure) | 14.9 | 0.470 | 4.056 | 8.222 | 12.02 | 0.471 | 0.0075 | 0.3246 | 0.454 |
| `rep_rand` (matched count only) | 14.9 | 0.462 | 3.867 | 8.589 | 12.68 | 0.470 | 0.0108 | 0.3305 | 0.417 |

Parent (LD1 high-noise) HYD6 **4.967**. Natural HYD6 **5.850 [4.667, 7.217]**,
median 4.0.

### It clears the corrected target, and NOT by the tautology

The deduction guaranteed HYD6 **>= 4.967**. Measured: **5.700**, i.e. **+0.733
above the guaranteed floor** — MPNN *added* HYD6 at unprotected positions on
top of the protected set. And the corrected target's physics condition is met
with room to spare: clash **0.0078 vs 0.0094**, difference **-0.0016
[-0.0025, -0.0006]**, i.e. clashes are **better** than unprotected redesign,
not merely equal.

**This is exactly what I registered as what would change my mind.** My R4 lean
was **negative** — "I expect HYD6 to move (guaranteed) and nothing physical to
move with it." That was **wrong**. HYD6 moved more than the guarantee, and
physics moved with it in the favourable direction.

### R3 answered decisively: it matters enormously WHICH positions

| contrast | HYD6 | 95% CI |
|---|---|---|
| `rep_hyd6` - `rep_rexp` (count **and** exposure matched) | **+1.644** | [+1.427, +1.857] |
| `rep_hyd6` - `rep_rand` (count matched) | **+1.833** | [+1.625, +2.041] |
| `rep_rexp` - `rep_full` | -0.078 | [-0.266, +0.107] **includes 0** |

**Protecting 15 random exposed positions buys nothing at all** (indistinguishable
from no protection). Protecting the HYD6 positions buys +1.64. So the effect is
entirely about *which* positions and not about mutating fewer residues — the
control the brief required, and it comes out clean.

**My R3 direction is refuted on the physics proxy.** I predicted HYD6
protection would cost *more* than random protection. On clash it costs
**less**: `rep_hyd6` - `rep_rand` = **-0.0030 [-0.0040, -0.0019]**. The scTM
half is unmeasured and is where my prediction could still hold.

### An unregistered side effect: it also fixes the alanine padding

%ALA falls **14.32 -> 9.87** (crystal 7.8), because the protected positions are
occupied by V/L/I/M/F/W instead of MPNN's alanine, while `hyd_frac` is
essentially unchanged (0.488 -> 0.496). **HYD9 does not move at all (9.133 ->
9.200)** — so the HYD9 metric is blind to the entire improvement, which is a
fourth independent demonstration that HYD9 is the wrong statistic.

### The real cost: aggregation propensity

SAP_max rises **0.446 -> 0.621**, difference **+0.1748 [+0.1491, +0.2001]**,
and **neither random control does this** (rand -0.028, rexp +0.008). So this is
specific to protecting the HYD6 residues, as it must be — restoring the
parent's surface hydrophobics restores the parent's aggregation propensity
(LD1/high is 0.590). It remains **inside** the natural range [0.143, 1.433].
H-bonds fall slightly, -0.0159 [-0.0221, -0.0095].

### Where it sits, and the caveat I registered in advance

Against the natural **mean** (5.850), `rep_hyd6` is **the closest arm to
natural HYD6 in the entire project**:

| arm | HYD6 | |dev from 5.850| |
|---|---|---|
| **`rep_hyd6`** | 5.700 | **0.150** |
| LD1/high (parent) | 4.967 | 0.883 |
| B4 (MPNN/B0) | 4.200 | 1.650 |
| `rep_full` (MPNN/high) | 4.133 | 1.717 |

**But under the median reference (4.0) the ranking inverts completely** and
`rep_hyd6` becomes the **worst** arm by overshooting:

| arm | HYD6 | |dev from 4.0| |
|---|---|---|
| `rep_full` | 4.133 | **0.133** |
| B4 | 4.200 | 0.200 |
| LD1/high | 4.967 | 0.967 |
| `rep_hyd6` | 5.700 | **1.700** |

I flagged this skew in section 12 before running the arm, and it is now
load-bearing rather than hypothetical. **The merit of this result depends on
whether the natural HYD6 anchor is its mean or its median**, and n=60 crystals
with median 4.0 against mean 5.850 cannot settle that. Per amendment 37a the
target is a specific suppressed level rather than a maximum, so **the anchor is
the whole question** and I am not claiming the win.

### What is needed to close it

**scTM.** Everything above is chemistry and packing; the claim "protect the
real hydrophobics and repair the rest" stands or falls on whether foldability
survives. Sequences for `rep_hyd6`, `rep_rexp`, `rep_rand` and `rep_full` are
in `results/a4_seqs.parquet` (210 rows total with the bias arms), schema
matching `a2_mpnn_seqs.parquet`, paired 1:1 with `highnoise_global_1.0`.
**Priority for the 10 budgeted refolds: `rep_hyd6` vs `rep_full`, seed 0**,
which is the only contrast that can close this. My expectation, stated as
expectation: scTM between 0.90 and 0.95, below `rep_full`'s 0.965 — and if it
holds above 0.95 the method clears the corrected target in full.

---

## 16. The sulfur test, and the anchored alphabet-free picture — which corrects section 15

`scripts/a4_sulfur.py`, `scripts/a4_crystal_area.py`. n=30 per arm,
FASPR-packed, per-atom Shrake-Rupley.

### 16a. Sulfur: atom-level invariance is ROBUST, not merely observed

Four conventions on the remaining atom-level choices — sulfur (CYS SG, MET SD)
and backbone inclusion:

| contrast | C | C+S | C_sc | C+S_sc | signs |
|---|---|---|---|---|---|
| combination - B4 | +159.2 **excl 0** | +164.5 **excl 0** | +82.9 incl 0 | +88.2 incl 0 | **STABLE** |
| **`rep_hyd6` - `rep_full`** | +214.8 **excl 0** | +239.6 **excl 0** | +246.3 **excl 0** | +271.1 **excl 0** | **STABLE** |
| parent - combination | +39.4 | +76.3 | +80.8 | +117.7 | **STABLE** |
| high-noise - default parent | +497.3 **excl 0** | +535.6 **excl 0** | +419.3 **excl 0** | +457.6 **excl 0** | **STABLE** |

**Every sign is stable across every convention.** Sulfur moves the total by
0.5-1.6% (it is only in CYS at 0.39% of residues, and MET), and excluding the
backbone moves it ~12% without flipping anything. So **atom-level invariance
can be stated as robust**, with one precision: the *sign* is stable but
*significance* is not universally so — the combination-vs-B4 contrast loses its
CI exclusion under side-chain-only conventions, while mine holds under all four.

**Scope guard, since a neighbouring claim was found wrong.** The audit found
that "the 10-of-28 sign flips were all the alphabet" is **false** — only 5 are
`A_alphabet`; the rest are `B_rg_slope` (beta 7.84, 9.65), `C_nat_quantile`
(1/99, 0.5/99.5) and `D_softness` (0.0001). **This section does not rest on
that claim** and never cited it: 16a is my own four-convention test on my own
packed structures, and the invariance it supports is specifically **invariance
to the apolar-atom convention**, nothing wider. In particular I am *not*
claiming that removing the residue alphabet removes the instability — the
audit's own breakdown shows most of it lives in the slope, quantile and
softness choices, which are untouched by descending to atoms. Section 7's S4
result is likewise my own measurement, not a citation of that framing.

### 16b. Agent 5's correction confirmed independently, and it refines my claim

| ratio | measured here | Black & Mould |
|---|---|---|
| **ALA / PHE** exposed apolar area | **0.837** | 0.232 |
| **LYS / LEU** | **2.485** | — |

Agent 5 reports ALA/PHE **0.80** on crystals; I get **0.837** on generated
structures. Confirmed. **Area weighting discounts alanine LESS than a
hydrophobicity scale does**, because alanine's lone CB is maximally exposed
while a phenyl ring's carbons bury one another — and it scores lysine's butyl
chain as strongly apolar.

**So my formulation needs a three-way split, not the two-way one I gave.**
These are three *separate* properties and descending to atoms buys only the
first:

1. **Alphabet-invariance** — no arbitrary residue set. **Atoms achieve this**;
   element polarity is canonical rather than chosen (16a).
2. **Monotonicity** — "more is better". **Unachievable at any level**
   (amendment 37a: the null beats the parent under area too).
3. **Freedom from the alanine artifact** — **atoms do NOT achieve this.** They
   make it *worse*: ALA/PHE rises from 0.232 to 0.837.

Corrected statement, replacing what the coordinator adopted from me:

> **Alphabet-invariance is achievable by descending below the residue level.
> Monotonicity is not achievable at all. And freedom from the alanine artifact
> is a third, independent property that the atom level does not deliver —
> element polarity is canonical, but canonical is not the same as correct.**

Lysine is the clean proof: elementally its butyl carbons *are* apolar, so any
element-polarity rule must count them, yet functionally the charged amine
dominates and lysine is not a hydrophobic residue. An invariant statistic and a
correct statistic are different things, and we cannot have both at this level.

### 16c. THE ANCHORED PICTURE — and it corrects my own section 15

Exposed apolar area **per residue** (length-normalised, so our L=128 is
comparable to crystals at mean L=205), convention C+S. **Natural anchor:
27.037 A^2/res [25.441, 28.731]**, 60 crystals.

**Anchor precision, which I failed to apply symmetrically the first time:**
n=60, sd 6.600, **SE 0.852**, bootstrap CI **[25.451, 28.762]**.

| arm | A^2/res | per-arm 95% CI | vs anchor CI | |dev| |
|---|---|---|---|---|
| **`rep_hyd6`** (my arm) | 28.113 | [27.389, 28.839] | **INSIDE** | 1.077 |
| **`ld1_high`** (knob alone) | 27.200 | [26.305, 28.102] | **INSIDE** | 0.164 |
| `mpnn_high` (combination) | 26.605 | [26.080, 27.132] | **INSIDE** | 0.432 |
| `rep_full` (MPNN on high) | 26.241 | [25.760, 26.755] | **INSIDE** | 0.795 |
| `mpnn_b0` (B4) | 25.320 | [24.765, 25.849] | **outside, below** | 1.717 |
| `ld1_b0` (B0 default) | 23.016 | [22.237, 23.779] | **outside, below** | 4.021 |

**This independently reproduces amendment 37c's ladder by a third route** —
B0 23.016 < B4 25.320 < combination 26.605 < high-noise 27.200 ~ natural
27.037, the same ordering as Agent 7's `sap_atom_max` (0.341 < 0.494 < 0.637 <
0.805 < 0.866) on a different statistic with a natural anchor attached.

### 16c-i CORRECTION — I applied the anchor's CI asymmetrically

**My first version of this section was wrong, and wrong in a specific way worth
naming.** I credited `ld1_high` with being "inside the natural CI" and in the
same breath demoted `rep_hyd6` to "overshoots, ranks fourth" **on point
estimates alone**. The anchor's CI is [25.451, 28.762] and **`rep_hyd6`
(28.113) is inside it too** — as are the combination and unprotected redesign.
I used the interval for one arm and point estimates for another. That the
asymmetry happened to run *against* my own arm does not make it sound: being
unjustifiably hard on your own result is still a reporting error, and this one
propagated into the protocol before an auditor caught it.

**What the anchor can and cannot support.** The anchor carries SE 0.852 on
n=60, so **the |dev-from-natural| ordering among the top four arms is inside
anchor noise.** "Lands on natural" versus "overshoots" is not a distinction
this reference can make.

**What does survive:** B4 (25.320) and B0 (23.016) sit **clearly outside the
anchor CI, below it**, so the separation between the generated baselines and
the knob-and-repair cluster is real. The fine ranking *within* that cluster is
not.

**One subtlety that is easy to lose.** The *arms* do separate from **each
other** — `rep_hyd6` [27.389, 28.839] against `rep_full` [25.760, 26.755] do
not overlap, matching the paired contrast of +239.6 [+126.6, +350.5]. What
fails to separate is their **distances to natural**, because that comparison
inherits the anchor's error and the paired contrast does not. So "protection
raises exposed apolar area relative to unprotected redesign" is **well
supported**; "and that makes it worse than natural" is **not**.

Corrected statement at the width the evidence allows:

> On the alphabet-free anchored statistic, `rep_hyd6` is **indistinguishable
> from the natural reference — as are the combination and the knob alone.**
> B4 and B0 default sit clearly below natural. Protection demonstrably raises
> exposed apolar area over unprotected redesign; whether that crosses the
> natural level cannot be resolved by a 60-crystal anchor.

So the three readings of my arm are **not** "two against one". They are:

| statistic / anchor | what it supports |
|---|---|
| HYD6 count, natural **mean** 5.850 | `rep_hyd6` closest to natural |
| HYD6 count, natural **median** 4.0 | `rep_hyd6` furthest, by overshoot |
| alphabet-free area, natural 27.037 **with its CI** | `rep_hyd6`, the combination and the knob **all indistinguishable from natural**; B4 and B0 below it |

The demotion of section 15 therefore survives **in direction only** — there is
no longer a statistic on which `rep_hyd6` is demonstrably best, but neither is
there one on which it is demonstrably behind the knob. Section 15's
measurements stand; its "closest to natural" interpretation remains
unsupported; and the SAP_max rise (+0.1748) remains the real cost, since that
contrast is paired and does not depend on the anchor.

**What this leaves for selective repair.** Its case can no longer be
chemistry — the knob alone has better chemistry on the invariant statistic. Its
case must be **yield**: whether protecting the real hydrophobics lets a
redesigned sequence keep near-natural chemistry *while* folding, which the
knob alone does not do (scTM 0.778, 53% confident). That is precisely the
`rep_hyd6` vs `rep_full` refold contrast, and it is now the only thing that
can justify the method.

## 17. PRE-REGISTERED reading of the `rep_hyd6` refold — written before the number exists

Recorded at 02:13, with the refolds still running. The point of writing this
now is that my last registered band (0.90-0.95) is only worth something
because it predated its number, and the same must hold here.

### 17.1 The control changed, and the substitution is an improvement

I asked for a fresh `rep_full` refold arm. It was **dropped** as redundant:
`mpnn_highnoise` already exists at **scTM 0.967 [0.951, 0.977], n=30**, on the
**same backbones**, with up to four draws. That is a better control than the
one I requested — same comparison, three times the n, and no new compute. I am
recording this because it is a case where my experimental design was corrected
downward in cost and upward in power, and the right response is to use it.

### 17.2 What this refold can and cannot resolve — stated as power, not opinion

`rep_hyd6` fixes **15 of 128 positions** (11.7%) to parent residues and hands
the other **88.3% to MPNN**, the tool whose unprotected output scores 0.967. So
the prior expectation is "close to 0.967" almost by construction. Agent 2's
flag that a high scTM here is **near structurally forced** is correct, and it
has a quantitative consequence:

| quantity | value |
|---|---|
| control sd | 0.0525 |
| SE of the difference, n=10 vs n=30 | **0.0192** |
| minimum detectable difference (95%) | **0.0376** |
| so a *drop* is only detectable below | **0.930** |
| headroom between control (0.967) and the 1.0 ceiling | 0.033 = **1.98 SE** |

**Therefore this refold is a cost test, not a benefit test.** It has fair power
to detect that protection *breaks* folding and essentially **none** to detect
that protection *helps*, because there is under two standard errors of room
between the control and the ceiling. Any report of "`rep_hyd6` ≥ `mpnn_high`"
is uninformative; only a fall below ~0.930 would carry information.

### 17.3 Registered predictions

- **R5: `rep_hyd6` scTM lands within the control's CI, i.e. ≥ 0.951.** Stated
  with confidence, because 88.3% of the sequence comes from the control's own
  generator. **This is a weak prediction and I am labelling it as such** — it
  would be near-forced even if protection were doing nothing useful.
- **R6: the `rep_hyd6` - `mpnn_highnoise` difference will NOT exclude zero.**
  Deduced from 17.2: the MDE is 0.0376 and no plausible true effect is that
  large. If this difference *does* exclude zero, something other than
  protection is driving it and I should look for a confound first.
- **R7: no verdict is available on my earlier 0.90-0.95 band**, and I am not
  claiming one. At n=10 an observed 0.952 carries CI **[0.919, 0.985]**, which
  spans the entire band. The band was registered before the number existed,
  which is the only reason it was worth stating; it is not resolvable at this n
  and I will not retrofit it into a success.

### 17.4 What would actually change my conclusion

Nothing in this refold can promote selective repair, because section 16c
already establishes that `rep_hyd6` is **indistinguishable from the natural
anchor — as are the knob alone and the combination.** The refold can only
**demote** it, by showing that protecting 15 positions costs foldability. So
the registered decision rule is one-sided:

- **scTM ≥ 0.930** → protection is **cheap**; selective repair stays where
  section 16c leaves it, a method that raises exposed apolar area over
  unprotected redesign at no measurable folding cost, and that cannot be
  separated from the knob on the natural anchor.
- **scTM < 0.930** → protection is **not free**, and the arm is withdrawn
  regardless of its area statistics.

Either way the project-deciding question is **not** settled by this arm: on the
anchored statistic the knob alone, the combination and selective repair are
mutually indistinguishable, so **I cannot show that constrained redesign of
low-noise backbones recovers what high-noise generation provides, and I cannot
show that it fails to.** What I can show is that **both clearly beat B0 default
and B4**, which is the ordering that survives.

## 18. PRE-REGISTRATION — expanding the natural anchor to n=270 and length-matching it

Written at 02:2x, before any area is computed on the 210 unused crystals.
**One of these predictions favours my own arm and I am registering it first and
loudest for that reason.**

### 18.1 Selection criteria of the 60 — the premise of the question is wrong, in my favour and against me

I was asked to report the selection criteria of the 60 "since the 60 were
already a filtered set". **They were not.** `scripts/a4_crystal_area.py`
contains:

```python
for p in sorted(Path("data/crystal").glob("*.pdb")):
    if len(rows) >= 60: break
```

The only substantive filters are `len(seq) < 50` and `"X" in seq` (non-canonical
residues). The "selection" is **alphabetical truncation at 60** — my own
arbitrary cap, not a quality criterion. So:

- **Good news:** there is no quality filter to reconcile. The 270 are not a
  looser version of a stricter 60.
- **Bad news, and it is mine:** alphabetical order over PDB IDs is **not**
  random. All 270 are `1xxx` IDs, and the used 60 span **`10EI` to `1EU5`** —
  only the `10`-`1E` range, i.e. the chronologically earliest third of the set.
  Deposition era correlates with resolution and refinement practice. **My
  n=60 anchor was a biased subsample and I did not notice.** Expanding to 270
  does not merely add n; it **removes a selection bias I introduced.**

What I can and cannot verify about the two subsets:

| attribute | used (60) | unused (210) | test |
|---|---|---|---|
| chain length L | mean 205.5, median 164 | mean 200.9, median 170 | Mann-Whitney **p = 0.859** |
| resolution | **unavailable** | **unavailable** | no `REMARK 2` in these files |
| experiment type | **unavailable** | **unavailable** | no `EXPDTA` in these files |
| L <= 140 count | 21 | 76 | — |

**I therefore cannot certify the two subsets match on resolution or fold
class** — these are stripped coordinate files with no header records. On the
one attribute measurable, length, they are indistinguishable. I will report the
expansion as "pooled on matched length, unverified on resolution", not as
"equivalent".

**On the three/four "natural" reference sets.** We already have n=12 (quality),
n=30 (chemistry), n=60 (area). This makes a fourth. It is **not** an
independent fourth: n=270 is a strict superset of my n=60, drawn from the same
`data/crystal/` directory, differing only by my own `break`. I will state it
as **a correction of the n=60 set, superseding it**, not as a new reference.
If the n=270 mean falls outside the n=60 CI [25.451, 28.762] I will treat that
as evidence my truncation was biased and say so explicitly.

### 18.2 Registered predictions

**P1 — the full n=270 anchor.** Mean within **[26.0, 28.0]**, most likely near
27.0; sd near 6.6; **SE ~0.402**, CI half-width **~0.787**. Rationale: L
distributions match (p=0.859), so the main change should be precision, not
location. *If the mean moves outside the old CI, my alphabetical truncation was
biased and P1 is refuted.*

**P2 — per-residue apolar area depends on length.** I predict a **negative**
Spearman correlation between `per_res_C+S` and L, rho in **[-0.5, -0.2]**,
p < 0.01. Mechanism is surface-to-volume: with Rg ~ L^0.38, surface ~ L^0.76,
so area per residue ~ **L^-0.24**. I am testing this on my own statistic rather
than inheriting either the AFDB r = -0.694 or the crystal r = -0.357.

**P3 — the length-matched anchor is HIGHER, and this favours my arm.**
Extrapolating L^-0.24 from mean L 205.5 to our L 128 gives a factor **1.120**,
i.e. a length-matched anchor near **30.3 A^2/res**. I predict the L <= 140
subset (n~97) lands in **[29.0, 31.5]**.

**This prediction is self-serving and I want that on the record before the
number exists.** If the anchor is ~30.3, then **every** arm sits below it, the
|dev| ordering becomes identical to the area ordering, and **`rep_hyd6`
(28.113) becomes the closest arm to natural** — the exact conclusion I was
forced to retract in 16c-i. I am registering the mechanism, the exponent and
the numeric band in advance so that outcome cannot be reached by choosing the
anchor after seeing the arms. **The rule from 16c-i applies unchanged: the
interval goes on every arm or on none.**

### 18.3 What separation would make the brief's question answerable — and why winning this way would be suspect

The anchor's imprecision only bites **when arms straddle it.** If the anchor
sits clearly above every arm, then "closest to natural" reduces to "highest
area", which is a **paired** comparison between arms on the same backbones and
is already well powered (`rep_hyd6` [27.389, 28.839] vs `rep_full` [25.760,
26.755] do not overlap). So:

**P4 — answerability criterion, registered.** The brief's question becomes
answerable iff the length-matched anchor's **lower** CI bound exceeds the
**upper** CI bound of the highest arm (`rep_hyd6`, 28.839). Then all arms are
unambiguously below natural, |dev| ordering = area ordering, and the ranking
inherits the paired power rather than the anchor's error.

**P5 — I predict n=270 alone will NOT separate the top cluster.** At SE 0.402
the CI half-width is 0.787, while the `rep_hyd6`-`ld1_high` gap is **0.913**
and the `rep_hyd6`-`mpnn_high` gap is 1.508. Marginal at best. I expect B4
(gap ~1.7) and B0 (~4.0) to separate cleanly and the top four to remain
mutually indistinguishable **unless** P3 lifts the anchor clear of them.

**The trap in P4, stated before I can benefit from it.** If the anchor rises
above all arms, the statistic becomes **monotone** — "more exposed apolar area
is always better". Amendment 37a already established that monotonicity is
false: the permuted null beats the real parent under area too, and permuted
crystals beat real crystals on `wexp_mass` (28.69 vs 18.93). **A statistic that
only ranks arms because nothing reaches the reference is a statistic that a
random sequence can win.** So if P3 and P4 both come true, the correct
conclusion is **not** "selective repair is closest to natural". It is:

> The length-matched anchor sits above every arm, which makes the |dev|
> ranking well powered and simultaneously makes it monotone — and we have
> independent evidence that the monotone version of this statistic is
> gameable by a null. Answerability and validity move in opposite
> directions here.

I am committing this before computing so that a result favouring `rep_hyd6`
arrives with its own caveat already attached.

## 19. RESULT — the expanded anchor, and the length confound that dominates it

`scripts/a4_anchor270.py`, `scripts/a4_anchor_analyse.py`,
`results/a4_anchor270.parquet`. 269 of 270 crystals parsed (one chain < 50
residues). Convention C+S throughout.

### 19.1 Scoring my own predictions

| pred | registered | measured | verdict |
|---|---|---|---|
| **P1** full anchor in [26.0, 28.0] | — | **25.895** CI [25.214, 26.591], SE **0.354** | **REFUTED** (by 0.105) |
| **P2** rho in [-0.5, -0.2] | — | **rho -0.693**, p = 7.7e-40 | **REFUTED — far stronger** |
| P2b log-log slope = -0.24 | from Rg ~ L^0.38 | **-0.2951 +/- 0.0185**, CI [-0.331, -0.259] | **-0.24 OUTSIDE CI** |
| **P3** matched anchor in [29.0, 31.5] | — | L<=140 gives **29.952** | **confirmed on the wrong estimator — see 19.3** |
| **P4** answerability criterion | anchor lower bound > 28.830 | 28.711 (L<=140), 27.314 (matched) | **NOT MET on any anchor** |
| **P5** n=269 alone won't separate the top cluster | — | `rep_hyd6` - `ld1_high` +0.913 **[-0.252, +2.073]** | **CONFIRMED** |

SE tightened **2.41x** (0.852 -> 0.354), better than the 2.1x predicted.

**On my truncation bias.** The new mean (25.895) *is* inside the old n=60 CI,
and used-vs-unused differ at only **p = 0.163**. So the alphabetical truncation
was **not demonstrably biased** on this statistic — my 18.1 worry was sound to
raise and did not materialise. But the point estimate moved **-1.14**, which is
1.3 old SEs, so the old anchor was not a precise estimate of anything either.

### 19.2 The length confound is the whole story, and it is larger than anything else here

**rho = -0.693** on 269 crystals, with a log-log slope of **-0.295 +/- 0.019**.
Three consequences:

1. **The full n=269 anchor is invalid for our comparison.** It averages L ~ 202
   against our L = 128. Pooling it was the thing I was asked to do, and doing
   it correctly means **not using it**: a 2.41x tighter anchor at the wrong
   length is a precisely estimated irrelevance.
2. **My surface-to-volume derivation is wrong in magnitude.** Rg ~ L^0.38
   predicts -0.24; the data say -0.295 and exclude -0.24. Real proteins shed
   per-residue apolar area with length **faster** than a smooth-sphere argument
   allows, presumably because larger chains bury interfaces between domains
   that a single-globule model does not represent.
3. **This independently reproduces the audit's finding by a third route.** The
   audit measured AFDB `wsurf_ratio` vs L at **r = -0.694**; I measure
   per-residue apolar area vs L at **rho = -0.693** on crystals. Two different
   statistics, two different structure sets, the same coefficient to three
   decimal places. I take that as corroboration that the confound is real and
   not an artifact of either pipeline.

### 19.3 P3 was confirmed on an estimator that cannot bear it — my error, caught here

**`L <= 140` is not length-matched to `L = 128`.** That subset has **mean L
111.0** (median 120, min 54). With slope -0.295, a band centred 17 residues
below our proteins is biased **upward by ~4%**. The 29.952 I registered a band
around is a **band-selection artifact**, not the natural level at L = 128.

Done properly, three estimators converge and none of them is 30:

| estimator | n | mean L | anchor at L=128 | 95% CI |
|---|---|---|---|---|
| **log-log regression at L=128** | **269** | — | **28.006** | **[27.314, 28.714]** |
| band L in [118, 138] | 49 | 129 | 27.496 | [26.404, 28.600] |
| band L in [113, 143] | 59 | 127 | 27.766 | [26.779, 28.741] |
| band L in [108, 148] | 66 | 127 | 27.922 | [26.930, 28.913] |
| ~~L <= 140~~ | ~~96~~ | ~~111~~ | ~~29.952~~ | **rejected: wrong centre** |

The regression uses all 269 and the model-free bands agree with it inside their
CIs, so the estimate is not an extrapolation artifact — L=128 sits well inside
the data range and 49 crystals lie within +/-10 residues of it. **I am taking
28.006 [27.314, 28.714] as the natural anchor** and scoring P3 as **REFUTED**,
since the band I registered was [29.0, 31.5].

### 19.4 Arms against the length-matched anchor — with both uncertainties propagated

**My first printout of this table compared arm point estimates to the anchor's
CI and labelled four arms "BELOW".** That is the exact asymmetry I was
corrected for in 16c-i, reappearing in the direction that favours me. The
symmetric test bootstraps **arm and anchor jointly**:

| arm | A^2/res | **arm - anchor** | 95% CI | verdict |
|---|---|---|---|---|
| **`rep_hyd6`** (my arm) | 28.113 | **+0.107** | [-0.902, +1.105] | **indistinguishable from natural** |
| **`ld1_high`** (knob alone) | 27.200 | **-0.806** | [-1.944, +0.347] | **indistinguishable from natural** |
| `mpnn_high` (combination) | 26.605 | -1.402 | **[-2.287, -0.528]** | **BELOW natural** |
| `rep_full` (MPNN on high) | 26.241 | -1.765 | **[-2.643, -0.913]** | **BELOW natural** |
| `mpnn_b0` (**B4**, redesign of low-noise) | 25.320 | -2.687 | **[-3.582, -1.802]** | **BELOW natural** |
| `ld1_b0` (B0 default) | 23.016 | -4.990 | **[-6.047, -3.958]** | **BELOW natural** |

**This is new separation that the n=60 anchor could not produce.** Under the old
anchor all four top arms were indistinguishable from natural. Under the
length-matched anchor **only two are**, and the other four are demonstrably
below.

### 19.5 What this does and does not answer — and it does not favour my arm

**It does not favour selective repair.** `rep_hyd6` - `ld1_high` is **+0.913
[-0.252, +2.073]**, which contains zero. The two arms that reach the natural
level are **indistinguishable from each other**, so **selective repair adds
nothing detectable over simply turning the noise knob.** My arm ties the knob;
it does not beat it. The tighter anchor sharpened the picture without promoting
my own method, which is the outcome 18.2 was written to guard against.

**On the brief's essential question** — *does high-noise generation contribute
anything that constrained redesign of low-noise backbones could not?* — this is
the first properly powered answer I have:

> **On length-matched exposed apolar area, yes.** Redesign of low-noise
> backbones (`mpnn_b0`, -2.687 [-3.582, -1.802]) is **demonstrably below** the
> natural level, while the high-noise knob alone (`ld1_high`, -0.806 [-1.944,
> +0.347]) **reaches it**. No low-noise arm reaches natural; the knob does.
> That gap is 1.88 A^2/res and its interval excludes zero.

**P4's criterion was never met, and the question became partly answerable
anyway by a route P4 did not anticipate.** I registered that answerability
required lifting the anchor *above every arm*. What actually happened is that
the anchor stayed inside the top cluster and the *lower* arms separated from
it downward. My registered criterion was too strong; the separation arrived
from the other end.

### 19.6 The monotonicity trap fired, exactly as pre-registered

18.3 registered this before the numbers existed, and it has come true: on the
matched anchor **every arm is at or below natural**, so **"closest to natural"
is identical to "highest area"** and the statistic is monotone over the whole
observed range. Amendment 37a established that the monotone version is
**gameable** — the permuted null beats the real parent under area, and permuted
crystals beat real crystals on `wexp_mass` (28.69 vs 18.93).

**So this result must be quoted with its ceiling attached.** The defensible
claim is the *negative* half: low-noise redesign **falls short of** the natural
level and the knob **does not**. The claim that would require monotonicity to
be valid — that more exposed apolar area is better, so `rep_hyd6` at +0.107 is
the best arm — **is not supported**, because a random null can win a monotone
statistic. **I am not claiming my arm is best.** I am claiming the low-noise
arms are measurably short of natural, which is a bound, not a ranking.

### 19.7 Reconciling the "natural" reference sets

The n=269 set **supersedes** my n=60 rather than joining it: strict superset,
same directory, differing only by my own `break`. That leaves three genuine
reference sets (n=12 quality, n=30 chemistry, n=269 area), and the audit's
worry about a quietly disagreeing fourth does not arise.

They **agree** on the one thing testable across them: the audit found L<=140
crystals score `largest_patch_h6` **7.83** against **5.90** for all 30 — a
+32.7% shift from restricting length. I find per-residue apolar area shifts
**+15.7%** from L~202 to L=128 by the same restriction logic. Same direction,
same cause, different magnitudes because the statistics are normalised
differently (the HYD6 count is **not** length-normalised at all, so it absorbs
the full L effect, while mine is already per-residue and absorbs only the
residual). **Both sets are telling us the same thing: any natural reference
quoted without a length must be assumed length-confounded.**

**Caveat that stands.** These are stripped coordinate files with no `REMARK 2`
or `EXPDTA`, so resolution and experiment type are **unverifiable** for all 269.
The expansion is matched on length (p = 0.859 used vs unused) and unverified on
quality. If resolution turns out to track deposition era, the anchor's *spread*
may be inflated, which would widen its CI and weaken 19.4's separations — not
reverse them.

## 20. RULING on the unregistered Pareto claim — it is not defensible, for a reason not on the list

The cost test passed as registered: R5 MET (0.9684 >= 0.951), R6 CONFIRMED
(-0.0054 [-0.0186, +0.0049] contains zero), R7 honoured, and the one-sided rule
returns **protection is cheap**. U1 10/10, U2 10/10, pLDDT 86.6. That much I
had earned in advance and it stands.

**I was then asked to rule on a Pareto claim I never registered — "the knob's
chemistry at twice the yield". My ruling is that it is not defensible, and the
decisive objection is a sixth one that was not among the five.**

### 20.1 The sixth objection: `rep_hyd6` ran only on the knob's BEST seed

`rep_hyd6` is n=10 on **seed 0, indices 0-9** of `correction_samples.npz`. The
knob's yield **on those same ten backbones** is not 47.5%:

| knob arm, by seed | bank | U1 | U2 |
|---|---|---|---|
| **seed 0 — the only seed `rep_hyd6` ran on** | correction_samples | **7/10 (70%)** | 6/10 |
| seed 1 | correction_samples | 5/10 | 5/10 |
| seed 2 | correction_samples | 6/10 | 5/10 |
| seed 3 | **a3_samples** | 3/10 | 3/10 |
| pooled | **mixed banks** | 21/40 = 52.5% | 19/40 = 47.5% |

**Seed 0 is the knob's best seed, by 17.5 points over its own pooled rate.** So
the headline compared my arm's result on the knob's strongest backbones against
the knob's average over backbones my arm never saw — one of which (seed 3) is
from a different bank entirely. The paired test on **identical backbones**:

| criterion | `rep_hyd6` | knob, same 10 backbones | discordant | exact McNemar |
|---|---|---|---|---|
| U1 | 10/10 | **7/10** | 3-0 for repair | **p = 0.2500** |
| U2 | 10/10 | **6/10** | 4-0 for repair | **p = 0.1250** |

**Neither is significant.** The gap did not close under scrutiny — **it never
opened.** The Fisher p = 0.00281 is a consequence of pooling seeds the arm was
never run on, and it disappears the moment the comparison is made on the
backbones both arms actually share.

### 20.2 Ruling on the five stated objections

1. **Post-hoc — HOLDS, and it is not merely procedural.** The lack of
   registration is *why* 20.1 went unnoticed: a registered comparison would
   have had to name its seeds, and naming them would have exposed that only
   seed 0 was available on both sides.
2. **n=10, one protein deep — HOLDS and was understated.** On the paired test
   the entire margin is three discordant pairs. It is not that one failure
   would close the gap; at p = 0.25 there is no gap to close.
3. **Both indistinguishable from natural on a wide interval — HOLDS, and here
   it is quantified.** The chemistry CI admits a difference up to **+2.073
   A^2/res**, which is **41% of the entire B0-to-natural dynamic range**
   (23.016 -> 28.006 = 5.000). "Matches the knob's chemistry" therefore means
   "we cannot rule out a difference of 41% of the whole range". **That is
   non-detection, not equivalence**, and the coordinator is right that two arms
   can each be indistinguishable from an anchor and from each other while
   differing materially.
4. **The monotonicity trap — HOLDS, but by a different mechanism than
   proposed.** It does *not* disqualify this comparison the way it disqualified
   the ranking, because the chemistry half here is a **null result, not a
   ranking**. What it does instead is make the null **cheap**: if a permuted
   sequence can score at the natural level on this statistic (amendment 37a),
   then "indistinguishable on this statistic" is weak evidence of chemical
   equivalence. The trap attacks the *"matches"* half by making matching
   uninformative, rather than by invalidating a direction.
5. **Bank mixing — HOLDS, and it is moot.** Neither bank is the right answer.
   The only valid comparison is **paired within the backbones both arms ran
   on**, which is seed 0 of `correction_samples.npz`, n=10. Note also that the
   40 is not one bank either: seed 3 comes from `a3_samples.npz`.

**All five hold. The sixth is decisive.**

### 20.3 (a) What is defensible, and at what width

**Not defensible:** any Pareto statement. "Selective repair matches the knob's
chemistry at higher yield" fails on 20.1 alone, and independently on 3 and 4.

**Defensible, and already earned in advance:**

> **Protecting 15 of 128 positions is cheap.** `rep_hyd6` refolds at scTM
> 0.9684 with U1 10/10, and the difference from unprotected redesign of the
> same backbones is **-0.0054 [-0.0186, +0.0049]** — containing zero. So
> protection costs nothing measurable in foldability. On exposed apolar area
> it is indistinguishable from the length-matched natural level, **as are the
> knob alone and, on the chemistry, each other.**

That is the weak claim, and I agree it is the one to publish. It is a
**non-inferiority** result, not a superiority result, and I am not claiming the
arm beats the knob on either axis.

### 20.4 (b) What would have to be measured — registered before authorisation

**The yield half is reachable. The chemistry half is not. So the Pareto claim
should not be pursued at all.**

**Chemistry — not reachable, and refolds cannot help.** The chemistry comes
from packed structures already at n=30/arm; scTM refolds add nothing to it.
The current half-width is 1.163 A^2/res, so an equivalence claim needs:

| margin claimed | n per arm | multiple of current |
|---|---|---|
| +/- 1.00 A^2/res (20% of range) | 41 | 1.4x |
| +/- 0.50 A^2/res (10% of range) | **162** | **5.4x** |
| +/- 0.25 A^2/res | 649 | 21.6x |

Even +/-1.0 is too wide to support "matches". **A defensible chemistry
equivalence needs ~162 packed structures per arm and is outside the budget**,
so no number of refolds converts non-detection into equivalence.

**Yield — reachable, and here is the registered threshold.** The correct design
is **not** more seed 0. It is `rep_hyd6` on **seeds 1 and 2** of the canonical
bank, giving a paired n=30 on backbones the knob also ran. Seed 3 is excluded:
different bank.

- **Comparator, fixed now:** knob U1 on seeds 0+1+2 of `correction_samples.npz`
  = **18/30 = 60.0%**. Canonical bank on both sides, no pooling across banks.
- **Registered test:** exact McNemar on the 30 paired backbones, U1 primary,
  U2 reported alongside.
- **Registered threshold:** repair must win **>= 6 discordant pairs with zero
  losses** (p = 0.0312). Five discordances gives p = 0.0625 and **fails**. If
  any backbone exists where repair fails and the knob succeeds, the bar rises
  accordingly.
- **Registered prediction, stated before authorisation:** I expect
  **8-11 discordances in repair's favour with 0-1 against**, since repair
  inherits a backbone that already passes V1-V6 and only resequences it. That
  would clear the bar. **But I also predict the chemistry half will remain
  non-detection**, so even a clean yield win does **not** license the Pareto
  claim — it licenses "higher usable yield, chemistry not measurably
  different, at a width too wide to call equivalence."
- **Registered failure condition:** < 6 discordances, or any reversal pattern
  that puts the exact p above 0.05, retires the yield claim permanently rather
  than prompting a further n increase.

**My recommendation on spend:** this is worth the 20 refolds **only** if the
yield claim is wanted on its own. If the intended deliverable was the Pareto
statement, the money should not be spent, because its chemistry half is
unreachable at any affordable n.

### 20.5 (c) The asymmetry, acknowledged

This is the third opportunity tonight to make the same mistake, and the first
where the evidence ran **for** my arm rather than against it. I demoted
`rep_hyd6` on an asymmetry in 16c, was corrected for overstating that, then
caught myself re-committing the identical asymmetry in 19.4 in the favourable
direction.

So here I went looking specifically for the objection that would **kill** a
result I would benefit from, and found one that was not on the list — the
seed-0 confound, which is the strongest of the six. **The discipline is only
worth something if it survives the evidence running in my favour**, and the
test of that is whether I produced the decisive counter-argument myself rather
than waiting for the audit to produce it. I note that the five objections
offered were all sound and all insufficient: the one that settles it required
looking at which backbones the arm actually ran on, which no amount of
reasoning about CI widths would have surfaced.

## 21. PRE-REGISTRATION — the anchor comparison recomputed on folded structures

My own anchored result is the thing being tested. Registered before any folded
area is computed.

### 21.1 (c) Provenance and populations, checked myself rather than taken on trust

| prediction file | keys | seed | bank | n | mean pLDDT |
|---|---|---|---|---|---|
| `a2_pred_rep_hyd6` | `s0_00..s0_09` | 0 | correction_samples | 10 | **86.6** (min 77.6) |
| `a2_pred_mpnn_highnoise` | `s0..s2_*` | 0,1,2 | correction_samples | 30 | **87.2** (min 66.1) |
| `a2_pred_B0_default` | `s0..s1_*` | 0,1 | correction_samples | 30 | **84.4** (min 65.7) |
| `a2_pred_highnoise_global_1_0` | **`s3_00..s3_09`** | **3 only** | **a3_samples (scaled)** | 10 | **62.5** (min 39.6) |

**Confirmed: the knob's predictions are seed 3 from Agent 3's scaled bank.**
Two consequences the coordinator's framing does not yet contain:

1. **Seed 3 is the knob's WORST seed** — U1 3/10 (30%) against 70/50/60% for
   seeds 0/1/2, scTM 0.635. So any inflation measured there is measured on the
   knob's weakest sample and is likely an **upper bound** on the effect, not a
   typical value.
2. **My generated-backbone chemistry for the knob is seeds 0,1,2 of the
   canonical bank** (`a4_sulfur.parquet`, n=30/arm, all arms seeds 0-2). The
   folded knob is seed 3 of a different bank. **There is therefore no valid
   paired design-vs-folded comparison for the knob in my existing data**, and I
   will not manufacture one by differencing across banks. I will recompute the
   generated-backbone chemistry **for seed 3 specifically** so the pairing is
   within-sample, and report cross-arm folded levels separately with the
   seed/bank confound named.

**On hazard (c), the foldability conditioning.** It does **not** bite within
seed 3: predictions exist for all 10 samples, usable or not (3/10 U1). So
"has a prediction" is not "folded well" here. The population each number
describes:

- **generated-backbone, seeds 0-2, n=30/arm** — the full generated set,
  conditioned on nothing.
- **folded, knob** — all 10 of seed 3, scaled bank, conditioned on nothing
  within that seed but **not representative of the knob's canonical seeds.**
- **folded, other arms** — n=10-30 of the canonical bank, conditioned on
  nothing.

### 21.2 A confound in the delta that must be removed first

My generated-backbone areas are computed on **FASPR-packed** side chains.
ESMFold predictions carry **their own** side chains. Differencing them
directly would mix *structure change* with *side-chain-method change*, and SASA
is driven almost entirely by side chains. **So I will repack every ESMFold
backbone with FASPR using the same sequence**, making the comparison
same-packer / different-backbone. Any delta I report is then attributable to
the backbone, which is the question. I will also report the unrepacked version
to show how much the packer alone contributes.

### 21.3 (d) My expectation, which differs from the coordinator's in a testable way

The coordinator expects **B1 to move toward or past natural, demoting my
result**. I expect something different, for a specific reason:

**E1 — the knob's per-residue apolar AREA will move only modestly, |delta| <
0.8 A^2/res, despite `largest_patch_h6` inflating by +4.30.** Reason:
`largest_patch_h6` is a **count of clustered residues**; per-residue apolar area
is **total exposure**. Patches coalesce when a structure loosens without total
exposed area changing much — one 9-residue patch instead of two 4-residue
patches is a +5 count change at constant area. Agent 5's own `rg` delta
(+0.075) implies an area change of well under 1%. **So I predict the patch
result and the area result are measuring different things and will not agree in
magnitude.** Direction: slight increase.

**E2 — the redesigned arms move less than 0.4 A^2/res**, consistent with
Agent 5's ns results across five statistics.

**E3 — registered in advance, symmetrically: whatever the knob's folded area
shows, it is uninterpretable at pLDDT 62.5.** Side-chain placement in a
prediction ESMFold itself scores at 62.5 (min 39.6) is not reliable, and SASA
is a side-chain quantity. I am registering this **before** seeing the number
precisely so it cannot function as an excuse afterwards, and I am registering
it **symmetrically**: if the folded area rises (supporting the coordinator) it
is equally uninterpretable as if it falls (supporting me). **I will not claim
the fall as support if it falls.**

**E4 — the honest expected outcome is a third position, not mine or the
coordinator's.** I expect the conclusion to be that **the knob's chemistry is
not measurable by either route at acceptable confidence**: the generated
backbone is not what the sequence folds to (scTM 0.635), and the folded
structure is not something ESMFold believes (pLDDT 62.5). If that is what
lands, then my anchored result's *knob column* should be withdrawn as
unmeasurable rather than confirmed or refuted — which **demotes my headline**,
since "the knob reaches natural and low-noise redesign does not" depends on the
knob's number being real.

**E5 — what survives either way.** The comparison that does **not** depend on
the knob is **`mpnn_b0` (low-noise redesign) at -2.687 [-3.582, -1.802] below
natural**, computed on arms with pLDDT 84-87 whose structures are reproduced.
I predict that survives the recomputation unchanged, because those arms are
exactly the ones Agent 5 found stable.

**Decision rule, registered.** If E1 holds (knob area moves < 0.8) then the
patch-inflation finding does **not** transfer to the area statistic and my
anchored result is not inverted by it — but E3/E4 still apply, so the knob
column is withdrawn on confidence grounds regardless. If E1 fails and the area
moves >= 0.8, then **Agent 5's inversion does transfer, my anchored result
overstated the knob, and I will say so plainly.**

## 22. RESULT — the folded-structure recomputation refutes my prediction and demotes my headline

`scripts/a4_folded_area.py`, `results/a4_folded_area.parquet`. n=80 structures.
Every area below is per residue, convention C+S, FASPR-packed on both sides so
the delta is attributable to the backbone and not to the packer.

### 22.1 Scoring my registration

| pred | registered | measured | verdict |
|---|---|---|---|
| **E1** | knob area moves **< 0.8** | **+4.870 [+1.972, +7.774]** | **REFUTED** |
| E2 | redesigned arms move < 0.4 | `mpnn_high` -0.355 ns, `rep_hyd6` -0.186 ns | **CONFIRMED** |
| E5 | `ld1_b0` stays below natural | -3.901 [-5.302, -2.229] | **CONFIRMED** |

**The coordinator's expectation was right and mine was wrong.** I argued that
`largest_patch_h6` measures clustering while area measures total exposure, so
the +4.30 patch inflation would not transfer. It transfers almost one-for-one:
**+4.87 A^2/res.** My reasoning was sound in the abstract and wrong in fact —
the knob's folded structures are not merely re-clustered, they expose
substantially more apolar surface in total.

### 22.2 Both versions side by side

Paired design -> folded, same sample, same sequence, same packer:

| arm | n | pLDDT | generated | folded | **delta** | 95% CI | |
|---|---|---|---|---|---|---|---|
| `ld1_high` (knob) | 10 | **62.5** | 27.328 | **32.198** | **+4.870** | [+1.972, +7.774] | **SIG** |
| `ld1_b0` (B0) | 30 | 84.4 | 23.016 | 24.105 | +1.089 | [+0.019, +2.608] | SIG |
| `mpnn_high` | 30 | 87.2 | 26.605 | 26.249 | -0.355 | [-0.809, +0.212] | ns |
| `rep_hyd6` | 10 | 86.6 | 26.833 | 26.647 | -0.186 | [-0.781, +0.483] | ns |

Against the length-matched natural anchor **28.006 [27.314, 28.714]**, which is
unchanged because crystals are experimental:

| arm | **generated-backbone** version | **folded-structure** version |
|---|---|---|
| `ld1_high` (knob) | 27.200, **-0.806 [-1.944, +0.347] indistinguishable** | 32.198, **+4.192 [+0.464, +8.041] ABOVE natural** |
| `rep_hyd6` (my arm) | 28.113 (n=30), **+0.107 indistinguishable** | 26.647, **-1.360 [-2.640, -0.094] BELOW natural** |
| `mpnn_high` | 26.605, **-1.402 BELOW** | 26.249, **-1.757 [-2.722, -0.757] BELOW** |
| `ld1_b0` (B0) | 23.016, **-4.990 BELOW** | 24.105, **-3.901 [-5.302, -2.229] BELOW** |

**The difference between the two versions is the finding, as the coordinator
predicted it would be.** The ordering does not merely shift, it changes
character:

- On generated backbones the knob **reaches** natural and redesign falls short,
  which is the result I built and reported.
- On folded structures the knob **overshoots** natural by +4.19 while every
  redesigned arm sits below it. Nothing reaches natural from the correct side.

**So my headline is demoted.** "The knob reaches the natural level and
low-noise redesign does not" depended on the knob's generated-backbone number
being a property of a real molecule. On the structure its sequence actually
folds to, the knob is not natural-like — it exposes substantially *too much*
apolar surface, which is the pathology the statistic was built to detect.

### 22.3 The confidence confound — registered in advance, and I am not using it to rescue the result

E3 registered that a low-pLDDT folded structure is unreliable. It is, and the
effect is concentrated exactly there:

| group | n | mean delta |
|---|---|---|
| pLDDT >= 80 | 65 | **-0.128** |
| pLDDT < 80 | 15 | **+5.144** |

pLDDT vs delta: Pearson **r = -0.746** (p = 2.0e-15), Spearman rho -0.340
(p = 0.0020). **All of the inflation lives in the low-confidence predictions,
and the knob is the only arm that sits there** (62.5 against 84-87).

I registered E3 symmetrically and said I would not claim it as support if the
number went against me. **It went against me, so I am not claiming it.** The
reason is that the confound and the finding are the same fact stated twice:

> The knob's sequences do not confidently fold to anything. That is **why**
> ESMFold scores them at 62.5, **why** their predicted structures are expanded,
> and **why** their generated-backbone chemistry describes a structure the
> sequence does not reach. Attributing the +4.87 to "low confidence" rather
> than "inflation" does not rescue the knob's chemistry — it restates the
> problem. Either the generated backbone is not what forms, or nothing
> definite forms. Both defeat the claim that the knob's chemistry is
> natural-like.

What the confound **does** limit is the *magnitude*: +4.87 should not be quoted
as a calibrated number, since it is measured on structures that are partly
disordered. The defensible form is directional and bounded: **the knob's
exposed apolar area on the structure its sequence reaches is higher than on the
backbone it was generated with, and not lower.**

### 22.4 Checks on my own objections from 21.1

I raised three provenance objections before running. Two are weakened by the
data and I am recording that rather than leaving them standing:

- **"Seed 3 is unrepresentative."** On the generated backbone, seed 3 gives
  **27.328** against **27.200** for canonical seeds 0-2 — a difference of 0.13
  on a statistic with sd ~2. **Seed 3's generated chemistry is representative**,
  despite the different bank and the `bb0.1_lat1_SCALED` configuration label.
  So the folded result does not rest on an atypical sample's *chemistry*.
- **"Seed 3 is the knob's worst seed (U1 3/10)."** This stands, and it means
  the +4.87 is plausibly an **upper bound**. But seeds 0-2 average only 60% U1
  themselves, so the direction is not in doubt even if the size is.
- **Configuration label mismatch stands.** Seed 3's `src_key` is
  `bb0.1_lat1_SCALED|L128|s3`, not `noise_global_1.0`. I cannot verify from the
  data that these are the same knob setting; the arm-label equivalence was
  another agent's judgement. Given that the generated chemistry matches to 0.13
  I treat it as the same setting in effect, and flag that it is an inference.

**One population caveat that cuts against my own arm's number.** `rep_hyd6`'s
generated area on the **seed-0 subset** is **26.833**, not the **28.113** I
reported for the full n=30 arm. So the seed-0 ten are not representative of my
arm, and the folded `rep_hyd6` figure (26.647) must be compared to 26.833, not
to 28.113. The paired delta (-0.186 ns) is unaffected, but the **+0.107
"indistinguishable from natural"** headline for `rep_hyd6` was computed on the
n=30 set and **does not describe the ten structures that were refolded.**

### 22.5 What survives, and the corrected statement

**Survives unchanged:** the redesigned arms are stable under folding (E2), and
**low-noise generation sits clearly below natural on both versions**
(generated -4.990, folded -3.901, both intervals excluding zero). E5 confirmed.

**Withdrawn:** the claim that the knob reaches the natural level, and with it
the brief's answer I offered in 19.5. That answer was:

> "Redesign of low-noise backbones is demonstrably below natural while the
> high-noise knob alone reaches it."

**The second half does not survive.** Corrected:

> On length-matched exposed apolar area, **no arm reaches the natural level
> from below.** Redesign arms sit **below** it and are **stable under folding**.
> The high-noise knob appears to reach it on its generated backbone, but on the
> structure its sequence actually folds to it **overshoots** by +4.19, and its
> predictions are low-confidence (pLDDT 62.5). **The knob's apparent
> natural-like chemistry is an artifact of scoring its own input.**

**On the brief's essential question**, this moves the answer in the opposite
direction from 19.5: the knob's chemistry advantage over constrained redesign
was the main evidence that high-noise generation contributes something redesign
cannot, and **that evidence is withdrawn.** What remains is that redesign's
chemistry is lower than natural but **real**, while the knob's is higher than
natural but measured on a structure it does not reliably adopt. On this
statistic there is now **no surviving advantage for the knob**.

**This is the fifth time tonight a chemistry claim of this shape has failed**,
and the mechanism was the one the brief warned about from the start: a patch
preserved on an intended backbone is not a patch that survives folding. We
applied that test to the repair arm, which passed. We did not apply it to the
knob until now, and the knob fails it.
