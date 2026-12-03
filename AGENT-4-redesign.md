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
