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
