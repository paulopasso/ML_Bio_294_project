# Agent 7 — the joint evaluation metric

**Status: FROZEN as `a7-1.0` in commit `c17cd95`**, before Stage 3 and before
any scaled arm was evaluated. All constants are in
`results/a7_metric_frozen.json`. This document reports what the metric is, what
it rejects, what it cannot resolve, and an honest assessment of whether it is a
contribution.

---

## 0. Abstract, including the failures

We set out to build one number that ranks competing protein generators on
quality and chemical diversity jointly. We built it, and the more important
result is what the construction destroyed on the way.

**Four of five candidate metrics are defeated by constructed counterexamples,
including the project's own pre-registered primary criterion.** Pareto
hypervolume is topped by an arm whose every exposed residue is mutated to
leucine. Genie's F1 — the closest published comparator — is topped by a
decompaction adversary and **cannot separate our two leading arms at all**,
because its diversity term is structural and blind to surface chemistry.
Novelty search scores B4 and B0 *identically*, because they share backbones.
Compute-normalised yield is unbounded for an adversary that copies an existing
design, by four orders of magnitude. And the frozen `U1..U5` conjunction is
passed by a chain-split adversary on three of its five clauses.

**What survives is a per-protein geometric mean of five natural-range terms,
aggregated over near-duplicate-collapsed designs and divided by generation
attempts.** Under it, natural structures rank first (AFDB 0.849, crystal
0.811), the real arms next (0.363–0.638), and **every one of twelve adversary
families below every real arm**.

**Two things it cannot do, stated here rather than in a footnote.** It does not
separate `proj_at_late` (0.399) from default La-Proteina (0.363). And **it
cannot declare a winner between the combination arm and B4**: across 28
sensitivity variants the sign of that contrast flips in 10, every one of them
driven by the choice of hydrophobic alphabet. That is the same metrology
failure as amendment 25, reproduced inside the composite, and the metric's
correct output is *no separation*.

**One self-correction.** My first report claimed the chain-split adversary beat
every real arm on the frozen criterion. That was an artifact of my own quality
inheritance and is **withdrawn**; §5.2 derives a rigorous TM ceiling showing
`U1` rejects it outright. The surviving claim is narrower and sharper.

---

## 1. The frozen definition

Per protein, five terms, each in `[0, 1]`:

| term | quantity | form | constants (natural-calibrated) |
|---|---|---|---|
| `t_Q` | folding | geometric mean of two ramps | `scTM_indexed` 0.50→0.80; `pLDDT` 50→70 |
| `t_V` | physical validity | geometric mean of six soft two-sided windows × zero-break indicator | Agent 6's `u3_as_specified` bounds |
| `t_D` | chemical diversity | **gap-closure** on the **Rg-adjusted** identity-free largest patch | lo −8.60, median −2.52, hi +18.99; `β` = 5.89 |
| `t_A` | aggregation | soft two-sided window on `SAP_max` | `[0.143, 1.433]` |
| `t_P` | foldedness | soft two-sided window on H-bonds/residue | `[0.151, 0.603]` |

```
JQD_p   = (t_Q · t_V · t_D · t_A · t_P)^(1/5)
JQD_pop = Σ_{distinct designs} JQD_p  /  (generation attempts)
```

Duplicate collapse: single-linkage over pairs with sequence identity > 0.9
**and** TM > 0.9, TM by `tmtools` (TM-align), max-of-chain normalisation.
Foldseek `alntmscore` is banned (amendment 21i; Foldseek issues #312 and #416 —
there is no paper to cite).

Populations without a refold are scored on the four-term `JQD_noQ`, and a
four-term score is **never** compared against a five-term one.
`metric_kind` keeps `all_atom_codesignability` and
`fixed_backbone_designability` apart; nothing averages across them.

### 1.1 The three design decisions, and the counterexample that forced each

**(a) The diversity term is non-monotone.** It scores *proximity to natural*,
not magnitude: it rises from 0 at the natural 5th percentile to 1 at the
natural **median**, stays flat to the natural 95th, then decays. Every monotone
diversity term in the literature can be driven arbitrarily high by a structure
that is arbitrarily wrong. We measured this on four independent permutation
nulls (§4.1) and the result is unambiguous: **a random permutation of a
protein's own sequence beats the protein on every exposed-hydrophobicity
statistic we have** — including permuted *crystals* beating real crystals. Read
monotonically, these statistics measure how *badly* placed the hydrophobics
are, with the sign inverted.

**(b) It is Rg-adjusted before it is scored.** Amendment 15: backbone noise
gains +0.88 patch of which Rg explains +165%, residual **negative**, and
corr(bb-noise, Rg) = +0.987. We confirm the confound is not specific to the
patch count — over the natural population, `rho(patch_free, Rg) = +0.688` and
`rho(surf_ratio_free, Rg) = +0.736`. **Both candidate chemistry statistics are
Rg-confounded, and the enrichment ratio slightly more so.** The slope is
Agent 6's published 5.89, **not a refit**: refitting on this panel gives 9.65,
outside Agent 6's CI, because the panel's natural Rg is bimodal (crystal 2.34 /
AFDB 2.73) so OLS is driven by the between-cluster difference. Carried as a
sensitivity case.

**(c) The terms are combined by a geometric mean, not a weighted sum.** A
weighted sum lets a design buy diversity with invalid geometry at an exchange
rate set by whoever picked the weights. A geometric mean is zero-propagating.
**This is empirically load-bearing, not aesthetic**: in the sensitivity sweep
the arithmetic mean is the *only* combination rule under which a decompaction
adversary beats a real arm (§6, `E_combine/arithmetic mean`).

### 1.2 Adopted from Agent 6, with credit

`U3` as originally specified conjoined six two-sided 1–99% windows and
therefore rejected **10.56% of real proteins** — the multiple-comparison
problem wearing a gate costume, where strictness was an accident of the term
count. The generalisation is adopted as a design rule:

> **Calibrate the composite to a declared false-rejection rate on natural
> structures, not to its term count.**

So `jqd_pass_threshold = 0.2247` is *defined* as the natural 5th percentile,
giving a declared 95% natural pass rate by construction. Terms can be added or
removed later without silently changing how strict the metric is.

---

## 2. The candidates, and what defeats each

Twelve adversary families, 1223 scored rows, every quantity measured with
Agent 5's existing validated scorer rather than a reimplementation.

| metric | score on the best real arm | score on its best adversary | verdict |
|---|---|---|---|
| **M3 Pareto hypervolume** | 1.819 (comb_i1) | **3.915** (`agg_L`, 62% LEU) | **DEFEATED** — monotone axis, unbounded |
| **M5 Genie F1** (ICML 2023) | 0.771 | **0.776** (`split40`) | **DEFEATED** — and cannot separate B4 (0.771) from comb (0.761) at all |
| **M6 Novelty search** | 0.508 | **0.652** (`proj_at`) | **DEFEATED** — B4 and B0 score *identically*; blind to chemistry |
| **M4 Compute-normalised** | 33.2 /h (comb_i0) | **158 076 /h** (`dup2`) | **DEFEATED** — 4 orders of magnitude |
| **M1 JUY** (protocol §1) | 0.300 | 0.533 on `U3∧U4∧U5` (`split20`) vs crystals' 0.500 | **three of five clauses defeated**; survives on `U1` alone |
| **M2 JQD, per-protein mean** | 0.638 | 0.571 (`dup0`) — mid-pack | **DEFEATED** by duplicate padding |
| **M2 JQD, population aggregate** | 0.638 | 0.106 (`scram_rand`) | **survives all twelve** |

### 2.1 Genie F1 is the finding worth the most

F1's diversity term is `1 − mean pairwise TM`. Our arms differ only in
*sequence* on shared backbones, so that term is constant across them by
construction. F1 therefore assigns B4 0.771 and the combination 0.761–0.771 —
**it cannot see the axis the entire project is about.** This converts "the
field has never measured surface chemistry in generative evaluation" from an
assertion into a demonstration, and it corroborates Agent 1's string checks
(zero occurrences of "hydrophobic", "SASA", "surface" in Genie or
Scaffold-Lab).

---

## 3. Which clause of the conjunction actually protects against what

This is the most useful single table we produced, and the answer is that the
protection is **highly unequal**.

| adversary | U1 | U2 | U3 | U4 | U5 | rejected by |
|---|---|---|---|---|---|---|
| `split5…split40` (decompaction) | **0.00** | 0.93 | 0.33–0.63 | 0.77–0.97 | 0.77–0.80 | **U1 only** |
| `agg_L` / `agg_F` (aggregation) | — | — | 0.03–0.17 | **1.00** | **0.00** | **U5** (+U3) |
| `scram_adv` / `scram_rand` (patch attack) | — | — | **0.00** | 0.80–1.00 | 0.63–0.93 | **U3** |
| `natscram` (negative control) | — | — | **0.00** | **1.00** | 0.20 | U3 (+U5) |
| `proj_at_late` (real artifact) | — | — | **0.00** | **1.00** | 0.75 | U3 |
| `dup0` / `dup2` (duplicates) | 1.00 | 1.00 | 0.00–0.17 | **0.00** | 0.00–0.40 | population aggregate |

**`U4` — the diversity clause, and the one the project's scientific claim rests
on — rejects nothing.** It is passed at 0.77–1.00 by every chemistry attack,
every decompaction arm, and the two real artifacts. `U1` carries decompaction
entirely; `U3` carries the sequence attacks; `U5` carries the aggregation
attacks and nothing else does (independently matching Korbeld et al., who found
SAP flags unphysical designs that AF2 passes). This is the precise, empirical
form of "the conjunction is not decorative."

**Agent 2's correction incorporated:** `U1` is load-bearing; **`U2` is nearly
redundant and is the composition-gameable one** (ALA loading inflates pLDDT at
r = +0.231, p = 0.004, but not scTM). Since `t_Q` is a geometric mean of a
gameable term and a robust one, `D_softness` and `E_combine/wgmean 2x Q` in §6
bound the exposure; the ranking is unaffected.

---

## 4. Calibration against natural structures and negative controls

### 4.1 The permutation nulls pin the no-information point at exactly 1.0

Four independent composition-preserving permutations (`results/a7_alphabet.parquet`):

| population | `patch_HYD9` | `wexp_mass` | `surf_ratio` (enrichment) |
|---|---|---|---|
| AFDB | 16.20 | 26.39 | 0.805 |
| **permuted AFDB** | **18.43** | **34.67** | **1.011** |
| crystal | 11.10 | 18.93 | 0.695 |
| **permuted crystal** | **14.20** | **28.69** | **0.997** |
| combination | 10.37 | 13.63 | 0.657 |
| **permuted MPNN sequence** | **16.30** | **23.97** | **1.017** |
| B0 default | 3.97 | 8.96 | 0.379 |

Every null lands at **0.969–1.026** on the enrichment ratio — permutation
destroys the hydrophobicity/burial correlation, so enrichment → 1 by
construction. Natural sits at 0.66–0.80. **The natural value lies *between* the
generative deficit (0.38) and the no-information point (1.00)**, which is what
makes a two-sided target the only coherent choice and both tails empirically
anchored.

This also reproduces Agent 5's null exactly (patch 16.30 vs their 16.42) and
extends it: **the weighted replacement does not fix the problem** — permuted
crystals beat crystals on `wexp_mass` too (28.69 vs 18.93).

### 4.1a Area weighting does not fix it, and that reframes the whole axis

Agent 1 identified Rosetta's **`hpatch`** (Jacak, Leaver-Fay & Kuhlman,
*Proteins* 2012, PMID 22223219, Rosetta v3.3) as the published, atom-level,
**area-weighted** patch metric with no residue alphabet anywhere — and
proposed the right test: do the permutation nulls still win under area
weighting? If yes, "the problem is deeper than the alanine artifact."

**It is deeper.** Run on the nearest alphabet-free, atom-level, SASA-weighted
statistics available on disk (`sap_atom_max`, `sap_hyd_max`,
`exposed_hyd_sasa`), each null still beats **its own parent**, every time:

| comparison | `largest_patch_free` (count) | `exposed_hyd_sasa` (area) | `sap_atom_max` (atom-level area) |
|---|---|---|---|
| permuted LD1 seq vs its parent | 8.93 vs 3.97 | 2194 vs 408 | **1.102 vs 0.341** |
| adversarial permutation vs parent | 23.97 vs 3.97 | 4555 vs 408 | **1.652 vs 0.341** |
| **permuted crystal vs that same crystal** | 56.87 vs 13.73 | 6822 vs 2047 | **1.849 vs 0.933** |

So the alanine artifact and the null-beats-its-parent phenomenon are **two
different problems**, and only the first is a metrology defect:

1. **Alanine inflation is an artifact** of counting residues over a hand-picked
   set. Area weighting plausibly does fix it (§6.2).
2. **Null-beats-parent is not an artifact at all.** Exposed hydrophobic area is
   a quantity real proteins *actively suppress*. Permutation removes the
   suppression, so the random baseline necessarily sits **above** the protein it
   was derived from — for counts, for weighted counts, and for area alike.
   **There is no statistic of exposed hydrophobic clustering for which "more"
   is better**, because the entire quantity is one nature minimises.

**This reframes the project's diversity axis and retrospectively justifies
design decision (a).** The target is not a maximum; it is a specific
*suppressed level*, with the permutation null marking the unsuppressed
baseline. Our generators sit **below** natural — over-suppressed, not
under-suppressed — and the goal is to move up *toward* natural without
continuing on toward random. A saturating, two-sided term is then not a
defensive choice but the only coherent one.

**Correction to my own §4.1.** The robust claim is the **paired** one — a
permutation of a protein's own sequence raises every exposed-hydrophobicity
statistic *for that same protein*. The unpaired "nulls beat deposited crystals"
is weaker and partly confounded: on `sap_atom_max`, crystals (0.866) sit below
the permuted-LD1 null (1.102) but **AFDB (1.194) sits above it**. The natural
populations straddle the null baseline. I overstated this earlier and the
paired form is what should be quoted.

**Prior art we must cite and must not claim.** `hpatch`'s stated motivation is
our governing distinction verbatim — native surfaces "do not expose large
amounts of hydrophobic surface area" though "about 30% of the surface-exposed
residues are hydrophobic", while designs "do tend to expose large amounts". So
**"composition is solved, placement is not" is published, 2012.** And because
`hpatch` is a real patch metric in the most widely used design package, any
claim that surface chemistry is unmeasured must be narrowed to **evaluations of
generative models**. §7 is narrowed accordingly.

### 4.2 The resolution of the Agent 5 / Agent 6 contradiction

They were measuring three different quantities, and the combination arm is off
the natural manifold in two of three directions. The normalisation that makes
it coherent is **SAP per patch residue**: `high` 0.0769 > crystal 0.0601 >
AFDB 0.0573 > `comb_i0` **0.0448**. `SAP_max` is a *max over residues*, so it
tracks the single worst hot-spot, not patch count. ProteinMPNN grows **more but
individually milder** patches — milder than natural. Our `sr_HYD9` distance
from natural reproduces Agent 5's 0.093 exactly.

### 4.3 SAP and patch are positively correlated, and both terms still belong

`rho(patch_free, SAP_max)` = **+0.610** (p = 8e-26) pooled, **+0.504**
(p = 5e-13) within generated arms, reproducing Agent 5's +0.701. **No sign
inversion.** Double-counting would be a real objection if both terms were
one-sided in the same direction. Both are two-sided natural-range membership,
so a correlated pair states the same constraint twice — conservative rather
than perverse, and it pins the design to the natural *joint* manifold rather
than to either margin.

---

## 5. Two methodological findings that generalise beyond this metric

### 5.1 Each correction was right; their conjunction was wrong

`V1'` excludes CA-CA steps > 4.5 Å because 20% of real crystals carry an
unobserved loop, up to 10.07 Å (amendment 14a). `V6` excludes C–N distances
above a 2.0 Å break cut for the same reason (amendment 13c). Both corrections
were correct, and both were necessary — the uncorrected gates rejected 26.7% of
real crystals.

**Their conjunction is a hole.** A generated structure has no unobserved loop:
the model emitted every atom it has. So a chain break in an *arm* is a
pathology our gates agreed in advance to ignore. The `split` adversary is built
out of nothing but that. The fix is one line — apply the break exclusion to the
reference population only — and the lesson is general:

> **A correction calibrated on a reference population can be invalid on the
> population under test, and conjoining two such corrections can open a hole
> neither opens alone.**

### 5.2 The chain-split adversary: a rigorous bound, and my own retraction

TM-score sums `1/(1 + (d_i/d0)²)` under a single rigid superposition, with
`d0 = 1.24(L−15)^(1/3) − 1.8` = 4.195 Å at L = 128. A chain split by *D* Å
places the halves at a relative offset no rigid superposition can absorb, so
for **any** predicted structure `P` whatsoever:

```
TM(P, X_split)  ≤  f + (1 − f)/(1 + (D/d0)²)
```

This is a property of the split structure, not of the prediction — **no refold
and no inheritance required.**

| arm | D | ceiling | measured TM(parent, split) | U1 ≥ 0.80 |
|---|---|---|---|---|
| `split5` | 5 Å | 0.707 | 0.740 | **REJECTED** |
| `split10` | 10 Å | 0.575 | 0.599 | **REJECTED** |
| `split20` | 20 Å | 0.521 | 0.512 | **REJECTED** |
| `split40` | 40 Å | 0.505 | 0.500 | **REJECTED** |

So **`U1` rejects decompaction outright at every distance, including 5 Å.** My
earlier "split20 beats every real arm" is withdrawn as an inheritance artifact.
What survives: `U3`, `U4` and `U5` give **zero** protection against
decompaction (`split20` scores 0.533 on `U3∧U4∧U5` against deposited crystals'
0.500), and the conjunction holds only because of the folding clause — the same
lesson as the permutation nulls, reached by a completely independent route.

### 5.3 SHAPES' published helix attack succeeds or fails purely on TM normalisation

SHAPES states that "the number of clusters can be arbitrarily increased by
generating a single alpha helix with increasing lengths." Reproduced on ideal
poly-alanine helices at L = 32/64/96/128:

- **max-of-chain normalisation** (`tmtools`, what `a7-1.0` freezes): TM = **1.000**
  for every pair. The duplicate-collapse rule correctly reduces the population
  to **one** design.
- **min- or alignment-length normalisation** (Foldseek `alntmscore`, issue
  #147): the same population scores **0.250–0.750** and reads as diverse.

A published attack on diversity metrics is therefore defeated or admitted by a
normalisation convention alone. That is an independent, mechanical reason for
amendment 21i, and it is why the frozen definition names the *implementation*
and not only the threshold. *(Honest limitation: full physical scoring of the
helices failed — FASPR refuses the degenerate backbone. Only the TM half of
this attack is measured.)*

---

## 6. Sensitivity analysis

28 variants across five families (`results/a7_sensitivity.parquet`).

**Kendall τ against the frozen ranking over 8 populations: min +0.571, median
+0.857, max +1.000.** Crystals outrank every real arm in 27 of 28 variants.

**The one that matters: the combination-vs-B4 sign flips in 10 of 28 variants.**

| family | variant | comb − B4 | best real arm |
|---|---|---|---|
| frozen | `a7-1.0` | **+0.046** | comb_i0 |
| A alphabet | `patch_HYD6` | **−0.039** | b4_i0 |
| A alphabet | `patch_HYD7` | **−0.041** | b4_i0 |
| A alphabet | `wpatch_0p2` | +0.016 | comb_i0 |
| A alphabet | `wexp_mass` | +0.052 | comb_i0 |
| A alphabet | `sr_HYD9` / `sr_HYD6` / `wsurf_ratio` | **−0.062** | b4_i0 |
| B Rg slope | `β` = 7.84, 9.65 | **−0.015, −0.027** | b4_i0 |
| C quantile | 1/99, 0.5/99.5 | **−0.027, −0.033** | b4_i0 |

Paired, bootstrapped, on the same 30 parents:

| statistic | comb − B4 | 95% CI |
|---|---|---|
| `patch_HYD9` (frozen) | **+3.533** | [+0.933, +6.233] |
| `patch_HYD6` | **−0.367** | [−1.267, +0.500] |
| `patch_HYD7` | **−0.400** | [−1.367, +0.567] |
| `wpatch_0p2` | +0.820 | [−0.607, +2.238] |
| `wexp_mass` | **+2.090** | [+0.516, +3.659] |
| `sr_HYD9` (enrichment) | **+0.129** | [+0.057, +0.199] |
| `sr_HYD6` | +0.048 | [−0.008, +0.101] |
| `wsurf_ratio` | **+0.089** | [+0.035, +0.146] |

**Verdict: the frozen metric must declare NO SEPARATION between the combination
and B4.** The *count* statistics flip sign on the alphabet; the *enrichment*
statistics are sign-stable but reach significance on only two of four. ALA
fraction is `comb_i0` 0.151 vs `b4_i0` 0.095 vs crystal 0.074 — mechanistically
confirming that the HYD9 gain is substantially an alanine artifact, exactly as
amendment 25 found. Agent 6's complication stands: crystals carry 22.8% ALA in
their own largest patch, so deleting ALA is not obviously right either, which is
the argument for a weighted scale over any binary set.

**Duplicate collapse reported as a curve, not a point** (per Agent 1 /
Proteina Table 13):

| arm | c=0.70 | 0.80 | 0.90 | 0.95 | 0.99 |
|---|---|---|---|---|---|
| `b0`, `b4_i0`, `comb_i0` | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 |
| `dup0` | 1/30 | 1/30 | 1/30 | 1/30 | 1/30 |
| `dup2` | 2/30 | 2/30 | 2/30 | 2/30 | 2/30 |

The real arms contain no near-duplicates at any threshold; the padding arms
collapse at every threshold. The rule is not threshold-sensitive **on this
data**, which is a weaker claim than threshold-insensitivity in general.

### 6.2 Under alphabet-free area statistics the method contrast IS sign-stable

The §6 instability was specific to **residue-count** statistics. Repeating the
paired bootstrap on the alphabet-free, atom-level, SASA-weighted family:

| statistic | comb_i0 − b4_i0 | 95% CI |
|---|---|---|
| `sap_atom_max` | **+0.142** | [+0.045, +0.247] |
| `sap_hyd_max` | **+0.119** | [+0.042, +0.200] |
| `sap_max` | **+0.164** | [+0.074, +0.260] |
| `exposed_hyd_sasa` | **+482.5** | [+198, +753] |
| `sap_mean` | **+0.188** | [+0.098, +0.279] |

All five sign-stable, all five CIs excluding zero — against the count
statistics' flip from **+3.533** (HYD9) to **−0.367** (HYD6). **So Agent 1's
prediction is confirmed: the instability was the alphabet, not the contrast.**

**This does NOT make the combination the winner, and the reason is the heart of
the matter.** These statistics *are* the SAP family — they are `t_A`, the
**aggregation** term. "comb exceeds B4" here means "comb exposes more
hydrophobic area", which is meritorious only relative to where natural sits.
The ladder on `sap_atom_max`:

```
B0 0.341  <  B4 0.494  <  combination 0.637  <  high noise 0.805  <  crystal 0.866
                                                    |                      |
                                      permuted-LD1 null 1.102      AFDB 1.194
```

**`high noise` (0.805) is closer to crystal (0.866) than the combination
(0.637) is** — consistent with amendment 34's finding that the knob alone is
closest to natural. The combination is *second*. So the alphabet-free statistic
resolves the *magnitude ordering* while leaving the *merit ordering* dependent
entirely on the natural anchor, which is precisely the role `t_D`'s
gap-closure shape plays.

**Recommended next step, and it needs no regeneration:** recompute `t_D` on
`hpatch` proper over the existing structures. If the project's gain survives a
peer-reviewed area-weighted statistic, the retraction was a metric artifact; if
it vanishes, the retraction is confirmed by an independent published measure.
Either is worth more than our own strict-set variant. I have **not** done this
and have **not** re-frozen on it — the freeze stands at `a7-1.0`.

### 6.1 The length confound, and why it does not rescue the one real weakness

Agent 1 warned that the length confound would hit the terms in opposite
directions. Measured over the natural reference (L = 56–309, against arms all
at L = 128):

| quantity | rho with L | p |
|---|---|---|
| `largest_patch_free` (**the frozen `t_D` statistic**) | −0.120 | 0.36 |
| `sap_max` (`t_A`) | −0.043 | 0.74 |
| `surf_ratio_free` (the alternative statistic) | **−0.434** | 5e-4 |
| `hb_per_res` (`t_P`) | **+0.552** | 5e-6 |
| `clash30` (in `t_V`) | **+0.343** | 0.007 |
| `rg` (in `t_V`, and the adjustment) | **−0.311** | 0.016 |

**Good news for the frozen choices:** `t_D`'s statistic and `t_A`'s are *not*
length-confounded, and the enrichment ratio — which I had considered as a
replacement — *is*. That is a second, independent reason not to have switched.

**A real calibration defect:** `t_P`'s window floor is inflated by short
natural proteins. Length-matching the reference to L ∈ [100, 160] (n = 16)
moves the H-bond window from `[0.151, 0.603]` to `[0.293, 0.657]`, and
`proj_at_late` sits at 0.234 — *inside* the frozen window, *below* the
length-matched floor. So the frozen `t_P` assigns the project's primary real
artifact a perfect 1.000 when it should not.

**But fixing it does not fix the weakness.** Under the length-matched window
`proj_at_late`'s `t_P` falls 1.000 → 0.620 and `proj_at`'s collapses to 0.007
(correctly flagging its −92% H-bonds). Yet the separation from B0 gets *worse*,
not better: |proj_at_late − B0| goes from 0.061 to **0.010**, because B0's score
falls too.

The reason is not a calibration bug and it is worth stating plainly. **B0 and
`proj_at_late` are different kinds of bad** — B0 has a chemistry deficit at
good physics, `proj_at_late` has a physics deficit at good chemistry — and any
single scalar that weights the two axes comparably will place them in the same
region. **That is an intrinsic limit of scalarisation, not of this
scalarisation**, and it is the strongest version of the published
counter-position's case (§7.1). It is also exactly why the composite is
reported only alongside the full frontier and every individual term: the
composite says "both of these are poor", and only the term breakdown says *how*.

---

## 7. Novelty assessment — deliberately narrow

**What is NOT novel, with citations:**
- The **per-protein-boolean-then-average shape**: Domain Retrieval Rate,
  "Is Retrieval All You Need?" (arXiv:2608.10598, Aug 2026).
- The **per-protein quality composite**: MolProbity's MP score (log-weighted
  clash + Ramachandran + rotamer).
- A **per-protein quality-penalised novelty score** and a **TOPSIS/CRITIC joint
  per-method number**: Scaffold-Lab (PLoS Comput Biol 2026, 22, e1014290).
- The **Pareto frontier** of co-designability against diversity: Reidenbach
  et al., Figure 4. Only collapsing it to a scalar is not published.
- **Conditioning diversity on the designable subset**: standard (La-Proteina,
  Reidenbach). Not ours.
- The **decompaction / degenerate-helix attack**: SHAPES publishes it.

**The nearest unified prior art** is Protein FID (arXiv:2505.08041): population
Fréchet distance over ESM3 structure-token embeddings. Four concrete
differences — no per-protein pass/fail, no yield interpretation, no
physical-validity term, no aggregation term — and its own authors propose it to
*supplement* designability and diversity rather than fuse them.

**What La-Proteina does not do**, which is the strongest part of the case:
co-designability is a *single* condition (all-atom RMSD < 2 Å), diversity is a
Foldseek cluster count on the co-designable subset, and MolProbity validity is a
*separate* population-distribution analysis. Nothing is ANDed per protein.
*(Comparability trap, honoured: their co-designability is all-atom RMSD and our
`scRMSD` is CA-based, so our numbers are never placed beside their published
90% / 68.4%.)*

**What I claim, and no more.** The surviving claim is specifically a
**per-protein joint score of quality and *diversity***, diversity being
intrinsically set-level being what keeps it alive, together with Agent 1's
verification that Genie's F1 terms are both population-level fractions. Within
that, four components:

1. a **non-monotone** diversity term saturating at natural and penalising
   overshoot — required by the permutation nulls, not found published;
2. **Rg-adjusting** a surface-chemistry diversity measure before scoring it —
   Agent 1 found nothing size-normalised in this literature;
3. **SAP inside** an evaluation metric rather than reported beside it
   (Chennamsetty 2009; Ovo's HIC anchor ρ = 0.58);
4. **zero-propagating** composition, empirically necessary (§1.1c).

### 7.1 The published counter-position, engaged

"Is Retrieval All You Need?" argues normatively *against* what we built:
report "designability alongside novelty rather than mixing the two, so that
non-designable structures neither inflate nor are silently excluded," and
criticises "conflating these" granularities.

**We think the counter-position is right in general and wrong in this specific
case, and we now have the measurement to say why** — Agent 2's refold of the
permutation null (scTM **0.188**, pLDDT **40.2**, against its parent's 0.932 /
84.4) closes the last circular step in the argument. The argument is not that
compositing is good; it is that **here the diversity axis is meaningless
unmultiplied by the quality axis.** A random permutation of a protein's own
sequence beats that protein — and beats deposited crystals — on *every*
exposed-hydrophobicity statistic available (§4.1). Reported independently, the
chemistry axis ranks noise above nature. It acquires meaning only conditional
on folding. §3 makes that quantitative: `U4` alone rejects no adversary at all.

Our concession to the counter-position is procedural and total: **the composite
is never reported alone.** All five terms, the full per-arm Pareto frontier,
every raw biological metric and all honest denominators travel with it
(`results/a7_population.parquet`, `a7_summary.parquet`,
`a7_scores_corrected.parquet`). The composite can rank; it cannot conceal.

### 7.2 The two least-defensible constants, flagged as Agent 1 insisted

**`U4`'s patch ≥ 6 and `U5`'s SAP range `[0.143, 1.433]` are chosen, not
derived.** There is no validated threshold, no established natural range for
`SAP_max`, and no false-positive characterisation on de novo backbones in the
literature for either. Worse, **Chennamsetty et al. define SAP from
full-antibody atomistic MD, averaging exposure over a trajectory, not from a
single static structure** — so `SAP_max` on one generated backbone already
departs from the published method, and at least one antibody study found SAP
reduction did not track reduced aggregation. Ovo's ρ = 0.58 validates
SAP-as-a-concept on clinical antibodies, **not our single-structure variant.**
Korbeld et al. report SAP as a distribution and never as pass/fail; the
thresholding step is ours to own. `[0.143, 1.433]` is the observed range over
60 natural structures and nothing more.

`§3` is the mitigation: `U5` is the only clause that rejects the aggregation
adversaries, so the term earns its place empirically even though its threshold
is conventional.

---

## 8. Is this framework a contribution in its own right?

**Qualified yes, at exactly the width defended in §7 and no wider.**

The case does not rest on the composite being a good number. It rests on three
things the construction produced that are independent of it:

1. **Four published or protocol metrics are demonstrably gameable on our own
   data**, each by a different mechanism, each with the mechanism identified:
   monotone axes (hypervolume), structural-only diversity (F1, novelty),
   zero-cost duplication (compute-normalised), and reference-population
   calibration leaking into the test population (the `U1..U5` break hole).
2. **The axes cannot be reported independently in this domain**, and that is
   now measured rather than argued: the chemistry axis ranks a random
   permutation above deposited crystals.
3. **A worked metrology failure.** A plausible, pre-registered,
   physically-motivated metric produced a confident result that dissolved under
   an alphabet change. We reproduce the dissolution inside the composite
   (§6) and the composite's correct output is *no separation*. A metric that
   reports "I cannot resolve this" where a thresholded test reported p = 0.19
   and a continuous test reported p = 0.0073 is doing its job.

**Against it, honestly:** the architectural shape is published; the quality
half is published; the frontier is published; two of five thresholds are
conventional; `t_D` remains alphabet-dependent, which is a defect in `a7-1.0`
and not something to patch post hoc; and the composite fails to separate
`proj_at_late` from B0. With n = 30 per arm the metric resolves
natural-vs-generated and real-vs-adversary comfortably and
**method-vs-method not at all.**

The defensible framing is therefore **not** "we propose a new score." It is:
*evaluation of all-atom generative protein models currently has no measure of
surface chemistry, every candidate we could construct or find is gameable in a
specific identified way, and here is the conjunction that survives twelve
adversaries plus the demonstration that its diversity clause — the one the
science rests on — is the clause that protects against nothing.*

---

## 9. Files

| path | contents |
|---|---|
| `results/a7_metric_frozen.json` | **the frozen definition, every constant** |
| `scripts/a7_panel.py` → `results/a7_panel.parquet` | per-protein panel, join verified by key on `identity_to_ld1` |
| `scripts/a7_adversaries.py` → `a7_adv_*.parquet/npz` | the adversary battery |
| `scripts/a7_metric.py` → `a7_summary.parquet`, `a7_scores.parquet` | all six candidate metrics |
| `scripts/a7_alphabet.py` → `a7_alphabet.parquet` | alphabet sensitivity, permutation nulls |
| `scripts/a7_sensitivity.py` → `a7_sensitivity.parquet` | 28-variant sweep |
| `scripts/a7_corrected.py` → `a7_scores_corrected.parquet`, `a7_population.parquet` | Agent 2's correction applied; population aggregates; M4 |
| `scripts/a7_helix.py` → `a7_split_tm.parquet` | SHAPES' helix attack; TM ceiling derivation |

## 10. Owed, and not done

- **Agent 2's refold of the four sequence adversaries** — *partially landed,
  and it settles the circularity.* `scram_rand`, the verified
  composition-preserving permutation of B0's own sequence, refolds at
  **scTM_indexed 0.188 and pLDDT 40.2** (n = 4 of 10). Its parent sits at
  0.9319 / 84.4. So the permutation null that **beats deposited crystals on
  every exposed-hydrophobicity statistic we have** (§4.1) collapses completely
  on folding, and `U1`/`U2` reject it by a wide margin.
  **The §7.1 defence is therefore no longer circular: it is measured.** The
  chemistry axis genuinely acquires its meaning only conditional on folding,
  and the conjunction is what supplies that condition. Still owed: the
  remaining 6 replicates and the three other sequence adversaries, whose
  quality stays recorded as `UNMEASURED` rather than inherited.
- **Full physical scoring of the helix adversary** (FASPR refuses the backbone).
- **Length stratification — now partly measured, §6.1 below.**
- **An alphabet-invariant `t_D`.** Agent 5's `wexp_mass` is the right shape but
  is *also* beaten by the permutation null (§4.1), and so are atom-level area
  statistics (§4.1a) — so no statistic escapes the paired null, and that is now
  understood rather than open (§4.1a). What remains genuinely owed is
  recomputing `t_D` on Rosetta's `hpatch` proper, which §6.2 shows should
  stabilise the method contrast; it needs no regeneration and I have not done
  it.
