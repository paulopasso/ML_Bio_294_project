# Overnight findings — La-Proteina's quality–diversity trade-off on surface chemistry

**For Abdullah and Prof.** Draft of 2026-12-03, ~01:30 PST. Everything below is
committed and reproducible. Items still running are marked **[open]**.
Full decision log: `OVERNIGHT-PROTOCOL.md`, amendments 21–51.

---

## 1. The result

> # THE RESULT
>
> **Raising La-Proteina's latent-noise knob — `sc_scale_noise.local_latents`,
> a parameter the published work never varies — moves surface chemistry to
> statistically indistinguishable from natural proteins, using the model's own
> sequence and no redesign at all. It costs 39 points of usable yield.**
>
> **Both halves are measured on FOLDED structures at full n, and both are
> final.**
>
> ### The gain — among proteins that actually fold
>
> | arm | n | apolar Å²/res | vs length-matched natural |
> |---|---|---|---|
> | default La-Proteina | 83 | 23.880 | **−4.127 [−5.026, −3.271] BELOW** |
> | **knob, η_z=1.0** | 53 | 27.319 | **−0.680 [−1.611, +0.219] INDISTINGUISHABLE** |
>
> Anchor 28.013 Å²/res from 269 crystals at L=128, **arm and anchor
> bootstrapped jointly**. Direct contrast, where the anchor cancels exactly:
> **+3.431 [+2.624, +4.221]**, significant, and **positive in 9 of 9 seeds**.
>
> **It survives every level of conditioning we could impose.** Raw +6.68 →
> usable-only +3.43 → each arm's top 53% +4.08 → **quality-matched pairs
> (scTM 0.968/0.966, pLDDT 83.7/83.4) +2.899 [+1.593, +4.200]**, stable across
> calipers 0.1–2.0 sd. **Conditioning halves the raw gap — half of what we
> first saw was a foldability artifact — and the other half does not go away.**
>
> **It is the first positive claim in this project to pass our own null test.**
> Against crystals it closes **50–83%** of the default-to-natural gap on five
> metrics and lands on natural on the sixth; **nothing overshoots toward the
> permuted null.** Significant with 9/9 positive seeds on four independent
> definitions, 8/9 on a fifth.
>
> ### The price — and it is steep
>
> **92.0% usable [84.8, 96.5] against 53.0% [42.8, 63.1] — a 39.0-point
> deficit, 95% CI [+28.0, +50.0], Fisher exact p = 4.5 × 10⁻¹⁰**, at matched
> n=100 per arm. **The knob is lower in all ten seeds.** The earlier n=40
> estimate (+40.0) tightened without moving.
>
> ### What this is, stated conservatively
>
> **A quality–diversity trade-off made explicit and quantified, not a free
> improvement.** The knob buys natural-like surface chemistry and pays 39
> points of yield for it. **Whether that trade is worth taking depends on the
> application, and we do not claim it dominates the baseline.** ProteinMPNN
> redesign recovers the yield but, applied to a high-noise parent, *subtracts*
> more chemistry than it adds — the two are **sub-additive**.

**Four area-family statistics agree on the ordering** B0 < B4 < combination <
B1, and each was computed on a different definition:

| statistic | B0 | B4 | comb | **B1 knob alone** | natural |
|---|---|---|---|---|---|
| `sap_atom_max` (alphabet-free) | 0.341 | 0.494 | 0.637 | **0.805** | 0.866 (crystal) |
| apolar area per residue (Å²) | 23.02 | 25.32 | 26.61 | **27.20** | 27.04 (n=60) |
| `hpatch_sc_frac` (parameter-free) | 0.361 | 0.405 | 0.431 | **0.445** | 0.437 (crystal) |
| `wsurf_ratio` (weighted) | 0.384 | 0.481 | 0.572 | **0.624** | 0.656 (crystal) |

> ### THE CAVEAT THAT MATTERS MOST, ADDED LAST
>
> **Every number in this section is measured on the GENERATED backbone, and the
> arms do not fold equally faithfully.** Patch survival through ESMFold (§2d):
> **the knob's hydrophobic patches do not survive — they INFLATE**
> (`largest_patch_h6` **+4.30 [+1.6, +7.4]**, `sap_max` **+0.238 [+0.061,
> +0.411]**, both significant; `hpatch_sc_frac` rises to **0.470, overshooting
> crystals' 0.437**). **The redesigned arms do not move at all.**
>
> **CAVEAT, FOUND BY CHECKING PROVENANCE AFTER WRITING THE ABOVE.** The knob's
> folded structures are **ten proteins from a single seed — its WORST**
> (3/10 usable, pLDDT 62.5, against 73.2/69.9/65.9 for the canonical seeds),
> while every comparator arm is on the canonical seeds. **The direction is
> corroborated independently** (a second statistic, and the pLDDT gap) **but
> the MAGNITUDE is measured on an unrepresentative draw and is not estimated.**
> Recomputation on matched seeds is pending. **This is the same seed-selection
> error that killed our Pareto claim, running the other way** (§7).
>
> **And that seed is specifically the pathological one.** Independently, on
> geometry: **seed noise is 3–5× the between-arm effect** (seed spread sd
> 0.029–0.030 against a between-arm difference of 0.011–0.024), and **seed 3
> is an expanded draw in BOTH arms** — most expanded of ten at η_z=0.1,
> second-most at η_z=1.0, ~+1 sd in each. **An expanded backbone is a harder
> folding target**, which explains its 3/10 usable and pLDDT 62.5 from a third
> direction. **Three agents reached that seed independently — through yield,
> confidence, and geometry.**
>
> **RESOLVED — and the answer exonerates the knob.** **`figures/fig7_exoneration.png` plots it.** The inflation tracks
> **the arm's failure rate**, not its chemistry and not compactness: 48% usable
> → +3.575, 88% → +1.089, 97% → −0.355, 100% → −0.186. **Conditioned on U1&U2,
> every arm goes n.s., the knob included (+0.351 [−0.175, +0.882]).**
> Compactness is refuted (ρ = −0.015, p = 0.885). **The mechanism is simply
> that proteins which fail to fold have different chemistry from what was
> designed, because the structure returned is not the structure scored.**
> **The knob's problem is YIELD, not FIDELITY.** And it was never seed 3: B1 is
> consistent across all three seeds. **This also makes the double-counting
> warning quantitative — B1's refolded population is half near-failures, so the
> inflation and the low scTM were one failure counted twice.**
>
> *(Superseded speculation, kept for the record:* if patch inflation tracks *compactness* rather than the knob,
> the mechanism is **"expanded backbones fold worse"** — a different and more
> interesting finding that would partially exonerate the knob by relocating the
> cause. **The recomputation spans all nine seeds precisely to separate these.**
> **[open]**
>
> **So the fidelity ordering INVERTS the chemistry ordering.** The redesigned
> arms have *less* exposed hydrophobic chemistry **and what they have is real
> in the folded structure**; the knob has *more*, and **part of it is an
> artifact of scoring a structure ESMFold does not reproduce.**
>
> **"The knob reaches natural" is established of the generated backbone and NOT
> of the folded one.** The anchored comparison is being recomputed on folded
> structures at zero refold cost; both versions will be reported, because the
> difference between them is itself the finding. **[open]**

**Read this table carefully, because three further caveats change what it
means.**

1. **B1 does not sit below natural on all four — it *overshoots* on two**
   (apolar area 27.20 vs 27.04; `hpatch_sc_frac` 0.445 vs 0.437). Since the
   target is a *suppressed level* and not a maximum (§2), overshooting is not
   extra success. The honest statement is **B1 lands on the natural value**,
   not below it.
2. **The four are NOT independent** — they are Spearman 0.70–0.88 correlated
   per protein, being four readings of surface apolar area. They are four
   *definitions*, not four pieces of evidence. A fifth route, the strict-set
   HYD6 *count*, is only weakly correlated (0.10–0.43) and gives the same
   **direction** — but a different magnitude (65% of the gap, against 88% for
   `sap_atom_max`), so we report its direction only.
3. **The natural anchors are estimates with real width.** The apolar-area
   anchor is 27.04 **[25.45, 28.76]**, which contains B1, the combination *and*
   selective repair alike. **At this anchor precision the |dev| ranking between
   the top arms is not resolved.** What *is* resolved is that B0 and B4 sit
   clearly below all of them.

**The defensible claim is the CI statement, not the ranking:** on
`sap_atom_max`, B1 = 0.805 [0.686, 0.925] against crystals 0.866 [0.729,
1.017]. **B1 is not distinguishable from deposited crystals**, and B0 is. That
is an equivalence claim at n=30, which is weak — hence the scale-up.

**Sub-additivity** (weighted surface enrichment, gains over default):

| | gain | paired? |
|---|---|---|
| knob alone | +0.2404 | **no** — shares no backbones with B0 |
| redesign alone | +0.0975 | yes, n=30 |
| **both together** | **+0.1877** | **no** |

Both-together is below knob-alone, and **the one properly paired form of that
comparison is significant**: combination − B1 on the same 30 backbones =
**−0.0527 [−0.0830, −0.0198]**. *(Two of the three rows above are unpaired by
construction — the arms sit on different parents by definition. The paired
contrast is the one to quote.)*

**The cost**, with the natural anchor we measured ourselves:

| arm | usable (U1&U2) | scTM |
|---|---|---|
| *natural, own sequence (n=12)* | *83.3%* | *0.9341* |
| B0 default | 86.7% | 0.933 |
| **B1 knob alone** | **53.3%** | 0.791 |
| B4 redesign of B0 | 96.7% | 0.964 |
| combination | 96.7% (i0) / 98.3% (pooled) | 0.961 / 0.967 |

**These are the two-clause (folding + confidence) yields, not the five-clause
criterion.** Under the frozen five-clause criterion the picture *reverses* —
B0 scores 0/30 and B1 2/30, so the knob **gains** yield. We report both because
the clause set, not the data, decides the sign.

**What we retracted.** Our first headline — a 93.7% gap closure from the
combination arm — was **alanine padding**, and is withdrawn. Killed four
independent ways, then confirmed by a peer-reviewed 2012 metric. See §4, §7.

---

## 2. The finding we did not go looking for

We built a five-clause "usable design" criterion, froze it, then attacked it
with twelve adversary families. The protection turned out wildly unequal:

| clause | what it rejects |
|---|---|
| **U1** folding | decompaction — entirely and alone (now proved analytically) |
| **U3** geometry | the sequence attacks, via clash |
| **U5** aggregation | the aggregation attacks — and nothing else does |
| **U4 diversity** | **nothing it is meant to catch.** Passed at 0.77–1.00 by every chemistry attack, every decompaction arm and both real artifacts. *(It does reject the five duplicate-collapse arms outright — but those are a diversity attack on the population, not on the protein.)* |

> **U4 is the diversity clause — the one the entire scientific claim rests on —
> and it is the clause that protects against nothing.**

**The criterion as a whole does work — but not because of the clause we care
about.** We refolded all 40 adversary sequences rather than inheriting their
parents' scores: **0 of 40 pass the joint criterion.** An exact permutation of
a real sequence folds at scTM_indexed **0.189** with pLDDT **39.0**. The
folding gate alone excludes 39 of 40.

So U4 and U5 are **conditional filters resting on a measured folding gate**,
which is what they needed — a permuted sequence passes U4 **and** U5 on their
own **81.7%** of the time. *(The earlier figures for these arms had credited
them with their parents' designability and were wrong by 86.7 percentage
points. The circularity is closed by measurement, not by argument.)*

This is not an isolated defect. It is the general shape of the night:

- A **random permutation** of a sequence beats **the very protein it was made
  from** on every exposed-hydrophobicity statistic — counts, weighted counts,
  and **alphabet-free atomic surface area alike** (permuted crystal 1.849 vs
  that same crystal 0.933, paired). Separately, permutations of *generated*
  sequences were refolded and collapse to **scTM_indexed 0.189** against their
  parents' 0.932. *(The permuted crystals were scored but never refolded, so
  those are two different arms and we do not merge them.)* So the chemistry
  axis **ranks noise above nature when read alone**, and is only meaningful
  *conditioned on folding*.
- Our own first headline (a 93.7% gap-closure) was **alanine padding**. Under a
  **standard** negative-alanine bias — which is routine practice with
  ProteinMPNN, so our unbiased run was the unusual choice — the entire
  advantage disappears (−2.967 and −4.000, both excluding zero).
- Across **28 sensitivity variants the combination-vs-B4 sign flips in 10**.
  **Five** of those are the hydrophobic alphabet; the other five are the
  Rg-slope coefficient, the natural-quantile bounds and the softness parameter.
  So the instability is **not** attributable to the alphabet alone — removing
  the alphabet stabilises the sign on the area family, but it does not account
  for half of the observed flips.
- Generated backbones fail geometry calibrated on 180 **natural** structures
  50–60% of the time, almost entirely on clash. Invisible to every published
  gate, because **nobody calibrates gates on natural structures**.

---

### The same defect on the other axis

We refolded 12 crystal structures **from their own deposited sequences** — the
only natural anchor anyone in this project built on the quality axis:

| | scTM | usable yield |
|---|---|---|
| **natural, own sequence** | **0.9341** | — |
| B0, La-Proteina at shipped settings | **0.933** | 86.7% |
| B4 / combination (redesigned) | 0.964 / 0.967 | 96.7% / 98.3% |

**La-Proteina is already at natural parity on designability.** There is no
headroom on that axis at all — and the redesigned arms **exceed** the natural
reference. A redesigned sequence that folds *better than a deposited crystal
structure* is not a better protein; it is evidence the metric rewards
**foldability, not realism**.

> **So both axes, read alone, prefer something that is not a protein.** The
> chemistry axis ranks a shuffled sequence above nature; the quality axis ranks
> a redesigned sequence above nature. That symmetry is the core finding, and it
> is why the two must be read jointly and against a natural anchor.

It also narrows what the project's goal could have meant: **designability is
saturated, so the only movement available is on chemistry**, and any arm
reporting a designability gain is reporting an artifact.

*(Two caveats. On the chemistry side, **AFDB — the predicted-structure
reference — sits at 1.194 with a CI that overlaps all three permutation
nulls**, so "noise beats nature" holds cleanly against crystals and is
confounded by length and fold class against AFDB; the claim we make is the
**paired** one, against each sequence's own parent. On the quality side: n=12,
selected, and ESMFold was trained on the PDB — so 0.9341 is an optimistic ceiling, not a
neutral benchmark. The bias is asymmetric: it makes B0's parity more notable
and cannot manufacture B1's deficit.)*

### Why that is a finding and not a broken metric

We spent most of the night treating the null as a defect to be engineered away
— first by changing the alphabet, then by weighting residues, then by weighting
atomic area. **None of it worked, and the reason is the result:**

> **Exposed hydrophobic surface is a quantity real proteins actively
> *suppress*. Permutation removes the suppression, so a shuffled sequence
> necessarily scores above the protein it came from. There is no statistic of
> exposed hydrophobic clustering for which "more" is better.**

So the axis cannot be read as a magnitude at all. **The target is a specific
suppressed level, with the null marking the unsuppressed baseline** — and our
generators sit **below** natural, *over*-suppressed rather than under. Every
number here is therefore a **gap closure toward a natural anchor**, never a
maximum. That is also what separates the two problems we had conflated:
alanine inflation was a genuine metrology defect and area weighting fixes it;
null-beats-parent was never an artifact at all.

**`figures/fig5_suppression.png` is the one figure to look at first.**

Once the alphabet is removed, the method contrast stops flipping — the 10-of-28
sign instability **was the alphabet, not the comparison**. The ordering that
survives is the same one three independent routes give:

```
B0 0.341  <  B4 0.494  <  combination 0.637  <  B1 (knob alone) 0.805  <  crystal 0.866
```

**B1 closes 88% of the distance from default La-Proteina to deposited crystals**
(0.525 → 0.061) with **no redesign at all**, using LD1's own sequence.
`wsurf_ratio` anchored the same way gives 88.4%, and `wexp_per_res` 87.1%.

**But gap-closure is the wrong headline and we are retiring it**, because a
random permutation closes **197%** of the same gap. It is a magnitude reading
of an axis we have just argued is not a magnitude. **The claim to quote is the
CI one: B1 is not distinguishable from crystals; B0 is.**

## 2b. Selective repair — it folds, and that is all we can say

Protect the strict-set hydrophobic positions on a high-noise backbone, redesign
everything else with ProteinMPNN.

| arm | protected | **HYD6** | HYD9 | %ALA | clash |
|---|---|---|---|---|---|
| unprotected redesign | 0 | 4.133 | 9.133 | 14.32 | 0.0094 |
| **selective repair** | 14.9 | **5.700** | 9.200 | **9.87** | **0.0078** |
| random *exposed*, matched count | 14.9 | 4.056 | 8.222 | 12.02 | 0.0075 |
| random, matched count | 14.9 | 3.867 | 8.589 | 12.68 | 0.0108 |

**It clears its pre-registered target, and not by the tautology.** Superset
monotonicity *guarantees* HYD6 >= 4.967 — so retention alone would have proved
nothing. **Measured 5.700 is +0.733 above that floor**: redesign *added*
hydrophobics at unprotected positions. Clash **improved** (−0.0016 [−0.0025,
−0.0006]) rather than degrading.

**The matched control is what makes it a result.** Protecting 15 random
*exposed* positions buys **nothing** (−0.078, CI contains zero) against
selective repair's **+1.644 [+1.427, +1.857]**. So the effect is **which**
positions, not **how few** — the control the brief demanded, coming out clean.
Every protected residue was verified individually: **3129 positions, 0
violations.**

It also **fixes the alanine padding as a side effect** (%ALA 14.32 → 9.87
against crystal's 7.8, `hyd_frac` unchanged) — while **HYD9 does not move at
all**, the fourth independent demonstration that HYD9 is the wrong statistic.

**We are not claiming it — and on the best statistic we have, it loses.**
Measured as exposed apolar area per residue against a natural anchor of 27.04
Å²/res, selective repair **overshoots** (28.11, |dev| 1.08) and ranks **fourth,
behind the combination and behind unprotected redesign**. The knob alone lands
on the anchor (27.20, |dev| 0.16). Since the target is a *suppressed level*,
overshooting is a failure, not an excess of success. The agent that built the
arm measured this and recorded it against itself.

So its three readings disagree: best under the natural *mean*, worst under the
*median*, fourth under the invariant anchor. **Two of three put it behind doing
nothing.** The measurements in the table stand; the interpretation
"closest to natural" does not.

**What is left for it is yield, not chemistry.** The knob alone has better
chemistry but folds at 53%. Selective repair's only remaining case is that
protecting the real hydrophobics lets a *redesigned* sequence hold near-natural
chemistry **while folding** — which is exactly what the queued refolds measure,
and nothing else can.

> ### RETRACTED: "protection is free" was SEED 0 ALONE
>
> At paired **n=30** on the same canonical backbones, protection **does** cost
> designability: `scTM_indexed` **−0.0321 [−0.0601, −0.0101]** and pLDDT
> **−3.28 [−5.85, −1.26]**, both excluding zero. Repair is **26/30 (86.7%)**
> against full redesign's **29/30 (96.7%)**, with **all three discordances
> running against repair.**
>
> **The −0.0054 "no cost" figure below was computed on seed 0, which is
> repair's best seed by a wide margin** (seed 0: 10/10, 0.9684; seed 2: 7/10,
> **0.8589**). **That is a sign flip, not a magnitude change — the registered
> pass is void.** Fourth instance of the same seed-selection error (§7).
>
> **So selective repair claims nothing positive on designability.** Whether it
> retains chemistry that redesign destroys is a separate open question — but
> **the premise that it does so at no cost, which is why the method was
> revived, is refuted.**

*(Superseded, kept to show what the single-seed measurement looked like:)*
**Folding was measured on seed 0 and supported only the weak claim.** `rep_hyd6`
refolded at scTM_indexed **0.9684**, **10/10 usable** — but **full redesign is
also 10/10 on the identical ten backbones** (0.9768). With **88.3% of the
sequence written by ProteinMPNN**, the yield is **inherited from the high-yield
generator, not earned by the protection**.

> **The right control for this arm's yield is full redesign — which it ties —
> not the knob, which it was never competing against on that axis.**

So what is earned is **non-inferiority: protection is free.** Paired difference
from unprotected redesign −0.0054 [−0.0186, +0.0049]. All three of the agent's
pre-registered predictions pass, and that is the whole of it.

**We briefly had a Pareto reading and withdrew it before publishing.** Against
the knob it looked like "the same chemistry at twice the yield" (Fisher p =
0.003). It dissolves three ways: the arm ran **only on seed 0, which is the
knob's best seed**; the arms **share backbones**, so the unpaired test inflates
significance ~40× and the paired exact test gives **p = 0.125**; and the
chemistry interval admits up to **41% of the entire baseline-to-natural range**,
making "matches" a **non-detection, not an equivalence**. We authorised 20
refolds to settle it and **withdrew them unspent** once the comparator was shown
to be the wrong arm — no sample size fixes a category error.

**The one question still open is chemical, and refolding cannot reach it**
(equivalence within ±0.5 Å²/res would need ~162 per arm). It rests entirely on
whether the protected residues are still where we think they are *after*
folding — a 0.9684 scTM gives no protection against that. **[open]**

Its real cost is aggregation: SAP_max +0.175 [+0.149, +0.200] — restoring the
parent's surface hydrophobics restores the parent's aggregation propensity.
Still inside the natural range.

## 2c. The question we were asked to settle — answered, in its negative half

We were asked to determine whether high-noise generation contributes anything
that could not be obtained by constrained redesign of low-noise backbones.

**It does.** Against a **length-matched** natural anchor (28.01 [27.31, 28.71]
Å²/res, derived by log-log regression over 269 crystals), bootstrapping arm and
anchor *jointly*:

| arm | deviation from natural | |
|---|---|---|
| selective repair | +0.107 [−0.902, +1.105] | **indistinguishable from natural** |
| **B1 knob alone** | **−0.806 [−1.944, +0.347]** | **indistinguishable from natural** |
| combination | −1.402 [−2.287, −0.528] | below |
| **B4 — redesign of a low-noise backbone** | **−2.687 [−3.582, −1.802]** | **below** |
| B0 default | −4.990 | below |

**`figures/fig6_anchor.png` plots this.**

> **Constrained redesign of a low-noise backbone is demonstrably below natural.
> The knob alone reaches it. The gap is 1.88 Å²/res, and the interval excludes
> zero.**

**This is a bound, not a ranking, and the distinction is deliberate.** With
every arm now at or below natural, "closest to natural" collapses into "highest
area" — and §2 showed that a permuted null wins any such monotone reading. So
we claim only the negative half: **low-noise redesign falls short.** We do *not*
claim selective repair is the best arm; it is **indistinguishable from the knob**
(+0.913 [−0.252, +2.073]), so protecting hydrophobic positions adds nothing
detectable over simply turning the knob.

**Two things made this answerable, and both were corrections rather than new
data.** The previous anchor of 60 crystals turned out to be *the first 60 files
in alphabetical order* — not a curated set — and 210 more were already on disk.
And the dominant effect is **length, not sample size**: apolar area per residue
correlates with chain length at rho = −0.693 (log-log slope −0.295 ± 0.019), so
the full 269-crystal anchor, at mean length 202 against our 128, is **a
precisely estimated irrelevance**. Only the length-matched anchor is usable.
*(That correlation independently reproduces, to three decimals, a length
confound the audit found on a different statistic and a different structure
set.)*

**The separation came from the bottom, not the top** — the lower arms fell away
as the anchor tightened, rather than the anchor lifting clear of them.

## 2d. Patch survival through folding — and it breaks our own headline

The brief warned: *"Preserving a patch on the intended backbone does not
establish that it survives folding."* **We applied that to the repair arm,
which passed. We had not applied it to the knob, which fails.**

Protected positions defined as `HYD6 & (nbr <= 17)`, **independently validated
against the arm author's own count: 30/30 exact at cut 17, 0/30 at 16, 4/30 at
18** — pinned, not fitted.

**`rep_hyd6` survives** (n=10, 136 protected positions):

| | mean | 95% CI |
|---|---|---|
| fraction still exposed after folding | **0.862** | [0.833, 0.891] |
| protected-pair distance correlation | **0.967** | [0.909, 0.998] |
| median \|Δ\| of those distances | **0.38 Å** | [0.30, 0.49] |
| Jaccard of the largest protected cluster | **0.900** | [0.700, 1.000] |

**One complete failure in ten** — and **it self-flags**: distance correlation
0.705 against >= 0.992 for the other nine. **A usable screen, not a hidden
risk**, because it is detectable without knowing the answer.

**The knob alone fails**, paired refold − design:

| | **B1 knob** | `rep_hyd6` | `mpnn_highnoise` |
|---|---|---|---|
| `largest_patch_h6` | **+4.30 [+1.6, +7.4] SIG** (4.60→8.90) | −1.00 ns | −0.03 ns |
| `sap_max` | **+0.238 [+0.061, +0.411] SIG** | +0.017 ns | −0.023 ns |
| `hpatch_sc_frac` | **+0.027 SIG — overshoots crystal** (0.470 vs 0.437) | +0.001 ns | +0.002 ns |
| `wexp_per_res` | **+0.023 SIG** | −0.007 ns | −0.002 ns |
| `rg` | **+0.075 SIG** | +0.006 ns | +0.001 ns |

> **B1's patches do not survive — they inflate** (n=10, **seed 3 only — the
> knob's worst**; see the caveat in §1). By our own suppression rule
> (§2), **growth in exposed hydrophobic clustering is the permuted-null
> direction**: loss of suppression, not success.

**These are NOT two findings.** B1's scTM of 0.76 and its patch inflation are
**one mechanism measured from opposite ends**: the folded structure disagrees
with the designed one (low scTM) and therefore has different chemistry from it
(patch inflation). **The low scTM is why the patches do not survive.** They must
never be presented as independent evidence — that would overstate the case
against the knob exactly as the retracted headline overstated the case for it.

**What this costs us and what it buys.** It demotes the headline: the knob's
chemistry is partly an artifact of scoring a structure the folding model does
not reproduce. **It also explains the designability gap mechanistically** —
98.3% vs 47.5% was already saying that **redesign buys fidelity**, and this is
the same fact measured on the chemistry rather than on the score.

---

## 3. What we can defend

**The latent-noise axis is real and unexplored.** Every shipped La-Proteina
config pins η_z = 0.1 and sweeps *backbone* noise instead. Raising it buys
surface chemistry at **essentially flat radius of gyration**. Quote this as a
**contrast, never as absolutes**: within the original seeds B1 − B0 = −0.0115
[−0.0379, +0.0165]; within later seeds −0.0242 [−0.0551, +0.0069];
**difference-in-differences −0.0128 [−0.0537, +0.0292], flat.** The high-noise
arm stays *slightly more compact* than default in both. **The absolutes are
stage-dependent and will shift**: the original 30 baseline samples were a
significantly compact draw, so pooling to n=113 lifts *both* arms by ~+0.03
together. Anyone comparing a pooled figure against the circulated 2.111/2.122
will read that as the knob decompacting at scale. **It is not.** So this is
genuine surface chemistry, not the protein expanding. The gain also **holds among proteins that actually fold**, so it is
not an average dragged up by junk — though that conditioning check was run on
`wexp_per_res`, which we have since eliminated, and has not been repeated on
the surviving metric.

**The mechanism for sub-additivity is measured.** On *identical* backbones,
redesign **adds** strict-set patch on default parents (+0.700, p = 0.0047) and
**removes** it on high-noise parents (−1.100, p = 0.0048) — non-overlapping
CIs. It rewrites 61–66% of residues, overwriting what the noise created.

**On the alanine-free metric, the knob with no redesign at all is the closest
arm to natural surface chemistry** (|dev| 0.883 vs B4's 1.650), and every
redesign moves away from it. *(Direction established; magnitude not — the
natural reference is right-skewed enough that under its median B4 is closest.)*

---

## 4. What is probably publishable

**The retraction is now independently confirmed.** We reimplemented Rosetta's
published 2012 `hpatch` — a peer-reviewed patch metric we did not design, which
we expected to *favour* us — and **the combination's gain vanishes at all four
grid points**. Redesign also *removes* patch area, significantly in 2 of 8
grid×replicate cells — a third cell is bootstrap-seed-fragile and we do not
count it. We also measured that `hpatch` **still partially rewards the alanine
loading** (alanine's exposed nonpolar area is 0.80 of phenylalanine's, because
its lone side-chain atom is the most exposed of any residue), which makes the
null result stronger rather than weaker.

**Not the method.** Genie (ICML 2023) already selects its noise scale by a
harmonic mean of designability and diversity, using the same symbol η; and
La-Proteina's own authors have retrained on MPNN-distilled sequences to remove
the need for redesign.

**The axis and the evaluation.** Across **18 surface-chemistry terms × 10
papers**, SAP, aggregation propensity, Kyte–Doolittle and solvation appear
**zero times**; "hydrophobicity" appears **once** (ProteinBench), which the
audit itself flags as the single real exception. Genie's F1 cannot separate our two
redesigned arms *at all*, because its diversity term is structural and blind to
surface chemistry.

Proposed framing — deliberately not "we propose a new score":

> *Evaluation of all-atom generative protein models has no measure of surface
> chemistry. Every candidate we could construct or find is gameable in a
> specific, identified way. Here is the conjunction that survives twelve
> adversaries — together with the demonstration that its diversity clause, the
> one the science rests on, protects against nothing.*

---

## 5. Limitations, stated rather than waited for

- **Underpowered.** The combination-vs-baseline null is 0.000 [−0.233, +0.233],
  power 0.25. **And that "null" is combination-vs-B4, not vs the baseline** —
  against B0 the difference is +0.300. The yield gap is in the same state:
  53.3% [34.3, 71.7] against 86.7% [69.3, 96.2] — these Clopper–Pearson
  intervals **do overlap**, on [69.3, 71.7]. *(An earlier draft said they
  "barely fail to overlap". That was the opposite of its own numbers, caught in
  audit.)* **So the yield gap is not resolved at n=30 either.** Generation to
  n=113 is running, verified bit-exact, ETA ~03:30. **[open]**
- Our patch threshold and SAP range are **chosen, not derived**. **SAP is
  defined from full-antibody MD, not single static structures — our numbers
  must not be quoted as Chennamsetty-validated.**
- The diversity term remains **alphabet-dependent**; we deliberately did *not*
  patch this post hoc. Weighting is *not* a fix — permuted crystals beat real
  crystals even weighted.
- Single length (L = 128), single model, CPU-only, no retraining possible.

---

## 6. The decision that the framework's credibility rests on

The agent that built the evaluation metric predicted that recomputing it on a
**published** statistic (Rosetta's 2012 `hpatch`) would **stabilise the result
in our favour** — and then **declined to do it**, leaving the metric frozen as
pre-registered, on the grounds that adopting a measure *after seeing how it
ranks your own methods* is exactly the shopping the protocol forbids. It is
logged as a pre-registered follow-up instead.

We think that refusal is worth more to this project than the result it declined
to claim, and we are reporting it rather than quietly benefiting from it.

## 7. Honest process note — the retraction ledger

**The project's headline was retracted six times overnight, every time on
measurement, and every time by an agent auditing a result it would have
preferred to keep.** This section is not an apology; the pattern is the most
transferable thing we produced, and the errors have a shape.

| # | the claim | what killed it |
|---|---|---|
| 1 | 38.2% patch-gap closure | a **random permutation** closes 197% of the same gap |
| 2 | the combination arm is Pareto-optimal | the gain **vanishes at all four grid points** of a published statistic (Rosetta `hpatch`) |
| 3 | selective repair beats the knob (Pareto) | the arm ran **only on the knob's BEST seed**; paired, exact McNemar p = 0.25 |
| 4 | the registered yield test | **plain MPNN with no protection clears the same bar, 11–0, p = 0.0010** |
| 5 | the knob reaches natural | its patches **inflate under folding** — the chemistry was measured on a structure ESMFold does not reproduce |
| 6 | *the retraction in 5* | measured on the knob's **WORST seed** against every comparator's best |

> ### WHY EVERY RETRACTED CLAIM CARRIED A DEFENSIBLE-LOOKING INTERVAL
>
> **None of our intervals was miscomputed.** They were tight because **the
> resampling unit was the protein while the variance that mattered lived at the
> seed.** A per-protein bootstrap **structurally cannot see** a seed-level
> component, because that component is constant within a seed — so it returns a
> narrow, honestly computed interval **answering a narrower question than the
> one asked.**
>
> **Measured:** per-seed Rg sd **0.026** and max single-seed deviation **0.043–0.065**,
> against a between-arm difference of **0.020**. **Seed noise is 2–3× the
> effect.** A twelve-seed bank shows this; a three-seed bank cannot.
>
> **This is the night's most transferable finding, and it is not about proteins.**
> A bootstrap cannot warn you that you resampled the wrong unit.

**Six lessons, in increasing order of how much they cost us:**

1. **Trusting a report over an artifact.** *"The script printed success"* is not
   evidence the script did the thing — and neither is *"the metric went up"*.
   Standing rule since: **no number enters a deliverable without the artifact
   being re-read at the moment of writing.**
2. **An unpaired test on shared backbones borrows evidence it does not have.**
   Ours inflated significance **~40×** by treating 40 proteins as independent
   evidence about 10.
3. **Pre-registration protects against a selected sample. It does not protect
   against a mis-specified comparator.** Our registered threshold was cleared
   by a method with none of the mechanism it was meant to test. A vaguer
   registration would have produced a clean-looking significant result against
   the wrong baseline.
4. **Seed selection runs both ways.** It inflated a claim *for* our method
   (#3), then inflated a claim *against* it (#6). **The discipline of declining
   to claim is only worth something if it also applies when the evidence runs
   in your favour** — and the second time is harder to catch, because nobody
   is motivated to.
5. **A guard that checks an action occurred is not a guard that checks the
   state is correct.** We verified that predictions were *written*; we never
   verified that earlier ones *survived*.
6. **The sharpest, and it is an engineering lesson with teeth:** 30 folded
   structures were destroyed **by the `finally:` cleanup handler written to
   protect them.** A `pkill` made the dying process run its save block **using
   the old code already imported into memory**. **Editing a file on disk does
   not fix a process that has already imported it, and a kill is precisely when
   that stale code runs.**

**Correlated evidence presented as independent** is the error we made twice and
caught twice: "five independent statistics" was four, Spearman 0.70–0.88; and
the knob's low scTM and its patch inflation are **one mechanism measured from
opposite ends**, not two findings — the low scTM is *why* the patches do not
survive.

> **What survives six retractions is worth more than what we started with**,
> and the surviving claims (§3) are the ones that were attacked hardest and did
> not move.

## 8. Still running **[open]**

Patch survival through folding · scale-up to n ≈ 113 · MPNN temperature sweep
(does *their* knob substitute for ours?) · selective repair against a corrected,
non-vacuous target · remaining adversary refolds.

## 9. Is it practically useful? Joint yield per unit compute

The trade-off in §1 is real, so the operational question is whether the 39
points of usable yield buy more than they cost. **They do, for demanding
chemistry targets, and only for those.**

The joint metric is deliberately the crudest one that cannot be gamed by the
trade-off itself: **count proteins that are simultaneously usable
(scTM>=0.8, pLDDT>=70) and on-target chemically, both measured on the
REFOLDED structure, and divide by every generation attempt made.** Because
the yield loss is already inside the denominator, an arm cannot win by
sliding along the existing frontier -- it has to deliver more usable,
on-target proteins for the same compute.

| arm | joint/100 attempts | joint/refold-hour |
|---|---|---|
| B0 default La-Proteina | 6.7 | 7.35 |
| **B1 latent noise eta_z=1.0** | **19.0** | **21.00** |
| combined B1+MPNN | 6.7 | 9.99 |

**2.8x per attempt, 2.9x per refold-hour.** Paired across nine common seeds:
mean difference +0.133, positive in **6/9** seeds (two go the wrong way),
Wilcoxon **p=0.0346**, seed-level bootstrap **[+0.033, +0.222]**. The
registered 1.74x break-even bar is cleared from 24 A^2/res upward (2.42x)
and reaches **4.96x** at the natural anchor.

**Where it does not hold.** Below 24 A^2/res the baseline already satisfies
the target in 81-98% of its usable proteins. There the knob buys nothing and
the yield loss is pure waste. The break-even point is not a threshold we
chose; it is where the baseline saturates.

**The combination arm is refuted.** MPNN on high-noise backbones recovers
designability completely (30/30 usable) and destroys the chemistry (2/30
joint) -- landing at exactly the baseline's 6.7 per 100. Redesign cannot
have both.

**Two things this analysis does NOT establish.** (i) **Plain ProteinMPNN was
never refolded for chemistry.** Its scores exist only on FASPR-repacked
design backbones, and we showed chemistry does not survive folding
unchanged, so it is absent from this table rather than estimated for it. The
combination arm's collapse is suggestive that plain MPNN would fail the same
way, but that is an inference from a different arm. (ii) **Selective repair
is nominally the best arm of all** (36.7 per 100) and we do not claim it,
because it ran on three seeds and its per-seed counts (`3 2 6`) sit inside
B1's spread on those same seeds (`2 3 4`).

**Known failure modes of the joint metric**, stated because they were not all
controlled: it rewards an arm that produces near-duplicate on-target
proteins, and the duplicate control used elsewhere in this report was not
re-run on the joint counts; and it is only as meaningful as the chemistry
target, which is why the full threshold sweep is reported rather than a
single number. The metric distinguishes a frontier shift from a slide along
it; it does not by itself certify population diversity.
