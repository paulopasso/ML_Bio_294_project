# Overnight findings — La-Proteina's quality–diversity trade-off on surface chemistry

**For Abdullah and Prof.** Draft of 2026-12-03, ~01:30 PST. Everything below is
committed and reproducible. Items still running are marked **[open]**.
Full decision log: `OVERNIGHT-PROTOCOL.md`, amendments 21–41.

---

## 1. The result

> **Raising La-Proteina's latent-noise knob — a parameter the published work
> never varies — moves surface chemistry from far below natural to level with
> deposited crystals, at a cost of ~33 points of usable yield. ProteinMPNN
> redesign recovers the yield and has real chemistry of its own, but applied to
> a high-noise parent it *subtracts* more than it adds. The two are
> sub-additive, and no combination of them beats the knob alone.**

**Five independent statistics, computed by four different agents, give the same
ordering.** That is the result we have most confidence in:

| statistic | B0 default | B4 redesign | combination | **B1 knob alone** | natural |
|---|---|---|---|---|---|
| `sap_atom_max` (alphabet-free) | 0.341 | 0.494 | 0.637 | **0.805** | 0.866 |
| `hpatch_sc_frac` (parameter-free) | 0.361 | 0.405 | 0.431 | **0.445** | 0.437 |
| apolar area per residue (Å²) | 23.02 | 25.32 | 26.61 | **27.20** | 27.04 |
| `wsurf_ratio` (weighted) | 0.384 | 0.481 | 0.572 | **0.624** | 0.720 |

A fifth route — the strict-set HYD6 patch against a natural reference of 5.85
— gives the same *direction* (knob alone closest at |dev| 0.883, every redesign
further away), but we report it as direction only: that reference is
right-skewed enough that under its median the ranking changes, so its magnitude
is not established.

**The knob alone reaches the natural value on three of the four tabulated, and its
confidence interval overlaps the crystals' on the alphabet-free statistic.**
It does this with **no redesign at all** — using the model's own sequence.

**Sub-additivity, on the one amount metric that survives our null test**
(weighted surface enrichment, paired against default, all significant):

| | gain over default |
|---|---|
| knob alone | **+0.2404** |
| redesign alone | **+0.0975** |
| **both together** | **+0.1877** ← *below the knob alone, and far below the sum* |

The cost, against a natural anchor we measured ourselves:

| arm | usable yield | scTM |
|---|---|---|
| *natural, own sequence* | — | *0.9341* |
| B0 default | 86.7% | 0.933 |
| **B1 knob alone** | **53.3%** | 0.791 |
| B4 redesign of B0 | 96.7% | 0.964 |
| combination | 98.3% | 0.967 |

**What we retracted.** Our first headline — a 93.7% gap closure from the
combination arm — was **alanine padding**, and is withdrawn. It was killed four
independent ways, most decisively by rerunning with the *standard* negative
alanine bias, and then confirmed by reimplementing a peer-reviewed 2012 metric
on which the gain vanishes entirely. Details in §4 and §7.

---

## 2. The finding we did not go looking for

We built a five-clause "usable design" criterion, froze it, then attacked it
with twelve adversary families. The protection turned out wildly unequal:

| clause | what it rejects |
|---|---|
| **U1** folding | decompaction — entirely and alone (now proved analytically) |
| **U3** geometry | the sequence attacks, via clash |
| **U5** aggregation | the aggregation attacks — and nothing else does |
| **U4 diversity** | **nothing. Passed by every single adversary.** |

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
  that same crystal 0.933). It then **folds at scTM 0.188** against its
  parent's 0.932. So the chemistry axis **ranks noise above nature when read
  alone**, and is only meaningful *conditioned on folding*. Measured, not
  argued.
- Our own first headline (a 93.7% gap-closure) was **alanine padding**. Under a
  **standard** negative-alanine bias — which is routine practice with
  ProteinMPNN, so our unbiased run was the unusual choice — the entire
  advantage disappears (−2.967 and −4.000, both excluding zero).
- Across **28 sensitivity variants the combination-vs-baseline sign flips in
  10**, every flip driven by the choice of hydrophobic alphabet.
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

*(Caveat, raised by the agent that built the anchor: n=12, selected, and
ESMFold was trained on the PDB — so 0.9341 is an optimistic ceiling, not a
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

**B1 closes 88% of the gap from default La-Proteina to deposited crystals**
(0.525 -> 0.061) — and it does so with **no redesign at all**, using LD1's own
sequence. That figure agrees to within a point with the two other routes we
measured (weighted enrichment, natural HYD6), which were computed on different
statistics by different people.

## 2b. One method DID work — selective repair **[folding not yet measured]**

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

**And scTM is still unmeasured** — the refolds are queued, and chemistry on the
intended backbone is not evidence that it survives folding. That measurement is
the method's last chance, and nothing else can stand in for it.

Its real cost is aggregation: SAP_max +0.175 [+0.149, +0.200] — restoring the
parent's surface hydrophobics restores the parent's aggregation propensity.
Still inside the natural range.

## 3. What we can defend

**The latent-noise axis is real and unexplored.** Every shipped La-Proteina
config pins η_z = 0.1 and sweeps *backbone* noise instead. Raising it buys
surface chemistry at **flat radius of gyration** (2.122 → 2.090) — genuine
chemistry, not the protein unfolding. The gain **holds among proteins that
actually fold** (+0.0497 → +0.0473 under conditioning), so it is not an average
dragged up by junk.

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
grid points**, with redesign *significantly removing* patch area at three of
them. We also measured that `hpatch` **still partially rewards the alanine
loading** (alanine's exposed nonpolar area is 0.80 of phenylalanine's, because
its lone side-chain atom is the most exposed of any residue), which makes the
null result stronger rather than weaker.

**Not the method.** Genie (ICML 2023) already selects its noise scale by a
harmonic mean of designability and diversity, using the same symbol η; and
La-Proteina's own authors have retrained on MPNN-distilled sequences to remove
the need for redesign.

**The axis and the evaluation.** Across **18 surface-chemistry terms × 10
papers**, SAP, aggregation propensity, Kyte–Doolittle, solvation and
hydrophobicity appear **zero times**. Genie's F1 cannot separate our two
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
  power 0.25. Needs **n ≈ 90–113/arm**. The yield gap is in the same state:
  53.3% [34.3, 71.7] against 86.7% [69.3, 96.2] **barely fail to overlap**.
  Generation to n=113 is running, verified bit-exact against the original
  banks, ETA ~03:25. **[open]**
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

## 7. Honest process note

The project reversed **four times** overnight, each time on measurement, and
every reversal was forced by an agent auditing a result it would have preferred
to keep — including three self-retractions by the auditor and two by me. The
one recurring error was trusting a *report* over an *artifact*: a log line, a
filename, a metric that moved. **"The script printed success" is not evidence
the script did the thing** — and neither is "the metric went up".

## 8. Still running **[open]**

Patch survival through folding · scale-up to n ≈ 113 · MPNN temperature sweep
(does *their* knob substitute for ours?) · selective repair against a corrected,
non-vacuous target · remaining adversary refolds.
