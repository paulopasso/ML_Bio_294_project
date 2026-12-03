# Overnight findings — La-Proteina's quality–diversity trade-off on surface chemistry

**For Abdullah and Prof.** Draft of 2026-12-03, ~01:30 PST. Everything below is
committed and reproducible. Items still running are marked **[open]**.
Full decision log: `OVERNIGHT-PROTOCOL.md`, amendments 21–35.

---

## 1. The result

> **Raising La-Proteina's latent-noise knob buys real surface hydrophobicity at
> a cost of ~33 points of usable yield. ProteinMPNN redesign recovers the yield
> and has chemistry of its own — but applied to a high-noise parent it
> *subtracts* more than it adds. The two interventions are sub-additive.**

The arithmetic *is* the claim (weighted exposed hydrophobicity per residue,
paired against default, all significant):

| | gain over default |
|---|---|
| knob alone (B1) | **+0.0497** |
| redesign alone (B4) | **+0.0201** |
| **both together** | **+0.0367** ← *less than the knob alone, and less than the sum* |

Ordering **B1 > combination > B4 > B0**, every pairwise gap significant. All
four arms sit *below* natural (0.38 / 0.48 / 0.57 / 0.62 vs natural 0.66–0.80),
so this is an ordering of **closeness to natural**, not "more is better".

| arm | usable yield | scTM |
|---|---|---|
| B0 default | 86.7% | 0.933 |
| **B1 latent noise η_z = 1.0** | **53.3%** | 0.791 |
| B4 MPNN redesign of B0 | 96.7% | 0.964 |
| combination | 98.3% | 0.967 |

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

This is not an isolated defect. It is the general shape of the night:

- A **random permutation** of a sequence beats our best method *and* beats
  deposited crystals on every exposed-hydrophobicity statistic — **including
  the weighted ones**. It then **folds at scTM 0.188** (vs its parent's 0.932).
  So the chemistry axis **ranks noise above nature when read alone**, and is
  only meaningful *conditioned on folding*. Measured, not argued.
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
  power 0.25. Needs **n ≈ 90–113/arm**. Scale-up blocked on generation. **[open]**
- Our patch threshold and SAP range are **chosen, not derived**. **SAP is
  defined from full-antibody MD, not single static structures — our numbers
  must not be quoted as Chennamsetty-validated.**
- The diversity term remains **alphabet-dependent**; we deliberately did *not*
  patch this post hoc. Weighting is *not* a fix — permuted crystals beat real
  crystals even weighted.
- Single length (L = 128), single model, CPU-only, no retraining possible.

---

## 6. Honest process note

The project reversed **four times** overnight, each time on measurement, and
every reversal was forced by an agent auditing a result it would have preferred
to keep — including three self-retractions by the auditor and two by me. The
one recurring error was trusting a *report* over an *artifact*: a log line, a
filename, a metric that moved. **"The script printed success" is not evidence
the script did the thing** — and neither is "the metric went up".

## 7. Still running **[open]**

Patch survival through folding · scale-up to n ≈ 113 · MPNN temperature sweep
(does *their* knob substitute for ours?) · selective repair against a corrected,
non-vacuous target · remaining adversary refolds.
