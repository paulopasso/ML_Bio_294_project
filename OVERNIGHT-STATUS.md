# Overnight status — the entry point. Rewritten 01:45 PST, 2026-12-03.

> ## SESSION PAUSED 02:55–05:41 (usage limit), THEN RESUMED
>
> **The overnight session was interrupted by a usage limit and resumed at
> 05:41.** Work continued to the planned 08:15 stop. The gap is recorded
> because **the refold and generation jobs kept running through it while
> coordination did not** — so artifacts timestamped in that window landed
> without live oversight, though all have since been verified.
>
> **Status at the pause, for the record:**
> - **Agent 3** — generation at 90/113; **since completed to seeds 0–11**.
> - **Agent 2** — B1 recovery and scale-up; **both since completed** — recovery restored 300 B1 structures, scale-up reached **matched n=100/arm**.
> - **Agent 5** — the folded-structure recomputation. **DELIVERED: the knob is exonerated** (see below).
> - **Agent 4** — **DEAD**, terminated by model safeguards mid-report. Work committed at `e7c6a84`.
>
> **RESOLVED after this note was written — Agent 5 landed the answer and it is
> NEITHER.** The inflation tracks **the arm's FAILURE RATE**: 48% usable →
> +3.575, 88% → +1.089, 97% → −0.355, 100% → −0.186. **Conditioned on folding
> successfully, every arm's inflation goes n.s., including the knob's
> (+0.351 [−0.175, +0.882]).** Compactness is refuted outright
> (ρ(Rg, inflation) = **−0.015, p = 0.885**, no link at any aggregation).
>
> **So the knob is EXONERATED on fidelity. Among proteins that fold, its
> chemistry survives folding as well as any redesigned arm's. Its problem is
> yield, not fidelity** — and the 40-point yield deficit was never in doubt.
>
> **It was never seed 3** either: B1 is consistent across all three of its
> seeds (+2.379 / +4.870 / +3.245). Seed 3 was aggravating, not causal.

**Read `FINDINGS-overnight.md` first. Then `figures/fig5_suppression.png`.**
Everything else below is navigation.

> ## THE LATEST DEMOTION, AND IT IS OURS
>
> **The knob's hydrophobic patches do not survive folding — they inflate.**
> `largest_patch_h6` **+4.30 [+1.6, +7.4]**, `sap_max` **+0.238 [+0.061,
> +0.411]**, `hpatch_sc_frac` rising to **0.470 against crystals' 0.437** — all
> significant, all on the knob. **The redesigned arms do not move.**
>
> **So every chemistry number we have is measured on a backbone that, for the
> knob specifically, is not what folds.** "The knob reaches natural" is
> established of the *generated* structure and **not** of the folded one.
> `figures/fig6_anchor.png` is stamped **PROVISIONAL** for this reason.
>
> **The fidelity ordering inverts the chemistry ordering.** The redesigned arms
> have *less* exposed hydrophobic chemistry and **what they have is real**; the
> knob has *more* and part of it is an artifact of scoring its own input.
> See §2d and amendment 51.

> **An earlier version of this file, written at 00:20, stated the project's
> headline as a 38.2% patch-gap closure and named B4 as the baseline to beat.
> Both are RETRACTED.** That version was superseded four times over the course
> of the night, each time by measurement. It is preserved in git history; it is
> not preserved here, because the first thing a reader opens should not be the
> part we disproved.

---

## What to read, in order

| file | what it is |
|---|---|
| **`FINDINGS-overnight.md`** | **the summary for Abdullah and Prof.** Start here. |
| **`figures/fig7_exoneration.png`** | **the subtlest result: the inflation was the failure tail, so the knob is exonerated on fidelity.** |
| `figures/fig6_anchor.png` | **the positive result.** Low-noise redesign falls short of natural; the knob alone reaches it. |
| `figures/fig5_suppression.png` | the measurement finding. Why "more exposed hydrophobicity" is never better. |
| `RESULTS-table.md` | every headline number, its CI, its convention, and which agent owns it |
| `OVERNIGHT-PROTOCOL.md` | the full decision log, amendments 21–41, including every retraction |
| `AGENT-{1..7}-*.md` | the seven agents' own reports, in their own words |

`figures/fig1_frontier.png` and `fig2_usable_yield.png` are **stamped
SUPERSEDED** — kept as the record of the retracted framing, not as results.

---

## The one-paragraph version

La-Proteina ships with a latent-noise parameter, η_z, that the published work
**never varies** — every released config pins it at 0.1 and sweeps *backbone*
noise instead. Raising it to 1.0 moves surface chemistry from far below natural
to **statistically indistinguishable from deposited crystals**, using the
model's own sequence and no redesign at all. **Four area-family statistics
agree on the ordering** — though they are correlated, being four readings of
the same quantity, and the knob *overshoots* natural on two of them. It costs ~33 points of usable yield. ProteinMPNN redesign recovers
the yield and has real chemistry of its own, but on a high-noise parent it
**subtracts** more than it adds — the two are sub-additive, and **no
combination beats the knob alone.**

**The question we were asked to settle now has a powered answer.** Against a
length-matched natural anchor built from 269 crystals, **redesign of a
low-noise backbone sits demonstrably below natural (−2.69 [−3.58, −1.80]) while
the knob alone reaches it.** So high-noise generation does contribute something
constrained redesign of low-noise backbones does not. We state it as a **bound,
not a ranking** — with every arm at or below natural, "closest to natural"
collapses into "most exposed hydrophobicity", which a random permutation wins.

**Our original headline was wrong and is retracted.** It was alanine padding,
killed four independent ways and then confirmed dead by reimplementing a
peer-reviewed 2012 metric.

**The more interesting result is about measurement.** Exposed hydrophobicity is
a quantity real proteins actively *suppress*, so a randomly shuffled sequence
scores **above the very protein it was made from** — on counts, on weighted
counts, and on alphabet-free atomic surface area alike. Meanwhile La-Proteina
at shipped settings is **already at natural parity on designability**, and
redesigned sequences fold *better than deposited crystals*. **Both axes, read
alone, prefer something that is not a protein.**

---

## Live state at 01:45 **[these will have moved by morning]**

| agent | job | state |
|---|---|---|
| 1 literature | audit, prior art | **done** — found our metric is a 2012 Rosetta term |
| 2 designability | ESMFold queue | **running** — nulls → `rep_hyd6` → recovery → scale-up |
| 3 sampling | generation to n=113/arm | **running** — verified bit-exact, ETA ~03:25 |
| 4 redesign | selective repair, invariance | **done** — refuted its own arm on the invariant anchor |
| 5 refinement | chemistry metrics, `hpatch` | **running** — patch survival through folding |
| 6 audit | independent replication | **done** |
| 7 metric | joint quality–diversity metric | **done** — froze it, then declined to re-freeze on a better one |

**Refold ledger: 604 used**, 10 held for the scale-up. Nothing launches after
**08:15**; nothing that cannot finish by **08:50**.

`main` is untouched. All work is on `latent-knob`.

---

## If you only remember three things

1. **Redesign of a low-noise backbone falls demonstrably short of natural; the
   knob alone reaches it.** That is the brief's central question, answered with
   an interval that excludes zero — and it only became answerable because the
   natural anchor had been built from the first 60 files in alphabetical order
   while 210 more sat unused on disk, and because the dominant effect turned
   out to be chain length rather than sample size.

2. **The knob alone — no redesign — is not distinguishable from deposited
   crystals** on the alphabet-free statistic, and the default model is. That CI
   statement is the claim; the "88% gap closure" framing is retired, because a
   random permutation closes 197% of the same gap. The scale-up running now is
   what decides whether the equivalence survives n=113.
3. **We retracted our own headline, four times over, and the final blow came
   from a published statistic we did not design and expected to favour us.**
4. **The diversity clause our entire scientific claim rests on rejected none
   of the attacks it was built to catch** — chemistry, decompaction, and both
   real artifacts all pass it. *(It does reject duplicate collapse, which
   attacks the population rather than the protein.)*

5. **An independent audit of these documents found the numbers right and the
   framing repeatedly wrong** — including one claim that was the opposite of
   its own printed numbers. Amendment 43 lists every correction.
