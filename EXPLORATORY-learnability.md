# Exploratory: is frame entanglement a generative bottleneck, or just an interpretability nuisance?

> **Exploratory. Nothing here is a result this project claims.** The settled
> results are in [README.md](README.md). This is a cheap, controlled probe of a
> question the Part A finding raises but does not answer.

## The question

Part A establishes that `z` is written relative to the **global** frame, not the
residue's own (README §1, §3c). That is a statement about *arrangement*. It does
not follow that LD1 pays anything for it:

- **Against a bottleneck.** Conditioned on the backbone — which fixes the
  residue's frame `R` — the raw latent is in principle just a rotated view of
  the canonical one. A generator that sees the backbone could learn the rotation
  and lose nothing.
- **For entanglement being useful.** A single shared coordinate system might
  *help*, by letting neighbouring residues' codes be compared directly rather
  than each in its own frame.

So the direction of the effect is genuinely open, and we did not assume
canonicalisation is beneficial.

## Why the obvious experiment is invalid

`z_can` is **not** a linear map of `z_raw`: `laprot.canonical.canonical_latents`
*re-encodes the rotated structure*. The two therefore live in different spaces
with different covariance and different higher-order structure, and there is no
exact inverse. Comparing "loss on raw" with "loss on canonical" is
apples-to-oranges — whichever space happens to be smaller-scale or more Gaussian
wins for free.

Two defences, both in `scripts/surrogate_learnability.py`:

1. **Whiten both targets** on training statistics, so a model that predicts the
   mean scores *identically* in both spaces. All scores are reported as a
   fraction of that trivial baseline, which makes them dimensionless.
2. **Make the primary statistic within-space**, so no cross-space comparison is
   needed at all:

   > `dR(target) = score(cond = none) − score(cond = R)`
   >
   > — how much a surrogate flow model gains from being told the frame.
   > A frame-free code gains nothing. A frame-entangled code gains a lot.

   The headline is then `dR(raw) − dR(can)`.

## Setup

Frozen AE1; no retraining of La-Proteina. Small rectified-flow MLPs (width 128,
depth 3), **identical across every arm**, so capacity cannot explain a
difference. 5,625 paired residues from 375 proteins, split **by protein**,
6 seeds with the split redrawn each seed. Targets `raw` / `can` × conditioning
`none` / `R` / `R shuffled` / `R with explicit x⊗R features`. Total cost: a few
minutes of CPU.

`scripts/surrogate_learnability.py` → `results/surrogate_learnability.csv`,
`scripts/surrogate_report.py` for the statistics.

## What happened

| target | cond | score (lower = better) | variance explained |
|---|---|---|---|
| raw | none | 0.7500 ± 0.0023 | 25.0% |
| **raw** | **R** | **0.7185 ± 0.0021** | **28.2%** |
| raw | R shuffled | 0.7579 ± 0.0018 | 24.2% |
| raw | R, bilinear | 0.7342 ± 0.0030 | 26.6% |
| **can** | **none** | **0.6896 ± 0.0023** | **31.0%** |
| can | R | 0.6986 ± 0.0021 | 30.1% |
| can | R shuffled | 0.6988 ± 0.0024 | 30.1% |
| can | R, bilinear | 0.7172 ± 0.0026 | 28.3% |

**Primary.**

```
dR(raw)          = +0.0315  [+0.0301, +0.0326]   t = +44.0   p < 1e-6
dR(can)          = -0.0090  [-0.0105, -0.0074]   t =  -9.9   p = 0.0002
dR(raw) - dR(can)= +0.0405  [+0.0386, +0.0425]   t = +35.8   p < 1e-6
```

The raw code wants the frame; the canonical code does not. Giving the canonical
model `R` makes it slightly **worse** — nine uninformative inputs cost a little
capacity. That is itself useful, because it means `dR(raw)` is if anything
*understated*: the raw model pays the same capacity cost and still gains.

**The control that makes this mean anything.** Shuffle `R` across residues —
same nine extra inputs, wrong frames:

```
dR_shuffled(raw) = -0.0079  [-0.0093, -0.0065]
dR_shuffled(can) = -0.0092  [-0.0113, -0.0072]
```

The entire raw gain disappears and lands exactly on the canonical capacity cost.
So the +0.0315 is about the **real frame**, not about input width.

## Counterarguments we tested

**"The raw model just lacks the right inductive bias."** The function it must
learn is an interaction between `x_t` and `R`, which a plain MLP has to
discover. Handing it the outer product `x ⊗ R` explicitly is the fairest
possible chance. It does not help — it **hurts**, in both spaces
(raw −0.0156, can −0.0186), and the remaining gap *widens* to +0.0446. At this
data scale (4,230 training residues) the 72 extra inputs cost more than the
structure buys. So the gap is not explained by a missing inductive bias, though
a larger training set might change that.

**"Canonicalisation destroys information, making the comparison unfair."**
Roughly symmetric: ridge `raw + R → can` reaches R² = 0.513 and `can + R → raw`
reaches 0.560. Neither direction is grossly lossier, so the canonical target is
not a degraded version of the raw one.

**"A shared global frame helps spatial interactions."** Tested by neighbour
predictability (predict residue *i*'s latent from a neighbour within 4 positions,
574 held-out pairs): raw R² = −0.005, canonical R² = −0.003. **Both are zero —
this is inconclusive, not a refutation.** The paired table subsamples ~15
residues per protein, so genuinely adjacent pairs are scarce, and a per-residue
surrogate cannot see multi-residue structure anyway. **This counter-hypothesis
remains substantially untested**, and it is the one that could overturn the
conclusion.

## The finding that cuts against the headline

Generation quality — energy distance between generated and held-out samples, a
proper metric — shows **no detectable difference at all**:

| target | cond=none | cond=R | gain from R |
|---|---|---|---|
| raw | 0.0103 ± 0.0039 | 0.0102 ± 0.0036 | +0.0001 [−0.0006, +0.0008] |
| can | 0.0112 ± 0.0021 | 0.0101 ± 0.0015 | +0.0011 [−0.0008, +0.0031] |

Every interval covers zero. So the effect is clear and highly significant in the
**training objective** and invisible in **sample quality** at this scale. Either
the surrogate is too small for a 0.04 difference in velocity loss to matter
downstream, or the energy distance on ~1,400 points in 8 dimensions is too
blunt to see it. We cannot tell which, and that is the honest state.

## Conclusion

**Frame entanglement is a real, specific and mechanistically validated burden on
the conditional density-estimation objective — and a small one whose effect on
generation quality we could not detect.**

Concretely: the raw target starts 6.0 points of explained variance behind the
canonical one. Knowing the frame recovers 3.2 of those points; 2.8 remain, and
explicit interaction features do not recover them. The shuffled-frame control
confirms the recovery is about the frame itself.

Neither of the framings in the original question is quite right. It is not
"merely an interpretability inconvenience": the generator demonstrably needs the
frame to read the raw code, with a t-statistic of 36. But calling it a
"generative learning bottleneck" overstates what we showed, because the one
metric that speaks to generation quality saw nothing.

## What would settle it

1. **Condition on real backbone context**, not just `R` — the current table has
   no Cα geometry, which is most of what LD1 actually sees.
2. **A joint multi-residue surrogate**, which is the only way to test whether a
   shared global frame helps spatial interactions. This is the live threat to
   the conclusion.
3. **More data.** 375 proteins is small, and the bilinear arm's failure is
   plausibly a sample-size artefact.
4. **A sharper generation metric** than energy distance in 8 dimensions.

---

# Follow-ups: one confounder closed, one experiment failed

## The secondary-structure control (confounder closed)

The audit named this the most serious un-eliminated alternative: `R` might help
the raw target because it is a **proxy** for secondary structure or burial, not
because it is the frame. Shuffling `R` cannot distinguish that, since shuffling
destroys a proxy exactly as thoroughly as it destroys a frame. The test is to
condition on ss3 + RSA directly and ask whether `R` still adds anything on top.
DSSP and Shrake-Rupley SASA for all 5,625 residues: `scripts/annotate_ss.py` →
`results/canon_frames_ss.parquet`.

| target | ss3+RSA alone gains | **`R` on top of ss3+RSA gains** |
|---|---|---|
| raw | +0.0089 [+0.0074, +0.0105] | **+0.0260 [+0.0237, +0.0283]** |
| canonical | +0.0185 [+0.0166, +0.0203] | **−0.0123 [−0.0132, −0.0115]** |

`R` contributes **+0.0260 beyond** what secondary structure and burial explain,
which is 83% of the original `dR(raw)` of +0.0315. **It is not a proxy for
them.** Confounder eliminated.

The asymmetry was not designed for and is the cleanest thing in the experiment:

- **Canonical latents are informed by environment (+0.0185) and not by
  orientation (−0.0123).**
- **Raw latents are informed less by environment (+0.0089) and strongly by
  orientation (+0.0260).**

The raw code spends its structure on *where the residue points*; the canonical
code spends it on *what the residue is doing*. That ss3+RSA helps the canonical
target more is also a useful sanity check, since side-chain conformation really
does depend on local environment.

## The multi-residue coordination test (failed, reported as such)

Built a contiguous-window table to test whether a shared global frame buys
spatial coordination: `scripts/canonicalise_windows.py` →
`results/canon_windows16.parquet`, 450 proteins × a 16-residue window, giving
4,950 centre windows (3,718 train / 1,232 test, split by protein).

**The experiment does not work, and its headline number must not be used.**

| | real neighbours | shuffled neighbours | real − shuffled |
|---|---|---|---|
| raw | −0.1246 | −0.1240 | **−0.0006 [−0.0064, +0.0052]** |
| canonical | −0.1501 | −0.1581 | +0.0081 [+0.0005, +0.0152] |

Two things make it uninterpretable:

1. **`dNbr` is negative in both spaces.** Adding the 5 neighbours' latents makes
   the model *worse* (0.74 → 0.87). So the conditioning is a capacity cost, not
   information. Even Cα geometry alone hurts (raw 0.726 → 0.742).
2. **Real neighbours do not beat shuffled ones** in the raw arm
   (−0.0006, interval straddling zero).

So the difference `dNbr(raw) − dNbr(can) = +0.0255` is significant (p = 0.0027)
and **meaningless**: it compares two *overfitting* magnitudes, and says only
that the raw arm wastes slightly less capacity on uninformative inputs. Reading
it as "the shared frame buys coordination" would be exactly the impressive,
confounded result this work is supposed to avoid.
`scripts/surrogate_multires_report.py` now carries a validity gate that refuses
to interpret the statistic unless real neighbours beat shuffled ones, so the
misleading line cannot be printed again.

Worth recording: the one arm that does show weak real-neighbour signal is the
**canonical** one (+0.0081), which if anything points the *opposite* way to the
shared-frame hypothesis. In a regime where all conditioning degrades the model,
that is not trustworthy either.

**Status: the spatial-coordination counter-hypothesis remains UNTESTED.** What
it needs is a surrogate that can actually use neighbour information — stronger
regularisation, far more independent proteins (effective sample size here is
bounded by 450 proteins, not 4,950 rows, because centres within a window
overlap), or an architecture with the right locality prior rather than a
flat MLP fed 58 concatenated numbers.
