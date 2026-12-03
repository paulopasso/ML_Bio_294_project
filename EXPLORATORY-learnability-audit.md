# Design audit: can "canonical vs frame-entangled" be compared fairly at all?

> **Read this before [EXPLORATORY-learnability.md](EXPLORATORY-learnability.md).**
> It was written before extending that experiment to a multi-residue joint
> model, and its conclusion is that **one of the requested comparisons cannot
> be made without a confounder that a frozen AE1 cannot remove.** Where that is
> the case this document says so and narrows the claim, rather than running the
> experiment anyway.

## Verdict first

| comparison | verdict |
|---|---|
| latent-space learnability (within-space `dR`) | **valid**, and extended to multi-residue |
| sample efficiency / convergence | **valid**, with a caveat on how it is read |
| **physical structural quality** | **NOT VALID** — no comparable decoder exists |
| **sample diversity of generated structures** | **NOT VALID** — same reason |
| spatial coordination from a shared frame | **valid in latent space only** |

## The fatal confounder: the canonical representation has no decoder

`z_can` for residue *i* is obtained by rotating the whole structure so that *i*
has the identity backbone frame and **re-encoding**. Each residue's canonical
latent therefore lives in **its own frame**. But AE1's decoder consumes one
(Cα, z) set in **one** global frame and emits the whole structure at once.

Consequences, neither of which can be engineered away with a frozen AE1:

1. Decoding a protein of *L* canonical latents requires **L sequential decodes**,
   each in a different orientation, with the result stitched together from *L*
   structures that are under no constraint to agree. The raw arm needs **one**
   decode and is self-consistent by construction.
2. There is no exact `z_can → z_raw` map. The inverse would require
   re-encoding the un-rotated structure, which is the thing being generated.
   The only available map is the fitted bilinear one, at grouped-CV
   R² = 0.656 — i.e. it discards about a third of the signal.

So any structural comparison would measure *the canonical arm's decode
pipeline*, not its learnability. Since the brief asks to "separate generation
errors from reconstruction errors," and here they are inseparable, the
structural and diversity comparisons are **not run**. Reporting them would be
precisely the impressive-but-confounded finding the brief warns against.

## The leakage confounder: measured, and smaller than expected

A joint model generates (Cα, z) and has **no N or C** before decoding, so it
cannot compute the true frame `R`. Giving the canonical arm the reference
structure's `R` would leak ground truth the raw arm never sees. The honest
alternative is to estimate `R` from the Cα trace, and the question is how much
that costs.

Measured on 12,864 residues from 80 LD1 samples, comparing a frame built from
Cα(i−1), Cα(i), Cα(i+1) against the true N/CA/C frame, after removing the best
constant offset between the two conventions:

| | residual angle |
|---|---|
| median | 8.1° |
| mean | 12.2° |
| p90 / p99 | 29.5° / 31.9° |

And the latent error that frame error induces (112 residues, re-encoded both
ways):

```
|| z_can(true R) - z_can(Ca-estimated R) ||   mean 0.239, median 0.183
z_can spread (same units)                     2.231
ratio                                         0.107
```

**So the canonical arm can operate without leaking ground-truth frames, at a
cost of ~11% latent noise.** That is a real handicap but a bounded and
quantified one, and it is matchable: the ablation is to inject equivalent noise
into the raw arm. It does not rescue the structural comparison, because the
L-decodes problem above is separate and unquantified.

## Every alternative explanation we could think of

| # | alternative explanation for `dR(raw) > dR(can)` | control | status |
|---|---|---|---|
| 1 | Extra input width helps, frames are irrelevant | `R` shuffled across residues | **eliminated** — the whole gain vanishes (+0.0315 → −0.0079) |
| 2 | Canonical latents are just lower-entropy for unrelated reasons | `dR(can)` itself: R is useless there (−0.0090) | **eliminated** for the within-space claim |
| 3 | The raw MLP lacks the inductive bias to apply a rotation | explicit `x ⊗ R` features | **eliminated** — they hurt, they do not help |
| 4 | Canonicalisation destroys information, so its target is easier | ridge both directions given R (0.513 vs 0.560) | **weakly eliminated** — roughly symmetric, but both are low because the relation is not linear |
| 5 | Scale/covariance differences | whiten both on train statistics | **partly** — whitening is affine, the raw↔can map is not |
| 6 | **`R` is a proxy for something else predictive (secondary structure, burial), not the frame as such** | condition on ss3+RSA, then add `R` on top | **ELIMINATED** — `R` still gains +0.0260 [+0.0237, +0.0283] given ss3+RSA, 83% of the original effect |
| 7 | Capacity differs between arms | identical width/depth/optimiser everywhere; only the `Rbil` arm differs in input width | **eliminated except for `Rbil`**, which is flagged |
| 8 | Hyperparameters tuned toward a positive result | one lr/width/depth fixed before any arm was run; no per-arm tuning | **eliminated by protocol** |
| 9 | Train/test leakage between homologous proteins | split is protein-level, redrawn per seed | **NOT eliminated** — no sequence-identity clustering; inflates absolute scores, should affect both arms alike, so the *difference* is the more trustworthy quantity |
| 10 | AE1 has seen these proteins (training IDs) | none available | **not eliminated**, affects both arms identically |
| 11 | A shared global frame helps multi-residue coordination | the multi-residue experiment below | **STILL OPEN** — the experiment was run and *failed its validity gate*: real neighbours did not beat shuffled ones, so nothing was learned |
| 12 | The energy-distance null is underpowered rather than true | larger samples, sharper metric | **not eliminated** — stated as an alternative, not a finding |

Item 6 has since been eliminated. Item 11 was attempted and the experiment did
not work, so it remains the most serious threat to the conclusion's direction;
items 9, 10 and 12 remain un-eliminated and bound the claim. See the follow-up
sections of [EXPLORATORY-learnability.md](EXPLORATORY-learnability.md).

## What is left that is worth running

A **multi-residue latent-space** experiment: windows of 6 contiguous residues
with their Cα geometry (`scripts/canonicalise_windows.py`, since the scattered
~15-residues-per-protein table has only 691 adjacent pairs in 5,625 rows and
cannot support any joint question).

The question it can answer, and the reason it bears on the counter-hypothesis:

> If a shared global coordinate system helps spatial coordination, then giving
> the model neighbouring residues should help the **raw** arm disproportionately
> — raw neighbours are expressed in one common frame and can be compared
> directly, whereas canonical neighbours each sit in their own. So the
> prediction is that the raw deficit **shrinks** with context.
>
> If instead the deficit is flat or grows with context, frame entanglement is
> not buying coordination.

That is a falsifiable, directional prediction, measured within each space, with
a shuffled-neighbour negative control. It does **not** require decoding, so it
sidesteps the fatal confounder entirely — and correspondingly it says nothing
about structural quality.
