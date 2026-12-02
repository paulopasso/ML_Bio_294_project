# Exploratory: steering the latent in the flow model's own coordinates

> **This is exploratory work and nothing here is a result this project claims.**
> The settled results are in [README.md](README.md). This document is a lab
> notebook for one question we chased further than the proposal asked: *can the
> χ1 edit be done in the coordinates the flow model itself uses, instead of in
> the canonical frame that needs an encoder pass?*
>
> **It is not an intervention in flow matching.** `laprot/flow.py` runs LD1's
> 400 integration steps as a black box and returns the finished latent; there
> is no hook into the velocity field and nothing here bends a sampling
> trajectory. Every edit below is applied to a latent the generator has already
> finished producing, and is then decoded. "In the flow model's coordinates"
> means exactly that and nothing more.
>
> It is kept because the code, the artifacts and — importantly — the ten
> adversarial reviews that attacked it are all real and reproducible. It is
> **not** promoted to a finding because the structural cost is unresolved (the
> edited side chain needs a repack, §5), the operating dose is selected rather
> than predicted, and the per-residue-type cells are small. Read the numbers as
> "this is where the exploration got to", not as "this is true".

## Contents

| § | Question |
|---|---|
| [1](#1-why-the-naive-edit-fails-and-what-fixes-it) | Why the naive edit fails, and the frame-conditioned pullback that fixes it |
| [2](#2-forty-simultaneous-edits-one-decode-the-flow-models-own-latent) | 40 edits, one decode, on the flow model's own latent |
| [3](#3-where-it-works-and-where-it-does-not) | Which residues steer, and which resist (β-branched) |
| [4](#4-what-we-tried-to-break) | Every attack we ran on this, including the one that worked |
| [5](#5-what-this-costs-and-what-is-still-broken) | What it costs and what is still broken |
| [6](#6-the-part-a-mechanism-is-what-made-this-work) | Why Part A's mechanism is what made this work |
| [Code](#code-and-artifacts) | Scripts, artifacts, how to re-run |

## The one-paragraph summary

The same arithmetic — move a residue's 8-d latent along a difference-of-class-means
direction — spans a dead null result and a 0.958 hit rate depending only on *which
coordinate system you do it in*. In the global frame, where the flow model's own
latent lives, a per-type direction does nothing (0.167 vs a 0.094 null, z=+1.5).
In the residue's own backbone frame it sets χ1 95.8% of the time, but reading that
frame costs an AE encode. Learning the canonicalisation as a bilinear map and
pulling the direction back through its Jacobian recovers 60.4% in the global
frame without that encode, which is what makes 40 simultaneous edits in a
single decode possible.

| arm | where the edit lives | peak hit | shuffled-label null | reversed | encoder pass? |
|---|---|---|---|---|---|
| `raw` | global frame, one direction per residue type | 0.167 | 0.094 (z=+1.5) | 0.156 | no |
| `frameJp` | global frame, frame-conditioned via J⁺ | 0.438 | 0.094 (z=+5.4) | 0.000 | no |
| **`frameJT`** | **global frame, frame-conditioned via Jᵀ** | **0.604** | 0.083 (**z=+7.6**) | 0.010 | **no** |
| **`canon`** | **the residue's own backbone frame** | **0.958** | 0.135 (**z=+11.5**) | **0.000** | yes |

![steering every arm against every null](figures/frame_steering.png)

`results/knob_frame_contrast.csv` · `scripts/knob_frame.py` · 10,752 decodes
over 4 arms × 4 directions × 7 doses, 96 residue-transition cases per cell.
## 1. Why the naive edit fails, and what fixes it

The latent is frame-entangled (README §1): the same geometric displacement means
different things depending on how the residue is oriented in the global frame.
So a single difference-of-means direction per residue type — the obvious thing
to try, and what the paper's perturbation experiment does — is **statistically
dead in the raw frame** (0.167 vs 0.094, z=+1.5). Canonicalising first (README §3c)
fixes it completely, but canonicalisation is a *read* operation: it needs an
AE encode. What that buys is narrower than it sounds and worth stating
exactly: the pullback needs the residue's backbone frame R, and LD1 emits only
alpha-carbons plus latents, so N and C exist only after a decode. The sequence
is therefore *generate -> decode -> read R -> edit -> decode*, against
*generate -> decode -> encode -> edit -> decode* for the canonical arm. It
saves an encode, not a round trip, and neither touches the sampling loop.

The fix is to learn the canonicalisation as a map and differentiate it. Fit

```
z_can  ≈  (A₀ + Σₖ Rₖ Aₖ) z_raw  +  b(R)
```

by ridge regression on `[z, vec(R), z ⊗ vec(R)]` (8 + 9 + 72 = 89 features),
grouped-CV by protein. **R² = 0.656**, against 0.497 for the same model with
the frame features removed — the frame carries real, non-redundant information
about how to read the code.

The payoff is that this map is **bilinear in (z, R)**, so its Jacobian
`∂z_can/∂z_raw = A₀ + Σₖ Rₖ Aₖ` depends on the residue's frame but **not on its
latent**. That makes the pullback exact and readable straight off the ridge
coefficients — no finite differences, no local linearisation. `scripts/selftest.py`
checks the analytic Jacobian against finite differences (agreement 4.4e-16) and
confirms it varies with R and not with z.

**Pull back with the adjoint, not the pseudo-inverse.** Given a direction
`d_can` that works in the canonical frame, the raw-frame direction is `Jᵀ d_can`,
not `J⁺ d_can`. The pseudo-inverse amplifies exactly the small singular values
where the fitted map is least trustworthy; the adjoint does not. This is visible
in both the geometry and the outcome:

| direction, measured as class separation | separation (σ) |
|---|---|
| raw, type-wide difference of means | 0.388 |
| raw, pulled back with J⁺ | 1.160 |
| **raw, pulled back with Jᵀ** | **2.298** |
| canonical (the ceiling, but needs the encoder) | 5.978 |

and the hit rates follow the same order (0.167 / 0.438 / 0.604 / 0.958). The
adjoint recovers **39%** of the gap between the dead raw direction and the
canonical ceiling, for free, in the coordinates the flow model actually uses.

## 2. Forty simultaneous edits, one decode, the flow model's own latent

The canonical arm cannot run this experiment: re-canonicalising 40 residues
means 40 reads of a latent that is being edited underneath you. The
frame-conditioned arm can, because the pullback is a closed-form function of
each residue's frame. So: take one LD1 sample, edit **40 residues at once**,
decode **once**, and ask what happened to all ~82.

| dose | edited residues reaching target | …and keeping identity | identity kept | **collateral χ1** | **collateral identity** | clash |
|---|---|---|---|---|---|---|
| 1 | 0.213 | 0.213 | 0.999 | **0.000** | **0.000** | 0.002 |
| 2 | 0.594 | 0.542 | 0.916 | **0.000** | **0.000** | 0.010 |
| **3** | **0.632** | 0.534 | 0.763 | **0.000** | **0.000** | 0.027 |
| 4 | 0.566 | 0.413 | 0.572 | **0.000** | **0.000** | 0.048 |
| 6 | 0.389 | 0.199 | 0.267 | **0.000** | **0.000** | 0.082 |
| 8 | 0.301 | 0.111 | 0.152 | **0.000** | **0.000** | 0.115 |

![40 simultaneous edits](figures/multi_edit.png)

`results/knob_frame_multi.csv` · 32 samples × 2 arms × 7 doses.

Two things to take from this. First, **the edits do not interfere**: 40
simultaneous latent edits leave the χ1 of every un-edited residue unchanged, at
every dose, in both the fitted and the random arm — collateral is 0.000, not
"small". The per-residue latent is genuinely local with respect to side-chain
conformation, which is consistent with the decoder reach measured in README §4b.
Second, **identity is the binding constraint, not accuracy**: the hit rate peaks
at dose 3 but identity has already fallen to 0.763 there, so the honest
operating point is dose 2 (0.594 hit, 0.916 identity, 0.542 for both at once).

## 3. Where it works and where it does not

At the canonical operating point (dose 6), 10 of 13 residue types reach 1.000.
**The cell sizes make that number softer than it looks**: GLN, TYR carry n=1,
ASP and SER n=2, and the median cell is 4. The pooled rate over all 96 cases
per dose is the number that carries weight; the per-type split is a breakdown,
not 13 independent results.

The split that *does* replicate, because two independent attacks found it, is
**β-branched and short side chains**:

| residue | `frameJT` @ dose 2 | `canon` @ dose 6 |
|---|---|---|
| LYS | 0.882 | 1.000 |
| GLU | 0.815 | 1.000 |
| ARG | 0.778 | 1.000 |
| LEU | 0.231 | 1.000 |
| ILE | 0.125 | 0.750 |
| **VAL** | **0.000** | 1.000 |
| **THR** | **0.000** | 0.750 |

`results/knob_frame_bytype.csv`, `results/knob_frame_bytype_raw.csv`.

Long, flexible, solvent-exposed side chains (K/E/R) steer well in the raw frame;
β-branched and short ones (V/T/I, and LEU) need the full canonical treatment.
The natural reading is that for β-branched residues χ1 is *more* frame-entangled
— the side chain's first atom shell is packed tight against the backbone, so its
latent encoding leans harder on orientation — and a single global bilinear map
is not enough to undo that. This is the sharpest open question the project
leaves: it predicts that a per-type frame map should rescue V/T/I in the raw
frame, which is one experiment we have not run.

## 4. What we tried to break

A steering rate means nothing without the right floor, and our first floor was
wrong in both directions. Ten adversarial reviews of this result produced two
corrections that matter more than any of the rates above.

**The measurement was biased in our favour.** `knob_chi1.py` originally computed
χ1 using the residue's *original* amino-acid type. When an edit changes the
decoded type — which large random edits do constantly and the fitted direction
almost never does — the old type's χ1 atoms are not in the structure, `chi_angles`
returns NaN, and the row scores as a miss **by construction**. That auto-failed
21% of the isotropic null's rows and 33% of the shuffled null's, and 0% of the
fitted arm's. Fixed in `laprot.knob.score_chi1`, which now reports χ1 under both
the original and the decoded identity and leads with the conjunction
(`hit_strict` = reached the target rotamer **and** is still the same residue).
At the three headline operating points the strict reading is *identical* to the
plain one (0.958 / 0.604 / 0.167) — the fitted direction essentially never buys
its hit by changing the residue. Every number here is post-fix; the
measurement jobs were killed and re-run.

**The null was too weak.** A random direction of matched norm is the *easiest*
possible control, because large random latent edits mostly destroy the side chain
rather than reassign it — **69%** of them leave χ1 in its source well, against
41% for the fitted direction. The real
ladder, all measured on the same decode batch:

| floor | what it controls for | canon @ dose 6 |
|---|---|---|
| direction reversed | magnitude, anisotropy, decoder priors — everything but sign | **0.000** |
| isotropic matched norm | edit magnitude only | 0.052 |
| within-type shuffled labels | magnitude **and** the type's pooled covariance | 0.135 |
| resample from P(rotamer \| type) | the natural rotamer prior | 0.443 |
| **fitted direction** | | **0.958** |

The prior-resample floor is the one that embarrasses the original write-up:
simply redrawing a rotamer from the residue type's own distribution beats a
random-direction edit by **4×**. Against the honest floors the effect is smaller
than we first reported, and still large.

**Sign reversal is the result that survives everything.** Negating the fitted
direction — identical magnitude, identical covariance, identical decoder, only
the sign flipped — reaches the target rotamer **0.000** of the time at **every
dose** in the canonical arm: 672 decodes, zero hits, while identity survives.
(Across all four arms the reversed direction hits 49 times in 2,688 — 1.8%,
carried entirely by the arms that do not work.) No account in terms of edit
size, latent anisotropy, or the decoder's own rotamer preferences predicts an
exact zero under sign flip; only a genuinely signed, directional encoding
does.

**Nestedness.** Where the fitted direction misses (n=1,953), the nulls land in
the target bin 5.0% (shuffled), 2.8% (random) and 2.5% (reversed) of the time —
so no null meaningfully succeeds where the direction fails. The nulls are not
finding a different route to the same place.

**The conditional rate** — did it go where it was *aimed*, given that it moved
at all — separates the arms the same way: `canon` 0.987 vs 0.885 shuffled
(z=+4.2), `frameJT` 0.898 vs 0.632 (z=+7.4), and `raw` 0.659 vs 0.626 (z=+0.6),
dead again. `results/knob_frame_conditional.csv`.

## 5. What this costs, and what is still broken

- **The side chain is not clean.** χ1 lands in the right well, but bond lengths
  elsewhere in the side chain compress — the decoder optimises local geometry,
  not packing. Three independent reviews converged on the same prescription: the
  edit needs a side-chain repack to be physically usable. **Not done. This is
  the honest headline limitation.**
- **Clashes rise with dose** (0.082 at dose 6 in the multi-edit run), and the
  bulky aromatics are worst, because they are the ones genuinely relocating mass.
- **Dose is selected, not predicted.** Reporting the best dose per arm inflates
  the rate; the doses above are the peak of a 7-point sweep, and a held-out dose
  would be lower. The reversal and nestedness results do not depend on dose.
- **Small cells.** Per-type rates rest on 1–27 cases each.
- **One review never reported.** Of ten adversarial reviews, the leakage probe
  did not return; leakage rests instead on the protein-grouped split
  (R² = 0.656 grouped-CV here, 0.9998 for the identity probe elsewhere).

## 6. The Part A mechanism is what made this work

The naive edit fails (z=+1.5) and the frame-aware edit works (z=+7.6 to +11.5).
That gap *is* the README's §1: a direction fitted in one orientation is meaningless in
another, and you only know to canonicalise if you have measured the
entanglement first. The analysis earned the intervention.
## Code and artifacts

```
laprot/
  knob.py        frame-conditioned directions (the bilinear pullback and its analytic
                 Jacobian), on-manifold transport edits, honest chi1 scoring, the
                 geometry-violation reference, and the nulls (shuffled / reversed / prior)
scripts/
  knob_sample.py       draw a bank of LD1 samples to steer (the flow model's own latents)
  knob_frame.py        the headline run: 4 arms x 4 nulls x 7 doses, plus N simultaneous edits
  knob_chi1.py         chi1 steering on held-out real structures, with geometry violations
  knob_identity.py     the same machinery applied to residue identity
  knob_composition.py  transport a sample's amino-acid composition (optimal-transport edit)
  knob_tables.py       aggregate the runs into the exact CSVs this document quotes
  knob_figures.py      render figures/frame_steering.png and figures/multi_edit.png
  knob_report.py       pooled reporting across the runs
```

Re-run, in order (needs `scripts/canonicalise.py` first, for
`results/canon_frames.parquet`):

```bash
.venv/bin/python scripts/knob_sample.py --lengths 64 100 --nsamples 80
.venv/bin/python scripts/knob_frame.py --n-trans 110 --per-sample 3 --multi 40 \
    --arms raw frameJT frameJp canon --lengths 64 100 --out results
.venv/bin/python scripts/knob_chi1.py --only real --real-proteins 140 --per-real 8
.venv/bin/python scripts/knob_tables.py    # the CSVs every number here cites
.venv/bin/python scripts/knob_figures.py
```

`scripts/selftest.py` additionally checks, for this code path: the analytic frame
Jacobian against finite differences, that the Jacobian varies with the frame and
not with the latent, that the transport map lands inside the target island, and
that the geometry reference calls real residues clean and flags a stretched bond.
