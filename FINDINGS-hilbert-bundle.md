# Is La-Proteina's latent space a fibre bundle worth the name?

> Branch `research/hilbert-bundle-latent-geometry`. Pre-registration and both
> amendments: [PREREG-hilbert-bundle.md](PREREG-hilbert-bundle.md), written
> before the corresponding runs. Nothing in `latent-knob` or `main` was
> modified; all outputs are under `results/hb/`.

## The one-paragraph answer

**No — and the reason is useful.** The frame-conditioned latent geometry that
`EXPLORATORY-knob.md` discovered really is a fibre bundle, but a *flat,
globally trivial, non-unitary* one, which is precisely the case where the
Hilbert-bundle apparatus is vacuous: its holonomy is the identity to 6e-13 by
construction, so a connection Laplacian on it is the ordinary graph Laplacian
in disguise. What the `Jᵀ`-beats-`J⁺` result actually measures is a classical
phenomenon with a classical name — **pseudoinverse instability near a singular
Jacobian**, surveyed in robotics by Buss (2009) — and the repository's own
stated intuition for it was correct. Taking that diagnosis seriously pays off:
the textbook remedy, **damped least squares**, beats the project's best
existing arm on held-out data, raising the χ1 hit rate from 0.396 to 0.445
*while* improving identity preservation from 0.734 to 0.818. That is the one
practical result here, and it comes from the robotics literature, not from the
bundle framing.

## 0. First, a correction to the premise

The brief proposes studying the decoder Jacobian `J_i = ∂s_i/∂z_i`.

> **Correction (2026-12-04).** An earlier version of this section claimed no
> such object exists in the repository. **That was wrong.** `laprot/jacobian.py`
> computes exactly it — `J = d(coords)/d(z_i)` by central differences, with the
> pullback metric `M = JᵀJ` already used there to define a non-arbitrary
> eigenbasis — and `scripts/a4_guide.py` obtains the same object by autograd
> (verified against the finite-difference version at cos sim 1.000000). What is
> true is only the narrower statement below: the `J` in `frameJT` is *not* that
> object. I conflated "the `frameJT` arm does not use the decoder Jacobian" with
> "the decoder Jacobian is absent", and the error mattered, because the decoder
> Jacobian is what the Phase C intervention actually runs on.

The `J` in the `frameJT` arm is the
Jacobian of a ridge-fitted *bilinear canonicalisation map*
(`laprot/knob.py:FrameMap.jac`):

```
z_can ≈ (A₀ + Σₖ Rₖ Aₖ) z_raw + b(R)      ⟹      J(R) = A₀ + Σₖ Rₖ Aₖ
```

square (8×8), dependent on the backbone frame `R`, and **independent of the
latent** (`∂J/∂z = 0` exactly). It says nothing about decoded side-chain
geometry. Every result in this document concerns this operator; the decoder
Jacobian is taken up separately in the Phase C work.

## 1. Verification of the starting numbers

All four reproduce exactly from `results/knob_frame_contrast.csv`:

| arm | peak hit | dose | shuffled null | z | reversed |
|---|---:|---:|---:|---:|---:|
| `raw` | 0.1667 | 3 | 0.0938 | +1.50 | 0.1562 |
| `frameJp` (J⁺) | 0.4375 | 3 | 0.0938 | +5.39 | 0.0000 |
| `frameJT` (Jᵀ) | 0.6042 | 2 | 0.0833 | +7.60 | 0.0104 |
| `canon` | 0.9583 | 6 | 0.1354 | +11.45 | 0.0000 |

**And they replicate at 8× the sample size.** Our independent run (800 cases
from 14 LD1 samples, 81,600 decodes, 0 failures, frame map and directions
fitted on a disjoint 225-protein training split) gives:

| arm | our peak hit | repo | our reversed | repo | our shuffled | repo |
|---|---:|---:|---:|---:|---:|---:|
| `Jᵀ` (α=0) | **0.6262** | 0.6042 | 0.0060 | 0.0104 | 0.0978 | 0.0833 |
| `J⁺` (α=1) | **0.4138** | 0.4375 | 0.0085 | 0.0000 | 0.0572 | 0.0938 |

The existing result stands. The near-zero reversed arm — 0.006 against a 0.626
fitted arm — is as striking as the original write-up says.

## 2. Two facts that are true by construction

Stated in the pre-registration *before* measurement, so they could not be
mistaken for discoveries. `scripts/hb1_algebra.py`.

**(a) The bundle is flat and globally trivial.** `z_can` is one common
coordinate system reached from every residue by `J(R_i)`, so the canonical
frame *is* a global trivialisation and the induced transport
`P_{i→j} = J(R_j)^{-1}J(R_i)` composes exactly:

| quantity | measured |
|---|---|
| holonomy `‖H−I‖/√8`, 400 random closed loops, max | **5.9e-13** |
| composition error `‖P_{i→k} − P_{j→k}P_{i→j}‖/‖P_{i→k}‖`, max | **3.2e-14** |
| `‖PᵀP − I‖/√8`, median | **8.71** |

Zero curvature, exact composition — and *very* far from unitary.

**(b) `Jᵀ = G J⁺` exactly**, with `G = JᵀJ` the pullback metric (max relative
error 1.9e-13). So `frameJT` and `frameJp` differ by precisely one object.

### Why this kills Experiment D analytically

A connection Laplacian `L_P` built from a flat trivial connection is the
ordinary graph Laplacian conjugated by `blockdiag(J(R_i))` — similar to
`L ⊗ I`, carrying no information the per-residue `J(R_i)` does not already
have. **H5 is not worth testing empirically; it is false by algebra.** This is
cheaper and stronger than a decode experiment, and it is why we did not build a
HilbNet.

### Why HilbNets do not apply

The paper (Tandon et al., arXiv 2605.06395) assumes unitary parallel transport
— its Prop. 4 makes metric-compatibility *equivalent* to unitarity — over a
closed Riemannian base manifold, with the interesting content in non-trivial
bundles and infinite-dimensional fibres. Our bundle is flat, trivial,
8-dimensional, and non-unitary by a factor of ~9. Its convergence theorems
(Thm 1, Thm 2) concern sampling density on the base and have no analogue here.
**We report the framework as inapplicable rather than adapting it.**

## 3. What the α-family actually is

`v_α ∝ G^{-α}Jᵀd_can` interpolates `Jᵀ` (α=0) and `J⁺` (α=1). It is exactly a
**gain ↔ alignment dial** (`scripts/hb2_tradeoff.py`, held-out proteins):

| α | gain: canonical displacement per unit raw norm | alignment cos(Jv, d) |
|---|---:|---:|
| 0 (Jᵀ) | 0.788 | 0.890 |
| 0.5 | 0.754 | 0.954 |
| 1 (J⁺) | 0.526 | **1.000** (exact, by construction) |

`J⁺` hits the concept axis perfectly and pays for it in displacement; `Jᵀ`
maximises displacement per unit raw norm (Cauchy–Schwarz) and accepts angular
error.

**And the gap is overwhelmingly a conditioning effect.** `κ(J(R))` has median
5.05 and effective rank 7.36/8, but a heavy tail (p95 = 72, max 6155). Gain
ratio α=0 over α=1, by κ quintile:

| κ bin | 1.7–3.3 | 3.3–5.0 | 5.0–13.6 | 13.6–36 | 36–6155 |
|---|---:|---:|---:|---:|---:|
| gain(α=0)/gain(α=1) | 1.12 | 1.26 | 1.56 | 2.55 | **5.87** |
| gain at α=0 | 0.86 | 0.79 | 0.75 | 0.75 | 0.75 |
| gain at α=1 | 0.77 | 0.63 | 0.48 | 0.29 | **0.13** |

`gain(α=0)` is flat in κ; `gain(α=1)` collapses. **`Jᵀ` is not better, it is
robust.** This falsified our own pre-registered P7 (which assumed κ was small
enough for the gap to be a pure metric effect) and we amended rather than
rewrote.

**The decoded outcome confirms the κ interaction** (`hb4`, 800 cases, matched
raw norm, dose-averaged, sample-level cluster bootstrap, Holm-corrected):

| κ stratum | α=0 | α=1 | Δ | 95% CI | p(Holm) |
|---|---:|---:|---:|---|---:|
| well-cond (κ ≤ 5.2) | 0.467 | 0.428 | +0.038 | [+0.010, +0.062] | 0.017 |
| mid | 0.378 | 0.211 | +0.167 | [+0.136, +0.197] | <1e-4 |
| ill-cond (κ > 20.8) | 0.345 | 0.071 | **+0.272** | [+0.221, +0.313] | <1e-4 |

At well-conditioned frames the two arms are nearly equivalent. **Roughly 85% of
the headline `frameJT`-over-`frameJp` advantage is conditioning, not geometry.**

## 4. The literature names the mechanism, and it is not ours

The targeted novelty review (§9 of the brief) returns a decisive answer from
outside geometric deep learning. Buss, *Introduction to Inverse Kinematics with
Jacobian Transpose, Pseudoinverse and Damped Least Squares Methods* (2009):

- the pseudoinverse is least-squares-optimal for `JΔθ = e` but **must be
  clamped near a singularity or it produces very large steps**;
- the Jacobian transpose is the cheap robust substitute;
- the principled fix is neither, but **damped least squares**, minimising
  `‖JΔθ − e‖² + λ²‖Δθ‖²`, i.e. `Δθ = (JᵀJ + λ²I)^{-1}Jᵀe`.

This is exactly our §3 diagnosis, and it is twenty years old. The pullback
metric `G = JᵀJ` and steepest-ascent-via-top-singular-vector are likewise
standard in the latent-geometry literature (Arvanitidis et al.; Shao et al.;
VAE pullback-metric work). We found no precedent for the specific `Jᵀ`/`J⁺`
*budget* comparison in that literature, but the robotics precedent is direct
and we defer to it.

**Novelty verdict, as §9 demands it be stated plainly.** The `frameJT` result is
not evidence of parallel transport, connections, or bundle structure. It is
pseudoinverse instability near a near-singular fitted map. Calling latents
"fibres" adds nothing, and we claim nothing on that basis.

## 5. The one practical result: damped least squares (P8)

If the diagnosis is right, the classical remedy should beat *both* endpoints.
Pre-registered as P8 in Amendment 2, before any Stage 2 output was read.

`v_λ ∝ (G + λ²I)^{-1}Jᵀd_can`, with λ in units of `median(sv(J))`, **selected
on a validation half of samples and evaluated on the held-out half** (split by
sample, so no sample informs both). `scripts/hb6_dls.py`, `hb7_dls_analyse.py`.

λ chosen on validation: **λ = 1** (validation hit 0.484, vs α=0 0.432).

Held-out half (1,820 decodes per arm, dose-averaged):

| arm | hit_strict | identity kept | clashes |
|---|---:|---:|---:|
| `J⁺` (α=1) | 0.2797 | 0.859 | 0.212 |
| `Jᵀ` (α=0) | 0.3956 | 0.734 | 0.059 |
| **DLS λ=1** | **0.4451** | **0.818** | 0.076 |
| DLS λ=1, reversed | 0.0049 | 0.778 | 0.174 |
| random direction | 0.0544 | 0.612 | 0.178 |

| contrast | Δ | 95% CI | p |
|---|---:|---|---:|
| DLS − `Jᵀ` | **+0.0508** | [+0.0258, +0.0827] | <1e-4 |
| DLS − `J⁺` | **+0.1657** | [+0.1295, +0.1983] | <1e-4 |

**P8 confirmed, and it is a Pareto improvement**: DLS beats the project's best
arm on hit rate *and* preserves identity far better (0.818 vs 0.734) — and
identity, per `EXPLORATORY-knob.md` §2, is the binding constraint, not accuracy.
The held-out λ curve is well-behaved and peaks in the interior:

| λ | 0.01 | 0.03 | 0.1 | 0.3 | **1** | 3 |
|---|---:|---:|---:|---:|---:|---:|
| hit_strict | 0.283 | 0.292 | 0.352 | 0.404 | **0.445** | 0.413 |

**An interior optimum is independently confirmed in the α family.** The
pre-registered falsification criterion for P3 — an interior α beating both
endpoints with a bootstrap CI excluding them — is met:

| contrast | Δ | 95% CI |
|---|---:|---|
| α=0.5 − α=0 | +0.0304 | [+0.0169, +0.0449] |
| α=0.5 − α=1 | +0.1540 | [+0.1324, +0.1739] |

Two different damping families agree, which is the strongest internal evidence
here that the effect is damping and not an artefact of either parameterisation.

## 6. No residual context dependence after canonicalisation

Experiment A / H1, in its only non-circular form. Asking "does backbone
geometry explain variation in the raw-frame direction" is circular: the raw
direction is `J(R)ᵀd_can` and `J` depends on nothing *but* `R`. The real
question is whether `d_can` itself still depends on context.

Fitting stratum-specific concept axes on train proteins and evaluating on test
proteins (`scripts/hb3_context.py`):

| context | pooled AUC | stratum AUC | Δ (95% CI) | cos(pooled, stratum) median |
|---|---:|---:|---|---:|
| secondary structure | 0.9997 | 0.9999 | +0.0001 [+0.0000, +0.0005] | 0.986 |
| burial (RSA tertiles) | 0.9997 | 1.0000 | +0.0003 [+0.0000, +0.0009] | 0.993 |

**This test is ceiling-limited and we do not lean on the AUC.** A single
type-wide canonical axis already separates rotamer classes essentially
perfectly, so there is no headroom in which to detect an improvement. The
load-bearing number is the cosine: the stratum-specific and pooled axes are
nearly parallel (0.99). All the context dependence in this system lives in the
frame map `J(R)` — one SO(3) gauge transformation that canonicalisation already
removes. **There is no residual fibre structure for a bundle framework to
exploit.**

## 7. Hypothesis scoreboard

| | hypothesis | verdict |
|---|---|---|
| H1 | same concept, different latent directions by context | **Yes in the raw frame, but trivially and circularly so** (it is one gauge transformation); **no** residual dependence after canonicalisation (§6) |
| H2 | transportability between local latent spaces | **Yes, but vacuously** — the canonical frame is a global trivialisation, so transport exists by construction and carries no information (§2a) |
| H3 | geometric organisation beyond identity/sensitivity/alignment | **No.** The organisation is exactly ordinary coordinate alignment; §6 finds nothing beyond it |
| H4 | bundle-inspired transport improves controllability | **Improvement achieved (+0.05 hit, +0.08 identity), but not from the bundle framing** — from damped least squares (§5) |
| H5 | neighbourhood structure exploitable by a connection Laplacian | **No, by algebra** (§2a). Not tested empirically because it cannot be true |

Pre-registered predictions: **P1 ✓, P2 ✓, P5 ✓, P6 ✓ (analytic), revised-P3 ✓,
P8 ✓** confirmed; **P3 ✗** (interior optimum, criterion met), **P4 ✗** (the α=0
advantage persists under the canonical-norm budget: +0.111 [+0.093, +0.130] vs
+0.123 [+0.101, +0.146] under raw norm, so our budget explanation is wrong),
**P7 ✗** (κ tail), **P9 ✗** (the DLS gain is *not* κ-concentrated: +0.056
ill-conditioned vs +0.044 well-conditioned) falsified.

P4's failure matters: we proposed that the `Jᵀ` advantage was a matched-raw-norm
budget effect, and it is not — the advantage survives changing the budget. The
conditioning account (§3) is what stands.

## 8. A bug that invalidated our first Stage 2 run

Reported because §6 of the brief requires exclusions and failures to be stated,
and because it nearly became a false finding.

The LD1 sample bank stores Cα coordinates **already in nanometres** (3.8 Å =
0.38). Our first `hb4` script divided by 10 again, collapsing every backbone
tenfold and handing the decoder physically absurd geometry. Decoded χ1 then
landed at the residue type's rotamer prior, and **the dose-0 hit rate was 0.32
instead of 0** — close to the 0.391 prior-resample floor the repository already
documents. On that run α had no effect at matched raw norm and we were one step
from reporting "P3 and P4 falsified" as a result. The same script also used an
all-ones atom mask instead of the atom37 mask from residue type.

Both fixed; dose-0 hit is now 0.0000 with identity 1.0000. **That check is now
printed as a hard guard by both analysis scripts**, because the unedited decode
must never score a hit and any nonzero value means the decode path is broken.
All numbers in this document are post-fix. 81,600 + 48,000 decodes, **0
failures, 0 exclusions**.

## 9. Limitations

- **Sample-level n is small.** The 800 cases come from only **14** LD1 samples
  (DLS: 7 validation, 7 test), and the cluster bootstrap resamples samples, so
  its resolution is limited by 14 clusters. A wider run across lengths
  64–300 is in progress; until it lands, treat the DLS CIs as provisional.
- **One descriptor, one concept.** Everything is χ1 rotamer state. No claim is
  made about other side-chain geometry.
- **The frame map is itself fitted**, with held-out R² = 0.66. Its
  near-singular frames are a property of that fit, not necessarily of the
  decoder. A better-conditioned map would shrink the effect we are explaining.
- **The repository's structural limitation is untouched**: the edited side chain
  still needs a repack. We ran no refolding, per the brief's §7.
- **Per-type cells are small** (§ table in `hb5`), and VAL/THR/SER remain the
  hard cases, consistent with the repo's β-branched finding.
- **No cross-residue-type transport was attempted.** Given §2a (transport is
  vacuous) and §6 (no residual context structure), it would be testing a
  construction rather than a hypothesis.

## 10. What we would do next

1. **Finish the wide-length DLS run** and re-estimate the P8 CIs with ~40+
   samples. This is the only thing needed to make the practical claim solid.
2. **Fix the conditioning at its source** rather than compensating for it:
   refit the canonicalisation map with a spectral floor or an orthogonality
   penalty, so `J(R)` is well-conditioned by construction. §3 predicts this
   shrinks the `Jᵀ`/`J⁺` gap toward the 0.038 seen at low κ — a direct test of
   the whole account, and cheap.
3. **Per-type frame maps for the β-branched residues**, which is the open
   question `EXPLORATORY-knob.md` §3 already identified and which our results
   leave exactly where it was.
4. **Drop the bundle framing.** It generated one good question — "what
   geometry does the pullback actually induce?" — and the answer turned out to
   be classical. Carrying the vocabulary further would be the mistake §9 of the
   brief warns against.

## Code

```
scripts/hb1_algebra.py       holonomy, J^T = G J^+, conditioning, effective rank
scripts/hb2_tradeoff.py      gain-vs-alignment dial, stratified by kappa
scripts/hb3_context.py       is d_can still context-dependent after canonicalisation
scripts/hb4_alpha_decode.py  alpha sweep, two matched-norm budgets, nulls
scripts/hb5_analyse.py       dose-response, kappa interaction, controls (+dose-0 guard)
scripts/hb6_dls.py           damped least squares, validation/test split by sample
scripts/hb7_dls_analyse.py   lambda selection then held-out evaluation
```

Re-run (needs `results/canon_frames.parquet` and `results/knob_samples.npz`):

```bash
.venv/bin/python scripts/hb1_algebra.py      # writes results/hb/hb_split.parquet
.venv/bin/python scripts/hb2_tradeoff.py
.venv/bin/python scripts/hb3_context.py
.venv/bin/python scripts/hb4_alpha_decode.py --n-cases 800
.venv/bin/python scripts/hb5_analyse.py
.venv/bin/python scripts/hb6_dls.py --n-cases 800
.venv/bin/python scripts/hb7_dls_analyse.py
```
