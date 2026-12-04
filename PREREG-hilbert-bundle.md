# Pre-registration: is La-Proteina's latent space a fibre bundle worth the name?

> Written **before** running any new experiment. Branch
> `research/hilbert-bundle-latent-geometry`. Nothing in `latent-knob` or `main`
> is modified; all new outputs go to `results/hb/` and `figures/hb/`.
>
> Amendments are appended with a date and never rewrite earlier text.

## 0. What exists already, verified

Re-read from the repository, not from the brief. `results/knob_frame_contrast.csv`
confirms every number we were given:

| arm | peak hit | dose | shuffled null | z | reversed |
|---|---:|---:|---:|---:|---:|
| `raw` | 0.1667 | 3 | 0.0938 | +1.50 | 0.1562 |
| `frameJp` (J⁺) | 0.4375 | 3 | 0.0938 | +5.39 | 0.0000 |
| `frameJT` (Jᵀ) | **0.6042** | 2 | 0.0833 | **+7.60** | 0.0104 |
| `canon` | 0.9583 | 6 | 0.1354 | +11.45 | 0.0000 |

n = 96 transition cases per cell, 6 doses, peak dose selected per arm.
`results/canon_frames.parquet` holds 5,625 residues over 375 proteins with
`raw*`, `can*`, `vec(R)`, χ1 and rotamer label.

**The most important correction to the brief's framing.** The brief proposes
studying the decoder Jacobian `J_i = ∂s_i/∂z_i ∈ R^(m×8)`. That object does not
exist anywhere in this repository. The `J` in `frameJT` is something else
entirely: `laprot/knob.py:FrameMap.jac` returns the Jacobian of a **ridge-fitted
bilinear canonicalisation map** `z_can ≈ (A₀ + Σₖ Rₖ Aₖ) z_raw + b(R)`, so

```
J(R) = A₀ + Σₖ Rₖ Aₖ ∈ R^(8×8),     ∂J/∂z = 0 exactly.
```

It is square, frame-dependent, latent-independent, and has nothing to do with
decoded side-chain geometry. Every claim below is about *this* operator. A
decoder-Jacobian study is a different project and we do not conflate them.

## 1. Two facts that are true by construction, and what they kill

These are algebra, not findings. We state them first so we cannot later mistake
them for discoveries.

**(a) The bundle is flat and globally trivial.** `z_can` is a single common
coordinate system reached from every residue by `J(R_i)`. So the canonical frame
*is* a global trivialisation, and the transport it induces,

```
P_{i→j} = J(R_j)^{-1} J(R_i),
```

composes exactly (`P_{j→k} P_{i→j} = P_{i→k}`) and has **holonomy exactly `I`
around every closed loop**. Zero curvature, by definition of a trivialisation.

Consequence for Experiment D: a connection Laplacian `L_P` built from these
operators is *exactly* the ordinary graph Laplacian conjugated by the
block-diagonal `blockdiag(J(R_i))`. It is similar to `L ⊗ I`, carries the same
spectrum up to that conjugation, and contains **no information the per-residue
`J(R_i)` does not already carry**. HilbNets earn their keep on *non-trivial*
connections; a flat trivial bundle is the one case where the machinery is
vacuous. We therefore predict Experiment D cannot beat "independent per-residue
geometric conditioning with no graph interaction", and we will not build a
HilbNet.

**(b) The two existing arms differ by exactly one object: the pullback metric.**
With `G(R) = J(R)ᵀJ(R)` and `J` invertible, `J⁺ = G^{-1}Jᵀ`, hence

```
Jᵀ d  =  G · (J⁺ d).
```

So `frameJT` vs `frameJp` is not "adjoint vs inverse" as a matter of taste. It is
a direct, already-collected measurement of whether the relevant geometry is the
**raw Euclidean** one or the **decoder/map pullback** one. The repo found Euclidean
wins (0.604 vs 0.438) and recorded it as a conditioning heuristic. We think it is
the one real geometric result here, and §2 says why.

## 2. The hypothesis we actually want to test

`pull_back` **normalises its output to unit norm** (`laprot/knob.py:663`), so all
arms are dosed at **matched raw-latent norm**. Under that budget, for a linear
canonical-space score `s(v) = ⟨d_can, J v⟩`, Cauchy–Schwarz gives

```
argmax_{‖v‖₂ = 1} ⟨d_can, J v⟩  =  Jᵀd_can / ‖Jᵀd_can‖.
```

**Jᵀ is not a transport operator. It is the steepest-ascent direction of the
concept score under the raw-norm budget** — the Riesz representative of a
*covector* `d_can`, taken in the raw Euclidean metric. `J⁺` instead solves a
different problem: hit the canonical displacement *exactly*, spending whatever
raw norm that costs, including on `J`'s small singular values.

**H-metric (our primary hypothesis).** The `frameJT > frameJp` gap is caused by
the matched-raw-norm budget, not by any transport or bundle property. The
concept is a one-form; the useful geometry is the dual pairing plus a raw-norm
budget; and the budget is binding because raw latent displacement is what
destroys amino-acid identity (the repo's own §2: identity, not accuracy, is the
limiting constraint).

This reframes an existing result rather than adding an arm, and it is falsifiable.

## 3. Pre-registered predictions

Define the one-parameter family interpolating the two existing arms:

```
v_α(d_can, R)  ∝  G(R)^{-α} J(R)ᵀ d_can,      α ∈ [0, 1],
```

`α = 0` is `frameJT`, `α = 1` is `frameJp`. Primary metric: χ1 rotamer hit rate
under `laprot.knob.score_chi1` `hit_strict` (reached target bin **and** identity
preserved), exactly as the existing runs score it.

| # | prediction | falsified if |
|---|---|---|
| **P1** | Holonomy of `P_{i→j}` around closed loops is `I` to machine precision (‖·‖ < 1e-10); composition is exact. | any loop deviates — would mean the fitted map is not a trivialisation |
| **P2** | `Jᵀd = G J⁺d` numerically for all sampled frames. | algebra wrong / `J` rank-deficient |
| **P3** | **At matched raw norm, hit rate decreases monotonically in α**, peaking at α = 0. | a strict interior peak (α* ∈ (0,1)) beats both endpoints by a protein-bootstrap CI that excludes them |
| **P4** | **At matched canonical-displacement norm `‖J v‖`, the α ordering flattens or reverses**, with α = 1 no longer worse than α = 0. | α = 0 still strictly wins under the canonical-norm budget |
| **P5** | Class separation in canonical space, as a function of α, reproduces the three recorded separations (0.388 raw / 1.160 J⁺ / 2.298 Jᵀ) and is *monotone decreasing in α*; it rank-orders the α hit rates. | separation does not recover the recorded values, or does not rank-order outcomes |
| **P6** | A connection Laplacian on these `P`'s gives **no** improvement over per-residue conditioning without graph interaction, beyond numerical noise. | geometry-aware aggregation beats the no-graph arm on held-out residues |
| **P7** | `J(R)` is well-conditioned and close to full rank (κ < 20, effective rank > 6), so the `Jᵀ`/`J⁺` gap is **not** a null-space artefact but a genuine metric effect. | κ is large / rank collapses — then the gap is conditioning and H-metric needs rewriting |

P3 and P4 together are the test. P3 alone is consistent with both our account and
"Jᵀ happens to be better conditioned"; **P4 is what discriminates**, because a
budget explanation requires the ordering to depend on which budget is matched.

## 4. Staging, and the stopping rule

**Stage 1 — zero decodes, pure linear algebra on the fitted map and
`canon_frames.parquet`.** P1, P2, P5, P7, plus Experiment A's variance
decomposition: how much of the variation in canonical concept direction is
explained by residue type, and how much by backbone geometry, rotamer state,
secondary structure and spatial neighbourhood beyond type. Cost: seconds.

**Stop here and abandon the bundle framing if:** P1 and P2 hold (confirming
flatness and the metric identity) *and* P5 fails to rank-order. Then there is no
geometry to find and we report that.

**Stage 2 — pilot decodes.** Only the α sweep, P3 and P4, on a held-out protein
split, matched seeds/residues/initial latents across α. Budget 5 α values × 3
doses × ~96 cases, two norm conventions — the same order as one existing arm
(~2,900 decodes), on MPS.

**Stage 3 — only if P3/P4 separate.** Unseen proteins, cross-residue-type
transfer where descriptors are compatible, off-target and clash accounting,
protein-level bootstrap CIs, decoder linearisation error vs dose.

**Stage 4 — nothing expensive.** No refolding. The repo's own limitation stands:
the edited side chain needs a repack, and we are not fixing that here.

## 5. Controls and threats, fixed in advance

- Matched across α arms: proteins, residues, initial latents, target rotamer,
  seeds, dose grid, decoder, scoring code.
- Both norm conventions reported, never one alone (that is P3/P4's whole point).
- **Full dose–response reported**, not peak-only. The existing peaks are
  dose-selected and we treat them as biased upward.
- The frame map is refit **on training proteins only**, grouped by `pid`;
  α is chosen on validation proteins, evaluated on test proteins. No residue
  from a protein appears in two splits.
- Nulls carried over unchanged from `laprot.knob`: shuffled-within-type,
  reversed, isotropic matched-norm, and the prior-resample floor — the last of
  which the repo showed is the floor that actually hurts.
- Protein-level bootstrap CIs; residues within a protein are not independent.
- Multiplicity: 5 α values on the primary metric, Holm-corrected.
- Report all failed decodes and exclusions. χ1 is scored under both original and
  decoded identity, as the fixed scorer does.

**Circularity, stated explicitly.** `d_can` is fitted in canonical space and
`J` maps into canonical space, so canonical-space separation (P5) is *partly
circular* and we use it only as a Stage-1 triage proxy, never as evidence. The
evidence is the decoded χ1 outcome (P3, P4) — a finite, nonlinear intervention
measured on the decoded structure, which the linearisation does not get to
predict for free.

**Novelty, stated in advance.** Jacobian/pullback-metric latent editing and
connection Laplacians are both well-established (Singer–Wu vector diffusion
maps; sheaf neural networks; gauge-equivariant CNNs; pullback-metric studies of
generative latent spaces). If H-metric survives, the contribution is a
*correct geometric reading of an existing protein-model result* — covector not
vector, raw-norm not pullback-norm — and explicitly **not** a new architecture.
We will not claim novelty for renaming latents as fibres.

## 6. What a negative result looks like, and that it is fine

The most likely outcome, given §1, is: the bundle is flat and trivial, so the
HilbNet apparatus does not apply; P6 confirms the connection Laplacian is
vacuous here; and the only durable statement is the H-metric reinterpretation.
That is the result we expect to report. If P4 also fails, we report that the
`Jᵀ` advantage is unexplained conditioning and that the bundle framing bought
nothing.

---

## Amendment 1 (2026-12-03) — Stage 1 outcomes, and a sharper P3

Stage 1 is done (`scripts/hb1_algebra.py`, `scripts/hb2_tradeoff.py`,
`results/hb/`). Written **before** any decode. Results:

**P1 confirmed.** Holonomy `‖H−I‖/√8 < 5.9e-13` over 400 random closed loops;
composition error `< 3.3e-14`. The fitted canonicalisation is a global
trivialisation and the induced connection is flat, exactly as the algebra said.

**P2 confirmed.** `max ‖Jᵀd − G J⁺d‖/‖Jᵀd‖ = 1.9e-13`.

**P5 confirmed, on held-out proteins.** Fitting concept axes on train proteins
and evaluating on test proteins reproduces the repo's recorded ordering —
raw-space class separation 0.40 (repo: 0.388), J⁺ 1.01 (repo: 1.160), Jᵀ 1.70
(repo: 2.298) — and both separation and gain are monotone decreasing in α.
Our magnitudes are lower than the repo's, as expected for held-out proteins.

**P7 partly falsified, and this is the important one.** `κ(J(R))` has median
5.05 and effective rank 7.36/8, but a heavy tail: p95 = 72, max = 6155. So the
pre-registered premise "κ < 20, therefore the gap is a metric effect and not a
conditioning artefact" is false for roughly 20% of frames.

**The α family is exactly a gain↔alignment dial** (`hb2_tradeoff.json`):

| α | gain (canon displacement / unit raw norm) | alignment cos(Jv, d) |
|---|---:|---:|
| 0 (Jᵀ) | 0.788 | 0.890 |
| 0.25 | 0.782 | 0.922 |
| 0.5 | 0.754 | 0.954 |
| 0.75 | 0.657 | 0.982 |
| 1 (J⁺) | 0.526 | **1.000** (exact, by construction) |

**And the gap is conditioning-driven.** Gain ratio α=0 over α=1, by κ quintile:

| κ bin | 1.7–3.3 | 3.3–5.0 | 5.0–13.6 | 13.6–36 | 36–6155 |
|---|---:|---:|---:|---:|---:|
| gain(α=0)/gain(α=1) | 1.12 | 1.26 | 1.56 | 2.55 | **5.87** |
| gain at α=0 | 0.86 | 0.79 | 0.75 | 0.75 | 0.75 |
| gain at α=1 | 0.77 | 0.63 | 0.48 | 0.29 | **0.13** |

`gain(α=0)` is near-flat in κ; it is `gain(α=1)` that collapses. So Jᵀ is not
*better*, it is *robust*: `G^{-1}` spends the raw-norm budget on `J`'s small
singular directions, which buys no canonical displacement. This is the
repository's own original intuition, stated at `EXPLORATORY-knob.md` §1, and
our budget reframing does not replace it — the budget argument is *why* the
misallocation costs anything, and κ is *how much* it costs. The two are one
mechanism, and the effect size is conditioning-dependent. Our §2 framing was
too clean and is corrected here.

**Revised P3 (supersedes P3; the original is kept above, unedited).** The
decoded χ1 hit rate decreases in α, **and the decrease interacts with κ**:
negligible for well-conditioned frames (κ below the median; predicted gain
ratio only 1.19) and large for the ill-conditioned tail. Falsified if the
hit-rate drop from α=0 to α=1 is statistically indistinguishable across κ
strata, or if it runs the other way. This is a stronger prediction than the
original monotonicity claim, which the gain table above already implies.

**Consequences for scope.**
- H5 / Experiment D is **dead on arrival** and we will not run it. A connection
  Laplacian on a flat trivial connection is the ordinary graph Laplacian
  conjugated by `blockdiag(J(R_i))`; it cannot carry information beyond the
  per-residue `J(R_i)`. P6 is therefore established analytically, not
  empirically, which is cheaper and stronger.
- HilbNets' central assumption does not hold here: median
  `‖PᵀP − I‖/√8 = 8.71`, so the transport is very far from unitary and the
  connection is not metric-compatible. The paper's guarantees (Prop. 4, Thm 1)
  assume unitary transport on a closed base manifold with a genuinely
  non-trivial bundle. Our bundle is flat, trivial, non-unitary and
  8-dimensional. **We report the framework as inapplicable rather than
  adapting it**, which is the honest reading of §9's instruction not to claim
  novelty from terminology.
- Stage 2 is reduced to the one open empirical question: does the decoder's χ1
  outcome follow *gain* or *alignment*, and does it interact with κ. Decodes
  will be **stratified by κ**, which Stage 1 did not anticipate.

---

## Amendment 2 (2026-12-03) — the literature names our mechanism, and predicts a better arm

Written **before** inspecting any Stage 2 decode output. The Stage 2 run was
launched before this amendment and its results have not been read.

The targeted literature review (§9) returns a result that reframes the whole
investigation, and it is not from geometric deep learning. **The Jᵀ-versus-J⁺
choice is textbook inverse kinematics**, surveyed by Buss (*Introduction to
Inverse Kinematics with Jacobian Transpose, Pseudoinverse and Damped Least
Squares Methods*, 2009):

- the pseudoinverse gives the least-squares-optimal step for `J Δθ = e`, but
  **near a singularity it must be clamped or it produces very large steps**;
- the Jacobian transpose is the cheap, robust substitute that does not blow up;
- and the principled fix is neither, but **damped least squares**, minimising
  `‖J Δθ − e‖² + λ²‖Δθ‖²`, i.e. `Δθ = (JᵀJ + λ²I)^{-1} Jᵀ e`.

Our Stage 1 measurement is precisely the classical diagnosis: the α=1 arm
collapses exactly where κ(J) is large (gain 0.77 → 0.13 across κ quintiles)
while α=0 is flat. The repo's `EXPLORATORY-knob.md` §1 intuition — "the
pseudo-inverse amplifies exactly the small singular values where the fitted map
is least trustworthy" — is correct, and is a 20-year-old result in robotics.

**This settles the novelty question (§9) negatively, and we state it plainly.**
The `frameJT` result is not evidence of parallel transport, bundle structure, or
anything HilbNet-shaped. It is an instance of pseudoinverse instability near
Jacobian singularities, in a setting where the "Jacobian" is a fitted
canonicalisation map. Renaming the latents as fibres adds nothing. The pullback
metric `G = JᵀJ` and steepest-ascent-via-top-singular-vector are both standard
in the latent-geometry literature; we found no precedent for the specific
Jᵀ/J⁺ *budget* comparison in that literature, but the robotics precedent is
direct and decisive and we defer to it.

**New pre-registered arm and prediction (P8).** Damped least squares,

```
v_λ(d_can, R)  ∝  (G(R) + λ² I)^{-1} Jᵀ d_can ,
```

interpolates α=0 (λ → ∞) and α=1 (λ → 0) but, unlike the `G^{-α}` family,
damps *per singular direction* in the way the classical analysis prescribes.

**P8: DLS with λ selected on validation beats BOTH α=0 and α=1 on test
cases**, under the matched-raw-norm budget, on `hit_strict`. Falsified if the
best validation λ does not beat α=0 on test by a case-bootstrap CI excluding
zero, i.e. if the robust endpoint is already optimal and damping buys nothing.

**P9: the DLS advantage over α=0 is concentrated in high-κ frames**, since that
is where α=1's information is being thrown away by α=0's crude robustness.

λ grid: `{0.01, 0.03, 0.1, 0.3, 1, 3}` times the median singular value of
`J(R)`, so λ is scale-free. **λ is selected on a validation half of the decoded
cases, split by sample `tag`, and evaluated on the held-out half** — the split
is by sample, so no sample contributes to both selection and evaluation. The
test half is not inspected until λ is fixed.

This is the one place this investigation can still produce a *practical*
improvement (H4), and it comes from the robotics literature rather than from the
bundle framing — which is the honest attribution.
