# Findings: confirming DLS, and testing whether it makes better proteins

Branch `research/hilbert-bundle-latent-geometry`. Pre-registration:
`PREREG-dls-downstream.md`, written and committed before any outcome in this
round was inspected. Nothing below redefines an endpoint or a threshold.

**Headline.** The latent-space improvement is real, broad, and causally
explained by numerical conditioning. It does **not** transfer to protein
design. Classification, against the categories fixed in the prereg:
**mechanistic success only.**

---

## The three questions

**1. Is the DLS improvement robust across independent proteins?** **Yes.**
Held-out hit rate 0.4818 vs 0.4410 for `Jᵀ`, a gain of **+0.0412
[+0.0278, +0.0568]**, clearing the pre-registered +0.02 minimum effect. 6/6
held-out samples favour DLS; the effect survives removing the single most
favourable sample (+0.0367). Identity preservation improves at the same time
(+0.0773 [+0.0691, +0.0875]), so this is not a trade. Lengths 64–300,
1400 cases, 84,000 decodes, 0 failures.

**2. Is numerical conditioning genuinely responsible?** **Yes, for about
three-quarters of it.** Spectral flooring takes median κ from 4.93 to 2.00 and
shrinks the `Jᵀ − J⁺` gap from +0.1636 to +0.0450 — a change of **+0.1186
[+0.1033, +0.1352]**, i.e. **72.5% of the gap removed** — while held-out R²
moves only 0.6598 → 0.6452, ruling out the accuracy confound. The effect is
differential in exactly the way a conditioning mechanism requires: −0.1943
[−0.1639, −0.2199] in originally ill-conditioned frames vs −0.0422
[−0.0213, −0.0618] in well-conditioned ones.

**3. Does better latent controllability produce better proteins?** **No.**
Under the frozen damping rule, DLS produces **no physical change whatsoever**
in the design pipeline: surf_ratio gain +0.0000 at every iteration budget from
2 to 40, against `Jᵀ`'s +0.0621. There is no positive gain level at which the
two arms can be matched, so the primary endpoint is not merely unmet — it is
degenerate, and the gate **fails**.

---

## Phase A — wide confirmation

λ was selected on the validation half of samples and evaluated on the held-out
half; no dose was selected retrospectively.

| arm | hit_strict | identity | clash |
|---|---:|---:|---:|
| DLS (λ=1·median σ) | **0.4818** | **0.8627** | 0.0509 |
| `Jᵀ` | 0.4410 | 0.7858 | 0.0514 |
| `J⁺` | 0.2854 | 0.8739 | 0.2159 |

**The binding limitation is the number of independent clusters, not the number
of interventions.** 1400 residue-level cases rest on **11 independent samples,
6 of them in the test half**. All inference is a paired cluster bootstrap over
samples, never over residues; residue-level CIs would be several times too
narrow. 11 clusters is a small number and no amount of residue sampling fixes it.

Stratifications behave as the conditioning account predicts: κ-tertile deltas
+0.0104 / +0.0323 / +0.0805, monotone in conditioning. One residue type
**regresses**: ASP, −0.0936 [−0.1874, −0.0250]. Measured at peak dose rather
than dose-averaged the gain is only +0.0177, below the pre-registered minimum —
the headline depends on averaging over the dose-response, which is the
pre-registered endpoint, and I note the peak-only figure rather than burying it.
4 of 5 DLS operating points dominate a `Jᵀ` point on both axes.

## Phase B — is conditioning causal?

| floor | median κ | `Jᵀ` | `J⁺` | gap |
|---|---:|---:|---:|---:|
| 0.0 (original) | 4.93 | 0.4440 | 0.2793 | +0.164 |
| 0.1 | 4.93 | 0.4443 | 0.2943 | +0.148 |
| 0.2 | 4.93 | 0.4437 | 0.3247 | +0.118 |
| 0.5 | 2.00 | 0.4407 | **0.3947** | **+0.045** |

`Jᵀ` is flat; `J⁺` is what rises. Flooring repairs the operator that small
singular values were hurting and leaves the robust one alone — the asymmetry a
conditioning mechanism demands, and not what a generic perturbation of the map
would produce.

**I am lowering my own earlier number.** The 85% reported from stratification
in `FINDINGS-hilbert-bundle.md` §3 was observational. Measured by intervention
it is **72.5%**, and only the interventional estimate earns the word "causal".
The residual ~27.5% (+0.045, CI [+0.0011, +0.0855], barely excluding zero) is
not conditioning.

**A pre-registered arm failed on its own terms.** The ridge refit does not work
as a conditioning knob at all: κ stays ~5 and rises to 5.67 as R² falls, because
ridge shrinks coefficients rather than the Jacobian's spectrum. Reported, not
dropped.

## Phase C — the design test

### Audit of the brief's premise

Arm A1 as the brief described it has **no referent**. The "noise" arm is
`sc_scale_noise: 1.0` on `local_latents` — a flow-SDE sampler setting, not a
latent intervention — and ProteinMPNN is a sequence step. The true referent is
`scripts/a4_placement.py`, whose plain gradient descent
`z ← z − α·(rms(z)/rms(g))·g` with `g = ∂E/∂z = Jᵀ ∂E/∂coords` **is** the `Jᵀ`
pullback arm. Phase C swaps the direction inside that descent and changes
nothing else: objective, bank, step rule, α, decoder, iteration budgets, seeds
and evaluation code are identical.

### Reproduction before modification

| | this run | Agent 4 |
|---|---:|---:|
| surf_ratio gain, 30 iters | **+0.0621** | +0.062 |
| H-bond change | **−31.0%** | −29.7% |
| identities changed | 0.12/128 | 0.1/128 |
| Rg | 2.116 (unchanged) | bit-identical |

### Guards

- **A0 is bit-identical across arms**: max across-arm SD over all metrics at
  0 iterations = 0.00e+00.
- **Arm dispatch**: no two arms produced identical update vectors
  (|corr| of first update: `Jᵀ`/DLS 0.018, DLS/`J⁺` 0.569, all others <0.02).
  This is the guard against the silent arm-selection bug, and it passed.
- **Matched latent step**: by construction via the shared relative-step rule.

### Result

| arm | 30 iters: surf_ratio gain | H-bond % | exp. hyd. SASA % |
|---|---:|---:|---:|
| `Jᵀ` (Agent 4) | +0.0621 | −31.0 | +14.2 |
| **DLS** | **+0.0000** | −0.3 | +0.6 |
| `J⁺` | +0.0000 | −0.3 | +0.0 |
| random | −0.0143 | −2.0 | +0.5 |

DLS moves the latents as far as `Jᵀ` does (lat_disp 0.0419 vs 0.0504) and
changes the protein not at all.

**The apparent DLS win is the trap the brief names explicitly.** At matched
iteration budget DLS "retains" +30.7 pp more H-bonds [+24.7, +37.2], p≈0.
That number is worthless: it is entirely an artifact of DLS making no physical
change. "A method that preserves more identities merely because it makes smaller
physical changes is not necessarily better" — here it makes *no* change, and the
matched-gain analysis that would have caught this is degenerate, because DLS
never reaches any positive gain. **0/6 DLS operating points dominate a `Jᵀ`
point.** Reported as a failure, not as a +30 pp improvement.

### Why it fails — mechanism

Per unit of latent step, the physical displacement each direction actually
produces:

| arm | phys. displacement per unit latent step | relative to `Jᵀ` | cos with gradient |
|---|---:|---:|---:|
| `Jᵀ` | 264.5 | 1.000 | 1.000 |
| random | 113.2 | 0.428 | −0.034 |
| **DLS** | **1.16** | **0.0044** | 0.015 |
| `J⁺` | 0.10 | 0.0004 | 0.003 |

DLS spends its entire step budget in directions the decoder barely responds to —
it is **100× worse than a random direction** at producing physical change. The
cause is a spectrum mismatch the frozen λ rule cannot absorb:

| | median κ | spectrum |
|---|---:|---|
| canonicalisation map `J(R)` (Phases A/B) | **4.9** | mild |
| decoder Jacobian `∂coords/∂z` (Phase C) | **212** (p90 504, max 1390) | σ = 2.07 … 0.009, 64% of energy in one direction |

`(JᵀJ + λ²I)⁻¹` scales direction *i* by `1/(σᵢ² + λ²)`. At κ≈5 with
λ = median σ, that ratio across the spectrum is ~5–10×, a gentle re-weighting.
At κ≈212 the same scale-free rule amplifies the smallest direction **163×**
relative to the largest. The λ rule transferred as frozen; the regime it was
calibrated in did not.

This also explains why `Jᵀ` is the *right* operator here while it was the
weaker one there. In the χ1 task the target is a prescribed direction in output
space, so an inverse is what is wanted and damping controls its blow-up. In the
design task the objective gradient is already a pullback, and preconditioning it
by `G⁻¹` rotates the step away from the directions that move atoms.

### What was not run, and why

- **No refolding / co-designability.** It would be spending GPU and a multi-GB
  ESMFold download to refold structures that are, to measurement precision,
  identical to the controls. The design question is answered without it. **I am
  not asking to download ESMFold.**
- **Adaptive λ is untested and stays untested.** A λ matched to the decoder's
  spectrum might work. The brief forbids adaptive damping, and re-tuning λ after
  seeing Phase C fail would be exactly the retrospective selection the prereg
  rules out. Flagged as the obvious next experiment, not quietly run.
- **Arm A5 (ProteinMPNN/B4) was not run.** It is a comparison against a baseline
  for an improvement that does not exist; it would cost GPU hours to compare
  nothing to something.

---

## Honest summary

A textbook numerical-conditioning fix, correctly diagnosed and causally
established in the latent space, buys nothing downstream — because the one
property it depends on, a moderate condition number, does not hold for the
operator the design pipeline actually uses. The informative part of this round
is the **negative transfer and its mechanism**, which is a sharper result than
the confirmation would have been: it says that latent-space controllability
metrics and design outcomes are separated by the decoder's spectrum, and that an
improvement in the former is not evidence about the latter.

The round began from a Hilbert-bundle hypothesis. None of what survived is
bundle geometry: the bundle is flat and globally trivial (holonomy = identity to
5.9e-13), HilbNets' unitarity assumption is violated by a factor of 8.7, and
every real effect here is ordinary linear algebra from the inverse-kinematics
literature. The framework contributed the question, not the answer.
