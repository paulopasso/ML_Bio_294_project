# Preregistration: recovering lost atomistic dependencies

Branch `research/atomistic-dependency-recovery`, based on `74809b8`.
Written 2026-12-04, before the Phase A confirmatory statistic was inspected.

## 0. Premise verification, done FIRST

Every number the brief supplied was checked against the repository before any
design work. All verified unless stated.

| premise | source | verdict |
|---|---|---|
| natural chi1 coordination 0.5700 | `EXPLORATORY-coordination.md:74` | ✅ 0.5700 [0.5656, 0.5741] |
| AE reconstruction 0.5694 | :75 | ✅ (99.2% of natural excess) |
| generated 0.5355 | :76 | ✅ (49.6%) |
| independence baseline 0.5016 | :73 | ✅ [0.4984, 0.5048] |
| generated below independence at range | :101 | ✅ at 7–8 Å |
| chi1 TVD: AE 0.0056, floor 0.0172, generated 0.1256 | :112–114 | ✅ |
| repacking repairs "a substantial portion" | :143 | ⚠️ **understated** — 95.5%, and at a 3.2 Å cutoff the residual is *statistically indistinguishable from zero* |
| physical-space +0.195 vs latent +0.062 | `FINDINGS-chemical-feasibility.md` | ✅ |
| AE preserves ~80% | ✅ `R_F` = 0.801 | |
| natural reconstruct ~0.267 Å | ✅ | |
| free +0.0197 re-encoding gain | ✅ | ⚠️ but see §0.2 |
| "dimension-specific latent spread differences" | my own prior round | ❌ **FALSIFIED, see §0.1** |

### 0.1 FALSIFIED PREMISE: the latent spread mismatch was a convention artefact

`ad1_posterior_audit.py`. La-Proteina's flow trains on `z_latent`
(`proteina.py:301`), and the encoder builds that as

    z_latent = LayerNorm( mean + eps * exp(log_scale) )   (`encoder.py:152-158`)

My previous round compared flow-sampled latents against `["mean"]`, which
differs from the flow's actual training target in **two ways at once**: no
posterior noise, and no LayerNorm. The posterior noise alone is 41.7% of the
mean's own spread.

| comparison | dims whose sd-ratio CI excludes 1.0 | ratio range |
|---|---|---|
| generated vs encoder **mean** (what I did) | **7/8** | 1.00 – 1.65 |
| generated vs **`z_latent`** (the real target) | 3/8 | 0.944 – 1.016 |

Pooled sd: flow 0.9939, `z_latent` 1.0021, mean 0.8583.

**The latent-spread mismatch essentially vanishes under the correct
convention.** The three surviving dimensions deviate by at most 5.6%, which is
detectable with 105 proteins but physically negligible. The generative model
reproduces its training target's marginal latent scale well.

This removes the main support for "the flow samples the wrong latent
distribution" as a *marginal* claim, and it is a correction to my own previous
findings, not to the brief. I will state it as such in the final report.

### 0.2 Consequence: the free +0.0197 cycle gain is now suspect

My Phase C/D cycle used `E(·)["mean"]`. Since `mean` has sd 0.8583 against the
flow's 0.9939, one cycle is a **13% contraction** of latent scale. The "free
gain" may therefore be the brief's **diversity confound** — smoothing toward
common rotamers — rather than a correction. **Pre-declared:** the cycle will be
re-run under both conventions, and if the gain appears only with `mean`, it is
classified as contraction, not correction, and discarded.

### 0.3 The existing coordination statistic is confounded with repacking

`C_clash` (`diag_coordination.py:134`) scores a pair by a **saturating clash
penalty at 3.2 Å**; `baseline_repack.py` **minimises clash**. So "repacking
restores coordination to 95.5%" is the brief's **objective confound**: the
baseline optimises the very quantity the metric rewards. Any claim about
remaining joint-dependency headroom must be made on a statistic that is not
clash-based. That is what Phase A builds.

## 1. Phase A primary statistic, fixed before inspection

Dependence discrepancy `D`, in `ad2_dependency.py`:

- **clash-free**: co-occurrence of chi1 rotamer states only, no energy term, so
  a clash-minimising repacker has no privileged access to it.
- **marginal-free**: the 4 independent adjacent-cell **log odds ratios** of
  each 3×3 context table. These are invariant to rescaling either margin —
  closed-form equivalent to comparing tables after iterative proportional
  fitting — so wrong marginals with right dependence score perfectly, and
  vice versa. This is what separates the brief's marginal confound from a
  genuine joint-distribution claim.
- **context-conditioned**: stratified by canonical unordered residue-pair
  identity, contacting pairs only (C-beta < 8 Å, |i−j| ≥ 3), with ≥ 40 pairs
  required in **every** arm and the qualifying contexts **shared**, so no arm
  is scored on a subset convenient to itself.
- **finite-sample controlled**: a permutation null that independently permutes
  i-states and j-states within a context, exactly preserving both conditional
  margins while destroying all association. This gives the floor.

Haldane–Anscombe 0.5 continuity correction. Weights from the reference's own
support. Protein-level bootstrap throughout; the protein is the unit of
inference.

## 2. Phase A gate (binding)

Dependency recovery proceeds only if **all four** hold:

1. `D(generated) > D(ae_recon)` — the deficit is generative, not representational.
2. Their protein-level CIs are disjoint.
3. `D(ae_recon)` is near the permutation floor — i.e. the autoencoder reference
   is a meaningful target rather than itself broken.
4. Ordinary repacking leaves **materially more** than zero headroom on this
   clash-free statistic. Given §0.3, I expect repacking's 95.5% to shrink
   substantially here; **if repacking still closes ≥ 80% of the headroom, the
   dependency-correction direction is declared dead** under the brief's
   stopping rule "cannot outperform a simple baseline", and I will say so
   rather than continue.

## 3. Pre-declared traps

- **Diversity confound.** Any arm that improves `D` while reducing conditional
  rotamer entropy is reported as collapse, not recovery. Entropy is reported
  beside every `D`.
- **Objective confound.** No arm may be evaluated on the statistic it
  optimises. A dependency-aware correction fitted to odds ratios will be
  evaluated on independent atomistic metrics as well.
- **Graph confound.** Any graph-structured correction must beat *both* a
  randomised-edge and a parameter-matched no-neighbour control, or graph
  structure is not claimed as the cause.
- **Posterior confound.** Already triggered once (§0.1). Every latent
  comparison from here states which convention it uses.
- **Compute confound.** Cost reported per arm.

## 4. Success thresholds, fixed now

Per the brief's §10, a strong result requires recovering **≥ 1/3** of the
validated dependency deficit with a protein-level CI excluding zero, beating
marginal-only calibration and randomised controls, improving at least one
independent atomistic metric, and preserving marginal fidelity, diversity and
validity. Any of these failing is reported as such.

## 5. What is already known not to be novel

Side-chain interactions; covariance calibration; graph corrections; repeated
encoding; flow re-noising; fixed-backbone packing. And specifically
**Proteina-Complexa already performs inference-time reward-guided search over
this exact latent generator.** The only contribution claimed is the
measurement: locating a dependency failure in a partially latent atomistic
generator and establishing its mechanism.
