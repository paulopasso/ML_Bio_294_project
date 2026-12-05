# Research log: atomistic dependency recovery

## Setup
Worktree `/private/tmp/.../atomdep`, branch `research/atomistic-dependency-recovery`
off `74809b8`. Heavy dirs symlinked and gitignored; `results/` is tracked.

## Experiment 1 — `ad1_posterior_audit.py`: the brief's posterior confound, on me

The brief warned that comparing generated latents against encoder *means* is
invalid if the flow trained on posterior *samples*. It does:
`proteina.py:301` returns `encoded_batch["z_latent"]`, and `encoder.py:152-158`
builds that as `LayerNorm(mean + eps*exp(log_scale))`.

My previous round used `["mean"]`. Two errors at once: no posterior noise (which
is 41.7% of the mean's own spread) and no LayerNorm.

| | dims with sd-ratio CI excluding 1.0 |
|---|---|
| vs `mean` (what I did) | 7/8, ratios to 1.65 |
| vs `z_latent` (the real target) | 3/8, all within 5.6% |

Pooled sd: flow 0.9939, `z_latent` 1.0021, `mean` 0.8583.
**The latent-spread finding is withdrawn.** Cost: ~1 min.

## Experiment 2 — the existing coordination statistic is confounded

`C_clash` (`diag_coordination.py:134`) is a saturating **clash** penalty at
3.2 Å. `baseline_repack.py` **minimises clash**. So the repo's "repacking
restores coordination to 95.5%, indistinguishable from natural" is the brief's
objective confound. Everything downstream needed a clash-free statistic.

## Experiments 3–5 — two failed inference attempts, and why they failed

This is recorded in full because the failure changed what I am willing to claim.

`ad2_dependency.py` built the statistic: log odds ratios of 3×3 context tables
(marginal-free by construction, since odds ratios are invariant to rescaling
either margin — the closed-form equivalent of comparing tables after IPF),
clash-free, context-conditioned with shared support, permutation null.

**ad2's bootstrap was invalid**: every point estimate fell *below* its own
percentile CI. `D` is a non-negative absolute difference of noisy log odds
ratios, so noise inflates it in one direction only, and resampling adds noise
to the arm while the reference stays at full data.

**ad3's fix failed too.** The scale-free ratio `S = D(arm)/D(perm(arm))` still
gave `covered=NO` for all three arms, because the permuted denominator is
dominated by a systematic difference and absorbs proportionally less of the
added noise than the numerator.

**ad4 is the correct design**: matched-size subsampling *without* replacement,
identical `m = 60` for every arm, so the inflation is common and cancels in a
difference. Absolute `D` is reported as a point estimate with **no interval**;
every headline claim is a difference. This is the honest resolution — a
bootstrap percentile interval is simply not a valid interval for this
statistic, and no renormalisation makes it one.

**A claim I had to retract between ad3 and ad4.** On ad3's biased statistic
`S(generated) = 1.029 > 1`, which I read as "generated dependence is *actively
wrong*, worse than having none". Under valid inference generated sits
`+0.0156 [-0.0744, +0.1007]` from its own null — indistinguishable. The correct
statement is that the dependence is **absent**, not inverted. The stronger
claim was an artefact of the biased estimator.

## Experiment 6 — `ad4` results (Phase A gate: PASSED)

| arm | D (matched m=60) | its own no-dependence null | chi1 entropy |
|---|---:|---:|---:|
| experimental | 0 by definition | — | 1.2608 bits |
| `ae_recon` | 0.3815 | 0.7564 | 1.2524 |
| `generated` | 1.1421 | 1.1265 | **0.9062** |
| `repacked` | 0.9234 | 0.9004 | 0.9431 |

Valid differences:

| comparison | value |
|---|---|
| `ae_recon` − its own null | **−0.3748 [−0.4646, −0.2767]** real dependence |
| `generated` − its own null | **+0.0156 [−0.0744, +0.1007]** none detectable |
| `generated` − `ae_recon` | **+0.7606 [+0.6687, +0.8437]** |
| `generated` − `repacked` (paired) | **+0.2187 [+0.1598, +0.2833]** |

Repacking closes **28.8%** of the headroom on a clash-free statistic, against
**95.5%** on the clash-based one. The confound, quantified.

**The diversity finding reverses the usual worry.** Generated proteins are
already **0.3546 bits (28.1%) less** diverse in chi1 than natural. So a
correction must *raise* entropy toward 1.26 bits; an arm that lowers it is
making the real problem worse whatever it does to `D`.
