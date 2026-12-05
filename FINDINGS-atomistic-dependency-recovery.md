# Findings: recovering lost atomistic dependencies — a negative result

Branch `research/atomistic-dependency-recovery`.
Prereg `PREREG-atomistic-dependency-recovery.md`; log
`RESEARCH-LOG-atomistic-dependency-recovery.md`; novelty
`LITERATURE-atomistic-dependency-recovery.md`.

**Headline: the central hypothesis is not supported, and no correction is
justified.** The mission was to show that partially latent generation fails to
reproduce conditional dependencies the autoencoder represents, and to recover
them cheaply. Three of the four load-bearing claims turned out to be artefacts
— two of them mine, from the previous round and from this one — and the
cheapest correction family failed against its own controls.

Unit of inference: the protein. 90 crystals, 80 generated samples, 40 of them
held out. Costs: every experiment below is minutes, not hours; nothing was
refolded; no model was downloaded.

---

## 1. Direct answers

**1. Is the missing conditional dependency phenomenon genuine?**
**Not demonstrated.** A decoded deficit is real but is not separable from the
already-documented *marginal* deficit. An independent review showed that an
artificial arm carrying the reference's **exact** odds ratios with the
generated arm's collapsed margins scores 0.926 on my statistic, against real
generated's ~1.02 and a zero-association arm's 0.993. At these supports the
statistic cannot make the one distinction it was built for.

**2. Marginal, joint, representation or sampling?**
**Marginal, and already known.** χ1 TVD 0.1395 for generated against 0.0056
for autoencoder reconstructions (0.0172 floor) was in the repository before
this round. Every *verified* latent-distribution measure matches (§3).

**3. Which mechanism contributes?**
On the evidence here, **none that is latent-distributional**. The deficit is in
the decoded torsion marginals, with the latent law matching its training target
on every measure whose convention I could verify.

**4. Can we causally correct it?**
**No.** Context-conditioned latent calibration, fitted on train proteins and
evaluated on protein-disjoint test proteins, moved χ1 TVD from 0.1395 to
**0.1392** and *lowered* entropy. It beat neither the context-free nor the
shuffled-identity control.

**5. Does it improve independent atomistic realism?** No. Clash, identity
preservation and entropy are unchanged or slightly worse.

**6. Does it beat calibration, re-encoding and repacking?** There is nothing to
beat with. Re-encoding does nothing for rotamer statistics under **either**
latent convention (TVD 0.1395 both). Repacking robustly fails to close the
dependency gap but worsens marginals (0.1343 vs 0.1256, pre-existing).

**7. Validity, diversity, designability?** Not reached. No arm earned the
expense, so no refolding was run — per the brief's §13.

**8. What is genuinely new?** Essentially nothing publishable. See
`LITERATURE`. The one transferable methodological point is §4.1: an
autoencoder reconstruction of the structures used as the reference is an
**invalid baseline**.

**9. What claims are defensible in a paper?** Only: the physical-feasibility
and representation-retention results from the *previous* round, and the
corrections in §3–4 as cautionary methodology. Not a dependency-recovery
result.

**10. Is continued investment justified?** **No, not on this hypothesis.** Four
of the brief's own stopping rules fire simultaneously (§5).

---

## 2. What the brief's premises actually say (all verified)

| premise | verdict |
|---|---|
| coordination 0.5700 / 0.5694 / 0.5355 / 0.5016 | ✅ exact |
| generated below independence at 7–8 Å | ✅ |
| χ1 TVD 0.0056 / 0.0172 / 0.1256 | ✅ |
| physical +0.195 vs latent +0.062; AE retains ~80%; recon 0.267 Å | ✅ |
| repacking repairs "a substantial portion" | ⚠️ the repo says **95.5%, indistinguishable from natural** — but see §4.2 |
| "dimension-specific latent spread differences" | ❌ **falsified, §3.1** |
| free +0.0197 re-encoding gain | ⚠️ real on `surf_ratio`, but does **nothing** for rotamer statistics (§4.4) |

## 3. The latent distribution matches. Twice I thought otherwise.

### 3.1 The posterior-convention artefact (my previous round's claim)

La-Proteina's flow trains on `z_latent` (`proteina.py:301`), built as
`LayerNorm(mean + ε·exp(log_scale))` (`encoder.py:152–158`). I had compared
generated latents against `["mean"]` — missing both the posterior noise (41.7%
of the mean's own spread) and the LayerNorm.

| comparison | dims with sd-ratio CI excluding 1.0 |
|---|---|
| vs `mean` (what I did) | **7/8**, ratios to 1.65 |
| vs `z_latent` (the real target) | 3/8, all within 5.6% |

Pooled sd: flow 0.9939, `z_latent` 1.0021, `mean` 0.8583. **The latent-spread
finding is withdrawn.**

### 3.2 A second artefact, from an unverified bank (this round's claim)

I then found that *conditioned on residue identity* generated latents were
1.65× narrower, and decomposed the variance to argue the flow allocates too
much variance between residue types and too little within. The within/total
ratio is scale-invariant, so I checked it on both generated banks:

| population | sd | within/total |
|---|---:|---:|
| natural (`z_latent`) | 1.041 | **0.534** |
| generated, `knob_samples.npz` (convention **unverified**) | 0.802 | 0.392 |
| generated, `cf1_structures.npz` (convention **verified**: flat per-dim sd ≈ 1.0, as the LayerNorm forces) | 0.994 | **0.514** |

**It does not replicate on the bank whose convention matches the flow's
training target.** 0.514 against natural's 0.534. The knob bank's latents sit
0.165 from `mean` and 0.49 from `z_latent`, with non-uniform per-dimension sd —
so they are not on the flow's scale, and the "finding" was its convention.
**Withdrawn.** This is the same class of error as §3.1, caught twice within one
session.

### 3.3 No latent coupling to restore

Cross-residue latent residual coupling on contacting pairs, against
partner-shuffled and non-contacting controls. Correlations are scale-invariant,
so a bank scale difference cannot drive this:

| population | contacting | shuffled | excess |
|---|---:|---:|---:|
| natural (`z_latent`) | 0.0423 | 0.0403 | **+0.0020 (n.s.)** |
| generated | 0.0613 | 0.0425 | +0.0188 |

**Natural encoder latents carry no detectable linear cross-residue coupling**,
and generated latents carry *more*, not less. So the brief's proposed
graph-structured dependency correction has nothing to restore. That is
consistent with the decoder being a transformer over all latents plus the
backbone: natural side-chain dependence can be reproduced from backbone
conditioning without latent–latent correlation. The brief warned not to assume
the decoder is independent across residues; it is not.

*(The script prints "retains 940% of natural coupling" — a
divide-by-near-zero artefact, not a finding.)*

## 4. The dependency statistic was fatally confounded

I built a statistic intended to be clash-free and marginal-free: log odds
ratios of 3×3 context tables, which are **exactly** invariant to rescaling
either margin (verified independently to 1.4e-12 against IPF, with the correct
4 degrees of freedom). The design was sound; the application was not.

### 4.1 Reconstruction-as-reference is an invalid baseline

`ae_recon` was built from the **same 90 crystals** that formed the reference,
inside one loop. Its sampling noise therefore cancels against the reference's
while an independent arm's adds.

The tell was in my own output and I did not act on it: **`D(ae_recon)` = 0.1667
sits 0.5188 *below* its own permutation floor of 0.6855.** No independent
sample can beat that floor. Confirmed by construction — a synthetic arm that is
*perfect* by construction scores 0.455–0.533, far worse than my "real" 0.167.

Held out properly, the ordering nearly vanishes:

| arm (reference = 45 held-out crystals) | S |
|---|---|
| `ae_recon` of the *other* 45 | 0.920, 1.022, 0.902 |
| **real crystals**, the other 45 | 0.901, 0.973, 0.918 |
| generated | 1.058, 1.158, 1.060 |

**The 0.793 "headroom" collapses to ~0.1.** Real crystals score like
reconstructions. Gates 1 and 2 were measuring protein sharing, not dependence.

Worse, I weakened the prereg criterion in the outcome-determining direction:
§2.3 required `D(ae_recon)` to be **near** the permutation floor — which would
have caught this — and my script silently reparameterised it to `< 0.5`,
*rewarding* the artefact. That is a prereg deviation and it is on me.

### 4.2 It is not marginal-free as implemented

The invariance holds at `eps = 0`; the +0.5 continuity correction breaks it,
and the damage concentrates where cells are empty — **22.4% of generated cells
are exactly 0 against 7.9% experimental**. IPF-ing reference tables to the
generated arm's margins, preserving odds ratios exactly, **doubles D** (0.514 →
1.017) and moves S 92% of the way to "no dependence".

So the headline comparison cannot distinguish a joint deficit from the known
marginal collapse, which is the only distinction the design existed to make.

Also: per-LOR sampling sd is ≈0.65–0.72 against a reference mean |LOR| of
0.648 — **signal-to-noise ≈ 1**. `MIN_SUPPORT = 40` over 9 cells cannot
support a 4-parameter association estimate. And pooling pairs across proteins
books between-protein marginal heterogeneity as association (~22% of the
reference's apparent association).

### 4.3 Three successive inference attempts failed

`ad2`'s bootstrap put **every** point estimate below its own CI. `ad3`'s
scale-free ratio `S = D/D(perm)` did not restore coverage either — and the
denominator converges to a constant, so it is asymptotically inert and cannot
be a bias correction at all. `ad4`'s matched-size subsampling is valid
inference, but it cannot repair §4.1 or §4.2.

**Two claims retracted along the way.** (i) `S = 1.029 > 1` as "dependence
actively worse than none" — under valid inference generated sits
`+0.0156 [−0.0744, +0.1007]` from its own null, i.e. **absent, not inverted**,
and a zero-association arm scores 0.993 ± 0.023 so 1.03 is untested noise.
(ii) "Repacking closes 28.8% where it closed 95.5% on `C_clash`, the objective
confound removed." The *qualitative* claim is the most robust thing here —
repacking does essentially nothing, in every seed. The **number is not**: it
read 24.7%, 1.9% and 28.8% across three versions of my own statistic, and
flips sign across RNG seeds. The confound in `C_clash` is real (it is a
saturating clash penalty; the repacker minimises clash) but I cannot quantify
it with this instrument.

### 4.4 The correction fails against its own controls

Context-conditioned affine calibration, fitted on 40 train proteins against 45
train crystals, evaluated on **40 protein-disjoint test proteins** with a
**held-out** 45-crystal reference:

| arm | χ1 TVD | entropy | clash | ident changed | \|δz\| |
|---|---:|---:|---:|---:|---:|
| identity (dose-zero) | 0.1395 | 0.9418 | 0.0327 | 0.0 | 0.000 |
| **calibrated** | **0.1392** | 0.9404 | 0.0335 | 0.4 | 0.386 |
| global affine (context-free) | 0.1363 | 0.9412 | 0.0393 | 0.2 | 0.325 |
| shuffled identity | 0.1249 | 0.9473 | **0.1054** | **5.5** | 0.554 |
| cycle, `z_latent` | 0.1395 | 0.9423 | 0.0329 | 0.0 | 0.488 |
| cycle, `mean` | 0.1395 | 0.9412 | 0.0334 | 0.0 | 0.167 |
| experimental | 0 | 1.1992 | — | — | — |

Calibration beats **neither** control. The shuffled-identity control "wins" on
TVD only by tripling clash and changing 5.5 identities — a reminder of why the
controls were preregistered.

**The pre-declared cycle test (PREREG §0.2) returns a clean negative**:
re-encoding changes rotamer statistics by nothing measurable under either
convention. The previous round's free +0.0197 was a `surf_ratio` effect and is
**not** a rotamer-distribution correction.

## 5. Why I stopped

Four of the brief's §13 stopping rules fire at once: the motivating discrepancy
does not survive valid controls (§4.1–4.2); the candidate cannot outperform a
simple baseline (§4.4); the one mechanism I found does not replicate under a
verified convention (§3.2); and there is nothing left for the proposed
graph-structured correction to restore (§3.3).

Per the brief, I did not proceed to the graph correction, the flow-refinement
family, or any refolding. Building a dependency-aware correction now would mean
optimising a proxy I have just shown cannot measure what it claims — precisely
the failure mode the brief's guiding principle names.

## 6. What a future attempt would need

1. **A held-out reference, always.** Never score an arm against reconstructions
   of the reference structures.
2. **A statistic with usable SNR.** Per-pair log odds ratios are at SNR ≈ 1
   here. A protein-clustered log-linear / GEE association model with
   pair-identity strata would give both a correct null and a variance estimate;
   `mean|ΔLOR|` with a percentile bootstrap gives neither.
3. **Arm-label permutation at the protein level** for the between-arm contrast,
   rather than a per-arm normaliser.
4. **Symmetric masks.** Crystals were scored on their real masks and generated
   structures on idealised ones; unresolved side chains are non-randomly
   missing (flexible, exposed, unusual χ1), so the reference is conditioned on
   well-ordered residues and the generated arm is not.
5. **Verified latent provenance** for every bank before any latent comparison.
   Twice in one session this was the whole finding.

## 7. Scoreboard against the brief's own levels

**Level 1 (strong diagnosis): not reached** — the dependency failure is not
separable from the known marginal one. **Levels 2–4: not reached.** What this
round produced is three corrections to prior claims and one reusable warning
about reconstruction-as-reference. That is real work, and it is not a
contribution to the literature.
