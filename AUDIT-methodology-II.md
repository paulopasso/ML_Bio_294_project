# Methodological audit, part II — §§6–14

Continues `AUDIT-methodology.md` (§§1–5). Same verification key:

`[CODE]` read from source · `[DATA]` recomputed from saved results in this
audit · `[DOC]` from a project document, not independently re-verified ·
`[MATH]` a mathematical consequence, not an experimental result ·
`[INTERP]` scientific interpretation · `[GAP]` asked, not established.

**Four new findings correct or materially qualify the record. They are F8–F11
below and they are collected first.**

---

# NEW AUDIT FINDINGS

### F8. `R_F = 0.801` was reported without an interval. It has one now: [0.68, 0.90]. `[CODE]` `[DATA]`

`cf11_phaseCD.py:86` carries the comment *"bootstrap the ratio itself, paired"*
immediately above `rf = n_["delta"] / d_["delta"]` — which does not bootstrap
anything. It divides two point estimates. **No CI was ever computed for R_F.**

I computed one (paired protein bootstrap over the 8 proteins, 4000 draws,
resampling numerator and denominator together):

    R_F = 0.7985,  95% CI [0.680, 0.902]

This **strengthens** the claim — the preregistered threshold was 0.5 and the
interval clears it comfortably. But the headline figure as published was a bare
ratio of two means with no uncertainty, and that should be said if pressed.

### F9. The "free +0.0197 from re-encoding" is one protein out of eight. `[DATA]`

Per-protein cycle-alone gain, `F(cyc S0) − F(S0)`:

    0.0184,  0.1394,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000

**Six of eight are exactly zero.** The mean of +0.0197 is carried almost
entirely by protein 1 (+0.1394). `FINDINGS-chemical-feasibility.md` §5 promotes
this to *"the cheapest defensible intervention in the project and it was sitting
in plain sight"* and recommends it as justified next step #1. **That
recommendation is not supported by its own data.** The honest statement is: the
autoencoder round trip usually changes `surf_ratio` by *nothing at all*, and
occasionally flips one protein.

The mechanism is the metric, not the model: `surf_ratio` is a threshold count
(§4.2 of part I), so unless a residue crosses RSA 0.5 or an identity changes,
the round trip is exactly identity-preserving on this statistic. Identity
changes through the cycle were **0 across all arms** `[DATA]`.

The later finding that re-encoding does nothing for rotamer statistics
(`FINDINGS-atomistic-dependency-recovery` §4.4) is consistent with this and
should be read as confirming it, not as a separate result.

### F10. The motif experiment uses a different model *and a different autoencoder*. `[CODE]`

`m1_motif_sample.py:63–64, 150`:

```python
LD4 = "checkpoints/LD4_motif_idx_aa.ckpt"
AE3 = "checkpoints/AE3_motif.ckpt"
assert "AE3" in AE3.name, "LD4 must be paired with AE3_motif, not AE1"
```

The source file states it outright: *"LD4 pairs with AE3_motif, NOT the AE1
every other result in this project uses. **The latent space is a different
one.**"*

**Consequence for the transfer claim.** "The chemistry win does not transfer to
motif scaffolding" is weaker than it sounds. η_z = 1.0 on LD1+AE1 and η_z = 1.0
on LD4+AE3 are the same *config key* applied to **two different latent spaces
belonging to two separately trained autoencoders**. The motif result is a valid
statement about LD4 — raising its latent noise hurts motif success — but it is
**not** a clean test of whether the AE1 chemistry effect survives into design.

This cuts both ways and should be presented as such: it weakens the negative
result as evidence against our own method, and it removes a potential criticism
("your own benchmark refutes you"). The accurate framing is *"we tested the
analogous intervention on the motif model and it did not help there."*

### F11. The targeted rotamer search *does* gate on the validated angular H-bond metric. `[CODE]`

Verified, because the brief asked and because a proxy here would have been
serious. `cf8_phaseB2.py:67–76`:

```python
def admissible(X, am, aa, cap, floor_):
    """Whole-structure validity gate. No subsampling."""
    if np.isinf(cap): return True, None
    c, _ = clash_near(X, am)
    if c > cap:                      return False, c
    if len(H.hbonds(X, am, aa)) < floor_:  return False, c
    return True, c
```

`H` is `cf_hbond` — the angular definition validated in `cf2_validate_hbond.py`
against DSSP (Jaccard 0.762), **not** the legacy contact proxy. The gate is
whole-structure, with the docstring explicitly noting "No subsampling" — the
scar left by the strided-penalty bug (part I, §5.3).

---

# §6. The autoencoder round-trip experiment

`scripts/cf10_phaseC.py` (regeneration + cycling), `scripts/cf11_phaseCD.py`
(inference) → `results/cf/cf10_phaseC.parquet`.

## 6.1 What is supplied and what is reconstructed `[CODE]`

```python
def cycle(ae, X, aa, ca):
    am = rc.restype_atom37_mask[np.clip(aa, 0, 19)].astype(bool)
    z  = ae.encode(X, am, aa)["mean"]     # POSTERIOR MEAN
    d  = ae.decode(z, ca)                 # CA supplied from the bank
    return d["coords_ang"], d["aatype"], z
```

| quantity | supplied or reconstructed |
|---|---|
| latent `z` | **posterior `mean`**, deterministic — *not* `z_latent`, no sampling |
| CA trace | **supplied**, unchanged, from the original sample's `ca` |
| all other heavy atoms | **reconstructed** by the decoder |
| amino acid sequence | **reconstructed** — `argmax(seq_logits)`, not supplied |
| atom mask | **reconstructed**, looked up from the decoded `aatype` |

Two things follow. First, the test is *not* "can the AE store this structure" —
the CA trace is given back for free, so only side chains and identity are at
risk. Second, **sequence is genuinely at risk**, which is why `ident_changed` is
recorded; measured result is **0 identity changes across all arms** `[DATA]`.

**Using `mean` rather than a sample is a deliberate and defensible choice here**
— it makes the round trip deterministic, so the measured retention is a property
of the autoencoder, not of a draw. It also means this experiment does **not**
test the representation under the convention the flow model actually uses
(`z_latent`). That is a scope limit, not an error.

## 6.2 The retention statistic `[CODE]` `[MATH]`

    R_F = [ F(cyc S*) − F(cyc S0) ] / [ F(S*) − F(S0) ],      F = surf_ratio

- `S0` = the unmodified decode; `S*` = the improved structure.
- `cyc(X) = D(CA, E(X))` — encode then decode.
- **Both numerator and denominator are differences against the cycled or
  uncycled baseline respectively.** This is the whole point: the cycle *itself*
  shifts `surf_ratio`, so comparing `E(S*)` directly against `S0` would credit
  the method with the autoencoder's own gain.
- It is a **ratio of two bootstrap means**, not a mean of per-protein ratios.
- Preregistered guard: R_F is **withheld entirely** when the denominator is
  below +0.02 or its CI spans zero (`MIN_DEN = 0.02`). This fired for the
  repacking arm (denominator −0.0016) and R_F was withheld rather than reported
  with a caveat — a case of a preregistered rule being honoured against
  interest.

## 6.3 Per-protein results `[DATA]`

| protein | S0 | S_T | cyc S0 | cyc S_T | denominator | numerator | ratio |
|---|---|---|---|---|---|---|---|
| 0 | 0.5333 | 0.6531 | 0.5517 | 0.5926 | 0.1197 | 0.0409 | 0.341 |
| 1 | 0.5577 | 0.6972 | 0.6972 | 0.8366 | 0.1394 | 0.1394 | 1.000 |
| 2 | 0.1702 | 0.7565 | 0.1702 | 0.6408 | 0.5863 | 0.4706 | 0.803 |
| 3 | 0.5723 | 0.6995 | 0.5723 | 0.6995 | 0.1272 | 0.1272 | 1.000 |
| 4 | 0.6957 | 0.6957 | 0.6957 | 0.6957 | 0.0000 | 0.0000 | — |
| 5 | 0.3810 | 0.6838 | 0.3810 | 0.6154 | 0.3028 | 0.2344 | 0.774 |
| 6 | 0.4339 | 0.6942 | 0.4339 | 0.6428 | 0.2603 | 0.2089 | 0.803 |
| 7 | 0.6261 | 0.6502 | 0.6261 | 0.6502 | 0.0241 | 0.0241 | 1.000 |
| **mean** | 0.4963 | 0.6913 | — | — | **0.1950** | **0.1557** | **R_F = 0.799** |

`R_F = 0.799`, 95% CI **[0.680, 0.902]** (F8). Protein 4 contributes no
information (denominator 0), so R_F rests on **7 informative proteins**.

Absolute numerator, as preregistered: **+0.1562 [+0.0658, +0.2620]** `[DOC]`.

## 6.4 A limitation the aggregate hides `[DATA]` `[INTERP]`

Three of eight per-protein ratios are **exactly 1.000**, and the cycle changes
`surf_ratio` by exactly zero for six of eight proteins. This is not fidelity so
much as **metric coarseness**: `surf_ratio` is a ratio of residue counts under a
hard RSA > 0.5 threshold, so on a single protein it takes few distinct values
and is usually invariant to sub-ångström side-chain movement.

So "80% of the improvement survives the autoencoder" is better read as *"the
round trip does not disturb this statistic on most proteins, and on the ones
where it does, it keeps about three quarters"* than as a smooth 80% retention
coefficient. The supporting continuous measurement — natural crystals
reconstruct at **0.267 Å** side-chain RMSD with `surf_ratio` change −0.0106
`[DOC]` — is the stronger evidence for the same conclusion and should carry the
claim.

---

# §7. The latent-temperature experiment

## 7.1 Sampler equations, verified `[CODE]`

`proteinfoundation/flow_matching/rdn_flow_matcher.py`. Interpolation, with
`t = 1` the data endpoint:

    x_t = t·x_1 + (1−t)·scale_ref·ε,        ε ~ N(0, I)

Velocity–score identity, as stated at lines 423–427 and used by `vf_to_score`:

    v(x_t,t) = (1/t)·[ x_t + scale_ref²·(1−t)·s(x_t,t) ]
    s(x_t,t) = [ t·v(x_t,t) − x_t ] / [ scale_ref²·(1−t) ]

Integration step, `sampling_mode: sc` (lines 360–370):

    score   = vf_to_score(x_t, v, t)
    eps     = randn_like(x_t)
    std_eps = sqrt( 2 · g_t · η · dt )
    Δx      = ( v + g_t · score ) · dt  +  std_eps · eps

with `η = sc_scale_noise`. Endpoint handling: above `t_lim_ode = 0.98` the step
switches to a low-temperature ODE with score scale `sc_scale_score_def = 1.5`;
below `t_lim_ode_below = 0.02`, `sc_scale_noise_def = 0.3` replaces η.

## 7.2 The marginal-preservation argument, and exactly what it assumes `[MATH]`

**Claim.** The family of SDEs indexed by `g_t ≥ 0`

    dx = [ v(x,t) + g_t·s(x,t) ] dt + sqrt(2·g_t) dW

all share the marginals of the probability-flow ODE `dx = v(x,t) dt`, **provided
the injected noise variance is exactly `2·g_t·dt`** — i.e. provided η = 1 in the
implemented step.

**Sketch.** If `p_t` is the marginal law of the ODE, it satisfies the continuity
equation `∂_t p_t = −∇·(v p_t)`. Adding a Langevin pair — drift `g_t ∇log p_t`
and diffusion `g_t` — contributes `−∇·(g_t p_t ∇log p_t) + g_t Δp_t`, and since
`p_t ∇log p_t = ∇p_t`, those two terms cancel identically. The Fokker–Planck
equation is unchanged, so `p_t` is unchanged.

**The assumptions, stated because they are load-bearing.**

1. `s(x,t) = ∇log p_t(x)` — the network's implied score must be the *true*
   score. It is a learned approximation, so the cancellation is exact only at
   optimum.
2. Continuous time. The implementation is Euler–Maruyama at 400 steps, so there
   is discretisation error, and that error is **not** symmetric in η: more noise
   means more per-step error to be corrected by a drift that is itself
   discretised.
3. The identity holds for the *marginals*, not the trajectories, and not for any
   functional of a finite sample.
4. `scale_ref` and the `g_t` schedule (`tan` for latents, `1/t` for CA) must be
   the ones the training interpolation assumed.

**Therefore.** η = 1 is the value at which the sampler is *consistent with its
own score correction*; the shipped default η = 0.1 injects **10% of the variance
the correction assumes**, which is a deliberately low-temperature,
under-dispersed sampler.

**This is `[MATH]` and `[INTERP]`, not `[DATA]`.** We did not measure that η = 1
recovers the true latent marginals. We measured that it moves four chemistry
statistics toward natural values and costs 39 points of yield. The
temperature argument is a *motivation and explanation* that the data are
consistent with — it is **not** an experimentally demonstrated mechanism, and
the honest sentence is:

> The default sampler is under-dispersed relative to its own score correction;
> setting η_z = 1 restores the consistent temperature, and we observe the
> chemistry and yield changes that framing predicts.

**What would make it `[DATA]`:** measuring a divergence between generated and
encoder-latent distributions as a function of η and showing it is minimised near
η = 1. We have the machinery (`ad1_posterior_audit.py`) and did not run the
sweep. `[GAP]`

## 7.3 Generation configuration `[CODE]` `[DATA]`

From `results/a3_arm_config.json`, every cell realised and recorded (the config
is read back from the sampler, not assumed):

| cell | η_bb | η_z | L | n | seeds | nsteps |
|---|---|---|---|---|---|---|
| `bb0.1_lat0.1` | 0.1 | 0.1 | 128 | 8 | [0] | 400 |
| **`bb0.1_lat1`** | **0.1** | **1.0** | 128 | 8 | [0] | 400 |
| `bb0.25_lat1` | 0.25 | 1.0 | 128 | 8 | [0] | 400 |
| `bb0.35_lat1` | 0.35 | 1.0 | 128 | 8 | [0] | 400 |
| `bb0.5_lat0.1` | 0.5 | 0.1 | 128 | 8 | [0] | 400 |
| `bb0.5_lat1` | 0.5 | 1.0 | 128 | 8 | [0] | 400 |
| `bb1_lat0.1` | 1.0 | 0.1 | 128 | 8 | [0] | 400 |
| `bb1_lat1` | 1.0 | 1.0 | 128 | 8 | [0] | 400 |
| `bb0.1_lat1.5` | 0.1 | 1.5 | 128 | 8 | [0] | 400 |
| `bb0.1_lat1.5_FINAL` | 0.1 | 1.5 | 128 | 10 | [0,1,2] | 400 |
| `bb0.1_lat{0.1,1}_SCALED` | 0.1 | 0.1 / 1.0 | 128 | 10 | [11] | 400 |
| `bb0.1_lat{0.1,1.5}` | 0.1 | 0.1 / 1.5 | 200 | 8 | [0] | 400 |
| `bb0.5_lat1_bbscore1` | 0.5 | 1.0 | 64 | 2 | [0] | 400 |

**This is a 2-D grid, not a one-knob change** — η_bb was swept independently at
0.1 / 0.25 / 0.35 / 0.5 / 1.0, which is what licenses the claim that the effect
belongs to the *latent* knob specifically. Main sweep is single-length
(L = 128); L = 64 and L = 200 are spot checks only.

Designability scale-up reached **n = 100 per arm** across seeds.

## 7.4 All four chemistry metrics `[DOC]`

Four statistics, each on a different definition, agreeing on the ordering
B0 < B4 < combination < B1:

| statistic | what it is | B0 default | B4 redesign | comb | **B1 knob** | natural |
|---|---|---|---|---|---|---|
| `sap_atom_max` | atom-level, SASA-weighted, **alphabet-free** | 0.341 | 0.494 | 0.637 | **0.805** | 0.866 (crystal) |
| apolar area per residue (Å²) | absolute area | 23.02 | 25.32 | 26.61 | **27.20** | 27.04 (n=60) |
| `hpatch_sc_frac` | **parameter-free** patch fraction | 0.361 | 0.405 | 0.431 | **0.445** | 0.437 (crystal) |
| `wsurf_ratio` | weighted surface enrichment | 0.384 | 0.481 | 0.572 | **0.624** | 0.656 (crystal) |

That the alphabet-free and parameter-free members agree with the
alphabet-dependent ones is the main defence against the alanine-padding failure
mode that killed the combination arm's headline.

## 7.5 Statistics on the headline `[DOC]`

Measured on **folded** structures, among proteins that pass the usability gate:

| arm | n | apolar Å²/res | vs length-matched natural |
|---|---|---|---|
| B0 default | 83 | 23.880 | **−4.127 [−5.026, −3.271]** below |
| B1 knob | 53 | 27.319 | **−0.680 [−1.611, +0.219]** indistinguishable |

Anchor 28.013 Å²/res from 269 crystals at L = 128, **arm and anchor
bootstrapped jointly**. Direct contrast, where the anchor cancels exactly:
**+3.431 [+2.624, +4.221]**, positive in **9 of 9 seeds**.

Conditioning ladder: raw +6.68 → usable-only +3.43 → each arm's own top 53%
+4.08 → **quality-matched pairs +2.899 [+1.593, +4.200]**. **Conditioning halves
the raw gap** — half of what was first seen was a foldability artefact — and the
other half survives.

---

# §8. The usability pipeline behind 92% vs 53%

## 8.1 Which protocol, exactly `[CODE]`

`scripts/a2_designability.py`, `a2_refold.py`, `a2_scaleup.py`.

```python
KIND_CODESIGN   = "all_atom_codesignability"   # model's own sequence
U1_SCTM_INDEXED = 0.8
U2_PLDDT        = 70.0
MODEL_NAME      = "facebook/esmfold_v1"
```

**Resolved, point by point:**

- **Sequence: La-Proteina's own co-generated sequence.** Not ProteinMPNN. This
  is *co-designability*, and it is the right protocol for the claim, because the
  knob is supposed to improve the model's own output — redesigning with MPNN
  would overwrite the very thing under test (and §5 of part I shows it does
  exactly that, erasing the parent's noise level).
- **Folding model: `facebook/esmfold_v1`**, one forward pass per sample.
- **Both gates required.** The reported figure is the **conjunction** U1 ∧ U2.
- **U1** = `scTM_indexed ≥ 0.8`. Note *indexed* TM, not plain `scTM`; both are
  recorded and they differ slightly.
- **U2** = mean pLDDT ≥ 70.0.
- **No diversity clause in this number.** U4 (diversity, patch ≥ 6) and U5
  (aggregation, SAP) belong to the *five-clause* criterion used elsewhere and
  are **not** part of 92% / 53%.
- **Denominator is generation attempts**, not survivors.

## 8.2 Exact numerators and denominators `[DATA]`

Recomputed from `results/a2_designability.parquet`:

| arm | n | U1 pass | U2 pass | **U1 ∧ U2** | scTM | scTM_idx | pLDDT |
|---|---|---|---|---|---|---|---|
| `B0_default` | 100 | 92 | 98 | **92/100 = 92.0%** | 0.9474 | 0.9464 | 85.36 |
| `highnoise_global_1.0` (η_z=1) | 100 | 58 | 54 | **53/100 = 53.0%** | 0.7870 | 0.7652 | 69.17 |
| `etaz1.5_a3bank` (η_z=1.5) | 30 | 10 | 6 | 6/30 = 20.0% | 0.6351 | 0.5971 | 53.11 |
| `B4_mpnn` | 120 | 118 | 120 | 118/120 = 98.3% | 0.9693 | 0.9695 | 87.69 |
| `mpnn_highnoise` | 60 | 59 | 59 | 59/60 = 98.3% | 0.9672 | 0.9652 | 87.46 |
| `rep_hyd6` | 30 | 26 | 27 | 26/30 = 86.7% | 0.9288 | 0.9256 | 83.90 |

**Difference 39.0 points. Fisher exact on [[92,8],[53,47]]: p = 4.490×10⁻¹⁰,
OR = 10.20** `[DATA]` — reproduces the documented 4.5×10⁻¹⁰ exactly.

Two details worth having ready:

- For **B0**, U1 is strictly binding: all 92 U1-passers also pass U2
  (92 = U1 count), while 6 proteins pass U2 but fail U1.
- For **B1**, the two gates cross: U1 = 58, U2 = 54, joint 53 — so five
  U1-passers fail on pLDDT and one U2-passer fails on TM. **pLDDT is the more
  binding gate for the knob arm**, which is consistent with the documented
  observation that U2 is the more composition-sensitive clause.
- η_z = 1.5 degrades monotonically (20.0%), so the trade-off is not a cliff at
  1.0.

## 8.3 Distinguishing this from the other protocols in the repository `[CODE]` `[DOC]`

Four distinct evaluations exist and they are easy to conflate:

| protocol | sequence | gates | where used |
|---|---|---|---|
| **co-designability** (this one) | model's own | U1 ∧ U2 | the 92% / 53% claim |
| **MPNN designability** | ProteinMPNN redesign | U1 ∧ U2 | B4, combination arms |
| **five-clause usability** | model's own | U1–U5 incl. diversity + SAP | adversary analysis, joint yields |
| **motif refolded criterion** | model's own co-generated | 4 motif clauses, no pLDDT gate | §10 |

The five-clause and the two-clause numbers are **not** interchangeable, and
`RESULTS-table.md` §3 explicitly warns that its "usable yield" column (U1&U2)
and its "per 100 attempts" column (five-clause) are different quantities.

---

# §9. Chemistry after matching folding quality

`scripts/a5_chemgain.py:170–215`.

## 9.1 Why matching was necessary `[INTERP]`

The two arms are filtered at different intensities — B0 keeps 92.0%, B1 keeps
53.0%. Any comparison on survivors therefore compares B1's **top half** against
nearly all of B0. If surviving selection itself improves surface chemistry, that
favours B1 for a reason unrelated to the knob. The script says this in its own
docstring before reporting anything.

## 9.2 The matching algorithm `[CODE]`

1. Restrict to refolded, **usable** (U1 ∧ U2) proteins in arms B0 and B1.
2. Standardise `(scTM_indexed, pLDDT)` using the mean and sd of the **pooled**
   usable set, so both arms share one scale.
3. Compute the full pairwise Euclidean distance matrix in that 2-D z-space
   between B1 proteins and B0 proteins.
4. Walk pairs in **ascending distance**, greedily; accept a pair if neither
   member is already used; **stop** when distance exceeds the caliper.
5. **Caliper = 0.5 sd. One-to-one, without replacement.**
6. Contrast is the **paired** difference over matched pairs; bootstrap is over
   the paired differences.

A superseded first attempt defined common support as the overlap of the two
arms' min–max ranges and collapsed to three proteins; the docstring records
this and the reason ("min and max are the two least stable statistics
available").

## 9.3 Result `[DOC]`

Matched pairs reach scTM 0.968 / 0.966 and pLDDT 83.7 / 83.4 — i.e. the match
succeeded, the arms are at equal folding quality.

**Chemistry gain on quality-matched pairs: +2.899 [+1.593, +4.200]**, and the
result is reported as **stable across calipers 0.1–2.0 sd** — a sensitivity
analysis over the one tuning parameter, which is the right robustness check.

Three populations reported side by side, as the script requires: all refolded
(+6.68), usable-only (+3.43), own-top-53% (+4.08), quality-matched (+2.899).
**The gain falls monotonically as the comparison gets fairer and does not reach
zero.** That pattern is the strongest form of this evidence.

**The matched-pair count, recovered** `[DATA]`. It is printed at runtime but not
persisted, so I re-ran `quality_matched()` on the saved inputs:

    n = 24 matched pairs
    largest distance used = 0.4971 sd  (caliper 0.5)
    delta = +2.899,  95% CI [+1.522, +4.231]

This reproduces the documented +2.899 [+1.593, +4.200] (CI differs only by
bootstrap seed).

**Two caveats this number exposes, and they matter.**

1. **The caliper was binding.** The largest accepted distance is 0.4971 against
   a cap of 0.5 — the loop stopped because it hit the caliper, not because it
   ran out of proteins. Pairs were being rejected at the boundary.
2. **Only 24 of ~53 usable B1 proteins found a match**, i.e. **fewer than half**
   the knob arm survives into this analysis. Matching selects the B1 proteins
   that happen to fold as well as some B0 protein does — a non-random
   subpopulation, specifically the better-folding tail of the knob arm. So the
   quality-matched estimate removes the *selection-intensity* confound but
   introduces a *matching-selection* one in its place.

That is not fatal — the gain is also present in the unmatched and
rank-matched populations, which is the point of reporting all three — but
"+2.899 on quality-matched pairs" rests on **24 pairs**, not on 100 proteins,
and should be quoted with its n.

---

# §10. The motif-scaffolding experiment

`scripts/m1_motif_sample.py`, `m2_motif_score.py`, `m3_motif_refold.py`;
`PREREG-motif.md` frozen 2026-12-03 before any arm ran.

## 10.1 Model and conditioning `[CODE]`

**Different model from everything else** — see **F10**. `LD4_motif_idx_aa.ckpt`
paired with `AE3_motif.ckpt`.

Conditioning is **indexed all-atom motif scaffolding**: the motif's atoms and
their sequence positions are both given. Mechanically:

- a **contig string** (e.g. `0-95/A46-48/...`) specifies scaffold length ranges
  and motif segments; ranges mean **each sample gets its own realised scaffold
  length and motif placement**, so samples are parsed and generated one at a
  time;
- `x_motif` must be **motif-centred, then masked** — not absolute PDB
  coordinates. The file flags this as silently wrong if done naively, since
  shapes match either way and the model still samples;
- `center_every_step = False`, taken from the motif config and **asserted**
  rather than trusted, because `inference_base` sets it `True`;
- motif indices are recorded per sample at generation time, derived from the
  parsed mask, because they cannot be recovered afterwards.

Upstream's own entry point asserts CUDA, so the batch construction was
reproduced against our CPU sampler; the file lists this as the reason it exists.

A guard worth noting: the script refuses tip-atom tasks, because those belong to
`LD5_motif_idx_tip` and feeding one to LD4 would silently condition the
all-atom model on the wrong thing.

## 10.2 Success criterion `[DOC]`

La-Proteina's own Appendix F.4 **"refolded"** criterion, all four clauses
conjunctive, per sample:

1. motif sequence recovery **= 100%**;
2. motif **CA RMSD < 1.0 Å**;
3. motif **all-atom RMSD < 2.0 Å**;
4. whole-protein **all-atom scRMSD < 2.0 Å**;

with clauses 2–4 measured on **ESMFold of the model's own co-generated
sequence**. ProteinMPNN is not involved, and there is **no scTM gate and no
pLDDT gate**, because upstream uses neither — the paper states its
co-designability filter does not use a pLDDT cutoff. This differs deliberately
from the LD1-era U1/U2 gates.

Secondary and acknowledged saturated: the **direct** (F.3) protocol, with
clauses 2–3 on the generated backbone. Amendment 63 measured **0.022 Å CA and
0.155 Å all-atom against thresholds of 1.0 and 2.0 — saturated by 6–10×**. It is
reported for comparability with published tables, never as evidence of an
improvement.

Motif sequence recovery is reported **separately and never folded into the
headline**, because all-atom RMSD silently drops side-chain atoms when an
identity is wrong (the `gen_mask * motif_mask` intersection).

## 10.3 Per-task results `[DATA]`

Recomputed from `results/m3_motif_success.parquet`, 20 samples per task per arm:

| task | arm | n | refold success | direct | seq rec | pLDDT | motif CA | motif AA | scRMSD |
|---|---|---|---|---|---|---|---|---|---|
| 1YCR_AA | default (η_z=0.1) | 20 | **0.60** | 0.60 | 1.0 | 77.5 | 0.546 | 1.040 | 2.485 |
| 1YCR_AA | knob (η_z=1.0) | 20 | **0.20** | 0.20 | 1.0 | 65.0 | 0.634 | 1.421 | 5.349 |
| 4ZYP_AA | default | 20 | 0.00 | 0.00 | 1.0 | 62.3 | 1.482 | 2.725 | 5.411 |
| 4ZYP_AA | knob | 20 | 0.00 | 0.05 | 1.0 | 57.8 | 1.927 | 3.228 | 6.083 |
| 6E6R_AA_SHORT | default | 20 | 0.05 | 0.15 | 1.0 | 66.4 | 0.799 | 1.523 | 5.239 |
| 6E6R_AA_SHORT | knob | 20 | 0.05 | 0.10 | 1.0 | 55.3 | 0.853 | 1.608 | 6.900 |
| **pooled** | default | 60 | **0.217** | 0.250 | — | — | — | — | — |
| **pooled** | knob | 60 | **0.083** | 0.117 | — | — | — | — | — |

Task-clustered bootstrap of the arm difference (3 clusters):
**−0.135, 95% CI [−0.400, +0.033]** `[DATA]`.

**Motif sequence recovery is 1.000 everywhere** — clause 1 never binds, in
either arm. The failures are geometric.

## 10.4 What this does and does not establish `[INTERP]`

**Establishes:** on LD4 motif scaffolding, raising η_z does not help. The point
estimate is negative on the one task with real headroom (1YCR, 0.60 → 0.20),
mean pLDDT falls in all three tasks, and no task improves.

**Does not establish:** statistical significance. The CI crosses zero. With
three task clusters it could hardly do otherwise, and that is a design
limitation, not a surprise.

**Limitations, all material:**
1. **Different model and latent space** (F10) — the central caveat.
2. **Three tasks, not the preregistered five.** `PREREG-motif.md` names 1QJG,
   1QJG_NATIVE, 7MRX_85, 7MRX_128, 5YUI for tiers 1–2 with **1BCF_AA as the
   degradation sentinel**. The pilot ran 1YCR_AA, 4ZYP_AA, 6E6R_AA_SHORT
   instead. **The preregistered task list was not executed**, so this is a pilot
   against the preregistered *criterion*, not the preregistered *design*, and
   the sentinel was never run. This must be stated.
3. n = 20 per cell, one seed.
4. Two of three tasks are at or near the floor (4ZYP at 0.00 in both arms), so
   they cannot show degradation — the pooled estimate is effectively driven by
   1YCR.

---

# §11. The metric discrepancy, resolved

## 11.1 Every chemistry metric on every arm `[DATA]`

Recomputed from `results/cf/cf10_phaseC.parquet`, same 8 generated proteins and
8 natural crystals:

| metric | S0 | **S_T** | S_C0 | S_rp | **natural** | T as × natural |
|---|---|---|---|---|---|---|
| `surf_ratio` (count ratio) | 0.4963 | **0.6913** | 1.1841 | 0.4946 | **0.6902** | **1.00** |
| `exp_hyd_sasa` (Å², absolute) | 1470.95 | **1498.70** | 1659.02 | 1483.30 | **1664.69** | **0.90** |
| `p_exposed_hyd` | 0.0956 | **0.1242** | 0.1759 | 0.0974 | **0.1592** | **0.78** |
| `mean_rsa_hyd` | 0.1864 | 0.1890 | 0.2102 | 0.1876 | 0.2491 | 0.76 |
| `mean_rsa` (all residues) | 0.2803 | 0.2797 | 0.2834 | 0.2821 | **0.3222** | 0.87 |
| `hb_total` (per residue) | 0.9111 | 0.9160 | 0.9238 | 0.9004 | 0.7084 | 1.29 |
| `hb_bb-bb` | 0.7324 | 0.7324 | 0.7324 | 0.7324 | 0.5094 | 1.44 |
| `clash` | 0.0342 | 0.0342 | 0.0332 | 0.0029 | 0.0018 | 19× |
| `cn_bad` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | — |
| `salt` | 0.0957 | 0.1016 | 0.0879 | 0.0840 | 0.0623 | 1.63 |
| `unsat` | 0.0967 | 0.0957 | 0.0811 | 0.0957 | 0.0947 | 1.01 |
| `rmsd_sc` (Å from start) | 0.0 | 0.414 | 1.792 | 0.517 | — | — |

## 11.2 The mechanism of the disagreement `[DATA]` `[INTERP]`

The two metric families disagree because they ask different questions, and the
data show exactly where the wedge is driven:

- **`surf_ratio` is a composition-normalised ratio of residue counts** under a
  hard RSA > 0.5 threshold. It asks *"given this protein's hydrophobic content
  and this protein's surface, are hydrophobics enriched at the surface in the
  natural proportion?"*
- **`exp_hyd_sasa` is an absolute area integral.** It asks *"how many square
  ångströms of greasy surface are there?"*

**The wedge is total surface area.** `mean_rsa` is **0.2797 for the generated
proteins against 0.3222 for crystals** — the generated backbones are
**over-compact**, independently established as a headline deficiency in the
structural audit. A rotamer search cannot create surface area: it can only
redistribute which residues occupy the surface that exists. So the *ratio* can
be driven to the natural value while the *absolute area* remains capped ~10%
below nature.

This is confirmed by the unconstrained arm. `C0` reaches `exp_hyd_sasa` 1659.0
against natural 1664.7 — **0.997×, essentially exactly natural** — and it does
so by driving `surf_ratio` to 1.1841, **1.72× natural**. The two metrics are
matched at *different points of the same search*.

## 11.3 What survives and what is metric-dependent `[INTERP]`

**Survives on every metric** (robust claims):

1. The targeted search produces a **large, real redistribution of side-chain
   chemistry at zero structural cost**: `rmsd_sc` 0.414 Å, backbone untouched,
   `clash` **bit-identical** to baseline (0.0342 → 0.0342), `cn_bad` = 0,
   H-bonds slightly up (0.9111 → 0.9160), salt bridges up.
2. It moves **every** chemistry metric in the natural direction —
   `surf_ratio` +39%, `exp_hyd_sasa` +1.9%, `p_exposed_hyd` +30%.
3. It **dominates ordinary repacking**, which moves none of them
   (`surf_ratio` 0.4963 → 0.4946, i.e. slightly *down*).
4. It dominates the latent route on gain, H-bonds and structural cost
   simultaneously.

**Metric-dependent** (do not claim without naming the metric):

1. **"We reached the natural level of surface chemistry."** True on
   `surf_ratio` (1.00× natural). **False on `exp_hyd_sasa` (0.90×) and
   `p_exposed_hyd` (0.78×).** This is the claim most at risk.
2. **"We closed the surface-chemistry gap."** Metric-dependent in the same way;
   Spearman across arms is 0.617, so the metrics do not even rank methods
   consistently.
3. Any claim that the latent route was *already* at natural — true on
   `exp_hyd_sasa` for `Jᵀ` (1.01×), false on `surf_ratio` (0.81×).

**Recommended wording for the talk:**

> Rotamer choice alone moves the composition-normalised surface-enrichment ratio
> onto the natural value, at zero structural cost. It closes only about a tenth
> of the gap in *absolute* exposed hydrophobic area, because the generated
> backbones are over-compact and side-chain rotation cannot create surface.

**Two further numbers that are awkward and should not be hidden:** generated
proteins have **29% more hydrogen bonds per residue than crystals** (0.911 vs
0.708, and 44% more backbone–backbone) and **19× the clash rate** (0.0342 vs
0.0018). The first is the over-idealisation finding; the second means these
structures are not clash-free by crystal standards *before or after* our
intervention. Our claim is that we did not make clash worse, and that is exactly
true — not that the structures are clean.

---

# §12. Statistical validity of the five central experiments

| # | experiment | unit of inference | n (clusters) | inference method | verdict |
|---|---|---|---|---|---|
| 1 | orientation entanglement | protein | **8** | protein-clustered bootstrap | **Sound.** Effect is 200× the control. Convenience sample ("first eight"); within-protein variance across rotations is large |
| 2 | χ1 steering | protein | **80** (509 cases) | protein-clustered bootstrap | **Strongest.** Proper train/test split by protein, norm-matched control, dose-0 guard. Cases not independent (480 residues → 509 cases); operating dose selected post hoc |
| 3 | knob chemistry | seed, then protein | 9–10 seeds, n=100/arm | paired seed-cluster bootstrap + Fisher | **Sound and unusually careful.** Joint arm/anchor bootstrap; four independent metrics; conditioning ladder; caliper sensitivity |
| 4 | chemical feasibility | protein | **8 + 8** | paired protein bootstrap | **Weakest of the five.** 8 clusters; mean skewed by one protein (median +0.133 vs mean +0.195); metric coarse and threshold-based; R_F had no CI until this audit |
| 3b | quality-matched chemistry | matched pair | **24 pairs** | paired bootstrap, caliper sensitivity | **Sound but smaller than it reads.** Caliper was binding; <half the knob arm matched, so the matched set is the better-folding tail |
| 5 | motif pilot | task | **3** | task-clustered bootstrap | **Underpowered by construction.** CI crosses zero; preregistered task list not executed; different model |

## 12.1 Cross-cutting threats

**Multiplicity.** Across the project, dozens of metrics × arms × doses were
examined. Formal multiplicity control appears only in places (Holm correction in
the bundle work). The defences actually relied on are preregistration and
replication across independent metric definitions, which are reasonable but are
not family-wise error control. **If a statistician asks, concede this.**

**Selection of operating points.** Dose 4–6 in steering, 30 iterations in the
latent descent, η_z = 1.0: all **selected**, none predicted in advance. The
steering dose was chosen after seeing the dose–response.

**Shared baselines.** Many arms are compared against the same B0 or S0 bank, so
contrasts are correlated. `RESULTS-table.md` flags that same-n arms are
resampled on an identical index stream, making CIs correct marginally but not
jointly — which matters because a central inference there is a CI *overlap*.

**Overlapping-CI reasoning.** The claim "B1 is indistinguishable from crystals"
rests on overlapping CIs at n = 30, which is **evidence of insufficient power,
not evidence of equivalence**. The document says this; say it out loud too.

**What is done unusually well, and is worth claiming:** preregistration with
dated amendments; per-protein and per-seed clustering rather than per-residue;
nulls that preserve the relevant marginals; validity gates checked before
metrics were trusted; reporting of withheld statistics (R_F for repacking);
and documented retractions where a control reversed a result.

---

# §13. Technical Q&A bank

## From structural biologists

**Q. Your structures clash 19× more than crystals. Why should I believe any of
this is physical?**
Concede immediately: generated structures start at clash 0.0342 against crystals
at 0.0018, and our intervention leaves that **bit-identical** rather than fixing
it. The claim is strictly conditional — *given this backbone and sequence*,
side-chain chemistry can be repositioned to natural enrichment at no additional
structural cost. We never claimed these are deposition-quality structures.

**Q. Discrete rotamer wells at ±60/180 is a 1980s side-chain model. Why not a
real packer?**
Deliberate and preregistered as a **floor, not a ceiling**. The action space is
identical to the repacking baseline, which is what makes that comparison fair. A
continuous-torsion or full-energy packer could only do better, so "achievable"
is a lower bound. We also do not use a backbone-dependent rotamer library, which
a Rosetta user would expect.

**Q. You use a hard RSA > 0.5 threshold for "exposed". That is arbitrary.**
Correct, and it is consequential — it is the mechanical reason gradient
projection returned *exactly* zero, since a 10% change in direction moves no
residue across the boundary. The defence is that the composition-normalised
*ratio* has a known no-information point at 1.0, and that three other chemistry
statistics with different definitions (including one alphabet-free and one
parameter-free) agree on the ordering.

**Q. Hydrophobicity alphabets are notoriously arbitrary.**
Agreed, and in this project an alphabet choice **destroyed a headline**: the
combination arm's +3.53 advantage reversed under a strict alphabet and was
retracted as alanine padding. That is why the surviving claims rest on
`sap_atom_max` (alphabet-free) and `hpatch_sc_frac` (parameter-free).

**Q. Your proteins have 29% more hydrogen bonds than real ones. Isn't that a
red flag?**
Yes, and it is one of our findings — over-idealisation. Generated proteins are
too regular, too compact and too segregated. It is also why the over-compactness
caps absolute exposed hydrophobic area at 0.90× natural no matter what we do
with side chains.

**Q. Does the steered side chain actually fit? Have you repacked?**
No. 34% of dose-6 edits clash, and the clean rate is 61.5%. The edited side
chain still needs a repack, and we say so. We also never refolded any steered
structure.

## From generative-model researchers

**Q. Isn't "turn up the sampling temperature" a known trade-off?**
Yes, and we say so — our own literature review cites SHAPES and La-Proteina's
Appendix J.4 temperature study, and concludes that "raising noise increases
diversity" has **no novelty**. Two things are ours: the observation that
η = 1 is the *marginal-preserving* value its own score correction implies, so
the default is under-dispersed by 10× in variance rather than merely
conservative; and the **burial-structured** chemistry measurement, which is the
part the literature does not have.

**Q. You claim η=1 is "correct". Did you verify the marginals?**
No — and this is the honest boundary. The marginal-preservation argument is
mathematics about the continuous-time SDE under an exact score; we did not
measure a divergence between generated and encoder latents as a function of η.
It is motivation consistent with the data, not a demonstrated mechanism. The
sweep that would settle it is cheap and we did not run it.

**Q. Why not just fine-tune, or train with an invariant encoder?**
Out of scope and out of compute — the entire project is CPU-only with frozen
weights. The orientation finding does suggest the experiment: re-train AE1 with
a local-frame featuriser and see whether linear readability and steering come
for free.

**Q. Your latent "steering" — is this guided sampling?**
No, and the distinction matters. `laprot/flow.py` runs the 400 integration steps
as a black box. Every edit is applied to a latent the generator has already
finished producing, then decoded. We never hook the velocity field.

**Q. Difference-of-class-means is the simplest possible direction. Did you try
anything better?**
That is deliberate — it is the same arithmetic as the paper's own perturbation
experiment, which is what makes the frame comparison clean: identical arithmetic,
0.958 in the canonical frame versus 0.167 in the global frame. The finding is
about the *coordinate system*, not about direction-finding sophistication.

**Q. 8-dimensional latent, 92.7% control — is there anything left for the
decoder to do?**
The decoder is a 12-layer transformer attending over all residues plus the CA
trace, so it is emphatically **not** independent per residue. That is why we
found no cross-residue coupling in natural encoder latents to "restore": the
decoder can reproduce side-chain dependence from backbone conditioning without
latent–latent correlation.

## From statisticians

**Q. n = 8. Why should I take any of the chemistry seriously?**
You should take it as a **feasibility existence proof**, not an effect-size
estimate. The question was "does a valid structure with this property exist on
this backbone," and 7/8 answers it. We additionally disclose that the mean
+0.195 is skewed — **median +0.133**, and excluding one protein the mean falls
to +0.139.

**Q. You selected dose 4–6 after seeing the dose–response.**
Correct, and it is a post-hoc operating point. The protections are that the
train/test split is by protein, the random control is norm-matched at every
dose, and dose 0 is a hard correctness guard that must read exactly zero.

**Q. Your motif CI crosses zero. Why report it as a negative result?**
Because the preregistered prediction was *positive* and the point estimate is
negative on every task. We report it as "did not help, underpowered to quantify
the harm", not as a demonstrated harm. The CI is [−0.400, +0.033] on three task
clusters.

**Q. How many comparisons did you run in total?**
Many, and family-wise error is **not** controlled project-wide. The defences are
preregistration with dated amendments and replication across independently
defined metrics. This is a genuine limitation.

**Q. Overlapping confidence intervals are not a test of equivalence.**
Agreed, and the document says so: at n = 30 the B1/crystal overlap is evidence
of insufficient power, not evidence of a match. The claim that carries weight is
the *paired direct contrast* where the anchor cancels: +3.431 [+2.624, +4.221].

**Q. R_F = 0.801 — where is its interval?**
It did not have one; the script's own comment promises a paired bootstrap that
the code does not perform. This audit computed it: **[0.680, 0.902]**, which
clears the preregistered 0.5 threshold.

**Q. The ratio has one protein with a zero denominator.**
Protein 4 started above the natural target, so the target-clipped objective
correctly made no change. It contributes no information and R_F rests on seven
proteins.

## The three hardest questions, and the honest answers

**1. "Your best result is that an inference-time scalar nobody tuned improves a
metric you chose, at a cost of 39 points of yield, and it does not transfer to
the one design benchmark you tried."**
Substantially fair. The reply is that (a) four independently defined chemistry
metrics agree, including alphabet-free ones; (b) the gain survives a conditioning
ladder down to quality-matched pairs; (c) the trade-off is quantified rather than
hidden; and (d) the motif test used a **different model and latent space**, so it
is not the clean refutation it appears to be.

**2. "Half your findings were retracted. Why trust the other half?"**
Because the retractions were ours, found by our own preregistered controls, and
documented with the mechanism. The surviving claims are the ones that passed
controls designed to kill them. A project with no retractions and this many
metrics would be the more suspicious object.

**3. "What is actually new here?"**
Narrower than it first looks, and this should be said before someone else says
it. Not: that side chains interact, that temperature trades diversity for
designability, that covariance calibration or damped least squares or graph
corrections exist. What is ours: **the orientation-entanglement diagnosis of a
partially latent protein code and the steering method that follows from it**, and
**a burial-structured decomposition of chemical controllability that separates
decoder capacity, encoder inference, flow sampling and local accessibility using
the autoencoder's own reconstruction as the reference.**

---

# §14. Consolidated list of what is NOT established

Stated as a block, because the brief asks for the boundary to be explicit.

**Mathematical consequences presented as such, never measured:**
- η = 1 preserves the probability-flow marginals (exact score, continuous time).
- A flat trivial connection makes a connection Laplacian the ordinary graph
  Laplacian — hence H5 was never tested empirically.
- `Jᵀ = G J⁺` exactly.

**Interpretations, not measurements:**
- That the default sampler's under-dispersion *causes* the chemistry deficit.
- That over-compactness is *why* absolute exposed hydrophobic area cannot reach
  natural (strongly supported by `mean_rsa` 0.280 vs 0.322, but not intervened
  upon).
- That reusing an orientation-sensitive trunk as a code is the *reason* for
  entanglement (architectural reading, no ablation — F4).

**Unsupported causal claims to avoid making:**
- That any generated protein would fold, function or be more designable.
  **Nothing was experimentally validated and no steered structure was refolded.**
- That matching a natural distribution establishes improved function.
- That the knob's chemistry gain would transfer to any design task — the one
  test used a different model (F10).
- That re-encoding is a generally useful free improvement (F9).
- That the latent carries no cross-residue dependency structure *in general* —
  what was measured is the absence of detectable **linear** coupling.

**Never run, and known to be missing:**
- Ablation of the two orientation-sensitive encoder features.
- The η-sweep against latent divergence that would make §7.2 empirical.
- The preregistered motif task list, including the 1BCF degradation sentinel.
- Any repack of a steered side chain.
- Any refolding in the chemistry or steering work.
