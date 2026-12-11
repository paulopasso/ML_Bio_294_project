# Methodological audit — La-Proteina project

**Purpose.** Presentation preparation and technical Q&A defence. Everything below
was re-derived from source code, configuration files, checkpoints and saved
result files, not from the prior summaries. Where a prior summary disagrees with
the code, the code wins and the disagreement is flagged.

**Scope.** My own work only (334 commits, five branches). The collaborator's
T8–T13 `latentrot` work is excluded.

**Verification key.**
`[CODE]` read from source · `[DATA]` recomputed from saved results in this audit ·
`[DOC]` from a project document, not independently re-verified here ·
`[GAP]` asked in the brief, not established by any experiment we ran.

---

# AUDIT FINDINGS FIRST

Seven things a reviewer could press on. Read these before the body.

### F1. There is no LayerNorm on the latent. Our own findings doc says there is. `[CODE]`

`encoder.py:105` sets `self.ln_z = torch.nn.Identity()` **unconditionally**.
`normalize_latent` is read into `self.normalize_latent` at line 27 and then
never used. `configs/nn_ae/nn_130m.yaml:35` sets it `false` anyway.

So the latent is

    z_latent = mean + ε ⊙ exp(log_scale),    ε ~ N(0, I)

with **no normalisation**. `FINDINGS-atomistic-dependency-recovery.md` §3.1
states it is `LayerNorm(mean + ε·exp(log_scale))`. That is wrong.

**What survives:** the load-bearing claim of that section — the flow trains on
the posterior *sample* `z_latent`, not the posterior mean — is correct and
verified at `proteina.py:301` (`return encoded_batch["z_latent"]`). The
retraction of the latent-spread finding stands.

**What does not survive:** §3.2's argument that `cf1_structures.npz` is the
"convention-verified" bank *because* its per-dimension sd is flat at ≈1.0 "as
the LayerNorm forces". There is no LayerNorm to force it. The empirical
observation (flat sd ≈ 1.0) may still be true, but the stated reason is void, so
the bank-selection argument needs a different justification or the §3.2
withdrawal should rest on §3.1 alone.

**If asked:** "The latent is an unnormalised Gaussian posterior sample. We
originally mis-described it as LayerNormed; that does not change the retraction,
which turned on mean-versus-sample, not on normalisation."

### F2. The 92.7% steering number is a marginal, not a joint. The joint is 61.5%. `[DATA]`

Recomputed from `results/steering.parquet`, dose 6, fitted direction, 509 cases
in 80 held-out proteins, protein-clustered bootstrap (4000 draws):

| quantity | rate | 95% CI | random-direction control |
|---|---|---|---|
| reached target rotamer | 0.9273 | [0.9058, 0.9484] | 0.0766 |
| identity preserved | 0.9646 | [0.9491, 0.9787] | 0.5285 |
| **target AND identity** | **0.9136** | [0.8900, 0.9371] | 0.0432 |
| **target AND identity AND no clash** | **0.6149** | [0.5765, 0.6550] | 0.0354 |

The README reports the first two as separate marginals and never states the
joint. The honest headline for a structural-biology audience is
**61.5% vs 3.5%** — still a 17× effect, but the number that survives a
steric-validity requirement. Expect this question and answer it before it is
asked.

### F3. The chemistry baseline of 0.496 is the high-noise arm, not default La-Proteina. `[DATA]`

`0.4963` is **correct and directly measured**, not inferred from aggregates — I
recomputed it from `results/cf/cf1_structures.npz` and got 0.4963 over the eight
proteins exactly. But its provenance matters:

`cf1_structures.py` imports `BANK` from `hb11_place_dls.py`, which is
`results/a4_samples.npz`. Every key in that file is `hinoise_s*`
(`a4_placement.py` defaults to `--src hinoise`). These eight proteins are
**η_z = 1.0 knob samples**.

The full ladder `[DATA]` + `[DOC]`:

| population | surf_ratio |
|---|---|
| default La-Proteina (η_z = 0.1) | **0.1906** |
| high-noise knob (η_z = 1.0) — the eight chemistry proteins | **0.4963** |
| deposited crystals | 0.5920 |
| AFDB predictions | 0.6496 |
| after rotamer optimisation (arm `T`) | **0.6913** |

Per-protein starting values are 0.533, 0.558, **0.170**, 0.572, 0.696, 0.381,
0.434, 0.626 — a very wide spread on n=8.

**Consequence.** "We took generated proteins from 0.496 to 0.691" is true of the
*knob* arm. Default La-Proteina sits at 0.19. Do not let the slide imply the
+0.195 was measured on stock La-Proteina. The result is arguably *stronger* this
way — rotamer search adds +0.195 on top of an already knob-improved population —
but stated carelessly it is a provenance error.

Note also 0.6913 **exceeds** both natural references (0.592 crystal, 0.6496
AFDB). The `T` arm targeted the natural value; slight overshoot.

### F4. The two orientation-sensitive inputs were identified by reading the config, never by ablation. `[CODE]` `[GAP]`

The claim appears only in README prose. No script ablates `x1_a37coors_nm` or
`x1_a37coors_nm_rel`. The supporting argument is exhaustion, and it is sound —
the encoder has exactly eleven input features and nine are invariant by
construction:

| feature | rotation behaviour |
|---|---|
| `chain_break_per_res`, `chain_idx_seq`, `chain_idx_pair`, `rel_seq_sep` | invariant (not geometric) |
| `x1_aatype` | invariant (identity) |
| `x1_bb_angles`, `x1_sidechain_angles` | invariant (torsions) |
| `x1_bb_pair_dists_nm` | invariant (distances) |
| `x1_bb_pair_orientation` | invariant (trRosetta 6-D) |
| **`x1_a37coors_nm`** | **absolute coordinates — sensitive** |
| **`x1_a37coors_nm_rel`** | **own-CA-subtracted, never rotated — sensitive** |

**If asked "did you ablate it?":** "No. It is an argument by exhaustion over a
closed list of eleven inputs, nine of which are invariant by construction. The
ablation is cheap and we did not run it."

### F5. The corrected and uncorrected steering numbers come from two different experiments. `[DATA]`

- README Part B: `canon` arm, **509 cases, 80 held-out AFDB proteins**, success
  0.927 at dose 6.
- `EXPLORATORY-knob.md`: four arms including `raw` (0.167) and `canon` (0.958),
  **96 cases per cell, LD1-generated samples**,
  `results/knob_frame_contrast.csv`.

Quoting "92.7% corrected versus 16.7% uncorrected" pairs a number from one
experiment with a number from another. Each internal comparison is valid; the
cross-pairing is not. **The defensible within-experiment contrast is
0.958 vs 0.167** (both from `knob_frame_contrast.csv`), or 0.927 vs its own
same-experiment random control 0.077. My own one-page summary made exactly this
cross-pairing — fix it on the slide.

### F6. The noise knob is the Langevin temperature, and η=1 is the thermodynamically consistent value. `[CODE]`

From `rdn_flow_matcher.py:360–370`, sampling mode `sc`:

    score  = (t·v − x_t) / (scale_ref²·(1−t))
    Δx     = (v + g_t·score)·dt  +  sqrt(2·g_t·η·dt)·ε

η is `sc_scale_noise`. The Langevin-corrected sampler preserves the probability-
flow marginals **only when the injected noise variance matches the score
coefficient**, i.e. η = 1. The shipped default is η = 0.1
(`inference_base.yaml:40,55`), which injects **10% of the required noise
variance** — a deliberately low-temperature, under-dispersed sampler.

So the knob is not an arbitrary dial nobody turned. **Default La-Proteina
under-samples the latent posterior by design; setting η_z = 1.0 restores the
marginal-preserving temperature.** That single sentence explains both halves of
our result at once: chemistry moves to natural because the sampler stops being
under-dispersed, and yield falls 39 points because low temperature was buying
designability. This is a much stronger framing than "a parameter the paper never
varies," and it is derivable from the sampler in two lines.

Caveat for honesty: `AGENT-1-literature.md` already establishes that
noise-versus-designability is known in the field (SHAPES, and La-Proteina's own
Appendix J.4 temperature study). The *novel* part is not that noise raises
diversity; it is the burial-structured chemistry measurement.

### F7. Sample sizes are the binding constraint nearly everywhere. `[DATA]`

| experiment | independent units |
|---|---|
| orientation entanglement | **8 proteins** × 4 rotations = 32 rows |
| steering | 80 proteins, 480 residues, 509 cases |
| chemical feasibility | **8 generated + 8 crystal** |
| DLS latent | 11 samples (6 in test half) |
| motif pilot | **3 tasks** × 20 samples × 2 arms |
| structural audit | 90 / 90 / 80 / 80 |

Every interval in the chemistry and motif work is limited by 3–8 clusters.

---

# §1. Architecture and biological foundations

## 1.1 What La-Proteina generates

A protein is a chain of amino acid residues. Each residue has a **backbone**
(the repeating N–CA–C=O unit that forms the chain) and a **side chain** (the
chemically distinctive part branching off CA, different for each of the 20 amino
acid types). All-atom protein generation means producing the 3-D coordinates of
every heavy atom plus the amino acid identity at every position.

La-Proteina is **partially latent**. It generates explicitly only the
**alpha-carbon (CA) trace** — one 3-D point per residue, the coarse fold — and
represents *everything else* (amino acid identity and all other heavy atoms) as
an **8-dimensional latent vector per residue**. A decoder expands
(CA trace, latents) back into the full all-atom structure.

Two models, trained in sequence:

- **AE1** — the autoencoder. Encoder: all-atom structure → per-residue latent.
  Decoder: (latent, CA) → all-atom structure + sequence.
- **LD1** — the latent flow model. Generates (CA trace, latents) from noise.

## 1.2 Tensor shapes `[CODE]`

With `b` = batch, `n` = residues, `latent_z_dim = 8`:

**Encoder** (`partial_autoencoder/encoder.py`)

| stage | shape |
|---|---|
| input `coords_nm` | `[b, n, 37, 3]` — atom37 representation, nanometres |
| input `coord_mask` | `[b, n, 37]` bool — which atom slots exist for this residue type |
| input `residue_type` | `[b, n]` int, 0–19 |
| token representation | `[b, n, 768]`, 12 transformer layers, 12 heads |
| pair representation | `[b, n, n, 256]` |
| head output | `[b, n, 16]` → split into `mean`, `log_scale`, each `[b, n, 8]` |
| `z_latent` | `[b, n, 8]` |

**Decoder** (`partial_autoencoder/decoder.py`)

| stage | shape |
|---|---|
| inputs | `z_latent [b,n,8]`, `ca_coors_nm [b,n,3]`, `residue_mask [b,n]` |
| trunk | `[b, n, 768]`, 12 layers |
| `seq_logits` | `[b, n, 20]` |
| `coors_nm` | `[b, n, 37, 3]` |
| `aatype_max` | `[b, n]` = `argmax(seq_logits)` |
| `atom_mask` | `[b, n, 37]`, looked up from `aatype_max` |

**atom37** is the standard fixed-slot all-atom encoding: 37 named heavy-atom
positions, of which each residue type uses a known subset (slot 1 is always CA).

## 1.3 What the 8-d latent must encode

The autoencoder reconstructs all-atom structure at ~0.1 Å with perfect sequence
recovery from (CA, z) alone — we reproduced **0.064 Å all-atom RMSD and 1.0000
sequence recovery** `[DOC]`. Since CA is given, `z` must carry:

- residue identity (log₂20 = 4.3 bits),
- every side-chain torsion angle,
- the backbone N, C, O positions relative to CA.

This reshapes the project: *demonstrating that a probe can read identity or χ1
out of `z` is an information-theoretic certainty, not a finding.* The research
question is about the **geometry** of the code — how accessibly that information
is arranged — not whether it is present. This framing is the single most
important slide for an ML audience, because it pre-empts "isn't this just
probing?"

Measured mutual information is 20.7 bits/residue `[DOC]`.

**Note `[CODE]`:** `x1_aatype` is an **input feature to the encoder**. The
encoder is told the amino acid identity; it does not have to infer it. `z` must
still *re-encode* identity because the decoder has to emit it, but identity is
not discovered information.

## 1.4 How the autoencoder is trained `[CODE]`

`configs/training_ae.yaml`. Total loss is the unweighted sum of three terms:

| term | definition | weight |
|---|---|---|
| structure | L2 on atom37 coordinates, **no alignment**, summed over atoms, divided by residues | 1.0 |
| sequence | cross-entropy of `seq_logits` against true residue type, mean over residues | 1.0 |
| KL | per-component Gaussian KL to N(0,I), summed over 8 dims and residues, divided by residues | **1e-4**, no annealing |

Also logged but not optimised: `rmsd_no_align_a37_ang`, sequence recovery rate.

Optimiser Adam at lr 1e-4, bf16-mixed, seed 42.

**Two consequences that matter later.**

1. **The KL weight is 1e-4 — effectively negligible.** This is an autoencoder
   with a token Gaussian bottleneck, not a well-regularised VAE. Latent
   dimensions can collapse silently, and the aggregate posterior need not match
   the prior. This is the structural reason a prior-hole / aggregate-posterior
   mismatch is plausible.
2. **The structure loss is alignment-free L2 against global-frame coordinates.**
   The target rotates with the input. This is why rotation augmentation cannot
   remove pose from the code (see §2.7).

Training data: `pdb_train_ucond`, with `GlobalRotationTransform` applying a
**uniform SO(3)** rotation to every example `[CODE]`.

## 1.5 Posterior mean vs posterior sample vs "normalised" latents `[CODE]`

Three distinct objects, and conflating them cost us two retracted findings:

| object | definition | who uses it |
|---|---|---|
| `mean` | the posterior mean, **deterministic** given the structure | all of *our* analysis latents |
| `log_scale` | per-dimension log posterior sd | kept, to measure each channel's rate |
| `z_latent` | `mean + ε⊙exp(log_scale)` — a **sample** | the decoder at training time, and **the flow's training target** |
| `z_latent_pre_ln` | identical to `z_latent`, since `ln_z` is Identity | nothing |

**The flow model trains on `z_latent`** — `proteina.py:301`,
`_get_clean_sample(dm="local_latents")` returns `encoded_batch["z_latent"]`.

Our deliberate choice to analyse `mean` is correct for interpretability — it
removes sampling noise, making the encoder a deterministic function — but it
makes any *distributional* comparison against flow-generated latents invalid
unless the posterior noise is added back. Pooled sd: flow 0.9939, `z_latent`
1.0021, `mean` 0.8583 `[DOC]`. The missing 41.7% of spread was the whole of the
retracted finding.

## 1.6 The flow model and the generation algorithm `[CODE]`

LD1 is a **flow-matching / stochastic-interpolant** model over the product space
(CA coordinates, latents). Interpolation is linear in `t`, with `t = 1` the data:

    x_t = t·x_1 + (1−t)·scale_ref·ε

The network predicts the velocity `v(x_t, t)`. Score and velocity are related by

    v(x_t,t) = (1/t)·( x_t + scale_ref²·(1−t)·s(x_t,t) )
    s(x_t,t) = ( t·v(x_t,t) − x_t ) / ( scale_ref²·(1−t) )

**Sampler** (`sampling_mode: sc`, the shipped default), Euler–Maruyama:

    Δx = ( v + g_t·s )·dt  +  sqrt( 2·g_t·η·dt )·ε

with `η = sc_scale_noise`. Near the endpoints it degrades gracefully: above
`t_lim_ode = 0.98` it switches to a low-temperature ODE step with score scale
1.5; below `t_lim_ode_below = 0.02` it uses `sc_scale_noise_def = 0.3`.

**Default inference hyperparameters** (`configs/inference_base.yaml`):

| parameter | bb_ca | local_latents |
|---|---|---|
| `nsteps` | 400 | 400 |
| `sampling_mode` | sc | sc |
| `sc_scale_noise` (η) | **0.1** | **0.1** |
| `sc_scale_score` | 1.0 | 1.0 |
| time schedule | log, p=2.0 | power, p=2.0 |
| `g_t` schedule | `1/t`, p=1.0 | `tan`, p=1.0 |
| `center_every_step` | True | False |
| `self_cond` | True | True |
| `guidance_w` | 1.0 (no CFG) | — |

**Where noise enters.** Three places: (i) the initial draw at `t=0`; (ii) the
injected Langevin noise at every one of the 400 steps, scaled by η; (iii) the
posterior sampling inside the encoder — but that is training-time only and does
not affect generation. **Our intervention changes exactly one scalar: η for
`local_latents`, 0.1 → 1.0.** See F6 for why that value is principled.

## 1.7 Orientation behaviour of each component `[CODE]`

| component | behaviour |
|---|---|
| encoder pair track (distances, trRosetta 6-D, seq-sep) | invariant |
| encoder torsion features | invariant |
| encoder `x1_a37coors_nm`, `x1_a37coors_nm_rel` | **rotation-sensitive** |
| decoder input `ca_coors_nm` | global coordinates |
| decoder output | `abs_coors: False` → predicts **CA-relative offsets in the global frame**, then adds CA. No local frame is ever constructed. |
| LD1 input `xt_bb_ca` | global CA coordinates |
| training | uniform SO(3) augmentation |

Net effect: the whole stack is a **non-equivariant transformer made
rotation-robust by augmentation**, never rotation-*invariant* in its internal
code. Proteina states this policy in print as a scalability choice.

## 1.8 What we modified `[CODE]`

**Nothing in the model.** No retraining, no fine-tuning, no architecture change.
AE1 and LD1 weights are frozen throughout (`p.requires_grad_(False)` in
`laprot/encoder.py`). Our interventions are all at inference:

1. one scalar config override (`sc_scale_noise`);
2. arithmetic on latents after the sampler has finished;
3. direct manipulation of decoded atomic coordinates;
4. gradients *through* the frozen decoder.

`laprot/flow.py` runs LD1's 400 steps as a black box. **We never hook the
velocity field or bend a sampling trajectory** — an important disclaimer, since
"latent steering" can be misread as guided sampling.

## 1.9 Biological concepts

| concept | intuition | technical definition as we use it |
|---|---|---|
| **amino acid identity** | which of 20 building blocks | integer 0–19 in OpenFold `restype_order`; `AA_INDEX` verified equal to vendored OpenFold at import |
| **backbone** | the chain itself | N, CA, C, O atoms; CA is atom37 slot 1 |
| **side chain** | the distinctive branch | all heavy atoms distal to CA |
| **torsion angle** | rotation about a bond | dihedral of four consecutive atoms; φ (C′–N–CA–C), ψ (N–CA–C–N′), ω (CA–C–N′–CA′) |
| **χ1** | first side-chain torsion | dihedral N–CA–CB–Xγ. Undefined for GLY (no CB) and ALA |
| **rotamer** | side chains prefer discrete staggered states | Dunbrack bins: `p` = [0,120), `t` = [120,240), `m` = [240,360), i.e. g+/t/g−. PRO excluded (ring-locked). π-periodic χ folded to 180° |
| **local frame** | the residue's own coordinate system | right-handed orthonormal from N, CA, C — see §3.2 |
| **hydrophobicity** | "greasy", avoids water | our alphabet: membership test against a fixed residue set; **alphabet choice is load-bearing** (see F-ALA in §4) |
| **SASA** | surface area reachable by a water probe | Shrake–Rupley, 1.4 Å probe |
| **RSA** | SASA normalised by residue size | SASA / Tien et al. 2013 theoretical max for that type; all 20 values checked against the published table, 20/20 exact |
| **hydrogen bond** | directional polar attraction | our validated definition: donor–H···acceptor ≥ 120° with constructed amide H; heavy-atom surrogate ≥ 110° for rotatable donors |
| **salt bridge** | charged pair attraction | oppositely-charged side-chain groups within cutoff |
| **steric clash** | two atoms occupying the same space | saturating penalty below 3.2 Å (coordination work) / van der Waals overlap (chemistry work) |
| **designability** | would this structure actually fold? | *in silico* proxy: design a sequence, refold it, compare. scTM ≥ 0.8 |

**Designability, precisely**, because it carries the yield claim: generate
backbone → ProteinMPNN proposes sequences → ESMFold predicts each structure →
compare prediction to the original (TM-score). High scTM means the structure is
self-consistent. It is a *computational* proxy and says nothing about whether
the protein folds in a tube.

---

# §2. Experiment 1 — orientation entanglement

`scripts/equivariance.py` → `results/equivariance.csv`;
`scripts/irreps.py`; `scripts/pose_cost.py`; `scripts/selftest.py`.

## 2.1 Motivation and hypothesis

The proposal asked what the latent contains. §1.3 shows containment is
guaranteed, so the question became *arrangement*. The observation that forced
this experiment: a linear probe read residue identity easily but read
rotation-invariant properties (χ1, secondary structure) poorly, while
non-linear probes did much better. The hypothesis — named before the answer, as
the script's docstring records — was that `z` might be written in the global
frame, which would make rotation-invariant targets non-linear in `z` as a matter
of algebra, and frame-independent targets (identity) linear.

The organising statement, which is what the slide should say:

> A rotation-invariant property cannot be a linear function of a
> frame-dependent code. A frame-independent property can be.

## 2.2 Proteins `[CODE]` `[DATA]`

Eight **AFDB-predicted** structures (accessions `A0A010RL13` … `A0A017HV78`),
the first eight of `data/structures/*.pdb` by sorted filename. 119–435 residues.
Not generated, not reconstructed — AlphaFold predictions.

Selection was *not* random and not stratified: it is "the first eight". With an
effect this large against a 0.4% control that is defensible, but it is a
convenience sample and should be described as one.

## 2.3 Rotation sampling `[CODE]`

Uniform (Haar) on SO(3), and this was *verified rather than assumed* —
`laprot/rotations.py` documents that the obvious QR implementation is **not**
uniform:

```python
q, r = np.linalg.qr(rng.normal(size=(3, 3)))
q = q * np.sign(np.diag(r))      # fix LAPACK's arbitrary signs -> Haar on O(3)
if np.linalg.det(q) < 0:
    q[:, 0] = -q[:, 0]           # flip ONE column -> Haar on SO(3)
```

The naive version (global sign flip on the determinant) biases toward large
angles — mean angle 2.518 rad against Haar's π/2 + 2/π = 2.207, KS D = 0.22,
rejected. The corrected version gives D = 0.002, p = 0.98 against the Haar angle
density (1 − cos t)/π. `scripts/selftest.py` checks this.

**This is a good slide.** It is a concrete, checkable instance of the project's
method: test the instrument before using it.

Rotations are applied **globally** to all atoms (`coords @ R.T`), not per
residue. Four independent rotations per protein → 8 × 4 = 32 rows.

## 2.4 Centring and translation `[CODE]`

The script does *not* pre-centre; `build_batch` centres on the CA centroid in
nanometres, exactly as `CenterStructureTransform` does in training. Since
rotation is linear and the centroid rotates with the structure, rotate-then-
centre and centre-then-rotate agree.

The translation arm adds `rng.normal(0, 50, 3)` Å to all coordinates. Because
centring removes it, the measured translation drift is the floating-point floor.

## 2.5 Controlling for posterior sampling noise `[CODE]`

Solved by construction: **every latent in this experiment is `mean`**, the
deterministic posterior mean. Re-encoding the same structure twice gives
bit-identical output, so no seed matching is required and no sampling noise
enters. Any measured drift is attributable to the input transformation alone.

## 2.6 The statistic `[CODE]` `[DATA]`

For protein *p* with *L* residues, latents `z⁰ ∈ ℝ^{L×8}`:

    scale(p)              = (1/L) Σ_i ‖z⁰_i‖
    rotation_drift(p,k)   = (1/L) Σ_i ‖z^{R_k}_i − z⁰_i‖
    rotation_rel(p,k)     = rotation_drift(p,k) / scale(p)
    rotation_cosine(p,k)  = (1/L) Σ_i cos(z⁰_i, z^{R_k}_i)

Headline = unweighted mean of `rotation_rel` over all 32 rows. Note this is a
**ratio of means** (per protein), then averaged — not a mean of per-residue
ratios. Defensible, but say "ratio of means" if asked.

**Scramble ceiling.** `zs = z0[permutation(L)]` — each residue's code is
replaced by *another residue's code from the same protein*. This preserves the
protein's own code distribution exactly and destroys only the assignment. For
independent zero-mean codes the expected relative drift is √2 = 141.4%.

It is the right ceiling because the raw drift figure is otherwise unreadable:
86% sounds like erasure. Against a destruction ceiling of 139% it is 62% of the
way to scrambled, with cosine +0.61 retained.

A nice methodological detail worth a sentence: the scramble null draws from a
**separate RNG stream** (`rng_null`), because sharing the stream would shift
every subsequently drawn rotation and silently change the published figure —
which, the comment records, is what happened the first time.

## 2.7 Results `[DATA]`

Recomputed from `results/equivariance.csv`, n = 32 (8 proteins × 4 rotations),
protein-clustered bootstrap:

| quantity | mean | sd | range | 95% CI |
|---|---|---|---|---|
| rotation (relative) | **0.8576** | 0.108 | 0.631–1.052 | [0.816, 0.893] |
| scramble (relative) | **1.3892** | 0.025 | 1.331–1.444 | — |
| translation (relative) | **0.0040** | 0.0013 | 0.0025–0.0079 | — |
| rotation cosine | **+0.6145** | 0.089 | 0.460–0.798 | — |

Fraction of the way to scrambled: 0.8576/1.3892 = **61.7%**.

Within-protein variation across rotations is substantial (e.g. `A0A015JSA0`:
1.052, 0.678, 0.981, 1.000) — the drift depends on *which* rotation, so this is
not a constant offset.

## 2.8 Not equivariant — and we checked `[DOC]`

"Frame-dependent" is weaker than "equivariant". Equivariance means
`z → ρ(R)z` for some 8×8 matrix. Two tests say no:

1. **Best affine map explains 66%.** Fitting the optimal `ρ(R)` per rotation over
   48 rotations gives R² = 0.655 (range 0.527–0.966). The design matrix is
   `[z, 1]`, so this is the best *affine* map — strictly more expressive than
   linear, which makes the negative result stronger.
2. **No vector irrep block.** *Conditional on ρ being orthogonal* (stated, not
   assumed), Schur's lemma makes the orientation-averaged pullback metric scalar
   on each irrep block, so an l=1 block would show three equal eigenvalues. The
   averaged spectrum is 5.631, 3.050, 2.048, 0.454, 0.165, 0.0049, 0.0020,
   0.0017 — best within-triplet spread 42%, against the ~0% required.

An earlier character-trace test of ours suggested "5 scalars + 1 vector"; it was
over-reading a noisy statistic and is superseded.

**Correct wording: `z` is rotation-*entangled*, not equivariant.** Nothing
downstream needs the stronger claim.

## 2.9 Does it cost anything at the output? `[DOC]`

`pose_cost.py`, 24 proteins × 24 random orientations (108,456 residue-orientation
pairs). Every reported quantity is rotation-invariant, so spread across
orientations is pure entanglement cost:

| | deposited frame | 24 random orientations |
|---|---|---|
| χ1 MAE | 2.21° | 2.21° (sd across orientations 0.018°) |
| sequence recovery | 1.0000 | 1.0000 |
| per-residue RMSD | 0.068 Å | 0.068 Å |

Per-residue pose-induced circular sd of decoded χ1: median 0.77°, i.e. 0.35× the
model's own 2.21° error floor. Identity stable in all 24 orientations for 100.0%
of residues.

**So it costs nothing at the output.** This is the answer to "is this a defect?"

## 2.10 Verdict: inconvenience or defect?

**Both, depending on the use.** Equivariance is *correct* for a generative
vector field — Proteina's appendix explicitly wants orientation sensitivity —
and *wrong* for a code, where you want invariance. The sign flip was never
re-examined when the trunk was reused as an autoencoder. Augmentation makes the
pose channel uniformly distributed, not absent, because the reconstruction
target rotates with the input (§1.4). So more augmentation cannot fix it; only a
frame-aware featuriser or an invariant loss could.

**Causal vs correlational.** The causal evidence is architectural, not
interventional: the encoder provably consumes absolute coordinates, and the loss
is provably alignment-free. We ran no ablation (F4). The strongest
*experimental* support is the downstream one — canonicalising the frame makes
the code linearly readable and makes steering work, while the identical
arithmetic in the global frame is a null (§3). That is a prediction derived from
the mechanism and confirmed, which is stronger than correlation but weaker than
an ablation.

**Alternative explanations considered.** (i) Posterior noise — excluded by
construction (§2.5). (ii) Encoder instability to any perturbation — excluded by
the translation control at 0.4%. (iii) Genuine equivariance — excluded by §2.8.

## 2.11 Minimal reproduction

```python
ae  = Autoencoder("checkpoints/AE1_ucond_512.ckpt")
z0  = ae.encode(coords, mask, aa, resseq)["mean"]          # (L, 8)
R   = random_rotation(rng)                                  # Haar SO(3)
zr  = ae.encode(coords @ R.T, mask, aa, resseq)["mean"]
zs  = z0[rng_null.permutation(len(z0))]                     # scramble ceiling

scale = norm(z0, axis=1).mean()
rot   = norm(zr - z0, axis=1).mean() / scale                # -> 0.858
scr   = norm(zs - z0, axis=1).mean() / scale                # -> 1.389
cos   = (z0*zr).sum(1) / (norm(z0,axis=1)*norm(zr,axis=1))  # -> +0.615
```

---

# §3. Experiment 2 — orientation-corrected steering

## 3.1 Reading information out: the accessibility ladder `[DOC]`

Probes are trained on 5,625 residues from 375 proteins, **grouped by protein**
in cross-validation so no protein contributes to both train and test — this is
the leakage control, and it is necessary because residues within a protein share
fold, composition and environment.

The ladder deliberately spans model classes — linear, quadratic, per-type,
gradient-boosted — with two anchors:

- **floor:** `aa` one-hot with a linear model. This is the trivial baseline: for
  classification it reduces to per-residue-type propensity, for angles to the
  per-type circular mean. *Any* probe must beat this to have read conformation
  rather than identity.
- **honest baseline:** the CA trace. `ca_trace_features` builds classical
  CA-only descriptors (i,i+2 / i,i+3 / i,i+4 distances, pseudo-bond angle,
  pseudo-dihedral, local density) in the spirit of P-SEA.
- **ceiling:** the decoder itself (χ1 at 2.15°).

**Distinguishing identity from conformation** is exactly what the floor is for,
and it is why per-type probes matter: a single shared direction that works
across types would mean the code is disentangled; a near-diagonal transfer
matrix means each residue-type island has its own geometry. The measured answer
is conditional — Part B fits **one direction per residue type**.

Angles are handled with circular statistics throughout: regressed as sin/cos
pairs, scored with wrapped error. The arithmetic mean of ω over a protein is
~94°, which is meaningless; the circular mean is 177.9°.

Side chains below pLDDT 70 are excluded from χ-based analyses.

**What the unsuccessful probes established:** that rotation-invariant targets are
not linear in raw `z` while identity is — which is §2's prediction, and is what
motivated canonicalisation.

## 3.2 Orientation correction `[CODE]`

**What it means.** Not a transformation of `z`. We **re-encode the protein,
rotated so that the residue of interest has the identity backbone frame**, and
take that residue's latent.

```python
def backbone_frame(N, CA, C):
    e1 = (C - CA) / ‖C - CA‖
    v  = N - CA
    v  = v - (v·e1) e1              # Gram-Schmidt
    e2 = v / ‖v‖
    e3 = e1 × e2
    return stack([e1, e2, e3])      # rows are axes

def canonical_latents(ae, coords, mask, aatype, resseq, residues):
    for i in residues:
        R = backbone_frame(coords[i,N], coords[i,CA], coords[i,C])
        rotated = (coords - coords[i,CA]) @ R.T     # whole protein moves
        out[i]  = ae.encode(rotated, mask, aatype, resseq)["mean"][i]
```

**Derivation.** The frame is a right-handed orthonormal basis from the residue's
own N, CA, C, by Gram–Schmidt on (C−CA, N−CA):

1. `e1 = (C−CA)/‖C−CA‖` — unit vector along CA→C.
2. Project N−CA onto the plane orthogonal to `e1`:
   `v⊥ = (N−CA) − ((N−CA)·e1)e1`; set `e2 = v⊥/‖v⊥‖`.
   Well-defined because N, CA, C are never collinear.
3. `e3 = e1 × e2` completes a right-handed orthonormal triple.
4. `R = [e1; e2; e3]` has orthonormal rows, so `R ∈ SO(3)`, `R⁻¹ = Rᵀ`.
5. Translating by `−CA_i` then applying `Rᵀ` on the right — `(X − CA_i)Rᵀ` —
   maps row vectors into the residue's frame: residue *i* now sits at the
   origin with its backbone in a canonical pose.

**Answers to the specific questions.**
- We transform **atomic coordinates**, then re-encode. Not latents, not targets,
  not gradients.
- The *coordinate* map is exactly invertible (`X = (X')R + CA_i`). The
  **latent** map `z_raw → z_can` is **not** invertible and **not linear** — it
  runs the encoder again. This is the single most-missed point: `z_can` is not a
  rotation of `z_raw`.
- It should improve linear predictability because it removes the nuisance
  variable: §2 says `z` mixes conformation with pose; fixing pose to the
  identity for every residue removes that mixing. Confirmed — logistic
  regression on canonicalised `z` beats gradient boosting on raw `z`.
- It needs the **encoder**, not the decoder. One encoder forward pass **per
  residue**, which is the dominant cost.
- Applicable to any structure with N, CA, C present: generated, reconstructed or
  experimental.
- **Assumptions:** N, CA, C all resolved (checked by mask); the backbone frame is
  a meaningful canonical pose for a side chain (standard in the field); and
  re-encoding a rotated structure is legitimate — which §2 establishes, since
  the encoder is rotation-robust in *outcome*.

**The cheaper alternative, and what it buys.** `laprot/knob.py` learns the
canonicalisation as a bilinear map and differentiates it:

    z_can ≈ (A₀ + Σ_k R_k A_k) z_raw + b(R),   J(R) = A₀ + Σ_k R_k A_k

fitted by ridge regression on `[z, vec(R), z⊗vec(R)]` (8+9+72 = 89 features),
grouped-CV by protein, held-out **R² = 0.656**. This avoids the per-residue
encode. The honest statement of what it saves: LD1 emits only CA and latents, so
N and C exist only after a decode — the sequence is
*generate → decode → read R → edit → decode* versus
*generate → decode → encode → edit → decode*. **It saves an encode, not a round
trip.** `J(R)` is independent of `z` (`∂J/∂z = 0` exactly).

## 3.3 The steering intervention `[CODE]` `[DATA]`

**Objective.** Move one residue's χ1 from its current rotamer well to a
specified target well, changing nothing else.

**Direction.** **Difference of class means** — not a probe coefficient, not a
gradient, not a Jacobian. For residue type *a* and transition *s→t*:

    d_{a,s→t} = mean{ z_can : type a, state t } − mean{ z_can : type a, state s }

fitted per residue type on the 375 training proteins, in the canonical frame.

**Magnitude.** Dose is measured in **standard deviations of the source cloud
along the direction** — a scale-free unit, so doses are comparable across
residue types. Swept over {0,1,2,3,4,6,8}.

**Mechanics.** Single-shot, not iterative. One residue's latent is edited; all
other residues' latents are held fixed; the CA trace is held fixed — exact,
because the decoder passes CA through unchanged (verified to 1.2e-6 Å). Then one
decode.

**Constraints.** None are imposed. Identity is **evaluated afterward, not
constrained** — which is what makes the 96.5% retention a result rather than a
tautology. Likewise clashes are measured, not penalised.

**Cost.** One decoder forward pass per (residue, dose, arm). The batched decode
in `laprot/encoder.py` shares the forward pass across doses since only one
residue's latent differs. CPU-feasible: the whole Part B grid is 7,126 decodes.

## 3.4 Evaluation `[CODE]` `[DATA]`

- **Torsions** from coordinates by the standard dihedral of N–CA–CB–Xγ, via
  `laprot.features.chi_angles`. An earlier hand-written χ1 of mine disagreed with
  it by up to 180°; **my formula was wrong** (projected onto the wrong vector,
  mixing conventions) and the corrected Praxeolitic form agrees to 0.000e+00°
  over 638 residues.
- **Discretisation:** Dunbrack bins `p` = [0,120), `t` = [120,240),
  `m` = [240,360). **Success is bin membership, not an angular tolerance** —
  there is no ±X° criterion. Periodicity is handled by the bin wrap; π-periodic
  χ angles (ASP χ2, GLU χ3, PHE χ2, TYR χ2) are folded to 180°. PRO is excluded
  entirely (ring pucker locks χ1 near ±30°, so the staggered partition is
  meaningless). GLY and ALA have no χ1.
- **Eligibility:** a residue is steered only toward a well it is **not already
  in**, so dose-0 success is 0.000 by construction — and that is used as a
  correctness guard. A residue with two reachable targets is steered toward each,
  giving **509 cases from 480 residues in 80 proteins**.
- **Denominator:** all 509 cases, for both success and identity. They are the
  same denominator.

**The joint rate — F2 restated.** At dose 6, fitted direction `[DATA]`:

| | rate | 95% CI (protein-clustered) |
|---|---|---|
| reached target | 0.9273 | [0.9058, 0.9484] |
| identity preserved | 0.9646 | [0.9491, 0.9787] |
| both | **0.9136** | [0.8900, 0.9371] |
| both + no clash | **0.6149** | [0.5765, 0.6550] |

So 92.7% is **not** conditional on identity; the joint is 91.4%, and the
structurally clean rate is 61.5%.

**Random baseline.** A random direction of **identical norm** in the same
canonical space, evaluated at the same doses on the same cases. At dose 6 it
reaches 7.7% and *destroys* identity (52.8%, falling to 39.7% at dose 8).

**Why 7.7% and 9.4% differ:** they are from different experiments (F5). 7.7% is
the random-direction arm at dose 6 within Part B's 509 cases. 9.4% is the
*shuffled-label* null within `knob_frame_contrast.csv`'s 96-case cells. Different
null construction, different population, different n.

**Full dose–response** `[DATA]`, fitted vs random:

| dose | hit | ident | both | both+noclash | clash rate | rand hit | rand ident |
|---|---|---|---|---|---|---|---|
| 0 | 0.000 | 1.000 | 0.000 | 0.000 | 0.012 | 0.000 | 1.000 |
| 2 | 0.102 | 1.000 | 0.102 | 0.085 | 0.116 | 0.008 | 0.969 |
| 3 | 0.373 | 0.996 | 0.369 | 0.279 | 0.173 | 0.024 | 0.892 |
| 4 | 0.684 | 0.992 | 0.676 | 0.489 | 0.253 | 0.035 | 0.764 |
| **6** | **0.927** | **0.965** | **0.914** | **0.615** | 0.340 | 0.077 | 0.528 |
| 8 | 0.906 | 0.868 | 0.866 | 0.538 | 0.379 | 0.098 | 0.397 |

Dose-0 clash rate 0.012 is the unedited baseline.

**Consistency across residue types** `[DATA]`, dose 6, n ≥ 10:

| type | n | hit | ident | clean |
|---|---|---|---|---|
| LEU | 66 | 1.000 | 0.955 | 0.636 |
| SER | 49 | 1.000 | 1.000 | 0.755 |
| ILE | 47 | **0.766** | 0.809 | 0.553 |
| ASP | 44 | 1.000 | 0.977 | 0.727 |
| ARG | 41 | 1.000 | 1.000 | 0.610 |
| VAL | 40 | **0.775** | 1.000 | 0.725 |
| GLU | 38 | 0.947 | 1.000 | 0.605 |
| LYS | 37 | 0.973 | 1.000 | 0.703 |
| THR | 37 | 0.946 | 1.000 | 0.838 |
| TYR | 19 | **0.684** | 1.000 | **0.263** |
| HIS | 18 | 1.000 | 1.000 | **0.333** |
| PHE | 18 | 0.833 | 1.000 | **0.111** |
| ASN | 17 | 0.941 | 1.000 | 0.765 |
| GLN | 17 | 0.941 | 0.941 | 0.706 |
| MET | 13 | 0.923 | **0.692** | 0.231 |

Two clean patterns, both chemically sensible: **β-branched residues (ILE, VAL)
are hardest to steer** — they are sterically restricted at CB, which the repo
documents independently — and **aromatics (PHE, TYR, HIS) and MET are where the
clash cost concentrates**, because they are the bulky side chains genuinely
relocating.

Only 1 of 16 type cells has n < 10. By *transition* (36 cells) 14 have n < 10,
together 72 of 509 cases — so the per-transition table is a breakdown, not 36
independent results, and the pooled figure is what carries weight.

**Side effects.** Backbone displacement is 0.12 Å from dose 3 through dose 6
(0.18 Å at dose 8) — so these really are side-chain-only edits. Clashes rise
monotonically with dose, and at dose 6 the fitted direction clashes *more* than
random (0.340 vs 0.224), which is the expected sign: it is the arm actually
moving a side chain into a new well.

**Unsuccessful interventions** are predominantly β-branched residues failing to
leave their well, and (at dose 8) ILE m→p collapsing from 0.718 to 0.231 — the
single cell responsible for the apparent dose-8 overshoot. Removing it, pooled
success *rises* from 0.945 to 0.962 between doses 6 and 8. We previously read the
dose-8 drop as the edit overshooting the target well; the per-cell data does not
support that reading.

## 3.5 Causal controllability: what is and is not demonstrated

**Demonstrated.** Editing a single residue's latent along a fitted direction, in
the canonical frame, causally changes that residue's decoded χ1 rotamer to a
specified target — 92.7% vs 7.7% for a norm-matched random direction, on
proteins disjoint from those used to fit the directions. Identity and backbone
are preserved. This is a genuine transfer test and a genuine causal
intervention: we set the input and measured the output.

**Not demonstrated.**
- That the edited structures are physically valid: 34% clash at dose 6, and the
  clean rate is 61.5%.
- That edited side chains survive a repack, which they still need.
- That any of this improves a downstream protein property. Nothing was refolded.
- That the operating dose generalises — dose 4–6 was **selected** on this data,
  not predicted in advance.
- Anything about side-chain geometry beyond χ1.

---

# §4. Experiment 3 — the chemical audit

## 4.1 Datasets `[DOC]` `[CODE]`

| arm | n | what |
|---|---|---|
| `experimental` | 90 | RCSB crystal structures, chain A only |
| `ae_recon` | 90 | the same 90 through AE1 — **paired** |
| `afdb` | 90 | AFDB monomers, mean pLDDT ≥ 80 |
| `generated` | 80 | LD1 samples, default noise |
| `repacked` | 80 | the same 80, 3 passes at 3.2 Å — **paired** |

55,976 + 13,940 residues. Scripts: `audit_structural.py`, `audit_afdb_control.py`,
`audit_triples.py`, `audit_report.py`.

**Why the AFDB arm decides the biggest question.** Two confounders could have
sunk the headline, and one would have invalidated using crystals as the target:

1. **Crystal interfaces.** `load_atom37` keeps chain A only, so subunit
   interfaces look solvent-exposed when they are buried in the biological
   assembly. This systematically inflates apparent surface hydrophobicity in
   crystals.
2. **The wrong reference distribution.** La-Proteina trains on **AFDB**, not the
   PDB. If AFDB monomers looked like the generated proteins, LD1 would be
   faithfully reproducing its training distribution and there would be no
   deficiency to report.

AFDB resolves both: it is monomeric (no interface artefact) and it is the actual
training distribution. That both references agree is what makes the deficit real.

**Known non-matching:** naturals carry `refiner=none` and generated arms
`refiner=faspr`, so side-chain treatment is not matched — this slightly flatters
the naturals and is stated as a limitation.

## 4.2 The surface-chemistry metric, exactly `[CODE]`

`scripts/exp_correction_noise.py:104–122`.

```python
sasa, rsa = rsa_of(X, am, aa, names)      # Shrake-Rupley, 1.4 A probe
hyd  = isin(names, HYD)                   # boolean, per residue
expo = rsa > 0.5                          # boolean, per residue
surf_ratio = hyd[expo].mean() / hyd.mean()   if expo.sum() >= 10 else nan
```

So, precisely:

    surf_ratio = P(hydrophobic | RSA > 0.5) / P(hydrophobic)

**It is a ratio of two conditional probabilities over residue COUNTS.** Not
area-weighted, not atom-level. Surface area enters *only* through the RSA > 0.5
threshold that defines "exposed". Guard: NaN unless ≥ 10 exposed residues and at
least one hydrophobic.

**Properties.**
- **Composition-normalised by construction.** The denominator is the protein's
  own hydrophobic fraction, so simply adding hydrophobic residues does not move
  it. This is why it survived the null test that eliminated others.
- **No-information point is a known constant, 1.0** — a randomly permuted
  sequence scores 1.0 in expectation. This is the property that made it
  reportable where unbounded metrics were not.
- **It is a threshold statistic.** A residue at RSA 0.49 and one at 0.51 are
  treated as categorically different. **This is the direct mechanical reason
  Phase E's gradient projection returned exactly 0.0000:** a 10% change in
  gradient direction moves no residue across the RSA boundary.

**Worked example.** A 100-residue protein, 40 hydrophobic overall, 30 residues
with RSA > 0.5 of which 9 are hydrophobic:
`surf_ratio = (9/30)/(40/100) = 0.30/0.40 = 0.75`. Below 1.0 means hydrophobics
are depleted at the surface, which is the natural direction.

**Validation.** Independently reproduced through a completely separate code path
in the audit — own PDB parser, Biopython Shrake–Rupley instead of mdtraj,
hand-typed Tien table, scipy connected components instead of BFS — giving LD1 /
crystal / AFDB = **0.1906 / 0.5920 / 0.6496** against the claimed 0.19 / 0.59 /
0.65. **Reproduces exactly.** That is strong evidence the metric is implemented
correctly.

**Known confounders.** (i) The HYD alphabet is a choice, and alphabet choice is
load-bearing elsewhere — the alanine retraction turned on it. (ii) The RSA > 0.5
threshold is chosen, not derived. (iii) Chain-A-only inflates crystal surface
exposure. (iv) It disagrees with the other chemistry metric (below).

**Subsequently corrected?** Not corrected, but **demoted**: Phase B established
that `surf_ratio` and exposed-hydrophobic-SASA **rank methods oppositely**
(Spearman 0.617 across arms). By exposed hydrophobic SASA, `Jᵀ` was already at
natural (1.01×) and the rotamer arm `T` is 10% short; by `surf_ratio`, the
reverse. **Any claim of the form "we closed the surface-chemistry gap" is
metric-dependent**, and this should be said out loud rather than discovered by a
reviewer.

## 4.3 Metrics that failed their own null test `[DOC]`

This is one of the strongest methodological points available and belongs on a
slide.

The null: take a real protein and **randomly permute its sequence** onto the same
backbone. This preserves composition exactly and destroys all structure–sequence
correspondence. Any metric on which a permuted sequence beats real crystals is
measuring something other than quality.

| metric | verdict |
|---|---|
| `wexp_per_res` | **eliminated** — permuted beats deposited crystals |
| `wexp_mass` | **eliminated** — same |
| `wsurf_ratio` | survives *weakly* — has a known no-information point at 1.0, but the null (1.0034) still outscores both naturals |
| `sap_atom_max` | survives — the family that stays sign-stable where residue counts flip |
| `surf_ratio` | survives — ratio, known no-information point |

Even for survivors, **all three nulls sit at or above the AFDB reference**, whose
CI overlaps all of them. So the unpaired "nulls beat nature" comparison is itself
confounded by length and fold class, and the defensible claim is the **paired**
one: a permuted sequence beats *the very protein it was made from*, 1.849 vs
0.933.

**No row in those tables may be read as "higher is better."**

## 4.4 The hydrogen-bond metric, before and after `[DOC]`

**The original metric was broken.** `audit_structural.analyse` counted, for each
**side-chain** polar atom, how many neighbouring residues carried any N/O within
3.5 Å. It had **no angular criterion**, and backbone N/O were absent from its
focal-atom list, so **backbone–backbone hydrogen bonding was invisible to it.**

**The replacement was validated before use** — this is the part to emphasise.
Constructed amide hydrogens, N–H···A ≥ 120° for backbone donors, heavy-atom
surrogate ≥ 110° for rotatable side-chain donors. On 30 natural crystals it:

- recovers 0.591 backbone–backbone bonds per residue,
- peaks at the α-helical **i→i+4** (40.9% of bb–bb bonds),
- agrees with Kabsch–Sander/DSSP at **Jaccard 0.762**,
- and removing the angular term **inflates counts by 83%** — which is precisely
  the false-positive load the legacy metric carried.

**Result of re-measuring the same structures:**

| | change |
|---|---|
| legacy side-chain contact metric | −31.0% [−37.8, −24.5] |
| **angular H-bonds, total** | **−4.7% [−5.6, −3.8]** |
| backbone–backbone | **+0.4% [−0.9, +1.5]** — unchanged |
| backbone–side-chain | −14.3% |
| side-chain–side-chain | −46.5% |

**The fold's hydrogen-bond scaffold was never damaged.** The loss is side-chain
polar contacts localised to residues the intervention moved (−11.2% targeted,
+0.25% untargeted; −12.8% buried, 0% exposed).

Note also my **own first replacement definition failed its own validation**
(peak at |i−j| = 2, angular term worth only 3%) and was replaced, not patched.

## 4.5 Side-chain coordination `[DOC]`

`scripts/diag_coordination.py`. The question: does LD1 get individual side-chain
conformations right but miss the *dependencies* between neighbours?

Conditional mutual information is the obvious statistic and a bad primary choice:
upward-biased at small n, and the arms differ in composition, burial and packing
density, so a raw MI gap would be confounded by all three.

Instead, for each neighbouring pair (CB–CB < 8 Å, |i−j| ≥ 3, so sequence-local
geometry explains nothing), enumerate all **9 χ1 well combinations** by rigid
rotation, holding backbone, both identities and the rest of the structure fixed.
Score each, then report

    C = P[ a marginally-drawn alternative combination is WORSE than the observed one ]

with alternatives drawn from **each population's own** P(well | aa). Under exact
marginal independence E[C] = 0.5 **by construction**. All 9 cells are scored at
the well centre, the observed one included, so a real structure earns no credit
for sub-rotamer relaxation.

**The score had to be fixed once, and the fix reversed the finding.** The first
version scored by **minimum distance** between side chains, larger being better.
That is wrong — real packing sits at van der Waals contact (~3.5–4 Å), not
maximum separation — and it read C = 0.4976 on crystals, i.e. it claimed natural
proteins show no coordination at all. Replacing it with a **saturating clash
penalty** (overlap below 3.2 Å only, zero once nothing clashes) reversed it. Both
are printed in the script output.

**Results**, stratified by CB–CB distance and residue size, reweighted to the
experimental stratum distribution, protein-level bootstrap:

| arm | C_clash | % of natural |
|---|---|---|
| `exp_independent` (null) | 0.5016 [0.4984, 0.5048] | — |
| `experimental` | 0.5700 [0.5656, 0.5741] | 100% |
| `ae_recon` | 0.5694 [0.5650, 0.5735] | **99.2%** — indistinguishable |
| `generated` | 0.5355 [0.5321, 0.5390] | **49.6%** — differs |

**G1 passes:** data built to be independent reads 0.5016, so the estimator is not
manufacturing dependence. The autoencoder preserves coordination essentially
perfectly; the flow model loses half of it.

**Three caveats that later became important.** (i) `C_clash` is a saturating
clash penalty and the repacker minimises clash, so "repacking repairs 95.5% of
the deficit" is **objective-confounded**. (ii) The follow-up round could not
separate this joint deficit from the known *marginal* deficit — the dependency
statistic built for that purpose was fatally confounded by scoring against
reconstructions of the reference structures themselves. (iii) Crystals were
scored on their real atom masks and generated structures on idealised ones;
unresolved side chains are non-randomly missing (flexible, exposed, unusual χ1),
so the reference is conditioned on well-ordered residues and the generated arm
is not.

## 4.6 What the audit established `[DOC]`

**Robustly established:** the dominant deficiency is **distributional**, not
coordination — generated proteins are over-idealised, over-compact and
over-segregated, with narrowed conformational diversity. Surface hydrophobic
patches: **0.39 patches of ≥ 3 residues per protein vs 2.06 (crystal) and 3.09
(AFDB)**. `surf_ratio` 0.1906 vs 0.5920 / 0.6496.

**Rejected:** the working hypothesis that LD1 insufficiently learns *spatial
dependencies between residues* survives only as a minor component and is the
wrong frame for the dominant failure. The coordination deficit is real but
smaller and has **no distinct higher-order component**.

**Retracted:** "LD1 drops the rare tail graded by training frequency,
ρ = +0.821". The statistic was **induced by its own construction** — retention
was computed as `gen/afdb` and regressed against `afdb`, putting the x-variable
in the denominator of y. A null with a constant *absolute* deficit and **no
rarity dependence whatsoever** produces ρ = +0.902 [+0.772, +0.973]; the observed
+0.821 lies *inside* that interval. The data favour the constant-shift model:
mean absolute deficit 0.1248, and ρ(deficit, frequency) = −0.238, p = 0.358 — no
trend.

**Repacking.** It fixes the steric subset, leaves every distributional deficiency
untouched, and **actively destroys hydrogen bonds and salt bridges** — correcting
a recommendation made earlier in this project on the strength of clash metrics
alone. **Why fixing collisions damages chemistry:** a clash-only objective has no
term for polar complementarity, so it resolves overlaps by rotating side chains
to whatever is sterically cheapest, which breaks existing donor–acceptor
geometry. It is a single-objective optimiser on a multi-objective problem.

**Strongest defensible conclusion:** the deficit is distributional and is
concentrated at the surface; the autoencoder reproduces natural statistics
essentially perfectly while the flow model does not; therefore the fault is in
*sampling*, not representation.

---

# §5. Experiment 4 — direct side-chain optimisation

## 5.1 Design `[CODE]`

**Hypothesis.** If a valid physical structure with the chemistry gain exists on
the *same backbone and sequence*, then the problem is not biology and not the
objective — it is representation, inference or optimisation. If no such structure
exists, the latent programme was chasing something unattainable.

**Why freeze backbone and sequence.** To isolate the question. The latent
intervention changed backbone geometry (0.118 Å N/C/O RMSD) and occasionally
identity; freezing both removes every degree of freedom except the one under
test, so the comparison is clean and the result is a statement about side-chain
placement alone.

**The eight proteins** — see **F3**. They are `hinoise_s*` samples, i.e.
**η_z = 1.0 knob output**, taken from `results/a4_samples.npz` via
`hb11_place_dls.BANK`. They are the same structures the Phase A H-bond
re-measurement ran on, which is deliberate: every Phase A measurement is
re-analysis of one fixed set rather than a new sample.

**Could selection bias explain the result?** They were not chosen for severity of
the chemistry defect — they are a fixed bank reused from the earlier round — but
they were also not randomly drawn from default La-Proteina. Starting values span
0.170 to 0.696, so they are heterogeneous. With n = 8 and 7/8 improving, the
result is not fragile to one protein, but the population is the knob arm and
must be described as such.

## 5.2 The algorithm `[CODE]`

**Discrete rotamer search**, not continuous optimisation.

- **Variables:** for each residue, the χ1 and χ2 **rotamer well** — a categorical
  choice from `WELLS = (−60°, 180°, +60°)`, the three staggered states. Up to two
  torsions per residue, chosen **jointly** per residue (not independently).
- **Candidate generation:** `apply_well` computes the current dihedral, then
  rigidly rotates every atom distal to the torsion's third atom about the bond
  axis by `(target_well − current)`. This is an exact rigid rotation, so bond
  lengths and angles are preserved by construction.
- **Action space:** `chi_sets` enumerates (residue, χ index) pairs where all four
  defining atoms are present in the mask. χ1 moves all distal atoms; χ2 moves
  those distal to its own third atom.

**This is a floor, not a ceiling** — and the preregistration says so in advance.
A continuous-torsion or full-energy packer could do better, so "achievable"
is a lower bound. The action space is deliberately the *same* as the repacking
baseline's, which is what makes that comparison fair.

**Objective and constraints.** The chemistry term is `surf_ratio`, evaluated
**globally** (it is a whole-protein ratio). Validity is enforced by **hard
whole-structure rejection constraints** — nothing worse than the starting
structure on clash or H-bonds — validated to match `a4_projection.geom` exactly.
Weight sweep `WEIGHTS = [0.0, 0.25, 0.5, 1.0, 2.0]`, where 0.0 is the P5
unconstrained diagnostic upper bound. `N_INIT = 2` initialisations, `PASSES = 2`.

**H-bonds and clashes are both:** they appear as validity constraints *and* are
reported as independent outcomes.

**Arms, preregistered:**

| arm | what |
|---|---|
| P0 | unmodified decode — the baseline |
| P1 | the `Jᵀ` latent intervention at 30 iterations |
| P2 | ordinary repacking (χ1 wells, greedy clash minimisation) |
| P3 / `T` | targeted torsional optimisation, validity-constrained, natural target |
| P4 | random but sterically screened changes, matched displacement |
| P5 / `C0` | P3 with the validity penalty off — diagnostic upper bound |

**Cost.** CPU-only, no GPU. Minutes per protein; the whole chemistry round is
"minutes, not hours". The bottleneck is SASA recomputation per candidate, which
`cf_fastsasa.FastRSA` caches. Scaling to hundreds of proteins is
straightforward; to thousands, the SASA cost dominates.

## 5.3 Results `[DOC]`

| arm | gain | H-bonds | Δclash | cn_bad | sc RMSD | bb RMSD |
|---|---|---|---|---|---|---|
| `P1` Jᵀ latent | +0.0621 | −4.75% | −0.030 | **+0.017** | 0.870 | 0.102 |
| `P2` repacking | −0.0016 | −1.16% | −0.031 | 0.000 | 0.517 | 0.000 |
| **`T` rotamer search** | **+0.1950** | **+0.53%** | 0.000 | **0.000** | **0.414** | **0.000** |

`T` beats `Jᵀ` on every axis simultaneously: **+0.1330 more gain
[+0.0710, +0.1948]**, **+5.27 pp more H-bonds [+4.08, +6.41]**, −0.0168 `cn_bad`.
Final value 0.6913 from 0.4963, 7/8 proteins improving.

**It is not the "does nothing" trap.** Its side-chain RMSD is 48% of `Jᵀ`'s, so
the arm is *active*, it simply does less damage. This check matters because the
DLS arm later failed exactly that way.

**Metric exploitation.** We **did** optimise and evaluate on the same metric
(`surf_ratio`). Three things address it, and none fully: (i) independent physical
metrics (clash, angular H-bonds, `cn_bad`, backbone RMSD) were measured and all
improved or held; (ii) the unconstrained arm `C0` shows what exploitation looks
like — it drives `surf_ratio` to **1.184, i.e. 1.72× natural**, which is how we
know the metric *is* exploitable; (iii) the metric-disagreement finding (§4.2)
emerged from this and is reported. **The honest statement: `surf_ratio` is
exploitable, we demonstrated the exploit ourselves, and the `T` arm was
constrained to the natural target precisely to avoid it.**

**Is exceeding the natural reference desirable?** No — and this is a trap. The
`C0` structures have essentially exactly natural absolute exposed hydrophobic
SASA (0.997×) while scoring 1.72× natural on `surf_ratio`. Higher is not better;
the natural value is the target, not the floor.

**The collision-checking bug.** The first Phase B run's validity penalty sampled
**every 4th residue** — 74% of the structure was unpenalised. The greedy search
found the gap and exploited it, driving `surf_ratio` to 1.41 with a **20× clash
increase**, while my analysis script printed **"B-H1 SUPPORTED"**. Fixed by
replacing the strided penalty with hard whole-structure rejection constraints.
Everything above is post-fix.

## 5.4 Per-protein results, and the protein that did not improve `[DATA]`

From `results/cf/cf10_phaseC.parquet`:

| protein | before (S0) | after (T) | Δ |
|---|---|---|---|
| 0 | 0.5333 | 0.6531 | +0.1197 |
| 1 | 0.5577 | 0.6972 | +0.1394 |
| **2** | **0.1702** | **0.7565** | **+0.5863** |
| 3 | 0.5723 | 0.6995 | +0.1272 |
| **4** | **0.6957** | **0.6957** | **0.0000** |
| 5 | 0.3810 | 0.6838 | +0.3028 |
| 6 | 0.4339 | 0.6942 | +0.2603 |
| 7 | 0.6261 | 0.6502 | +0.0241 |
| **mean** | **0.4963** | **0.6913** | **+0.1950** |

**Why 7 of 8 and not 8 of 8 — and the answer is reassuring.** Protein 4 started
at **0.6957, already above the natural target of 0.649**. The `T` arm optimises
*toward* the natural value, not upward without limit, so for protein 4 there was
nothing to gain and the search correctly made **no change at all** (Δ = exactly
0.0000, not a failed search). The single "failure" is the arm behaving as
designed.

**A robustness caveat the aggregate hides.** The mean gain of +0.195 is heavily
influenced by protein 2, which started at 0.170 — far below every other protein
— and gained +0.586. The **median gain is +0.133**. Excluding protein 2 the mean
falls to +0.139. The qualitative conclusion is unaffected (6 of the remaining 7
still gain, all with zero structural cost) but **do not present +0.195 as a
typical per-protein effect**; it is a mean over a skewed n=8.

---

# Status and what is not covered

**Covered and verified in this pass:** §1 complete; §2 complete; §3 complete,
including a joint success rate the project had never computed; §4 metric
definitions, validation, null tests, coordination, and the retractions; §5
complete, including the per-protein table and the identity of the one protein
that did not improve.

**Not covered.** Your paste ends mid-sentence in §5
("Is outperforming the natural reference actually desirable, or —"), so any
sections after that point are missing. Send the rest and I will extend this
document.

**Known remaining gaps inside §1–§5**, listed rather than glossed:
- SASA/RSA implementation details of `cf_fastsasa.FastRSA` (the caching layer)
  were not line-audited;
- the salt-bridge, radius-of-gyration and compactness metric definitions are
  reported from documents, not re-read in source;
- the probe architectures and exact train/val/test split sizes for the
  accessibility ladder are from README, not re-derived.

# The seven things to rehearse

1. **Containment is trivial; arrangement is the question.** (§1.3)
2. **The code is written in the global frame** — 86% drift against a 139%
   destruction ceiling, cosine +0.61, with a Haar-verified rotation sampler. (§2)
3. **Correct the frame and steering works** — 92.7% vs 7.7%, transfer to 80
   held-out proteins. **Say 61.5% for the clash-clean rate before you are
   asked.** (§3, F2)
4. **The chemistry is physically free** — +0.195 by rotamer choice alone, 3×
   the latent route, zero structural cost. **Say that the baseline is the
   high-noise arm.** (§5, F3)
5. **The knob is the sampler's temperature**, and η=1 is the marginal-preserving
   value the default undershoots by 10×. (F6)
6. **Most of our findings were measurement errors** — a bad H-bond ruler, a
   self-induced correlation, alanine padding, a strided clash penalty our own
   script called "SUPPORTED". The habit of pre-registered controls is the
   contribution. (§4.3–4.6, §5.3)
7. **Everything rests on 3–14 independent clusters.** (F7)
