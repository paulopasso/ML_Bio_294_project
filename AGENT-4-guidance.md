# Agent 4 — training-free physical guidance during LD1 sampling

Arm **B3** of `PROTOCOL-benchmark.md`: high sampling noise plus a differentiable
physical objective applied inside LD1's 400-step Euler integration, with no
retraining.

Scripts: `scripts/a4_guide.py` (mechanism + objective),
`scripts/a4_feasibility.py` (gates), `scripts/a4_projection.py` (the
projection operator), `scripts/a4_sweep.py` (arms), `scripts/a4_analyse.py`
(scoring). Results: `results/a4_*`.

## 0. Headline

**Cost is not the reason to reject gradient guidance here.** Measured
end-to-end at L=128, n=8, 400 steps, 245 guided steps: **1.81x** the unguided
runtime (43.5 -> 78.6 s/sample). Not 10x, not 100x. Three papers predict
training-free guidance is too expensive to be practical; on this model and
this hardware that prediction is **wrong**, because one decoder
forward+backward (1.0 s at B=8) is cheaper than one flow-network step. We
abandon the method for novelty (it is already published) and for two
mechanistic reasons below — *not* for cost. Getting this right is the
difference between rejecting it for the right reason and rejecting it for a
reason that happens to be false.

The two mechanistic findings:

1. **Gradient guidance structurally cannot reach residue identity**, which is
   ~43% of the deficit under study. Not "the gradient is small" — the
   objective is *locally constant*. Section 2, GATE 1x.
2. **Closed-form projection cannot survive inside the sampling loop**: one
   decoder pass gives back 110% of its gain. It is post-processing, and it is
   excellent at that (15 ms/protein, 83-94% fewer clashes, no diversity cost).
   Section 3.

---

## 1. The mechanism

`laprot.flow.FlowSampler.sample` installs a hook that fires after every Euler
step with the live state (`local_latents`, `bb_ca`). That is enough to perturb
the state but not enough to guide it correctly: a mid-trajectory `x_t` is not a
sample, and decoding it is off-distribution.

The predicted clean sample `x_1` is already computed upstream.
`full_simulation` calls `nn_out_to_clean_sample_prediction` *before*
`simulation_step`, and that writes `nn_out[mode]["x_1"]` **in place** into the
same dict that is then passed to `simulation_step`. So wrapping
`simulation_step` one layer *below* laprot's own wrapper exposes `x_1`, `x_t`,
`t` and `dt` to the hook with no edit inside `laprot/`:

```
FlowSampler.sample's wrapper  ->  our CleanPred wrapper  ->  real simulation_step
      (calls hook(i, x))              (captures nn_out)
```

`CleanPred` in `scripts/a4_guide.py` does this and restores the method
afterwards.

**The update.** With `E` the objective evaluated on the decoded clean
prediction, we use the standard training-free (reconstruction-guidance / DPS)
approximation `dE/dx_t ~= dE/dx_1`, i.e. we take the gradient at the clean
prediction and apply it to the state, treating `dx_1/dx_t` as the identity.
This **is** an approximation and is stated rather than hidden: the exact
Jacobian needs a backward pass through the flow network, which runs under
`torch.no_grad()` inside `full_simulation`.

The step is direction-only and scaled by the state's own RMS, so `alpha` means
the same thing at every `t` and every length:

```
x <- x - alpha * rms(x) * g / rms(g)
```

---

## 2. Feasibility gates

### GATE 1 — autograd to the latent through the decoder: **PASS**

`Autoencoder.decode` is wrapped in `@torch.no_grad()` and throws the sequence
logits away, so `ae.model.decoder(...)` is called directly. Model parameters
have `requires_grad_(False)`, which is what we want — the gradient is needed
w.r.t. the input, not the weights. `FlowSampler.sample` is itself
`@torch.no_grad()`, so the hook re-enables grad locally with
`torch.enable_grad()`.

At L=128, B=1, CPU (`scripts/a4_feasibility.py --gate 1`):

| quantity | value |
|---|---|
| plain `no_grad` decode | 150–173 ms |
| grad-enabled forward | 152–157 ms |
| backward to `z` | 134–153 ms |
| **forward + objective + backward** | **~298 ms (1.7x a plain decode)** |
| gradient w.r.t. `z` | finite, norm 7.8e3, non-zero at 128/128 residues |
| gradient w.r.t. `ca_coors_nm` | finite, norm 1.2e5 |

Batched (`B` samples in one call, L=128):

| B | plain decode | fwd+obj+bwd | per guided step |
|---|---|---|---|
| 1 | 173 ms | 298 ms | 0.30 s |
| 2 | 265 ms | 402–438 ms | 0.42 s |
| 8 | 620 ms | 936–1048 ms | **1.0 s** |

**Correctness check.** Against `laprot.jacobian.latent_jacobian` (central
finite differences), *with the atom mask applied to both sides*:

```
autograd  [ 0.3827  0.0104 -0.1705  8.4488  6.8029 -0.0103 -9.2519 -0.2473]
fin-diff  [ 0.3807  0.0121 -0.1734  8.4440  6.8008 -0.0126 -9.2545 -0.2444]
cos sim 1.000000, max rel err 5.2e-04
```

and for a single existing atom coordinate (`d CB_x(res 5) / d z_5`), cos sim
1.000000, per-component ratio 0.967–1.000. Autograd is exact.

A trap worth recording: comparing *unmasked* `ae.model.decoder` output against
`latent_jacobian` gives up to 74x disagreement, because
`Autoencoder.decode` multiplies coordinates by the atom mask and the raw
decoder does not. They are different functions. The atom mask must be applied
(detached) on the autograd side.

Finite differences are not a viable fallback: 1164 ms per residue, i.e. **149 s
for one gradient** at L=128, versus 0.3 s for autograd — ~500x slower, and it
would be ~16 hours per generated sample at 400 guided steps.

### GATE 1x — the identity channel is *not* differentiable in practice

This is the sharpest negative finding and it constrains the whole design.

The decoder's sequence head is **saturated**:

| latent source | top1−top2 logit margin | softmax max-prob | residues with max-prob < 0.99 |
|---|---|---|---|
| encoded real structure, L=128 | mean 16.45, min 14.75 | mean 1.000000 | 0/128 |
| LD1-generated latent, L=100 | mean 15.81, min 13.02 | mean 0.999999 | 0/100 |

So a softmax-based chemistry objective (`sum_i P(hydrophobic_i)`) has gradient
norm **9.2e-06** and is numerically inert: stepping along it by eps = 0.01,
0.05 or 0.2 changes the objective by exactly 0.0000. **Any objective built on
`softmax(seq_logits)` is a no-op.** The decoded `aatype` is of course an
argmax, and the atom mask is indexed by it, so atom-displacement terms are
blind to identity change by construction (the already-known trap).

The only usable handle is the **raw logit margin**,
`logsumexp(l_hyd) - logsumexp(l_nonhyd)`, which is unsaturated: gradient norm
42, and the linear prediction is accurate (eps=0.01 predicted +0.420, observed
+0.422).

#### "The gradient is small" is the weak claim. The strong claim is that the objective does not move at all.

These are different statements and only the second rules the channel out,
because a small gradient is fixable with a larger step size and a constant
function is not. The evidence for the strong claim:

* Stepping along the normalised softmax-objective gradient by eps = 0.01, 0.05
  **and 0.2** changes `sum_i P(hyd_i)` by **exactly 0.0000** each time. In
  float32 the objective is numerically *constant* in a neighbourhood of `z`.
* The objective's value is an **exact integer**: 41.000 over L=128. The softmax
  output is numerically a one-hot vector, not a sharp distribution.
* 0 of 128 residues have max-prob below 0.99; the minimum max-prob is
  0.999999.

So the softmax identity channel is not poorly conditioned. It is flat.

#### Is the saturation an artifact of the objective, or a property of the decoder?

It is a property of the decoder, and the discriminating test is already above:
the **logit margin objective has no saturating nonlinearity at all** — it is
the best-conditioned member of this family — and it still needs a ~20%
relative latent displacement to flip an identity (GATE 1y). The barrier is the
~16-logit margin sitting in *the model's own logits*, not a vanishing
derivative in *our* objective. Concretely, `mean ||d margin / d z_i|| = 3.045`
against ~16 logits to cross, i.e. a required `||dz_i|| ~ 5.26 = 2.18 x
||z_i||` by the naive linear estimate, and 0.21 x `||z_i||` in practice once
the nonlinearity helps.

Routes considered and rejected, with reasons, since a reviewer will ask:

| route | why rejected |
|---|---|
| `softmax(seq_logits)` objective | numerically constant (above). Tested, not assumed. |
| **temperature** on the logits, `softmax(l/T)` | rescales the gradient magnitude but not its direction — it is the same Jacobian times 1/T. It cannot shrink the ~16-logit margin that has to be crossed, so it buys conditioning, not reach. Taking T -> large is the limit in which the objective *becomes* the logit margin, which is what we did instead. |
| **straight-through estimator** through the argmax | (i) the atom mask is indexed by the argmax, so the decoded geometry genuinely does not change until an identity actually flips; an STE gradient would report progress the structure does not show. (ii) what is needed is a *bigger step*, not a smoother surrogate, and STE supplies neither. (iii) STE is a training-time trick for learning weights; here the weights are frozen and we optimise the input, where the discontinuity is real rather than an optimisation obstacle. |
| guiding **`bb_ca`** to change identity indirectly | the decoder's identity is a function of (z, Ca), so this is in principle open. Measured and closed: a corrected Ca trace with ~1.0-1.5 A of displacement changed **0 of 100 identities**. |
| a large in-loop step on the margin (`grad_mar`, alpha_z = 1e-2) | run as a comparison arm rather than rejected a priori. The line search bounds what it can achieve: a 42% latent displacement does flip 78/128 identities but takes clash/residue to 0.227, failing gate V2 (<= 0.10). |

The consequence for the project's accounting: the ~43% of the surface deficit
that earlier work attributes to **identity assignment** is unreachable by
gradient guidance through this decoder, at any step size that keeps the
structure inside the validity gates. That is a statement about La-Proteina's
autoencoder, not about guidance in general.

### GATE 1y — how far must the latent move to flip an identity?

Per-residue line search along each residue's own margin gradient
(`--gate 12`), L=128, encoded real latent (mean `||z_i||` = 2.410):

| eps | eps / ‖z_i‖ | identities changed | n hydrophobic | CA-CA sd | clash/res |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 41 | 0.0164 | 0.0391 |
| 0.25 | 0.10 | 0 | 41 | 0.0164 | 0.0469 |
| **0.50** | **0.21** | **26** | **63** | 0.0164 | 0.0469 |
| 1.00 | 0.42 | 78 | 97 | 0.0164 | 0.2266 |
| 2.00 | 0.83 | 96 | 90 | 0.0164 | 0.4688 |
| 8.00 | 3.32 | 116 | 85 | 0.0164 | 1.5859 |

Reading: there is a usable band around a **~20% relative latent
displacement** — 26 flips, hydrophobic count 41 -> 63, clash still inside the
V2 gate (0.047 <= 0.10). Beyond that the structure breaks: at a 42%
displacement clash/res is 0.227, failing V2.

The consequence for guidance is quantitative, not qualitative: the identity
channel is a **finite-step** channel, not an infinitesimal one. The gradient
*direction* is informative, but roughly 16 logits of margin must be crossed,
which needs a displacement two orders of magnitude larger than a single
per-step guidance nudge. Guidance can only reach identity by **accumulating**
over many steps, which is exactly the regime in which the flow's own dynamics
get to pull the state back.

(CA-CA sd is unchanged at every eps because `d(CA)/dz` is identically zero —
CA is an input to the decoder, not an output.)

### GATE 2 — the predicted clean structure inside the hook: **PASS**

`--gate 2`, L=128, n=2, 400 steps. The captured `x_1` is verified against the
flow matcher's own definition `x_1 = x_t + (1-t) v`: **max abs deviation
0.00e+00**. `t` is recovered per step from the captured call.

Decoded geometry at the same step, clean prediction vs noisy state
(`results/a4_gate2_cleanpred.parquet`):

| step | t | clean CA-CA | sd | clash/res | noisy CA-CA | sd | clash/res |
|---|---|---|---|---|---|---|---|
| 19 | 0.002 | 0.411 | 0.149 | 415.0 | 5.935 | 2.488 | 110.0 |
| 79 | 0.039 | 2.093 | 0.417 | 3.574 | 3.048 | 1.321 | 34.59 |
| 159 | 0.158 | 3.739 | 0.059 | 0.211 | 3.323 | 0.718 | 3.898 |
| 239 | 0.357 | 3.785 | 0.023 | 0.074 | 3.608 | 0.249 | 0.871 |
| 279 | 0.487 | 3.797 | 0.022 | 0.047 | 3.707 | 0.149 | 0.418 |
| 319 | 0.636 | 3.803 | 0.019 | 0.027 | 3.737 | 0.081 | 0.074 |
| 359 | 0.806 | 3.809 | 0.017 | 0.035 | 3.782 | 0.025 | 0.074 |
| 399 | 0.995 | 3.811 | 0.016 | 0.039 | 3.811 | 0.016 | 0.039 |

This confirms the coordinator's warning with numbers: at t = 0.158 the noisy
state decodes to CA-CA 3.32 A with sd 0.72 and 3.9 clashes per residue, which
is not a protein, while the clean prediction is already at 3.74 / 0.059 /
0.211. Guiding on `x_t` would be guiding on garbage for the first half of the
trajectory.

**A second window constraint falls out of this table, and it was not
anticipated.** Before t ~ 0.04 the *clean prediction* is also useless, but for
the opposite reason: CA-CA 0.41 A at t = 0.002 means the predicted clean Ca
trace is a collapsed blob — the conditional mean of the data distribution,
which is near the centroid. So the usable guidance window is bounded **below**
at roughly t >= 0.15, independently of where the surface deficit emerges.

---

### GATE 3 — one guided run end to end: **PASS**

`--gate 3 --n 8 --nsteps 400 --noise 1.0 --alpha-z 1e-3 --w-rep 1.0`, seed 0,
L=128, guidance window t in [0.15, 1.0], matched unguided control at the same
noise and seed (`results/a4_gate3_runs.parquet`,
`results/a4_gate3_objtrace.parquet`):

| arm | s/sample | CA-CA | sd | clash/res | Rg/L^0.38 | mean RSA | surf_ratio | largest patch | V1-V4 |
|---|---|---|---|---|---|---|---|---|---|
| unguided | 43.5 | 3.826 | 0.034 | 0.034 | 2.116 | 0.280 | 0.496 | 4.62 | PASS |
| guided | 78.6 | 3.826 | 0.034 | **0.005** | 2.116 | 0.280 | 0.481 | 4.38 | PASS |

**Overhead 1.81x** (281 s extra for 8 samples over 245 guided steps; the t
schedule is quadratic in step index, so t >= 0.15 is 245 of the 400 steps, not
340). Guidance cut clashes by 85% and cost little on the diversity side
(surf_ratio 0.496 -> 0.481, largest patch 4.62 -> 4.38). Both arms pass V1-V4.

Two honest qualifications. The machine was shared with other agents' runs
throughout, so 78.6 s/sample is a loaded-machine number; the isolated cost of
one guided step was measured at 1.0 s at B=8. And `clash` is not designability
— no scTM is claimed here, and per the coordinator's constraint ESMFold was
never run by this agent.

---

## 3. The projection operator (primary deliverable)

### Why a closed-form projection can be exact here, and free

The decoder config `nn_ae/nn_130m.yaml` sets **`abs_coors: False`**, so the
decoder's forward ends with

```python
coors_a37_nm[..., CA, :] = 0
coors_a37_nm = coors_a37_nm + ca_coors_nm[:, :, None, :]
```

Every atom of residue i is therefore *(a decoder-predicted offset) + CA_i*.
For a fixed latent, **translating CA_i translates residue i rigidly, with
Jacobian exactly the identity** — no decoder backward pass, no re-encoding, and
no damage to the residue's internal bond lengths or angles. A steric correction
computed in coordinate space can be written straight onto `bb_ca`, the one
state variable the decoder passes through unchanged.

The price, stated up front: a projection on `bb_ca` moves the backbone but
**cannot touch residue identity or side-chain internal geometry**, which live
in `local_latents` and have no closed-form inverse. Earlier work on this branch
attributes ~57% of the surface deficit to the backbone and ~43% to identity
assignment, so this operator addresses the larger half and provably cannot
address the smaller one. Measured directly: a corrected Ca trace changed
**0/100 residue identities**.

### The operator

`scripts/a4_guide.py::project_ca`. Three constraints, alternated Gauss-Seidel:

1. **Steric push.** For every residue pair with |i-j| >= 2 whose minimum
   heavy-atom clearance is below `tau` = 3.4 A, separate the two residues along
   the Ca-Ca axis by the shortfall, half each (damped 0.5, 3 outer sweeps).
   Equal and opposite, so the centroid is preserved exactly. `mode="atom"`
   takes the clearances from one decoder **forward** pass; `mode="ca"` uses
   Ca-Ca distances alone and then needs no decoder call at all.
2. **Chain restoration.** Consecutive Ca-Ca to 3.81 A (centre of the V1 band).
3. **Peptide-bond restoration**, and it is *not* optional — see below.

### A trap found and fixed: Ca-Ca alone is necessary but not sufficient

The first version constrained only Ca-Ca. It looked excellent on clashes and
was **invalid**: a rigid translation keeps each residue's internal geometry,
but C(i) and N(i+1) sit off the Ca-Ca axis, so restoring the Ca-Ca *distance*
while changing its *direction* still tears the peptide bond apart.

| version | clash/res | CA-CA | C-N mean | C-N sd | frac C-N off by >0.1 A |
|---|---|---|---|---|---|
| unprojected (noise 1.0) | 0.0227 | 3.823 +- 0.030 | 1.326 | 0.023 | 0.2% |
| Ca-Ca constraint only | 0.0078 | 3.811 +- 0.004 | 1.242 | 0.240 | **69.0%** |
| + C-N, run in sequence | 0.0055 | **3.862 +- 0.130** | 1.328 | 0.005 | 0.0% |
| + C-N, **interleaved** (frozen) | **0.0039** | 3.816 +- 0.022 | 1.329 | 0.005 | 0.2% |

Run in sequence, whichever constraint goes last wins and the other drifts out
of band. Interleaving them (16 alternating sweeps) finds a point satisfying
both. Since C(i) = CA_i + offset and N(i+1) = CA_(i+1) + offset, with offsets
constant under translation, the peptide bond is just another distance
constraint on the Ca variables and projects identically.

**Had only the protocol's V1-V4 gates been checked, the broken version would
have passed.** V1-V4 contain no peptide-bond test. This is worth flagging to
the coordinator for any other arm that moves coordinates.

### Frozen projection configuration

```
mode = "atom"   tau = 3.4 A   iters = 3   damp = 0.5
bond = 3.81 A   cn_bond = 1.329 A   chain_iters = 16 (interleaved)
```

### Operator results (seed 0, n=10 cached Section-5 samples)

`results/a4_proj_operator.parquet`, `results/a4_proj_posthoc.parquet`:

| source | clash/res | near 3.0 A | CA-CA | C-N | surf_ratio | largest | P(>=6) | cost |
|---|---|---|---|---|---|---|---|---|
| default (noise 0.1) | 0.0375 | 0.898 | 3.816 +- 0.023 | 1.321 +- 0.020 | 0.163 | 1.70 | 0.000 | — |
| default + projection | **0.0023** | 0.560 | 3.817 +- 0.016 | 1.329 +- 0.003 | 0.179 | 1.80 | 0.000 | 13 ms |
| noise 1.0 | 0.0227 | 0.891 | 3.823 +- 0.030 | 1.326 +- 0.023 | 0.457 | 3.90 | 0.100 | — |
| noise 1.0 + projection | **0.0039** | 0.569 | 3.816 +- 0.022 | 1.329 +- 0.005 | 0.466 | 3.70 | 0.100 | **15 ms** |

Reading: the projection removes **83-94% of clashes**, *improves* covalent
geometry (C-N sd 0.023 -> 0.005, CA-CA sd 0.030 -> 0.022), and does **not** pay
for it in diversity (surf_ratio 0.457 -> 0.466, P(largest>=6) unchanged at
0.100). Cost: **15 ms per protein**, versus 35 s/sample of guidance overhead —
about **2300x cheaper**, and it needs no gradient.

### The decisive negative: IN-LOOP projection cannot persist

`scripts/a4_projection.py --part B`, 6 LD1 samples at L=100
(`results/a4_proj_redecode.parquet`). Project the Ca trace, then re-decode with
the corrected Ca — which is exactly what the next integration step does:

| | CA-CA | CA-CA sd | clash/res | near 3.0 A |
|---|---|---|---|---|
| original | 3.816 | 0.0176 | 0.0533 | 0.882 |
| rigid translation (projection applied) | 3.811 | 0.0055 | **0.0183** | 0.555 |
| **re-decoded with the corrected Ca** | 3.811 | 0.0055 | **0.0567** | 0.835 |

**One decoder pass gives back 110% of the clash reduction.** The mechanism is
not subtle: the overlap lives in the *side-chain conformation*, which is
encoded in `local_latents`, not in the Ca trace. The projection moves the
backbone; the decoder re-places the side chains relative to the new Ca and
re-creates the same overlaps, slightly worse. And 0/100 identities changed, so
nothing on the identity side moved either.

**Pre-registered prediction, recorded before running the in-loop arms:** the
in-loop projection arms (`proj_ca`, `proj_at`, `proj_at_b03`, `proj_at_e4`)
will show a final clash count statistically indistinguishable from the
unguided high-noise control, because every correction is undone by the next
decode. The one in-loop arm that should survive is `proj_at_late` (t in
[0.90, 1.0]), and only to the extent that few decodes remain after it. If this
prediction holds, the honest conclusion is that projection on `bb_ca` is a
**post-processing** method, not a sampling-time method — which places it in
Agent 5's refinement arm, not in a guidance arm.

This is the same failure class as the earlier noise-injection-in-window
result on this branch (zero hydrophobic patches because the remaining 20% of
steps re-contracted the state), but with the mechanism measured rather than
inferred.

---

## 3b. Side-chain PLACEMENT — pre-registration (written before the run)

Agent 6 (protocol 9b, commit e6ae738) finds that ~60% of the surface deficit
is side-chain **placement**, not identity: LD1's polar residues reach RSA >
0.5 at 0.542 (crystal 0.524) while its hydrophobics reach only 0.193 (crystal
0.386). The hydrophobics LD1 does place are turned into burial. FASPR (+0.002)
and PyRosetta (-0.010) barely move `surf_ratio`, and Ca projection changes
0/100 identities and essentially no diversity, so nothing in the benchmark
currently touches this dominant share.

### My judgement: the saturation argument does NOT cover placement

Asked whether GATE 1x already settles this, my answer is no, and the reasoning
is specific rather than hopeful:

* Saturation is a property of **`logit_linear`**, a 20-way classifier whose
  top-1 margin is ~16 logits. Placement is produced by **`struct_linear`**, a
  linear regression head onto 37x3 coordinates, with no saturating
  nonlinearity anywhere in it. There is no mechanism that would make the
  coordinate channel flat.
* The coordinate gradient was already measured **large** (norm 7.8e3) and
  **exact** (cos sim 1.000000 against finite differences). That is the
  opposite of the identity channel's norm-9e-6, objective-change-exactly-zero
  behaviour.
* GATE 3 is already a positive existence proof for the channel: a pure
  coordinate objective (steric repulsion) at alpha_z = 1e-3 moved decoded
  geometry enough to cut clashes 85%, passed V1-V4, and — unlike Ca
  projection — the change **persisted to the final sample**. Guidance on `z`
  is not undone by the flow in the way a correction on `bb_ca` is.

A structural guarantee falls out that is worth stating, because it is unusual
among the interventions tried on this branch: **`d(CA)/dz` is identically
zero**, so guiding `local_latents` alone leaves every Ca position *exactly*
unchanged. Gates **V1** (CA-CA) and **V3** (Rg, computed from Ca) are
satisfied **by construction**. The gates genuinely at risk are V2 (clashes),
V4 (mean RSA) and the new V6 (peptide bond), since N, C and the side chains
are all decoder outputs.

### The objective

`PhysicalObjective(w_place=...)`. For each residue, the side-chain centroid
(differentiable in `z`); a smooth count `nb` of **other** residues' heavy
atoms within 6.0 A of it; and a penalty `softplus(nb - n_target)` applied only
at residues whose identity is hydrophobic (identity detached, as always).
Softplus, not a linear count, so residues already exposed contribute **no
gradient** — the term cannot win by inflating the protein.

### The decisive cheap experiment, chosen over a sweep

Post-hoc gradient descent on the latent of a finished sample, no flow model at
all (~0.3 s/iteration). This asks whether the decoder's reachable output set
even **contains** exposed hydrophobic rotamers for a backbone LD1 already
produced. If descent cannot move `surf_ratio` with the latent completely free,
no in-loop schedule can, because in-loop guidance is strictly more
constrained. Only if this moves do we spend on an in-loop arm.

### Pre-registered predictions

* **P1** Descent **will** move `surf_ratio` by more than FASPR/PyRosetta's
  +-0.010, because the placement channel is unsaturated. Stated as a
  prediction of success, so a null result counts against me.
* **P2** The gain will come with a **proportional rise in exposed hydrophobic
  SASA** — this project's own **aggregation proxy**. My expectation is that
  the surf_ratio gain and the aggregation cost are largely *the same quantity
  measured twice*, which is precisely the caveat the protocol requires be
  tested rather than assumed benign. If so, "recovered the deficit" and
  "raised aggregation risk" are not two findings but one.
* **P3** V1 and V3 hold **exactly** (zero Ca movement). V6 and V2 are the
  gates at risk.
* **P4** Identity changes will be near zero at the latent displacements
  needed, consistent with GATE 1y, so any `surf_ratio` gain here is
  attributable to placement and not to composition. This is the control that
  makes the result interpretable.

All comparisons are against the **matched control**: the same samples, same
seed, zero descent steps — never against B0.

---

## 3c. Where the projection's clash reduction actually came from

Agent 5 measured the operator I handed over and found it costs **-21.6% of
H-bonds**, against FASPR's -4.7%, with **92.7% of H-bonded pairs targeted and
15.1% broken**. My prediction that a rigid translation could not cause H-bond
loss was wrong. Recording the error precisely, because the diagnosis offered
to me was more generous than the truth:

It was not merely that I conflated intra-residue geometry (which the
offset+CA construction does preserve exactly) with inter-residue contacts
(which it does not). **It was a specification error visible in my own
objective.** The protocol defines a clash as a heavy-atom pair below
**2.2 A**. A hydrogen bond sits at **2.8-3.2 A**. My steric threshold was a
single `tau = 3.4 A` applied to every atom pair — so the term treated *every
hydrogen bond in the structure* as an overlap to be pushed apart. That was
knowable when I wrote the threshold, not only when someone measured it.

**The fix, and what it reveals.** Make the threshold element-aware: N/O-to-N/O
pairs get 2.6 A (below the H-bond range), carbon contacts keep 3.4 A.
Reproduced and measured on 6 high-noise samples
(`results/a4_proj_hbond.parquet`, `--part D`):

| variant | clash/res | ΔH-bonds | salt bridges | buried unsat |
|---|---|---|---|---|
| `tau_polar = 3.4` (as handed over) | 0.0182 -> 0.0039 (**-79%**) | **-17.3%** | 0.065 -> 0.068 | 0.072 -> 0.077 |
| `tau_polar = 2.6` (**corrected**) | 0.0182 -> 0.0130 (**-29%**) | **-8.5%** | 0.065 -> 0.065 | 0.072 -> 0.077 |
| `tau_polar = 2.2` | 0.0182 -> 0.0130 (-29%) | -7.9% | 0.065 -> 0.065 | 0.072 -> 0.076 |

My -17.3% reproduces Agent 5's -21.6% in direction and rough magnitude at
n=6. The important line is the second one: **the fix halves the H-bond damage
and in doing so removes three quarters of the clash benefit.** Most of the
operator's headline clash reduction was being *delivered by* breaking hydrogen
bonds. That reframes the result rather than repairing it, and the honest
headline for the operator is now -29% clashes at -8.5% H-bonds, not -83%
clashes at no cost.

**The residual -7.9% at a threshold below any hydrogen bond identifies the
real limit**, and it is structural, not a tuning problem: a rigid per-residue
translation cannot separate two residues' carbons without dragging their polar
atoms along with them, so it cannot fix one close contact without disturbing
every other inter-residue contact those two residues make. FASPR moves
side-chain torsions and has the degrees of freedom to do this; this operator
has three translational degrees of freedom per residue and does not. That is
why FASPR loses 4.7% and the corrected operator still loses 8.5%.

Combined with Agent 5's other two measurements — it cannot change an internal
bond angle (10.91 deg unchanged vs FASPR's 4.23), and on **real crystals** it
makes clashes **+382% worse** — the operator is **narrow**: it is safe only
where close contacts are genuine generative errors, and it is not a general
refiner. It still beats FASPR on clashes in generated structures (-87% vs
-75% in Agent 5's hands), so it is not useless. It should be described as a
cheap, narrow pre-filter for generated structures, never as refinement.

**Which of my conclusions rested on the bad inference?** Only the handover
note in section 4b, now struck. The identity-Jacobian result, the
`d(CA)/dz = 0` guarantee, the re-decode persistence finding and the
pre-registered placement predictions are all independent of it. But the
general lesson is applied below: for the placement arm, inter-residue contacts
are **measured**, never inferred from the Jacobian structure.

---

## 4. Novelty status (coordinator's instruction, recorded here)

Gradient guidance as specified in my original brief is **already published**:
GOLD (arXiv:2610.22992) is the same construction applied to RNA inverse
folding, MPGD-LDM (ICLR 2024) Algorithm 2 is the same update rule, ProtScape
publishes the decoder-Jacobian pullback for proteins with AMBER14, and
ProteinZen — La-Proteina's direct predecessor — already names "a clash loss on
decoder outputs" as future work. Per the project's abandonment rule, no
novelty is claimed for it, and it is retained here only as a **comparison
arm** against the projection.

---

## 4b. Handover of the projection operator to Agent 5

The coordinator has placed Ca projection beside Agent 5's repackers and asked
us to agree who runs the comparison against FASPR. **Proposal: Agent 5 runs
it**, because it owns the refinement arm, already has FASPR/SCWRL installed,
and a single owner keeps the comparison internally matched. We do not run it.

Entry point, stable and dependency-free apart from torch/numpy:

```python
from a4_projection import project_one      # scripts/ on sys.path
new_ca_ang, coords_ang_corrected, atom_mask = project_one(X, aa, "atom")
```

`X` is (L, 37, 3) in Angstrom, `aa` is (L,) OpenFold `restype_order`. Returns
the corrected structure; the sequence is **unchanged**, so a designability
comparison against the unprojected structure is matched by construction.
Frozen settings are the defaults (section 3). Cost 15 ms/protein, single
thread. Two cautions for whoever runs it:

* **CORRECTION — the clause struck here was wrong.** I originally wrote that
  because the operator translates whole residues rigidly and never changes a
  rotamer, it "cannot fix the H-bond and salt-bridge losses that the greedy
  chi1 repacker causes — and equally cannot cause them." The second half does
  not follow and is false. See section 3c: measured, the operator costs
  **-21.6% of H-bonds** (Agent 5) against FASPR's -4.7%. It is not a repacker,
  and it is also not harmless.
* Gate **V6** (the peptide-bond test this agent's near-miss produced) must be
  applied to the repackers too, not only to this operator.

## 5. Samples for Agent 2

Generated coordinates are cached in `results/a4_samples.npz` with keys
`{arm}_s{seed}_X` of shape (n, L, 37, 3) in Angstrom, `{arm}_s{seed}_aa` of
shape (n, L) (OpenFold `restype_order`), plus `{arm}_s{seed}_z`,
`{arm}_s{seed}_ca` (nm) and `{arm}_s{seed}_wall` (seconds for the whole cell).
Sample index is the leading axis. This agent does **not** run ESMFold.

---

*(Section 6 — final results on seeds 0/1/2 with the frozen configuration —
pending the coordinator's go/no-go.)*
