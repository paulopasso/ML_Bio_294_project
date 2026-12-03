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

Arms present, all L = 128:

| key prefix | seeds | n | what it is |
|---|---|---|---|
| `hinoise` | 0,1,2 | 8 | **the matched control** for everything below |
| `ph_proj` | 0,1,2 | 8 | post-hoc Ca projection, uncorrected threshold |
| `ph_proj_c` | 0,1,2 | 8 | post-hoc Ca projection, element-aware (**the one to use**) |
| `grad_rep` | 0 | 8 | gradient guidance, steric objective |
| `proj_ca`, `proj_at`, `proj_at_late` | 0 | 8 | in-loop projection; `proj_at` FAILS V3/V4/V6 and `proj_at_late` is a false positive — refold only if you want the confound documented |
| `place_control` | 0 | 8 | placement control (= `hinoise_s0` re-decoded, zero steps) |
| `place_place_a3e3` | 0 | 8 | **placement guidance at the usable step size** |
| `place_place_a1e2`, `place_place_a1e2_t8` | 0 | 8 | larger step; both FAIL V6 |

**The two comparisons worth Agent 2's compute**, in priority order:
1. `place_place_a3e3_s0` vs `place_control_s0` — does a +0.062 surf_ratio move
   bought with -29.7% H-bonds survive co-designability? Same backbone, same
   seed, identity unchanged, Rg bit-identical, so the comparison is as clean
   as it gets.
2. `ph_proj_c_s0/1/2` vs `hinoise_s0/1/2` — does a free -72% clash reduction
   change yield at all? Expect no change; worth confirming because it is free.

If the `place_*` keys are missing from the bank (the run that writes them was
queued behind the compute lock), regenerate them with

```
.venv/bin/python scripts/a4_placement.py --src hinoise --seed 0 --n 8
```

which takes ~70 s, needs no flow model, and is deterministic given
`hinoise_s0_z` — it reproduces the numbers in section 6.5 exactly.

---

## 6. Results

All comparisons are against the **matched control** `hinoise`
(`sc_scale_noise = 1.0`, same seeds, same n) — never against B0. Flags in the
raw script output assume higher-is-better and should be read off the numbers,
not the labels.

### 6.1 Three-seed arms (n = 24, seeds 0/1/2) — `results/a4_final.parquet`

| arm | s/sample | clash/res | CA-CA | C-N sd | Rg | RSA | surf_ratio (CI) | largest | P(≥6) | chi1 ent | H-bonds/res | exp hyd SASA | V1-V6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **hinoise** (control) | 42.3 | 0.029 | 3.826 ± 0.029 | 0.022 | 2.11 | 0.276 | 0.550 [0.486, 0.617] | 4.83 | 8/24 | 0.867 | 0.389 | 1518 | PASS |
| **ph_proj** (uncorrected) | **0.0** | 0.007 | 3.815 ± 0.020 | 0.004 | 2.14 | 0.286 | 0.546 [0.483, 0.612] | 5.13 | 9/24 | 0.867 | **0.316 (-18.8%)** | 1605 | PASS |
| **ph_proj_c** (corrected) | **0.0** | 0.008 | 3.812 ± 0.017 | 0.003 | 2.12 | 0.280 | 0.561 [0.504, 0.620] | 4.79 | 8/24 | 0.867 | 0.355 (-8.7%) | 1555 | PASS |

**The headline, and it is modest.** Post-hoc projection with the corrected
element-aware threshold gives **-72% clashes** (0.029 -> 0.008, CI excluding
the control), *improves* covalent geometry (C-N sd 0.022 -> 0.003, CA-CA sd
0.029 -> 0.017), and costs **no measurable runtime** (15 ms/protein against
42.3 s/sample of generation). It changes **nothing** on the diversity side:
surf_ratio 0.550 -> 0.561 with almost identical CIs, chi1 entropy 0.867 ->
0.867 **identical to three decimals**, P(largest>=6) 8/24 -> 8/24, Fisher
p = 1.0000. The aggregation proxies are also flat (exposed hydrophobic SASA
1518 -> 1555; largest patch area 396 -> 395), so it does not buy patches and
does not raise aggregation risk either.

**The element-aware correction is validated here, and it matters.** The
uncorrected operator loses **-18.8% of H-bonds with a CI excluding the
control** — independently reproducing Agent 5's -21.6%. The corrected operator
loses -8.7% with a CI that **includes** the control, i.e. no longer a
detectable loss, and on these samples it costs essentially nothing in clash
reduction (0.007 -> 0.008).

**A discrepancy I am flagging rather than smoothing over.** On the Section-5
cached samples (`--part D`, n=6) the same correction cost three quarters of
the clash benefit (-79% -> -29%); on my own `hinoise` samples (n=24) it costs
nothing (-76% -> -72%). The two sample populations differ in baseline clash
rate (0.018 vs 0.029), so the fraction of close contacts that are genuine
carbon overlaps rather than hydrogen bonds evidently differs between them. The
clash benefit of the corrected operator is therefore **sample-dependent** and
should not be quoted as a single number.

### 6.2 In-loop arms (seed 0, n = 8) — the pre-registered test

V5 fails by construction in all of these: they are single-run prediction
tests, as approved, not evaluated arms. `results/a4_tune.parquet`.

| arm | s/sample | clash/res | Rg | RSA | surf_ratio | largest | P(≥6) | H-bonds | cn_bad | gates |
|---|---|---|---|---|---|---|---|---|---|---|
| hinoise s0 (control) | 40.4 | 0.034 | 2.12 | 0.276 | 0.496 | 4.62 | 2/8 | 0.389 | — | — |
| `proj_ca` | 44.1 | **0.051** | 2.12 | 0.281 | 0.515 | 4.00 | 2/8 | 0.401 | 0.001 | V1-4,6 pass |
| `proj_at` | 64.8 | 0.017 | **2.90** | **0.617** | 1.022 | 13.88 | 8/8 | **0.032 (-92%)** | 0.087 | FAIL V6 (and V3/V4 under the OLD gates — see 6.7) |
| `proj_at_late` | 45.6 | 0.025 | 2.35 | 0.419 | 0.670 | **19.25** | 8/8 | **0.147 (-62%)** | 0.047 | V1-4,6 pass |
| `grad_rep` | 82.8 | **0.005** | 2.12 | 0.280 | 0.481 | 4.38 | 2/8 | 0.361 | 0.000 | V1-4,6 pass |

**My pre-registered prediction was right in its conclusion and WRONG in its
mechanism, and the real mechanism is worse.** I registered that the in-loop
projection arms would show a final clash count indistinguishable from the
control *because every correction is undone by the next decode*. What actually
happens:

* `proj_ca` makes clashes **worse** (0.034 -> 0.051), not equal.
* `proj_at` **inflates the protein**: Rg 2.12 -> 2.90, mean RSA 0.276 ->
  0.617, H-bonds -92%, salt bridges -89%. It fails V3, V4 and V6. This is not
  a protein.
* `proj_at_late` is the dangerous one (below).

The correct mechanism is not reversion but **unopposed repulsion**. The steric
projection is purely repulsive and there is nothing in the loop pushing back
with equal force; applied once, post hoc, that is harmless, but iterated
inside the trajectory it integrates into net expansion. The re-decode
experiment (section 3) correctly predicted that the correction would not
*persist as a clash fix* — what it did not predict is that the residue of each
push survives as outward drift. **In-loop projection does not fail by being
ignored; it fails by destabilising the trajectory.**

### 6.3 `proj_at_late` is a false positive, and the gates nearly missed it

Read naively, `proj_at_late` is a spectacular win: surf_ratio 0.670 vs 0.550,
largest patch **19.25** vs 4.83, P(largest>=6) **8/8 vs 8/24, Fisher
p = 0.0024, significant at the Bonferroni-corrected alpha = 0.0083**. It
passes V1, V2, V3, V4 and (marginally) V6.

It is an artifact. Mean RSA is 0.419 against the control's 0.276, Rg is 2.35
against 2.12, and **H-bonds are down 62%** with salt bridges down 44%. The
structure is partially unfolded, so the whole surface is exposed and
single-linkage clustering merges everything into one 19-residue "patch". A
largest patch of 19 is not a better protein than one of 5 — natural proteins
sit near 6.

This is precisely the decompaction confound Agent 5 quantified
(rho(Rg, largest patch) = +0.711 across 60 natural proteins). The important
point for the benchmark: **V1-V6 do not catch it.** Rg 2.35 and RSA 0.419 both
sit inside their bands, and cn_bad 0.047 is just under the 0.05 limit. What
catches it is **H-bond count**, which is not a gate. I would suggest to the
coordinator that any arm claiming a patch improvement must additionally report
H-bonds per residue against its matched control, because an arm can satisfy
every geometric gate by unfolding slightly.

### 6.4 Does the gradient buy anything over the closed-form correction? No.

This was the single question arm (c) was sized to answer.

| | clash/res | H-bonds | Rg | RSA | surf_ratio | s/sample |
|---|---|---|---|---|---|---|
| `grad_rep` (decoder backward) | 0.005 [0.001, 0.010] | 0.361 | 2.12 | 0.280 | 0.481 | **82.8** |
| `ph_proj_c` (closed form, post hoc) | 0.008 [0.005, 0.011] | 0.355 | 2.12 | 0.280 | 0.561 | **0.0** |

The clash CIs **overlap**. H-bonds, Rg, RSA and chi1 entropy are
indistinguishable. Neither moves surf_ratio. The gradient costs **1.96x the
generation time** (82.8 vs 42.3 s/sample) and the closed-form correction costs
**15 ms**. So the decoder backward pass buys **nothing measurable** here, at a
cost ratio of roughly 5000:1. Agent 1's prediction, drawn from Diffeomorphic
Optimization, Inference-Time Projection and ConfDiff, is **confirmed**.

Two properties of gradient guidance are nevertheless worth recording, because
they are real and they are the reason it is not simply worse:

* It is the only in-loop variant that does not decompact. Rg (2.12) and mean
  RSA (0.280) are **exactly** the control's, because `d(CA)/dz` is identically
  zero and it guides `local_latents` only. The prediction in section 3b that
  V1 and V3 hold by construction is confirmed. `proj_at`, which writes to
  `bb_ca`, is the arm that blew up.
* It achieves the lowest clash count of anything tested (-83%).

But it also **reduced** exposed hydrophobic SASA (1362 [1287, 1449] vs 1518,
CI excluding the control): the steric term pulls side chains inward slightly,
which is the opposite of what the project wants. Guidance fixed quality and
very slightly worsened the thing we are trying to recover.

### 6.5 Side-chain PLACEMENT — all four predictions resolve

`scripts/a4_placement.py`, seed 0, n = 8, latent descent on the `hinoise`
samples with no flow model. Matched control is **the same samples at zero
descent steps**. `results/a4_placement.parquet`.

| arm | latent disp | surf_ratio | P(exp\|hyd) | P(exp\|pol) | exp hyd SASA | largest | P(≥6) | clash | Rg | RSA | C-N sd | cn_bad | ident Δ | H-bonds | salt br | V1-4,6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| control | 0.000 | 0.496 | 0.096 | 0.271 | 1471 | 4.62 | 2/8 | 0.0342 | 2.1159 | 0.280 | 0.021 | 0.000 | 0.0 | 0.398 | 0.096 | PASS |
| **`place_a3e3`** | **0.050** | **0.558** | 0.112 | 0.284 | 1676 | 5.38 | 4/8 | **0.0039** | **2.1159** | 0.295 | 0.035 | 0.017 | **0.1** | **0.280 (-29.7%)** | 0.080 | **PASS** |
| `place_a1e2` | 0.165 | 0.649 | 0.151 | 0.309 | 2043 | 7.00 | 6/8 | 0.0186 | **2.1159** | 0.328 | 0.074 | 0.087 | 2.9 | 0.248 (-37.7%) | 0.057 | **FAIL 6** |
| `place_a1e2_t8` | 0.165 | 0.674 | 0.154 | 0.307 | 2076 | 7.38 | 7/8 | 0.0059 | **2.1159** | 0.328 | 0.075 | 0.085 | 2.4 | 0.248 (-37.7%) | 0.061 | **FAIL 6** |

**P1 — confirmed, and this vindicates the judgement that the saturation
argument does not extend to placement.** At a 5% latent displacement,
descent moves `surf_ratio` by **+0.062** (0.496 -> 0.558). FASPR manages
+0.002 and PyRosetta -0.010. That is a 30x larger move than the best existing
repacker, and it passes V1, V2, V3, V4 and V6. The placement channel is
reachable by gradients; the identity channel is not. The two heads behave
completely differently, as predicted from their architecture.

**P3 — confirmed exactly, and more strongly than I expected.** `Rg`,
`ca_mean` and `ca_sd` are **bit-identical across every placement arm**
(2.1159 / 3.8259 / 0.0336). `d(CA)/dz` is zero, so guiding `local_latents`
cannot move a Ca, full stop. V6 is indeed the gate that breaks: cn_sd
0.021 -> 0.035 at the usable step size and 0.074 at the larger one, where
cn_bad 0.087 **fails V6**. That sets the step-size ceiling.

**P4 — confirmed.** Identity changes 0.1 of 128 residues at the usable step
size. The `surf_ratio` gain is **pure placement**, with composition held
fixed — which is what makes it interpretable, and is the control that
distinguishes this from Agent 3's noise knob.

**This is the only intervention in the benchmark that moves the patch metric
without decompacting.** Compare directly with `proj_at_late` (section 6.3),
which reached largest patch 19.25 by inflating the protein (Rg 2.12 -> 2.35,
RSA 0.276 -> 0.419). Here Rg is *exactly* fixed and RSA moves 0.280 -> 0.295.
P(largest>=6) goes 2/8 -> 4/8 and largest patch 4.62 -> 5.38, which lands near
the natural value of ~6 rather than overshooting to 19. The patch gain is real
geometry.

**P2 — confirmed, and it is the first of two reasons this is not a win.**
Exposed hydrophobic SASA rises 1471 -> 1676, **+14%**, against a surf_ratio
rise of +12.5%. The gain and the aggregation-proxy cost are, as registered,
**largely the same quantity measured twice**. Recovering surface hydrophobics
*is* raising predicted aggregation propensity; the protocol was right to
demand this be tested rather than assumed benign.

**The second and decisive reason: H-bonds fall 29.7%.** This is the measurement
the coordinator asked me to make directly rather than infer, and it is the
largest inter-residue cost of anything tested here — bigger than the
uncorrected Ca projection's -18.8%, and **6x FASPR's -4.7%**. Salt bridges
also fall 17%. The mechanism is not mysterious: the objective buys exposure by
dragging hydrophobic side chains out of the core, and the core is where the
hydrogen-bond network is. There is no version of "move side chains to the
surface" that leaves the interior contacts intact.

### 6.6 Verdict on placement guidance

Placement guidance **does** reach the dominant ~60% of the deficit, and it is
the only method here that does so without the decompaction confound. That is a
real finding and it is more than "the identity head is saturated" — the
failure analysis is now complete in both components: guidance **structurally
cannot** reach identity (locally constant objective), and it **can** reach
placement but pays 30% of the hydrogen-bond network for a +0.062 surf_ratio
move.

Whether that trade is better or worse than the blunt noise knob's yield cost
(co-designability 86.7% -> 48.3%) **I cannot determine**, because it requires
refolding and this agent does not run ESMFold. My expectation, stated as such
and not as a result: a 29.7% H-bond loss will show up as a substantial
co-designability hit, so I do **not** expect placement guidance to beat the
noise knob on yield. The structures are in the bank for Agent 2 to settle it:
keys `place_place_a3e3_s0_X` / `_aa`, plus `place_a1e2` and `place_a1e2_t8`,
and `place_control_s0` as the matched control. **The comparison that matters
is `place_place_a3e3_s0` against `place_control_s0`** — same samples, same
seed, identical backbone.


### 6.7 Re-evaluated under the CURRENT gates — and the gates no longer catch my artifacts

The gate set changed after my arms were run (amendments 5a, 14a-c): V3 widened
to [1.90, 3.00], **V4 dropped**, V1' now excludes chain breaks, V2' excludes
SG-SG pairs. `scripts/a4_gates.py` re-evaluates every cached arm under the
current definitions rather than quoting my stale verdicts
(`results/a4_gates.parquet`):

| arm | n | CA-CA (V1') | clash (V2') | clash30 | Rg (V3) | C-N (V6) | % within 0.1 | verdict |
|---|---|---|---|---|---|---|---|---|
| hinoise | 24 | 3.826 ± 0.029 | 0.0293 | 0.866 | 2.109 | 1.327 ± 0.022 | 99.9% | **PASS** |
| ph_proj | 24 | 3.815 ± 0.020 | 0.0065 | 0.571 | 2.138 | 1.329 ± 0.004 | 99.9% | **PASS** |
| ph_proj_c | 24 | 3.812 ± 0.017 | 0.0081 | 0.755 | 2.121 | 1.329 ± 0.003 | 99.9% | **PASS** |
| grad_rep | 8 | 3.826 ± 0.034 | 0.0049 | 0.736 | 2.116 | 1.327 ± 0.021 | 100.0% | FAIL V5 only |
| proj_ca | 8 | 3.810 ± 0.000 | 0.0508 | 0.914 | 2.115 | 1.315 ± 0.022 | 99.9% | FAIL V5 only |
| `proj_at` | 8 | 3.811 ± 0.007 | 0.0166 | **0.159** | **2.895** | 1.320 ± 0.058 | 91.3% | FAIL V5, V6 |
| `proj_at_late` | 8 | 3.812 ± 0.022 | 0.0254 | **0.380** | 2.345 | 1.316 ± 0.044 | **95.3%** | **FAIL V5 only** |

**This is worse than what I reported in section 6.3, and the direction is
uncomfortable.** Under the *old* gates both decompaction artifacts were
caught: `proj_at` failed V3 (Rg 2.90 > 2.45) and V4 (RSA 0.617 > 0.45), and
`proj_at_late` was flagged by V4. Under the *current* gates, V3 admits Rg up
to 3.00 and V4 does not exist — so:

* `proj_at`, a protein with **H-bonds down 92%** and mean RSA 0.617, now fails
  only on a peptide-bond technicality (91.3% vs the 95% requirement) and on
  n < 24.
* **`proj_at_late` passes every gate it is eligible for** — V1', V2', V3 and
  V6 (at 95.3%, just over the line) — while being partially unfolded with
  **H-bonds down 62%**, and while reporting P(largest>=6) **8/8 vs 8/24,
  Fisher p = 0.0024, significant at the corrected alpha**. Run on three seeds
  it would enter the benchmark as the best diversity result in the study.

I want to be clear that V4's removal was **correct** on its own terms — it is
circular, as Agent 6 showed, since it moves when residues are relabelled with
geometry fixed. The problem is that nothing replaced the job it was
accidentally doing.

**A concrete, cheap replacement: put a FLOOR under `clash30`.** The protocol
already requires `clash30` (3.0 A near-contacts per residue) to be reported
beside V2', but only as a companion to a *ceiling*. Natural proteins are
densely packed — the protocol's own calibration is p99 0.801, max 0.938 — so
**too few** near-contacts means not packed, which is exactly what slight
unfolding looks like. Across everything I ran:

| | clash30 |
|---|---|
| `proj_ca` | 0.914 |
| hinoise (control) | 0.866 |
| `ph_proj_c` | 0.755 |
| `grad_rep` | 0.736 |
| `place_a3e3` | 0.703 |
| `place_a1e2` | 0.639 |
| `ph_proj` (uncorrected) | 0.571 |
| **`proj_at_late`** | **0.380** |
| **`proj_at`** | **0.159** |

A floor somewhere near 0.5 separates the two artifacts from every legitimate
arm with a wide margin, and it is free — `clash30` is already being computed.
I am proposing the *existence* of the floor rather than the exact number,
which should be calibrated on the crystal and AFDB reference populations that
Agents 5 and 6 hold, not on my seven arms.

As a secondary check, **H-bonds per residue against the matched control**
catches both artifacts even more sharply (-92% and -62% against noise-level
scatter elsewhere), and it is the measurement that first told me `proj_at_late`
was fake. It is not a geometric gate, which may be why it was missed.

One incidental confirmation from this table: the uncorrected `ph_proj` sits at
clash30 0.571 against the corrected `ph_proj_c`'s 0.755. The uncorrected
operator was thinning out genuine near-contacts — i.e. hydrogen bonds — and
`clash30` would have shown that before Agent 5 measured it.

---

## 7. Conclusions

**What should go into the benchmark from this agent:**

1. **`ph_proj_c` — post-hoc element-aware Ca projection.** -72% clashes, C-N
   sd 0.022 -> 0.003, CA-CA sd 0.029 -> 0.017, at **15 ms/protein** and with
   chi1 entropy identical to three decimals. It is free, it passes V1-V6 on
   24 proteins across three seeds, and it costs no diversity. It is **not**
   refinement and must not be described as such: it has three translational
   degrees of freedom per residue, cannot change a rotamer or a bond angle,
   loses 8.7% of H-bonds even when corrected, and makes real crystals **+382%
   worse** on clashes (Agent 5). It is a cheap, narrow pre-filter for
   generated structures. Agent 5 owns the FASPR comparison.

2. **`place_a3e3` — placement guidance, as a documented near-miss**, pending
   Agent 2's yield numbers. It is the only intervention in the whole benchmark
   that moves the patch metric without decompacting, and the only one that
   touches the dominant ~60% placement component. If the -29.7% H-bond cost
   translates into a smaller co-designability hit than the noise knob's
   86.7% -> 48.3%, it is a genuine practical result; my expectation is that it
   does not.

**What should not:**

3. **In-loop projection** (`proj_ca`, `proj_at`, `proj_at_late`) — fails, and
   `proj_at_late` fails in the specific way that would have looked like the
   best result in the study.

4. **Gradient guidance as a method of ours** — already published (GOLD,
   MPGD-LDM, ProtScape, and ProteinZen's own future-work note), and measured
   here to buy nothing over the closed-form correction at ~5000x the cost.
   Retained as a comparison arm only.

**Three things worth carrying to the protocol:**

* **Cost was not the problem.** 1.81-1.96x, not 10-100x. Three papers predict
  training-free guidance is impractically expensive; on this model that is
  false, because one decoder forward+backward is cheaper than one
  flow-network step. We abandoned the method for novelty and for mechanism.
* **V1-V6 do not catch slight unfolding.** `proj_at_late` passes them all and
  is a partially unfolded protein. H-bonds per residue against the matched
  control is the measurement that catches it.
* **Two channels, two verdicts.** Guidance **structurally cannot** reach
  residue identity — the objective is locally *constant*, not merely
  flat-gradient — and **can** reach side-chain placement, because the two come
  from a saturated 20-way classifier and an unsaturated coordinate regression
  head respectively. Any future attempt should target `struct_linear` and
  leave `logit_linear` alone.

**Errors I made, recorded so they are not repeated:** I set a single 3.4 A
steric threshold that treated every hydrogen bond as a clash, when the
protocol's own clash definition is 2.2 A; and I inferred from the decoder's
identity-Jacobian structure that a rigid translation could not break H-bonds,
when the Jacobian says only that *intra*-residue geometry is preserved. Both
were caught by measurement — Agent 5's, not mine.
