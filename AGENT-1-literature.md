# Agent 1 — literature, novelty verdict, and baselines for arm B4

Branch `latent-knob`. Written against `PROTOCOL-benchmark.md` section 0 (what is
established), section 4 (the arms) and section 6 (the abandonment rule).

Everything below was checked against primary sources. Where I could only read
an abstract page and not the body, I say so. Where a search engine summarised a
paper for me and I could not verify the mechanism myself, I say so rather than
dressing it up as a citation.

---

## 1. VERDICT, up front

**The proposed method is not novel. The exact recipe — differentiate a
data-space objective through a frozen decoder with respect to the latent, on
the predicted clean sample, at inference time — has been published
independently at least four times since February 2023, and by 2026 it is cited
in related-work sections as the expensive standard baseline that new papers are
written to avoid. The canonical citation we would be reduced to re-applying is
MPGD-LDM (He et al., ICLR 2024, Algorithm 2). The protein-domain version of
the same idea has shipped as a user-facing feature of RFdiffusion since 2023.**

Our proposal was: at each Euler step, take the predicted clean latent, decode
it with the frozen decoder, compute a differentiable physical objective on the
decoded all-atom structure, differentiate w.r.t. the latent, nudge the
trajectory. No retraining.

Each of those clauses is published, and several papers publish all of them
together:

1. **Evaluate the objective on the predicted clean sample** rather than on the
   noisy intermediate — reconstruction guidance (Ho et al., *Video Diffusion
   Models*, NeurIPS 2022, <https://arxiv.org/abs/2204.03458>, Eq. 8, which
   also already backpropagates through a *fixed differentiable operator*), and
   Diffusion Posterior Sampling (Chung et al., ICLR 2023,
   <https://arxiv.org/abs/2209.14687>). Our scheme is DPS with the decoder
   folded into the forward operator `A`. This is the standard target, not a
   choice we get credit for — and note that La-Proteina's own sampler already
   computes it: `product_space_flow_matcher` calls
   `nn_out_add_clean_sample_prediction` every step and stores `x_1`.
2. **Any off-the-shelf differentiable objective, training-free** — LGD (Song
   et al., ICML 2023, <https://proceedings.mlr.press/v202/song23k.html>)
   generalises DPS from a measurement operator to *any differentiable loss*;
   Universal Guidance (Bansal et al., CVPR-W 2023); FreeDoM (Yu et al., ICCV
   2023); TFG (Ye et al., NeurIPS 2024).
3. **Gradient w.r.t. the LATENT, backpropagated through the frozen decoder, on
   the DECODED predicted clean latent.** Four independent publications, in
   order:
   - **Universal Guidance** (Bansal et al., Feb 2023,
     <https://arxiv.org/abs/2302.07121>), §4.1 verbatim: *"To perform forward
     guidance on Stable Diffusion, we forward the predicted clean latent
     variable computed by Equation (3) through the image decoder of Stable
     Diffusion to obtain predicted clean images."* That is our sentence, three
     and a half years early, with arbitrary off-the-shelf objectives.
   - **FreeDoM** (Yu et al., ICCV 2023, <https://arxiv.org/abs/2303.09833>),
     §4.3 and Fig. 19: *"We first decode the clean latent code x₀|t into the
     image domain … Note that the computation of the Decoder and affine
     transformation is all differentiable, so the energy gradient to x_t is
     computable."*
   - **PSLD** (Rout et al., NeurIPS 2023, <https://arxiv.org/abs/2307.00619>) —
     the same update with provable recovery theory in a linear setting.
   - **MPGD-LDM** (He et al., ICLR 2024, <https://arxiv.org/abs/2311.16424>),
     Algorithm 2, which is line-for-line our update rule:
     `z₀|t ← z₀|t − c_t ∇_{z₀|t} L(D(z₀|t); y)` with `D` a frozen VQGAN
     decoder, applied every step to the Tweedie-predicted clean latent. MPGD
     also pre-empts the motivation we would most naturally reach for: it
     *proves* the decoder's Jacobian projects the guidance gradient onto the
     data manifold's tangent space, so "the frozen decoder keeps us on the
     manifold" is their theorem, not our insight.

   Worse than being published, it is published *as the thing to beat*:
   **ReSample** (Song et al., ICLR 2024, <https://arxiv.org/abs/2307.08123>)
   writes "Latent-DPS" — `z_t − ζ∇_{z_t}‖y − A(D(ẑ₀(z_t)))‖²` — explicitly as
   the naive baseline, and replaces the single gradient nudge with a full inner
   optimisation to convergence plus stochastic resampling. And **TFG** (Ye et
   al., NeurIPS 2024, <https://arxiv.org/abs/2409.15761>) claims by
   construction that DPS, LGD, FreeDoM, Universal Guidance and MPGD are all
   special cases of one four-hyperparameter family, running its own Stable
   Diffusion experiment on `D(z₀|t)` "a decoded image generated from the
   estimated clean latent variable". A reviewer who reaches for TFG will say we
   occupy a point in its published design space.
4. **The same thing for flow matching rather than diffusion** — OC-Flow
   (ICLR 2025), already demonstrated on all-atom peptide design.
   <https://arxiv.org/abs/2410.18070>
5. **Physical/steric energy as the guidance objective, differentiated on the
   predicted clean sample, in a biomolecular generator** — MLIPDiff scores each
   predicted clean ligand with four energy terms including an analytic steric
   clash term and uses their gradients to shift the reverse-process mean
   (<https://arxiv.org/abs/2610.33315>); ConfDiff applies force-field
   energy/force guidance to an SE(3) protein conformation model
   (<https://arxiv.org/abs/2403.14088>).
6. **In proteins, as a shipped feature.** RFdiffusion's README section "Using
   Auxiliary Potentials" states that at each step the model predicts the final
   structure, the potential is evaluated on that t=0 prediction, and its
   gradient "is combined with the original update vector" to bias the step;
   `potentials.guide_scale` and `potentials.guide_decay` (constant / linear /
   quadratic / cubic) are exposed as user options, and "whatever potential you
   write, it is differentiable."
   <https://github.com/RosettaCommons/RFdiffusion>
7. **In a protein model's own latent/embedding space, inference-time,
   training-free, reward evaluated on the denoised prediction** — EmbedOpt
   does RMS-normalised gradient ascent on a reward evaluated at the denoised
   prediction, in the conditioning-embedding space of an AlphaFold3
   reproduction (<https://arxiv.org/abs/2602.05285>); the ICML 2026
   inference-time-optimization paper optimises AF3 latents against an ensemble
   log-likelihood combined with a force-field prior and reports improvements in
   "diversity, physical energy, and agreement with data"
   (<https://arxiv.org/abs/2602.24007>).
8. **On La-Proteina's own architecture family, at test time** —
   Proteina-Complexa (ICLR 2026, <https://arxiv.org/abs/2603.27950>). I read
   the body: it **builds on La-Proteina's partially-latent flow-matching
   framework and reuses La-Proteina's autoencoder without modification**, then
   runs best-of-N, beam search, Feynman-Kac steering, MCTS and a
   generate-and-hallucinate hybrid at inference. Its rewards are `fipAE`
   (interface predicted aligned error) and **`fH-Bond`, an interface
   hydrogen-bond energy computed on re-folded structures following Rosetta via
   Tmol with HBPlus**, including a combined fipAE + fH-Bond beam search. So
   "physical/energetic reward, at test time, on La-Proteina's own autoencoder"
   is **taken**.
9. **Exposed hydrophobic SASA as a test-time objective in protein generation** —
   Uehara et al. use exactly "minimizes the average solvent-accessible surface
   area of hydrophobic residues (V, I, L, F, M, W)" as one of their test-time
   rewards, alongside globularity and pLDDT
   (<https://arxiv.org/abs/2502.14944>); Villegas-Morcillo et al. steer an
   antibody sequence/structure co-design diffusion model by a Kyte–Doolittle
   hydropathy objective at sampling time, training-free
   (<https://doi.org/10.1101/2023.11.22.568230>).

So the honest description of our proposal is: *MPGD-LDM with an RFdiffusion-style
hand-written physical potential, on La-Proteina.* A reviewer who knows either
paper will write exactly that sentence, and they will be right.

### By 2026 the technique is background knowledge, not a contribution

This is the most damaging evidence, because it shows the recipe is now a line
item in other people's related work:

- *Not All Prediction Targets Keep Training-Free Diffusion Guidance on the
  Manifold* (<https://arxiv.org/abs/2607.00647>), Appendix F, verbatim: *"**DPS
  in latent space.** For latent diffusion models (DiT, SiT), guidance with
  pixel-space objectives requires VAE decoding. The guidance gradient becomes
  `g_t = ρ∇_{z_t} log p(y | D(ẑ))` where `D` is the **frozen VAE decoder** and
  `ẑ` is the latent clean estimate."* It is listed as a known baseline
  configuration, with its three drawbacks (a decoder forward pass per step,
  stored decoder gradients, reconstruction artifacts) already catalogued.
- *Linear Probes Can Guide* (<https://arxiv.org/abs/2611.33037>), related work,
  verbatim: *"Training-free alternatives apply off-the-shelf predictors to the
  **decoded clean estimate** […] but **decode and backpropagate through the
  predictor and denoiser at every step**."* The entire paper exists to avoid
  doing what we proposed to do.

### The protein-side architectural precedent: PLAID

Worth knowing because it is the closest protein analogue of our *setting*, not
our method. PLAID — *All-Atom Protein Generation with Latent Diffusion*
(<https://doi.org/10.1101/2024.12.02.626353>, code
<https://github.com/amyxlu/plaid>) — is a latent diffusion model sampling in a
pretrained predictor's latent space, whose samples are decoded to all-atom
coordinates by **frozen** heads (the CHEAP decoder, then ESMFold's frozen
structure decoder). That is structurally the same situation as ours: a latent,
a frozen decoder, all-atom output. But PLAID controls generation with
**classifier-free** guidance on Gene Ontology and organism prompts, not with
gradients through the decoder.

So in proteins specifically, the remaining unoccupied square is "PLAID- or
La-Proteina-style latent-plus-frozen-decoder architecture + MPGD-LDM's
update". That is a square, not a contribution: both halves are published and
the join is mechanical. Note also PLAID's own stated limitation — its structure
decoder is deterministic — which is equally true of La-Proteina's decoder given
`(z, CA)`, and is the reason the latent is the only lever we have.

### The one narrow gap, and why it is not defensible

The precise combination *latent **flow matching** + frozen decoder* is not yet
a named generic method. OC-Flow (ICLR 2025), Feng et al. (ICML 2025,
<https://arxiv.org/abs/2502.02150>), Coupled Guidance
(<https://arxiv.org/abs/2610.40109>) and Pokle et al.
(<https://arxiv.org/abs/2310.04432>) all stay in data space — OC-Flow and Feng
et al. contain zero occurrences of "decoder" — and D-Flow (ICML 2024,
<https://arxiv.org/abs/2402.14017>) does latent flow matching through a decoder
but differentiates through the *whole* ODE with respect to the source noise
rather than nudging a one-step x̂₁.

**Do not build a paper on this gap.** Porting an x̂₀/x̂₁ gradient from diffusion
to flow matching is a schedule-coefficient change that Pokle et al. already
published in pixel space, and Coupled Guidance has already diagnosed the
subtleties of that transfer. Claiming the port as the contribution invites
exactly the review we would deserve.

### Three further attacks we are currently exposed to

- **CEP** (Lu et al., ICML 2023, <https://arxiv.org/abs/2304.12824>) derives
  the *exact* intermediate guidance for an arbitrary unnormalised energy and
  shows that the naive substitution "energy evaluated at x̂₀" is **wrong**. Our
  objective is exactly that naive substitution. This is the sharpest
  theoretical objection and we have no answer to it.
- **SAG** (<https://arxiv.org/abs/2312.12030>) argues the one-step clean
  estimate is inaccurate at high noise — which is precisely the regime we
  propose to work in, since the whole point of arm B3 is to repair *high*
  sampling noise. If we run B3 we owe an ablation on the estimate quality.
- **SVDD** (Li, Uehara et al., NeurIPS 2025,
  <https://arxiv.org/abs/2408.08252>) is derivative-free by design, built so
  that non-differentiable scientific rewards (docking, QED, SA) work. Together
  with FK steering (ICML 2025) it means a reviewer can ask why we did the
  differentiability engineering at all — and our objective did not need to be
  differentiable.

### What is genuinely unclaimed

Three things survive, and **none of them is the method**:

- **The direction of the objective.** Every protein paper I found that touches
  exposed hydrophobicity *minimises* it — for solubility, developability,
  aggregation (Uehara et al.; Villegas-Morcillo et al.; the soluble-analogue
  design line; ProteinMPNN's `--use_soluble_model` weights). I found nobody
  deliberately *raising* exposed hydrophobicity to restore a natural
  statistic. That is a genuinely unoccupied direction, and the de novo
  SARS-CoV-2 binder paper gives it a motivation in the literature's own words:
  surface hydrophobicity is "a limited design resource that must be carefully
  distributed rather than simply minimized or maximized"
  (<https://pmc.ncbi.nlm.nih.gov/articles/PMC13753715/>).
- **The framing**: guidance as a *distributional-realism / mode-coverage* fix
  rather than a designability or constraint-satisfaction fix. Every guidance
  paper above optimises a target property or satisfies a measurement; none
  tries to put back a distributional feature the model dropped.
- **A measurement gap I can point at precisely, twice over.**
  Inference-Time Compute Scaling for Flow Matching runs unconditional protein
  generation with FoldFlow2 and **does not measure diversity or novelty for
  proteins at all** — diversity is quantified only for ImageNet
  (<https://arxiv.org/abs/2510.17786>, §5.2 and App. B.3). And
  Proteina-Complexa, the one paper working on La-Proteina's own autoencoder,
  does not address unconditional generation and does not analyse mode
  coverage. So "what inference-time intervention does to the *diversity* of an
  all-atom latent protein generator" is genuinely unmeasured, and that is the
  hole our benchmark fits.

The first and third are **findings**, not methods. That is what we have.

### Published results that predict our method fails

This is the part that should change what we do next.

- **A geometric verifier does not buy designability.** The same flow-matching
  inference-time-scaling paper repeats its protein experiments with a verifier
  built from "fast and easily computable geometric properties (Ca distance,
  number of clashes, etc.)" and reports, verbatim: *"optimizing for the
  geometric verifier function does not optimize protein designability"*, with
  the results appearing "uncorrelated" (App. B.3). Our steric-repulsion term is
  that verifier. The published expectation is that it will not repair the
  quality loss that high noise causes — which is the entire purpose we assigned
  it in arm B3.
- **Plug-in reward guidance hacks the reward instead of moving the
  distribution.** Dandapanthula & Boffi show in closed form that reward hacking
  in reward-guided diffusion/flow arises from the finite-particle plug-in
  estimation of the Doob h-function itself, and that it has two failure modes:
  over-optimisation of the reward *within* each mode, and an inability to
  *select* high-reward modes. <https://arxiv.org/abs/2606.02884> Our objective
  is a within-mode quantity and our target (exposed hydrophobic patches) is a
  mode-selection problem. The predicted outcome is: the objective improves, the
  distribution does not move, patches stay absent. They propose a closed-form
  reward damping schedule, and they say best-of-n is what compensates for the
  mode-selection failure — i.e. the baseline, not our method, is the thing that
  addresses our actual problem.
- Relatedly, the ICML 2026 AF3 latent-optimisation paper explicitly warns that
  "perturbing AlphaFold3 embeddings can artificially inflate model confidence."
  Latent nudging inflates the metrics computed downstream of the latent. Any
  arm-B3 result must be checked against a metric that does not pass through the
  guided latent.

### Recommendation

**Do not publish this as a method.** Under the protocol's own abandonment rule
(§6) the method arm is already in trouble before it is run: the algorithm is
MPGD-LDM, the protein version is an RFdiffusion feature, and two papers predict
the specific failure mode.

Publish instead what we actually have and what nobody else has measured:
*all-atom latent protein generators systematically fail to produce
solvent-exposed hydrophobic surface, those configurations are enriched at
functional sites, and here is a controlled benchmark of which inference-time
interventions recover them and at what cost to designability.* Arm B3 becomes
one arm among published baselines, and a rigorous negative result for it is a
contribution, not a loss. The diversity-measurement gap in
<https://arxiv.org/abs/2510.17786> is the hole our benchmark fits into.

---

## 2. Closest competitors

Full machine-readable version: `results/a1_competitors.csv`. The columns that
matter are *does it evaluate the objective on the predicted clean sample*,
*does it differentiate through a decoder into a latent*, and *is it
training-free*. Our claim needs all three to be unoccupied. They are not.

#### 2a. The generic-method cluster — all three columns occupied

| # | method | venue | the three columns | what it already achieves that we claimed |
|---|---|---|---|---|
| 1a | **MPGD-LDM** — He et al., *Manifold Preserving Guided Diffusion* <https://arxiv.org/abs/2311.16424> | ICLR 2024 | **yes / yes / yes** | **Our algorithm, exactly.** Alg. 2: loss on `D(z₀|t)`, gradient w.r.t. the latent through a frozen VQGAN decoder, plus the theorem that the decoder's Jacobian projects the gradient onto the data manifold's tangent space, plus a 3.8x speed-up. **This is the citation we would be reduced to re-applying.** |
| 1b | **Universal Guidance** — Bansal et al. <https://arxiv.org/abs/2302.07121> | CVPR-W 2023 | **yes / yes / yes** | Earliest statement of the recipe (Feb 2023): decode the predicted clean latent, apply any off-the-shelf objective, differentiate back. Establishes "arbitrary differentiable objective, no retraining" as not ours. |
| 1c | **FreeDoM** — Yu et al. <https://arxiv.org/abs/2303.09833> | ICCV 2023 | **yes / yes / yes** | Training-free *energy* guidance of a latent diffusion model via the decoded clean latent, with the explicit observation that the decoder is differentiable so the energy gradient is computable. Occupies the word "energy" in our pitch. |
| 1d | **PSLD** — Rout et al. <https://arxiv.org/abs/2307.00619> | NeurIPS 2023 | **yes / yes / yes** | The same latent update with provable recovery theory, plus a "gluing" term that re-encodes to keep the latent consistent. If we wanted theory for our scheme, it exists and is not ours. |
| 1e | **Latent-DPS / ReSample** — Song et al. <https://arxiv.org/abs/2307.08123> | ICLR 2024 | **yes / yes / yes** | Writes our update down as *the naive baseline*, then beats it by solving `argmin_z ½‖y − A(D(z))‖²` to convergence every ~10 steps with stochastic resampling, for nonlinear operators. **Our method is the baseline this paper was written to beat.** |
| 1f | **TFG** — Ye et al. <https://arxiv.org/abs/2409.15761> | NeurIPS 2024 | **yes / yes / yes** | Claims DPS, LGD, FreeDoM, Universal Guidance and MPGD are special cases of one four-hyperparameter family, with a search recipe, over 7 models / 16 tasks / 40 targets. **The most dangerous citation: it asserts subsumption by construction.** |
| 1g | **D-Flow** — Ben-Hamu et al. <https://arxiv.org/abs/2402.14017> | ICML 2024 | partial / **yes** / no | Latent *flow matching* through a decoder, but differentiating the loss through the entire ODE solve w.r.t. the source noise. The expensive-but-correct version; ours is its cheap one-step approximation. |
| 1h | **CEP** — Lu et al. <https://arxiv.org/abs/2304.12824> | ICML 2023 | theory | Derives the exact intermediate guidance for an arbitrary unnormalised energy and **proves the naive "energy at x̂₀" substitution is wrong**. The sharpest theoretical objection to our objective, and we have no answer. |
| 1i | **SVDD** — Li, Uehara et al. <https://arxiv.org/abs/2408.08252> | NeurIPS 2025 | derivative-free | Per-step candidate sampling with a soft look-ahead value, built specifically so non-differentiable scientific rewards work. Removes the need for the differentiability engineering our method is built on. |

#### 2b. The protein-domain cluster

| # | method | venue | the three columns | what it already achieves that we claimed |
|---|---|---|---|---|
| 2 | **RFdiffusion auxiliary potentials** — Watson et al. <https://www.nature.com/articles/s41586-023-06415-8>, README <https://github.com/RosettaCommons/RFdiffusion> | Nature 2023 | clean-sample **yes** (t=0 prediction), decoder-gradient n/a (not latent), training-free **yes** | Hand-written differentiable potentials, gradient-biased updates on the predicted clean structure, with `guide_scale`/`guide_decay` schedules, shipped as a documented user feature. Subsumes "training-free physical guidance of a protein generator" as prior practice, not prior art to extend. |
| 3 | **Proteina-Complexa** — *Scaling Atomistic Protein Binder Design with Generative Pretraining and Test-Time Compute* <https://arxiv.org/abs/2603.27950> | ICLR 2026 | clean-sample **yes**, decoder-gradient **no** (all methods are gradient-free search/resampling), training-free at inference | **Reuses La-Proteina's autoencoder unmodified** and runs best-of-N, beam search, FK steering, MCTS and generate-and-hallucinate against `fipAE` and a Rosetta-derived interface **hydrogen-bond energy** `fH-Bond` on re-folded structures. Occupies "inference-time intervention with a physical reward on a partially-latent all-atom protein flow model". **Verified to leave open:** no gradient into the latent, no unconditional generation, no formal mode-coverage analysis, and "reduced noise injection" used without any tuning sweep. |
| 4 | **EmbedOpt** — Li, Han, Cossio, Wu <https://arxiv.org/abs/2602.05285> | arXiv Feb 2026 | clean-sample **yes** (`x̂₀`), decoder-gradient **through the denoiser**, training-free **yes** | Inference-time gradient ascent on a reward evaluated at the denoised prediction, in a protein model's embedding space, no parameter changes. Subsumes "guide a protein generator by differentiating a reward w.r.t. an internal continuous representation". |
| 5 | **IT-optimization** — Maddipatla et al. <https://arxiv.org/abs/2602.24007> | ICML 2026 | clean-sample **yes**, latent optimisation, training-free (implied) | Optimises AF3 latents against ensemble log-likelihood **combined with a force-field prior**; reports beating state-of-the-art guidance on "diversity, physical energy, and agreement with data". This is the closest in *spirit*: latent optimisation + physics + diversity. |
| 6 | **MLIPDiff** <https://arxiv.org/abs/2610.33315> | arXiv 2026 | clean-sample **yes**, data-space gradient, training-free **yes** | Four energy terms on the predicted clean sample — MLIP interaction and strain, plus **analytic steric clash** and pocket anchoring — gradients shift the reverse mean. Subsumes our steric-repulsion + attractive-interaction objective, for ligands. |
| 7 | **OC-Flow** <https://arxiv.org/abs/2410.18070> | ICLR 2025 | clean-sample **yes**, data-space, training-free **yes** | Training-free guided **flow matching** with optimal-control theory, evaluated on all-atom peptide design. Closes the "but ours is flow matching, not diffusion" gap. |
| 8 | **ConfDiff** <https://arxiv.org/abs/2403.14088> | ICML 2024 | clean-sample **yes**, data-space, partly training-free | Force-field energy/force guidance of an SE(3) protein structure generator at sampling time. Subsumes "physical guidance of a protein structure generative model". |
| 9 | **FK steering (proteins)** — Hartman, Wallin, Malmström, Olsson <https://arxiv.org/abs/2511.09216> | arXiv v2 Apr 2026 | clean-sample **yes**, gradient-free, training-free **yes** | Particle resampling of RFdiffusion trajectories against guiding potentials built from ProteinMPNN **and structural relaxation**, reporting 89.5% binder designability. The gradient-free twin of our method and therefore our mandatory ablation. |
| 10 | **FK steering (general)** — Singhal et al. <https://arxiv.org/abs/2501.06848>, <https://proceedings.mlr.press/v267/singhal25b.html> | **ICML 2025** | clean-sample **yes**, gradient-free, training-free **yes** | The framework: interacting particles resampled against any reward, no gradients, no fine-tuning. Note its own framing that fine-tuning is "prone to mode collapse". |
| 11 | **Uehara et al.**, reward-guided iterative refinement <https://arxiv.org/abs/2502.14944> | arXiv 2025 | clean-sample **yes** (via ESMFold), derivative-free, training-free **yes** | Uses "the average solvent-accessible surface area of hydrophobic residues (V, I, L, F, M, W)" as a test-time reward, with globularity and pLDDT. **Our objective already exists in the literature** — pointed the other way. Base model is EvoDiff (sequences), baselines SVDD/SMC/GA. |
| 12 | **Villegas-Morcillo et al.** <https://doi.org/10.1101/2023.11.22.568230> | NeurIPS 2023 MLSB | clean-sample **no**, gradient-free, training-free **yes** | Sampling-time steering of DiffAb by Kyte–Doolittle hydropathy and predicted ΔΔG, via a property-aware prior and per-timestep sampling-by-property. Precedent for "steer a protein generator's surface chemistry at sampling time". |
| 13 | **Temporal Score Rescaling** <https://arxiv.org/abs/2510.01184> | arXiv 2025 | n/a (sampler-level), training-free **yes** | Time-dependent score rescaling giving a sharper-or-broader distribution than training, "does not require any finetuning", "any off-the-shelf model", **protein design among its five tasks**. The principled version of our `sc_scale_noise` knob — it makes arm B1 a weak baseline unless B1 uses this. |
| 14 | **Ma et al.**, inference-time scaling via noise search <https://arxiv.org/abs/2501.09732> | CVPR 2025 | n/a, training-free **yes** | Establishes the verifier × search-algorithm design space over initial noises. The canonical citation for our best-of-N baseline. |
| 15 | **Inference-Time Compute Scaling for Flow Matching** — Stecklov et al. <https://arxiv.org/abs/2510.17786> | arXiv 2025 | n/a, training-free **yes** | Noise search preserving the linear interpolant; FoldFlow2 unconditional protein generation; beats random best-of-N. **Also publishes the negative result that a CA-distance/clash geometric verifier does not optimise designability**, and does not measure protein diversity. |
| 16 | **SHAPES** — Lu, Liu, Chen, Kim, Huang <https://doi.org/10.1101/2025.01.09.632260> | bioRxiv 2025 / Cell Systems | n/a (evaluation) | Fréchet Protein Distance coverage across generators and sampling settings; documents that coverage rises and designability falls with temperature/noise. Kills any novelty in "raising noise increases diversity" and supplies the field-standard coverage metric. |
| 17 | **Calibrating Generative Models to Distributional Constraints** <https://arxiv.org/abs/2510.10020> | arXiv 2025 | requires **fine-tuning** | Same *problem statement* as ours — make a generator's sampling statistics match target values — solved by constrained fine-tuning (relax loss, reward loss) across hundreds of constraints, protein design included. Not a runnable baseline here, but it occupies the problem framing. |
| 18 | **ProtComposer** — Stark, Jing, Geffner, Yim, Jaakkola, Vahdat, Kreis <https://arxiv.org/abs/2503.05025> | **ICLR 2025 oral** | conditioning, needs training | Conditions on 3D ellipsoid layouts and reports (verified abstract quote) "expanded Pareto frontiers between designability, novelty, and diversity". A search snippet attributed the stronger claim that this frontier "far surpasses that of adjusting inference-time parameters" to the body; **I did not verify that sentence** — read the paper before using it. |
| 19 | **Are we really tilting?** — Dandapanthula & Boffi <https://arxiv.org/abs/2606.02884> | arXiv Jun 2026 | theory | Reward hacking in guided diffusion/flow comes from the plug-in h-function estimate itself: within-mode over-optimisation plus inability to select modes. Proposes closed-form reward damping; notes best-of-n compensates for the mode-selection failure. Predicts our failure mode. |
| 20 | **Gauss-Seidel projection / ProteinGS** <https://arxiv.org/abs/2510.08946> | arXiv 2025/26 | data-space, **not** training-free | Differentiable projection of provisional all-atom diffusion coordinates onto the nearest physically valid configuration, enforced at training *and* inference. A stronger way to get steric validity than a soft penalty. |

Items I list but did not verify mechanistically from the body of the paper (I
read abstract pages or secondary summaries only): #2's exact gradient target
beyond what the README states, #18's body claim about inference-time
parameters, #20. #3's internals **are** verified — read from the arXiv HTML.
Agent-level caution: do not quote numbers from the unverified ones without
reading the body.

Two further leads worth a read but not load-bearing here: Amalga
(<https://doi.org/10.1101/2023.11.07.565939>, inference-time folding and
inverse-folding guidance of backbone diffusion), and Chroma's programmable
conditioner framework (Ingraham et al., Nature 2023), which is the other
pre-2024 precedent for arbitrary differentiable constraints at sampling time.

### One more thing a reviewer will find in our own repo

`vendor/la-proteina/proteinfoundation/generate.py` and
`flow_matching/product_space_flow_matcher.py` already implement
**classifier-free guidance and autoguidance** (`guidance_w`, `ag_ratio`,
`ag_ckpt_path`), and the validation configs already sweep `sc_scale_noise`
across 0.0 / 0.35 (`configs/generation/validation_local_latents.yaml`) and use
0.15 / 0.05 for long proteins (`configs/inference_ucond_notri_long.yaml`). So
"La-Proteina has no guidance" is false, and "nobody tuned the noise scale" is
false. Arm B1 must be described as reproducing the authors' own practice.

---

## 3. Recommended baselines for arm B4

Cost unit, from `NOTES-local.md:948`: 8 samples at L=100 with a per-step hook
took **10.4 min**, i.e. ~78 s/sample; L=200 was cut at ~30 min. Call L=128
**~2 min/sample**, so one 24-sample arm is **~50 min of locked model time**.
Every estimate below is in those units and assumes the protocol's two lock
slots.

Environment facts I verified, some of which correct the brief:

- `transformers 5.25.1` **is** installed (the brief said it was not), with
  `accelerate`, `tokenizers`, `huggingface_hub`, `lightning`, `mdtraj`,
  `biopython`, `tmtools`, `scikit-learn`. `fair-esm` is **not** — but it is not
  needed: I checked that `transformers.EsmForProteinFolding` exists in this
  venv, so the scTM verifier route is `facebook/esmfold_v1` through
  `transformers`, with no `fair-esm` install and no CUDA. Agent 2 owns the
  pipeline; this is recorded only so the verifier recommendation in B4-2 is not
  resting on an assumption.
- ProteinMPNN is fully vendored at `vendor/proteinmpnn/repo` with **three**
  weight sets: `vanilla_model_weights`, `soluble_model_weights`,
  `ca_model_weights`. Its CLI exposes `--score_only`, `--save_score`,
  `--sampling_temp`, `--backbone_noise`, `--bias_AA_jsonl`, `--ca_only`,
  `--use_soluble_model`.
- **FASPR is already built** at `vendor/faspr_dl/FASPR-master/FASPR` —
  verified `Mach-O 64-bit executable arm64`, with `dun2010bbdep.bin` present.
  (Agent 5's arm; noted so nobody rebuilds it.)
- `results/knob_samples.npz` holds 80 samples at L = 64/100/150/200/300 — **no
  L=128**, so no best-of-N arm can be assembled from the cache for free.
- Checkpoints on disk: `AE1_ucond_512.ckpt` (3.8 G) and
  `LD1_ucond_notri_512.ckpt` (2.7 G) only. **No conditional model and no
  autoguidance "bad" checkpoint**, so CFG and autoguidance are not runnable.
- 60 GiB free disk. (Per the standing note about disk pressure on this machine,
  check before any multi-GB download; ESMFold's `facebook/esmfold_v1` is
  ~2.6 GB and fits, but it is Agent 2's call.)

### B4-1 (top priority) — ProteinMPNN fixed-backbone redesign, with its own knobs

**Why it is the baseline most likely to beat us.** Our own established split
(PROTOCOL §0) says ~43% of the surface-hydrophobic deficit is identity
assignment. MPNN redesign fixes that term outright, for free, and
`--bias_AA_jsonl` is a one-line JSON that dials surface hydrophobicity
directly. The literature already treats AA-biasing MPNN as a legitimate
intervention on surface chemistry — the soluble-analogue line biased *toward*
hydrophilic residues and retrained on soluble proteins only
(<https://www.nature.com/articles/s41586-024-07601-y>). Biasing the other way
is the mirror image and costs nothing. If this baseline recovers
P(largest ≥ 6) at no designability cost, arm B3 is dead on arrival.

Four sub-arms, all cheap:

| sub-arm | command sketch | purpose |
|---|---|---|
| a | `--sampling_temp 0.1 0.3` vanilla | the field-standard redesign |
| b | `--bias_AA_jsonl` with +Δ on A/V/I/L/M/F/W/Y | the direct attack on our metric |
| c | `--use_soluble_model` | the *opposite*-direction control; should push patches down |
| d | `--ca_only` with `ca_model_weights` | matched to La-Proteina's own explicit CA output |

**Cost:** minutes on CPU, no lock. Already 90% implemented —
`scripts/exp_fixed_backbone.py` writes backbone-only PDBs and shells out to
`protein_mpnn_run.py` at a temperature list, with gate G2 on sequence recovery.
Needs a new `scripts/a1_*.py` copy pointed at the frozen L=128 benchmark set.

**Two caveats the coordinator must rule on before this is run.** (i) MPNN
returns a *sequence*, not an all-atom structure, so to be comparable on
side-chain metrics it must be chained through FASPR — making this arm
"MPNN + FASPR" and overlapping Agent 5's B2. Agree the chaining once. (ii) It
changes the residue identity, so the protocol's *primary* designability metric
("ESMFold of **the model's own sequence**", §5) no longer applies; this arm can
only be scored on the *secondary* self-consistency metric. That asymmetry must
be stated in the results table or the comparison is unfair in our favour.

Published caveat to report: side-chain packers "work well on experimental
backbones but fail to generalize in repacking AlphaFold-generated structures"
(*To pack or not to pack*, <https://doi.org/10.1101/2025.02.22.639681>;
benchmark code at <https://github.com/Bhattacharya-Lab/PackBench>). Expect
FASPR to underperform on LD1 backbones, and say so rather than discovering it.

### B4-2 — Best-of-N / verifier-based noise search

**Why.** Proteina-Complexa reports that on easy targets *plain best-of-N
already outperforms all baselines*, and Stecklov et al. call random search
best-of-N a "competitive baseline" that their method only narrowly beats. The
theory paper (#19) says best-of-n is specifically what compensates for the
mode-selection failure that our gradient guidance cannot fix. This is the
baseline a reviewer will reach for first.

**It must be compute-matched.** Measure arm B3's wall-clock overhead factor
first (decode + backward per step), then set N to that factor. Reporting
best-of-N at N=1 against guidance at 4x cost is the standard way to fake a
win and we should not do it.

**Verifier choice is the whole experiment.**

- *scTM via ESMFold* — gold standard, Agent 2's pipeline. ~1–3 min/sequence on
  CPU at L=128; N=8 x 24 = 192 refolds ≈ 3–10 h. Heavy but the only verifier
  with published support.
- *ProteinMPNN `--score_only`* on the model's own sequence and its own
  backbone — seconds per protein, no lock, no download. Legitimate and cheap,
  but I found **no published evidence** that MPNN log-likelihood tracks
  designability; label it exploratory.
- *Geometric verifier* (CA-CA distance, clash count) — include it **because**
  of the published negative: "optimizing for the geometric verifier function
  does not optimize protein designability" (<https://arxiv.org/abs/2510.17786>
  App. B.3). It is the cheapest possible arm and it pre-registers the expected
  failure of our steric term.
- **Never** use `P(largest ≥ 6)` or `surf_ratio` as the verifier. Selecting on
  the outcome metric is circular, and it is the identical error already
  retracted in `EXPLORATORY-rarity-retraction.md` — a statistic induced by its
  own definition.

**Cost:** N=4 → ~3x sampling ≈ 2.5 h/arm plus verifier; N=8 → ~7x ≈ 6 h/arm
plus verifier. Both fit a serialised overnight slot; neither fits a casual
afternoon.

### B4-3 — Feynman-Kac / SMC particle steering on the *identical* objective

**Why this is the single most important baseline for our methodological claim.**
It is our method with the gradient removed. If K-particle resampling against
the same physical objective matches gradient guidance, our contribution is
zero and we have a clean, publishable negative. Precedent: Singhal et al.
(general, <https://arxiv.org/abs/2501.06848>), Hartman et al. on RFdiffusion
with ProteinMPNN-and-relaxation potentials
(<https://arxiv.org/abs/2511.09216>), and FK steering is one of
Proteina-Complexa's four strategies.

**It is implementable in the existing hook, and cheaper per step than B3.**
`FlowSampler.sample(nres, nsamples, seed, hook)` fires `hook(step, x)` after
every Euler step with live `local_latents` / `bb_ca` which "may mutate in place
or return a replacement" (PROTOCOL §7). Run the particle ensemble as the
`nsamples` batch dimension and implement resampling as copying particle *i*'s
latent and CA state over particle *j*'s inside the hook. No autograd through
the decoder is needed, so each decode is forward-only.

**Cost control:** K=4 particles, decode-and-resample every 20 steps (20 resample
events over 400 steps) → ~4x sampling plus 80 forward decodes per sample, call
it ~3–4 h/arm. Do **not** decode every step; PROTOCOL §7 already warns that a
mid-trajectory `x_t` is not a sample, so resample on predicted-clean decodes
only.

**Cheaper cousin if FK bookkeeping proves awkward:** SVDD
(<https://arxiv.org/abs/2408.08252>) selects among M per-step candidates by a
soft look-ahead value instead of maintaining particle weights, and was built
precisely so that non-differentiable scientific rewards work. Same message for
us: the objective never needed to be differentiable. One of FK or SVDD is
mandatory; both is better.

### B4-4 — Temporal Score Rescaling as the principled tuned-temperature arm

**Why.** TSR is training-free, works on any off-the-shelf model, includes
protein design among its five tasks, and gives a *scheduled* sharper/broader
knob rather than a single scalar
(<https://arxiv.org/abs/2510.01184>). SHAPES and the Genie "generative
modeling trilemma" framing (<https://proceedings.mlr.press/v202/lin23a/lin23a.pdf>)
have already established the crude noise-diversity trade-off, so a flat
`sc_scale_noise` is the weak form of this baseline. If arm B1 is a flat scalar
and TSR beats it, our "tuned noise baseline" was never tuned.

**Implementation caveat, and it is real.** TSR rescales the score *inside* the
step; our hook fires *after* the step. A faithful implementation needs to wrap
`ProductSpaceFlowMatcher.nn_out_add_simulation_tensor` (or the per-modality
equivalent) rather than use the hook. Per PROTOCOL §2 that must be a monkeypatch
inside an agent's own `scripts/aN_*.py`, not an edit to `laprot/` or `vendor/`.
Moderate effort — half a day — and no sampling overhead once working
(~50 min/arm).

**Cheap cousin worth one hour of anyone's time:** our own measurement says
patch emergence is abrupt between t ≈ 0.65 and 0.80 (PROTOCOL §0). A baseline
that raises noise **only inside that window** is a two-line change to B1 and
costs nothing extra. If it recovers patches, arm B3 is unnecessary and we have
saved ourselves the whole method. I would run this before B3.

### B4-5 — low priority / explicitly not runnable

| candidate | verdict | reason |
|---|---|---|
| Classifier-free guidance, autoguidance | **not runnable** | implemented in `generate.py` (`guidance_w`, `ag_ratio`, `ag_ckpt_path`) but we hold only the unconditional AE1/LD1 pair — no conditional model, no "bad" AG checkpoint. Say this in the paper; it is a limitation, not an omission. |
| Calibration fine-tuning <https://arxiv.org/abs/2510.10020> | **not runnable** | requires fine-tuning a 2.7 GB flow model; no CUDA, 36 GiB RAM. Cite as related work occupying our problem statement. |
| ProtComposer, SPID distillation | **not runnable** | different models, require training. Cite only. |
| Rosetta FastRelax / PyRosetta | **not runnable** | no binary, no licence, no arm64 wheel in `.venv`. Agent 5 should confirm rather than assume. |
| DiffPack / AttnPacker / FlowPacker | **high risk, low priority** | weights are small but they need `torch_scatter` / `torch_geometric`, which are absent — `vendor/shims/torch_scatter.py` is a stub, not the real package, and building these on arm64 without CUDA is a known time sink. FASPR covers the same ground at 0.1 s/structure. |
| Our greedy chi1 repacker `scripts/baseline_repack.py` | **reference only** | already known to destroy 42% of H-bonds and 37% of salt bridges (PROTOCOL §4). Keep it in the table as the weak floor, never as "the baseline". |

### Ranked summary

1. **B4-1 ProteinMPNN redesign + AA bias** — minutes, no lock, already
   half-implemented, and the most likely to Pareto-dominate arm B3.
2. **B4-2 compute-matched best-of-N** — 2.5–6 h/arm, needs a verifier decision;
   the baseline a reviewer demands, and the one the theory says should win.
3. **B4-3 FK/SMC steering on the identical objective** — 3–4 h/arm, implementable
   in the existing hook; the only baseline that isolates what the *gradient*
   buys. Without it arm B3 has no claim at all.
4. **B4-4 Temporal Score Rescaling** (plus the free t ∈ [0.65, 0.80] windowed-noise
   variant) — makes "tuned noise" an honest baseline.
5. Everything in B4-5 — cite, do not run.

---

## 4. Metrics the literature will expect, that we do not currently have

Flagged for the coordinator, not acted on (PROTOCOL §5 forbids me re-inventing
metrics):

- **A distributional coverage metric.** SHAPES uses Fréchet Protein Distance on
  structure embeddings (<https://doi.org/10.1101/2025.01.09.632260>, Cell
  Systems); Protein FID (<https://arxiv.org/abs/2505.08041>) is the other
  option. Our diversity metrics are all local (χ1 entropy, rotamer TVD). A
  reviewer asking "did you improve coverage or just one marginal?" has no
  answer in the current metric set.
- **Genie's F1** = harmonic mean of designability and diversity
  (<https://proceedings.mlr.press/v202/lin23a/lin23a.pdf>) is the established
  single-number summary of the trade-off our success criterion is about.
- Both require embeddings we do not have installed, so neither is free. I am
  not proposing we add them; I am recording that their absence is a known
  reviewer objection.

---

## 5. Sources

Primary, read directly (abstract page or body as noted):

- He et al., *Manifold Preserving Guided Diffusion*, ICLR 2024 — <https://arxiv.org/abs/2311.16424> (body read via <https://ar5iv.labs.arxiv.org/html/2311.16424>; Alg. 2 confirmed)
- Watson et al., RFdiffusion, Nature 2023 — <https://www.nature.com/articles/s41586-023-06415-8>; potentials documentation <https://github.com/RosettaCommons/RFdiffusion> (README read)
- Geffner et al. / NVIDIA-Mila, *La-Proteina*, ICLR 2026 — <https://arxiv.org/abs/2507.09466>; code <https://github.com/NVIDIA-Digital-Bio/la-proteina> (vendored copy read)
- *Scaling Atomistic Protein Binder Design with Generative Pretraining and Test-Time Compute* (Proteina-Complexa), ICLR 2026 — <https://arxiv.org/abs/2603.27950>, <https://research.nvidia.com/labs/genair/proteina-complexa/> (body read via <https://arxiv.org/html/2603.27950v1>, first ~100k chars; the OpenReview PDF is behind a browser check and the arXiv PDF exceeds the fetch limit)
- Li, Han, Cossio, Wu, *Robust Inference-Time Steering of Protein Diffusion Models via Embedding Optimization*, Feb 2026 — <https://arxiv.org/abs/2602.05285> (body read)
- Maddipatla et al., *Inference-time optimization for experiment-grounded protein ensemble generation*, ICML 2026 — <https://arxiv.org/abs/2602.24007>, <https://icml.cc/virtual/2026/poster/62022>
- Wang et al., *OC-Flow*, ICLR 2025 — <https://arxiv.org/abs/2410.18070>
- *MLIPDiff* — <https://arxiv.org/abs/2610.33315>
- *ConfDiff: Protein Conformation Generation via Force-Guided SE(3) Diffusion Models* — <https://arxiv.org/abs/2403.14088>
- Singhal et al., *A General Framework for Inference-time Scaling and Steering of Diffusion Models* (FK steering), ICML 2025 — <https://arxiv.org/abs/2501.06848>, <https://proceedings.mlr.press/v267/singhal25b.html>
- Hartman, Wallin, Malmström, Olsson, *Controllable protein design with particle-based Feynman-Kac steering* — <https://arxiv.org/abs/2511.09216>
- Uehara et al., *Reward-Guided Iterative Refinement in Diffusion Models at Test-Time* — <https://arxiv.org/abs/2502.14944> (protein section read)
- Villegas-Morcillo, Weber, Reinders, NeurIPS 2023 MLSB — <https://doi.org/10.1101/2023.11.22.568230> (PDF read)
- Ma et al., *Scaling Inference Time Compute for Diffusion Models*, CVPR 2025 — <https://arxiv.org/abs/2501.09732>, <https://openaccess.thecvf.com/content/CVPR2025/html/Ma_Scaling_Inference_Time_Compute_for_Diffusion_Models_CVPR_2025_paper.html>
- Stecklov et al., *Inference-Time Compute Scaling for Flow Matching* — <https://arxiv.org/abs/2510.17786> (§5.2 and App. B.3 read)
- *Temporal Score Rescaling for Temperature Sampling in Diffusion and Flow Models* — <https://arxiv.org/abs/2510.01184>
- *SPID: Distilled Protein Backbone Generation* — <https://arxiv.org/abs/2510.03095>
- Lu, Liu, Chen, Kim, Huang, *SHAPES* — <https://doi.org/10.1101/2025.01.09.632260>, <https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11761634/>
- Smith et al., *Calibrating Generative Models to Distributional Constraints* — <https://arxiv.org/abs/2510.10020>, code <https://github.com/smithhenryd/cgm>
- Dandapanthula & Boffi, *Are we really tilting? The mechanics of reward guidance in flow and diffusion models* — <https://arxiv.org/abs/2606.02884>
- Chen et al., *Physically Valid Biomolecular Interaction Modeling with Gauss-Seidel Projection* — <https://arxiv.org/abs/2510.08946>
- Lin & Alquraishi, *Genie*, ICML 2023 — <https://proceedings.mlr.press/v202/lin23a/lin23a.pdf>
- Stark et al., *ProtComposer: Compositional Protein Structure Generation with 3D Ellipsoids*, ICLR 2025 (oral) — <https://arxiv.org/abs/2503.05025>
- *Protein FID* — <https://arxiv.org/abs/2505.08041>
- Vangaru & Bhattacharya, *To pack or not to pack: revisiting protein side-chain packing in the post-AlphaFold era* — <https://doi.org/10.1101/2025.02.22.639681>, <https://github.com/Bhattacharya-Lab/PackBench>
- FlowPacker, *Bioinformatics* 2025 — <https://academic.oup.com/bioinformatics/article/41/3/btaf010>
- DiffPack, NeurIPS 2023 — <https://arxiv.org/abs/2306.01794>
- Dauparas et al., ProteinMPNN, *Science* 2022 — <https://www.science.org/doi/10.1126/science.add2187>
- Goverde et al., soluble membrane-protein analogues, *Nature* 2024 — <https://www.nature.com/articles/s41586-024-07601-y>
- de novo SARS-CoV-2 binders, surface hydrophobicity as a limited design resource — <https://pmc.ncbi.nlm.nih.gov/articles/PMC13753715/>
- Amalga — <https://doi.org/10.1101/2023.11.07.565939>
- Lu et al., *All-Atom Protein Generation with Latent Diffusion* (PLAID) — <https://doi.org/10.1101/2024.12.02.626353>, <https://github.com/amyxlu/plaid>
- NOS, *Protein Design with Guided Discrete Diffusion*, NeurIPS 2023 — <https://arxiv.org/abs/2305.20009>
- RosettaSearch, ICML 2026 — <https://arxiv.org/abs/2604.17175>
- ProteoCraft — <https://arxiv.org/abs/2611.03963>
- TTS-Design, IJCAI 2026 — <https://www.ijcai.org/proceedings/2026/0616.pdf>

Generic training-free-guidance literature (the cluster that settles the
verdict; arXiv pages and, where quoted, the body or appendix):

- Bansal et al., *Universal Guidance for Diffusion Models*, CVPR-W 2023 — <https://arxiv.org/abs/2302.07121> (§4.1 quoted)
- Yu et al., *FreeDoM*, ICCV 2023 — <https://arxiv.org/abs/2303.09833> (§4.3 / Fig. 19 quoted) · <https://openaccess.thecvf.com/content/ICCV2023/html/Yu_FreeDoM_Training-Free_Energy-Guided_Conditional_Diffusion_Model_ICCV_2023_paper.html>
- Rout et al., *PSLD: Solving Linear Inverse Problems Provably via Posterior Sampling with Latent Diffusion*, NeurIPS 2023 — <https://arxiv.org/abs/2307.00619>
- Song et al., *ReSample* (and "Latent-DPS" as its stated baseline), ICLR 2024 — <https://arxiv.org/abs/2307.08123>
- Ye et al., *TFG: Unified Training-Free Guidance for Diffusion Models*, NeurIPS 2024 — <https://arxiv.org/abs/2409.15761>
- Ben-Hamu et al., *D-Flow*, ICML 2024 — <https://arxiv.org/abs/2402.14017>
- Chung et al., *Diffusion Posterior Sampling*, ICLR 2023 — <https://arxiv.org/abs/2209.14687>
- Song et al., *Loss-Guided Diffusion* (LGD), ICML 2023 — <https://proceedings.mlr.press/v202/song23k.html>
- Song, Vahdat, Mardani, Kautz, *ΠGDM*, ICLR 2023 — <https://iclr.cc/virtual/2023/poster/11030>
- Ho et al., *Video Diffusion Models* (reconstruction guidance, Eq. 8), NeurIPS 2022 — <https://arxiv.org/abs/2204.03458>
- Lu et al., *Contrastive Energy Prediction* (CEP), ICML 2023 — <https://arxiv.org/abs/2304.12824>
- Li, Uehara et al., *SVDD*, NeurIPS 2025 — <https://arxiv.org/abs/2408.08252>
- Pan et al., *Symplectic Adjoint Guidance* — <https://arxiv.org/abs/2312.12030>
- Feng et al., *On the Guidance of Flow Matching*, ICML 2025 — <https://arxiv.org/abs/2502.02150>
- *Coupled Guidance for Flow Matching* — <https://arxiv.org/abs/2610.40109>
- Pokle et al., *Training-free linear image inverses via flows* — <https://arxiv.org/abs/2310.04432>
- *Not All Prediction Targets Keep Training-Free Diffusion Guidance on the Manifold* — <https://arxiv.org/abs/2607.00647> (App. F quoted)
- *Linear Probes Can Guide* — <https://arxiv.org/abs/2611.33037> (related work quoted)
- Wu, Trippe, Naesseth, Blei, Cunningham, *Twisted Diffusion Sampler*, NeurIPS 2023 — <https://arxiv.org/abs/2306.17775>
- Dhariwal & Nichol, classifier guidance, NeurIPS 2021 — <https://arxiv.org/abs/2105.05233>
- Ho & Salimans, classifier-free guidance — <https://arxiv.org/abs/2207.12598>
- Zhao et al., *EGSDE*, NeurIPS 2022 — <https://arxiv.org/abs/2207.06635>

Checked and **does not exist**: there is no paper titled "Gradient Guidance for
Flow Matching"; the nearest real work is Feng et al. above. Noted so nobody
cites a title from memory.
