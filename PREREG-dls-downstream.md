# Pre-registration: does DLS survive wide confirmation, is conditioning the cause, and does it reach protein design?

> Branch `research/hilbert-bundle-latent-geometry`. Written **before** any new
> experiment in this round. The Phase A wide run was launched at the end of the
> previous round and **its output has not been read**; nothing below was
> informed by it. Amendments appended with dates, never rewriting earlier text.
>
> Companion to [PREREG-hilbert-bundle.md](PREREG-hilbert-bundle.md) and
> [FINDINGS-hilbert-bundle.md](FINDINGS-hilbert-bundle.md).

## 0. An audit of the brief's Phase C premise, done first

The brief instructs: find "the strongest existing intervention pipeline",
"replace only the latent intervention operator with DLS", and compare arms
A1 (`Jᵀ` pipeline) against A2 (same pipeline, DLS). Before accepting that
framing we audited what the repository's downstream arms actually are.

**Finding: the arm labelled A1 in the brief does not exist as described, and
two of the three candidate pipelines have no latent operator to replace.**

| existing downstream arm | what it actually does | is there a `Jᵀ` operator to swap? |
|---|---|---|
| `B0_default` | raw LD1 generation | no — no intervention at all |
| `highnoise_global_1.0` (B1) | `sc_scale_noise` 0.5 → 1.0 on `local_latents` **inside the flow SDE** (`results/a3_arm_config.json`) | **no** — a sampler setting, isotropic, not a directed post-hoc edit |
| `B4_mpnn` | ProteinMPNN resequencing + FASPR repack | **no** — a sequence-design step, no latent operator |
| `frameJT` / `frameJp` (`EXPLORATORY-knob.md`) | post-hoc χ1 rotamer steering via the **canonicalisation-map** Jacobian | yes, but the objective is χ1 rotamer state, **not** surface chemistry, and it was never wired into any downstream evaluation |
| **`place_*` (`scripts/a4_placement.py`)** | **post-hoc gradient descent on a finished latent against a `surf_ratio` objective** | **yes — this is the real referent** |

`scripts/a4_placement.py:descend()` runs
`z ← z − α·rms(z)/rms(g)·g` with `g = z.grad` backpropagated through the
decoder, i.e. **`g = Jᵀ ∂E/∂coords` with `J` the genuine decoder Jacobian**.
Plain gradient descent *is* the Jᵀ arm. So Phase C is well-posed, but on
`a4_placement`, not on the noise or MPNN arms, and we say so rather than
forcing a swap into a pipeline that has no operator.

**This also relocates the open question we are answering.** Agent 4 established
(`AGENT-4-guidance.md` §6.5–6.6) that placement descent moves `surf_ratio`
+0.062 by *pure placement* — identity changes 0.1/128 residues, `Rg` and
`ca_sd` bit-identical — but pays **−29.7% hydrogen bonds**, −17% salt bridges,
and +14% exposed hydrophobic SASA. Agent 4 then wrote, explicitly: whether that
trade beats the noise knob's yield cost "**I cannot determine**, because it
requires refolding and this agent does not run ESMFold". We confirm it was never
settled: `results/a2_designability.parquet` contains arms `B0_default`,
`B4_mpnn`, `highnoise_global_1.0`, `mpnn_*`, `rep_hyd6`, `etaz1.5_a3bank` — and
**no `place_*` arm**. The co-designability cost of placement guidance is an
open question in this repository, and it is the question Phase C inherits.

## 1. The scientific hypothesis for Phase C

This is the part worth getting right, because it is not "DLS is better" but a
specific mechanism with a specific predicted signature.

Agent 4's H-bond destruction is an **off-target** cost: the objective rewards
exposed hydrophobic surface, and the gradient buys it by dragging side chains
out of the core, where the H-bond network lives. Under DLS the update becomes

```
δz_i = (J_iᵀJ_i + λ²I)^{-1} J_iᵀ ∂E/∂coords_i
```

Plain gradient descent (`Jᵀ`) moves the latent along whatever direction has the
largest *raw* coordinate response, which is dominated by `J`'s **large**
singular directions — the ones that move many atoms at once. Those are
precisely the directions least able to make a targeted local change.
Gauss-Newton with damping instead equalises the response across singular
directions down to the `λ` floor, trading total displacement for *selectivity*.

**H-offtarget (primary Phase C hypothesis).** At **matched achieved
`surf_ratio` gain**, DLS incurs less off-target structural damage than `Jᵀ` —
specifically fewer H-bonds lost — because it reaches the same objective value
with a better-conditioned, more selective latent displacement.

This is falsifiable, and it is *not* the same claim as "DLS has a better
hit rate". It also sets up the one honest trap: a method that preserves H-bonds
merely by making a smaller physical change is not better, which is exactly why
the comparison must be at matched achieved gain and not at matched step size.

## 2. Phase A — wide confirmation of DLS (protocol frozen here)

**Frozen before reading the run.** The damping-selection procedure is exactly
as in `scripts/hb6_dls.py`: λ grid `{0.01, 0.03, 0.1, 0.3, 1, 3} ×
median(sv(J))`, λ chosen on a **validation half of samples**, split by sample
`tag`, evaluated on the held-out half. No change to the grid, the selection
rule, or the split. λ is **not** re-selected on the wide run's test half.

Primary endpoint: `hit_strict` (target rotamer bin **and** identity preserved),
dose-averaged over doses > 0, **no retrospective dose selection**.

| | pre-registered |
|---|---|
| **A-H1 (primary)** | DLS at the frozen λ beats `Jᵀ` on `hit_strict` on held-out samples spanning lengths 64–300 |
| minimum meaningful effect | **+0.02 absolute** on `hit_strict`. Below that we call it null regardless of p |
| inference | paired cluster bootstrap resampling **samples**, 4,000 draws, 95% percentile CI |
| A-H2 | DLS also preserves identity better than `Jᵀ` (previous estimate 0.818 vs 0.734) |
| stratification | protein length, residue type, κ(J) tertile, secondary structure, burial |
| reported regardless | full dose–response; number of **independent samples**, not just cases; Pareto frontier of hit vs identity; per-sample contribution of the effect |
| robustness | the effect must not be driven by a small subset: we report the distribution of per-sample deltas and the result with the single most favourable sample removed |

**Failure branch.** If the wide run does not reproduce ≥ +0.02 over `Jᵀ`, we
stop and diagnose before any downstream work, per the brief. Candidate causes
to check in order: length dependence (the previous run was 64–100 only), κ
distribution shift with length, and λ transfer across lengths.

## 3. Phase B — is conditioning causal? (cheap, no new decodes beyond a small sweep)

The 85% attribution in `FINDINGS` §3 is **observational**: it stratifies by
κ, it does not manipulate κ. Phase B manipulates it. Pre-registered arms, all
sharing cases, seeds, doses and scorer:

| arm | construction |
|---|---|
| `orig` | the fitted canonicalisation map as-is |
| `floor_s` | **post-hoc singular-value flooring**: `J = UΣVᵀ → U max(Σ, s·σ_max)Vᵀ`, singular vectors unchanged |
| `refit_c` | map **refitted** with a conditioning constraint (ridge path: stronger `alpha`, which shrinks the ill-conditioned directions at fit time) |
| `dls` | DLS on the original map (the §5 result, as reference) |

Spectral floors pre-registered: `s ∈ {0.02, 0.05, 0.1, 0.2, 0.5}` as fractions
of `σ_max`. Ridge path: `alpha ∈ {1, 10, 100, 1000}`.

| | pre-registered |
|---|---|
| **B-H1** | Flooring reduces κ **and** shrinks the `Jᵀ`−`J⁺` gap toward the +0.038 measured at low κ |
| **B-H2 (the confound to rule out)** | Flooring also changes the map's **accuracy**. We report held-out R² of the map at every floor alongside κ. An improvement attributable to accuracy rather than conditioning falsifies the causal reading |
| falsified if | the gap is unchanged at floors that materially reduce κ, or if every gap change tracks R² rather than κ |

**We will not report the 85% figure as causal unless B-H1 holds with R² roughly
flat.** If accuracy and conditioning move together, the honest conclusion is
that the two cannot be separated with this map, and we say that.

## 4. Phase C — staged, with a hard gate before anything expensive

**Reproduce first.** Stage 1 re-runs `scripts/a4_placement.py` unmodified on
its own cached samples and checks it reproduces Agent 4's numbers
(`surf_ratio` +0.062 at the usable step size, identity ~0.1/128 residues
changed, `Rg`/`ca_sd` bit-identical). Only then is the operator swapped.

**Arms**, all sharing starting latents, backbones, objective, iteration count,
seeds, decoder, and evaluation code:

| arm | operator |
|---|---|
| A0 | no intervention (`place_control_s0`, the matched control) |
| A1 | plain gradient descent, `g = Jᵀ∂E/∂coords` — Agent 4's arm |
| A2 | **DLS**, `(JᵀJ + λ²I)^{-1}Jᵀ∂E/∂coords` |
| A3 | Gauss-Newton / pseudoinverse, `λ → 0` |
| A4 | random latent direction at matched latent displacement |
| A5 | `B4_mpnn` (ProteinMPNN + FASPR), the strongest existing external arm |

`J` is the **decoder** Jacobian, taken block-diagonally per residue by central
differences (8 batched decodes per iteration for the whole protein, exploiting
the locality the repo already measured: collateral χ1 = 0.000 in
`EXPLORATORY-knob.md` §2). The block-diagonal approximation is an
approximation and is stated as one; we measure its error against the full
`laprot.jacobian.latent_jacobian` on a few residues.

**Dose sweep, pre-registered and common to all arms**: iteration counts
`{0, 2, 5, 10, 20, 40}` at Agent 4's usable step size. Reported as a full
dose–response. **Comparisons are made at matched achieved `surf_ratio` gain**,
by interpolating each arm's own dose–response, *and* at matched latent
displacement. Both, always, because the brief is right that either alone can be
gamed.

### Primary endpoints, with the thresholds recovered from the repository

| endpoint | definition, as the repo defines it | source |
|---|---|---|
| chemistry | `surf_ratio` = P(hyd \| RSA>0.5) / arm's own hyd fraction; **and** the identity-free virtual-CB variant | `EXPLORATORY-overidealisation.md` §5b, `a5_b4.py` |
| off-target (primary C) | H-bonds per residue, salt bridges | `AGENT-4-guidance.md` §6.5 |
| validity | clashes (heavy-atom pair < 2.2 Å), `cn_sd`/`cn_bad` (gate V6), identity preservation, `Rg`, `ca_sd` | `a4_guide.py` gates |
| aggregation | exposed hydrophobic SASA, `SAP_max` | `a5_sap.py` |
| **co-designability** | **scTM_indexed ≥ 0.8** (frozen U1), and the stricter scTM ≥ 0.80 **and** scRMSD_aligned ≤ 2.0 | `a2_codesignable.py:43`, `a5_filtered.py` |

**Primary downstream endpoint: unconditional joint success rate** — the
fraction of *all attempted* designs that are both co-designable and achieve a
pre-specified chemistry gain. Conditional (post-filter) chemistry is reported
too, but is explicitly the selection-biased number and is never the headline.

| | pre-registered |
|---|---|
| **C-H1 (primary)** | At matched achieved `surf_ratio` gain, A2 loses fewer H-bonds than A1 |
| minimum meaningful effect | recovering **≥ 1/3** of A1's −29.7% H-bond loss, i.e. ≥ +10 percentage points, at matched gain |
| **C-H2** | A2 ≥ A1 on unconditional joint success |
| inference | protein-level paired bootstrap; Holm correction across the endpoint families |

### The hard gate before refolding

Stage 3 (ESMFold refolding for co-designability) is **not** run unless Stage 2
shows A2 beating A1 on off-target damage at matched gain by at least the
minimum effect above. Reasons, stated in advance: ESMFold is **not cached on
this machine**, needs a multi-GB download against 33 GB free disk with
documented disk pressure, and ~16 GB RSS of 36 GB. We will **ask before
downloading it** rather than spend the user's disk on a speculative arm. If the
gate fails or refolding is declined, Phase C reports as *mechanistic success
only* and says the co-designability question remains open — the same answer
Agent 4 gave, with the reason named.

## 5. Controls, and the specific failure modes we are guarding against

- Paired everything: samples, latents, targets, seeds, iteration counts, decoder, scorer.
- **Arm-dispatch guard.** The brief records a past silent arm-selection bug. Every arm writes its operator name, λ, step size and a hash of its first update vector into its output rows; the analysis **asserts** all arms differ pairwise in their update vectors and share identical starting latents, and refuses to aggregate otherwise.
- **Unit and dose-zero guards retained.** The nm/Å check and the dose-0 identity assertion from the previous round stay in, and extend to the placement arms: at 0 iterations every arm must be bit-identical to A0.
- λ is **frozen from Phase A**, never tuned on Phase C test proteins.
- Protein-disjoint splits; no test-set hyperparameter selection anywhere.
- Full accounting of failed decodes, invalid structures, exclusions.
- Selection bias: every chemistry number reported both on the full population and post-filter.
- We report the *conditional* and *unconditional* rates separately and lead with the unconditional one.

## 6. Decision categories, fixed now

- **Strong success** — A-H1 holds wide; B-H1 supports causal conditioning; A2 beats A1 on unconditional joint success with structural validity maintained.
- **Partial success** — A-H1 holds and the Pareto frontier improves, but unconditional joint success is inconclusive.
- **Mechanistic success only** — A-H1 and B-H1 hold; no meaningful downstream improvement (or the refolding gate is not passed).
- **Negative** — A-H1 fails to replicate wide, or dies under matched controls.

We will not redefine these after the fact. Given that Agent 4 already measured
a −29.7% H-bond cost and expected it to translate into a co-designability hit,
**our honest prior is "mechanistic success only"**, and C-H1 is the one place
that could change it.
