# Latent-Space Rotamer Steering in La-Proteina — Implementation Plan

Target repo: La-Proteina (NVIDIA, arXiv:2507.09466 / ICLR 2026).
Goal: test whether per-residue latents encode side-chain rotamer state in a
linearly steerable way, independently of amino-acid identity and backbone.

## How to use this file

Each task below is a self-contained prompt. Feed them to Claude Code **in order**
(T0 → T7); later tasks assume the artifacts earlier ones write. Do not let a task
begin before its `Depends on` artifacts exist on disk.

## Architectural facts that constrain every task

Confirm each of these in T0 before relying on them.

- Per-residue latent is **8-dimensional**: `z ∈ R^{L×8}`.
- VAE trained with **β = 1e-4** against `N(0, I)`. The latent space is
  near-unregularized, so directions are expected to be **locally** linear at
  best. Never assume a global linear structure.
- Decoder factorizes as `p(s | x_Cα, z) · p(x_¬Cα | x_Cα, z)`:
  identity and side-chain coordinates come from the **same** 8 dims.
- Side-chain atoms are a **factorized unit-variance Gaussian** over an Atom37
  `[L, 37, 3]` tensor. The decoder emits a conditional **mean**, not a mode — so
  an intermediate edit can smear a side chain through a rotamer barrier instead
  of flipping it. Expect and measure this.
- Atom37 slots are selected by residue type: **ground-truth sequence in
  training, decoded sequence at inference**. If an edit flips identity, the set
  of valid atoms changes. Identity preservation is a hard gate, not a nicety.
- **Cα is copied from the input, not predicted.** "Backbone fixed" is therefore
  true by construction for Cα only. N, C, O, Cβ are decoded and must be measured.
- The decoder is a pair-biased transformer → a single-residue latent edit is
  **not local**. Off-target effects must be quantified, not assumed away.

## Shared conventions (apply to every task)

- Python package `latentrot/` at repo root-adjacent; never edit La-Proteina
  source in place. Wrap it. If a patch is unavoidable, keep it in
  `patches/*.patch` and apply at runtime.
- All randomness seeded from a single `--seed`; log the seed in every output file.
- Every experiment writes **one row per (protein, residue_index, condition,
  step_size, seed)** to Parquet under `results/`, with a JSON sidecar recording
  git SHA, checkpoint hash, and full config. No metric is ever computed only
  in-memory.
- Canonical column names, fixed in T1 and never renamed:
  `pdb_id, resi, native_aa, decoded_aa, native_rotamer, decoded_rotamer,
   chi1, chi2, condition, direction_id, step, seed, bb_rmsd_NCO, cb_dev,
   max_vdw_overlap, n_clashes, rotamer_outlier, bond_z_max, angle_z_max,
   sasa_rel, ss_dssp`
- Leucine χ definitions: `χ1 = N-CA-CB-CG`, `χ2 = CA-CB-CG-CD1`.
- Rotamer classes from a Dunbrack-style library. Leu canonical states:
  `mt (χ1≈-60, χ2≈175)`, `tp (χ1≈180, χ2≈65)`, plus minor `tt`, `mp`.
  Assign by nearest library mode with a ±40° acceptance window; anything outside
  all windows is labelled `outlier` and kept as its own class — do not drop it.
- Report χ as **continuous distributions** alongside discrete classes in every
  task that touches rotamers.

---

## T0 — Recon, environment, and a frozen API surface

**Depends on:** nothing.

Prompt:

> Clone and set up La-Proteina (arXiv:2507.09466). Do not modify its source.
> Produce `docs/API_NOTES.md` that answers, with a file:line citation for each
> answer, and a runnable snippet where noted:
>
> 1. How are the VAE encoder and decoder instantiated and loaded from a
>    checkpoint, separately from the flow/denoiser network? Give the exact import
>    paths and constructor calls.
> 2. What is the encoder's input signature (coordinate convention, atom ordering,
>    sequence encoding, masking, centering/scaling of coordinates)? Is there a
>    featurization helper, and is it exported?
> 3. What exactly does the encoder return — mean and log-scale, or a sampled z?
>    Confirm the latent dim is 8. Does the code use the mean or a sample at
>    inference?
> 4. What is the decoder's input signature and return structure? Confirm: Cα is
>    copied from input; atom selection uses the decoded sequence at inference;
>    the atom head is a unit-variance Gaussian over Atom37.
> 5. Is there a hook or flag to force the decoder to use a **supplied** sequence
>    rather than its own decoded sequence? If yes, document it — T3 needs it for
>    an ablation. If no, say so explicitly.
> 6. How are PDB/mmCIF structures loaded into model inputs, and what
>    preprocessing (chain selection, missing-atom handling, trimming) is applied?
> 7. Any coordinate normalization applied before encoding and inverted after
>    decoding? Document the exact transform.
>
> Then write `scripts/smoke_encode_decode.py`: load one PDB, encode, decode with
> the unmodified latent, and report per-atom RMSD and sequence recovery. It must
> run end-to-end and print a table. Pin the environment in
> `env/requirements.lock` and record checkpoint SHA256 in `docs/API_NOTES.md`.
>
> Stop and report if any of facts 1–4 above contradicts the paper; do not
> work around a contradiction silently.

**Acceptance:** smoke script runs; reconstruction is self-consistent (sequence
recovery high, side-chain RMSD small) on at least 5 proteins.

---

## T1 — Dataset, rotamer labelling, and the reconstruction ceiling

**Depends on:** T0.

This is the single most important task. If the VAE cannot reconstruct a minority
rotamer without any editing, steering has nowhere to go, and every later number
must be read against this ceiling.

Prompt:

> Build the evaluation dataset and measure the unedited reconstruction ceiling.
>
> 1. Assemble a held-out set of monomeric PDB structures at ≤2.0 Å resolution
>    that are **not** in La-Proteina's VAE training set — verify the exclusion
>    against the training-set definition found in T0, and document how. Target
>    ≥150 chains, 60–400 residues, redundancy-filtered at 30% sequence identity.
> 2. Implement `latentrot/rotamers.py`: compute χ1/χ2 for all residues
>    (use biotite or mdtraj; validate against a second implementation on 100
>    residues and assert agreement within 1e-3 degrees). Assign Dunbrack-style
>    rotamer classes per the conventions above. Include an `outlier` class.
> 3. Extract every leucine with complete side-chain density. Record native
>    rotamer class, χ1, χ2, relative SASA (DSSP or freesasa), DSSP secondary
>    structure, and burial. Report the class histogram — expect mt to dominate
>    and tp to be the main minority state.
> 4. **Ceiling measurement.** For every extracted leucine, encode the native
>    structure and decode with the latent **unmodified**. Record: decoded
>    identity, decoded rotamer class, χ1/χ2 error, side-chain RMSD, and the
>    geometry/clash metrics from T4. Break all of it down **by native rotamer
>    class**.
> 5. Write `results/ceiling.parquet` and `reports/T1_ceiling.md`. The report must
>    state, per rotamer class, the fraction of residues the autoencoder
>    round-trips into the correct class. This is the denominator for T3's
>    success rates and must be quoted alongside them everywhere.
>
> If any class round-trips at under ~70%, flag it prominently: steering toward
> that class is confounded by decoder capacity and the whole experiment's
> headline metric must be reported as a ratio to this ceiling.

**Acceptance:** `results/ceiling.parquet` exists with per-class breakdown;
χ implementation cross-validated; training-set exclusion documented.

---

## T2 — Probes: rotamer, identity, and orthogonalization

**Depends on:** T1.

Prompt:

> Fit linear probes on per-residue latents and construct edit directions.
>
> 1. Encode the T1 dataset; cache latents as `cache/latents/{pdb_id}.npz`
>    (`z` plus residue metadata). Use the encoder **mean**, not a sample, and say
>    so in the config. Separately cache one sampled-z version for a robustness
>    check in T5.
> 2. **Rotamer probe.** Multinomial logistic regression on the 8-dim latent of
>    leucine residues → joint (χ1, χ2) rotamer class. Group-split by chain (never
>    by residue) into train/val/test. Report balanced accuracy, per-class
>    recall, and a confusion matrix. Compare against: a majority-class baseline;
>    a probe on shuffled labels; and an MLP probe (1 hidden layer, 64 units) — the
>    gap between linear and MLP is your evidence on whether the information is
>    linearly accessible at all.
> 3. **Identity probe.** Multinomial logistic regression on latents of *all*
>    residues → 20 amino-acid classes. Report accuracy. Extract the weight matrix
>    `W_id ∈ R^{20×8}`.
> 4. **Direction construction.** For each ordered pair of rotamer classes (a→b),
>    build:
>    - `d_raw`: difference of class-conditional latent means (also report the
>      logistic-weight-difference variant; keep both as separate `direction_id`s).
>    - `d_orth`: `d_raw` projected onto the null space of the row space of
>      `W_id` restricted to the identity logit contrasts involving Leu. Since
>      `z` is only 8-dimensional and `W_id` has rank up to 8, **first report the
>      dimension of that null space**. If it is 0 or 1, say so plainly: identity
>      and conformation are then not separable by a linear projection in this
>      latent, which is itself the finding, and T3 should proceed with the
>      soft-constrained variant below instead of claiming orthogonality.
>    - `d_soft`: direction maximizing rotamer-logit gain subject to an L2 penalty
>      on predicted identity-logit change. Sweep the penalty weight; keep the
>      whole sweep.
>    Normalize every direction to unit L2 norm and record its norm relative to
>    the empirical per-dimension latent std (needed for norm-matched controls).
> 5. **Locality check.** Because β = 1e-4, test whether directions are stable
>    locally: refit `d_raw` within strata (buried/exposed × helix/sheet/loop) and
>    report pairwise cosine similarities between stratum-specific directions and
>    the global one. Low similarity means you must use stratum-local directions
>    in T3 and report both.
> 6. Write `results/probes/` (fitted probes, directions, metrics) and
>    `reports/T2_probes.md`.

**Acceptance:** probe metrics reported with chain-level splits; null-space
dimension stated explicitly; directions serialized with metadata.

---

## T3 — Edit-and-decode harness with step-size sweep

**Depends on:** T2.

Prompt:

> Build the steering harness and run the main sweep.
>
> 1. `latentrot/steer.py`: given a protein, a residue index, a direction, and a
>    step size α, produce `z' = z + α·d` **at that residue only**, decode with Cα
>    held fixed, and return the full decoded structure plus decoded sequence.
> 2. Sweep α over a geometric grid spanning roughly 0.1× to 5× the per-dimension
>    latent std, both signs, ≥12 points. **Never report a single α.** The
>    deliverable is a tradeoff curve, not a point estimate.
> 3. For every (residue, direction, α) record all T4 metrics. Conditions to run:
>    `d_raw`, `d_orth` (if its null space is non-degenerate), `d_soft` at ≥3
>    penalty weights, and stratum-local variants if T2 step 5 showed instability.
> 4. **Headline metric** is the joint rate: rotamer class changed to the target
>    **AND** decoded identity still leucine. Report it as a raw rate and as a
>    ratio to the T1 ceiling. Also report the two components separately, and the
>    χ1/χ2 continuous distributions at each α so smearing is visible —
>    specifically, check whether mass accumulates **between** rotamer wells
>    rather than transferring between them. That is the predicted failure mode of
>    a unit-variance factorized Gaussian decoder and it must be looked for
>    directly, not inferred from the class rates.
> 5. **Forced-sequence ablation.** If T0 found a way to force the decoder to use a
>    supplied sequence, repeat the sweep with identity pinned to leucine. This
>    separates "the edit moved the side chain" from "the edit moved the identity
>    and the side chain followed." If no such hook exists, implement the
>    equivalent by overriding the Atom37 slot selection, and document the patch.
> 6. Write `results/sweep.parquet` and `reports/T3_sweep.md` with the tradeoff
>    curves.

**Acceptance:** sweep covers all conditions; joint-rate curves plotted against
α; smearing analysis present; forced-sequence ablation run or its absence
justified.

---

## T4 — Metric module: geometry, clashes, backbone displacement

**Depends on:** T0. Write this **before** T3 runs; T1 and T3 both import it.

Prompt:

> Implement `latentrot/metrics.py`. Every function takes a decoded structure and
> its native counterpart and returns a flat dict of scalars. Unit-test each
> against a hand-computed case.
>
> 1. `rotamer_state`: χ1/χ2 and class, reusing T1's labeller exactly.
> 2. `backbone_displacement`: RMSD over N, C, O (Cα is fixed by construction —
>    assert this holds and fail loudly if it does not), Cβ deviation, and φ/ψ
>    shifts at the edited residue and its ±2 neighbours.
> 3. `geometry_validity`: bond lengths and bond angles for all side-chain and
>    backbone bonds, expressed as z-scores against ideal values (Engh–Huber or
>    equivalent); report max and mean |z|. Also check Cβ chirality and
>    planarity where applicable. A conditional-mean decoder can produce
>    geometrically impossible side chains that still land in a rotamer bin — this
>    function is what catches that.
> 4. `clashes`: heavy-atom van der Waals overlaps, MolProbity-style —
>    overlap > 0.4 Å counted as a clash, with the max overlap also recorded.
>    Exclude bonded and 1-3 pairs. If a MolProbity/phenix clashscore is
>    available in the environment, report it as a second, independent measure.
> 5. `rotamer_outlier`: fraction of residues outside all library windows.
> 6. **Reference distributions.** Compute every metric on the native structures
>    and on unedited reconstructions (T1), so results are reported as
>    "relative to native" and "relative to reconstruction," never as bare
>    absolutes. "No clashes" is meaningless without the native baseline.
>
> Write `reports/T4_metrics.md` documenting each metric's definition, units, and
> baseline value.

**Acceptance:** unit tests pass; all metrics computed on natives and
reconstructions; definitions documented.

---

## T5 — Controls and off-target specificity

**Depends on:** T3.

A steering result means nothing without these. Run all four.

Prompt:

> Run the control suite at matched conditions to T3's sweep.
>
> 1. **Norm-matched random perturbation.** Random directions on the unit sphere
>    in R^8, same α grid, ≥20 directions per residue. This is the paper's
>    baseline and the floor for every claim.
> 2. **Shuffled-label probe.** Refit the rotamer probe on permuted labels,
>    build directions the same way, and steer with them. Any apparent effect here
>    is leakage from the fitting procedure, not biology. Use ≥10 permutations.
> 3. **Off-target residue edit.** Apply the rotamer direction to a *different*
>    residue's latent (matched for identity where possible) and measure the
>    rotamer change at the intended target. This tests whether the effect is
>    addressed to the residue you edited.
> 4. **Collateral / non-locality.** For every T3 edit, measure at neighbouring
>    residues (sequence-adjacent ±1..±4 and spatially adjacent within 8 Å Cα):
>    identity flips, rotamer-class changes, side-chain RMSD, and new clashes.
>    Report collateral change as a function of α alongside on-target success.
>    Because the decoder uses pair-biased attention, nonzero collateral effects
>    are expected — the question is the ratio of on-target to off-target change,
>    so report that ratio explicitly as the specificity metric.
> 5. **Encoder-sample robustness.** Repeat a reduced sweep using sampled z
>    instead of the encoder mean; confirm conclusions are unchanged.
> 6. Write `results/controls.parquet` and `reports/T5_controls.md`. Every T3
>    headline number must be restated here next to its matched control value.

**Acceptance:** all four controls run at matched α; specificity ratio reported;
no T3 claim left without a control counterpart.

---

## T6 — Transfer and stratification

**Depends on:** T3, T5.

Prompt:

> Test whether directions generalize, and whether they encode conformation or
> merely context.
>
> 1. **Cross-protein transfer.** Fit directions on one set of chains, apply to a
>    disjoint held-out set (chain-level split, enforced). Report joint success
>    rate in-domain vs. out-of-domain.
> 2. **Stratified transfer.** Stratify by relative SASA (buried/intermediate/
>    exposed) and DSSP secondary structure. Fit within one stratum, test across
>    all. Build the full fit-stratum × test-stratum matrix.
>    This is the key confound check: if a direction fitted on exposed leucines
>    fails on buried ones, the probe may have learned "exposed leucines tend to
>    be tp" rather than a conformational axis. State that interpretation
>    explicitly in the report when the matrix is strongly off-diagonal.
> 3. **Residue generalization.** Repeat the whole pipeline for at least two more
>    residue types: **Val or Thr** as a clean three-state χ1 positive control, and
>    **Met or Lys** as a hard high-entropy case. Report whether the leucine
>    conclusion is residue-specific.
> 4. **Protein-length and novelty checks.** Report success vs. chain length, and
>    vs. sequence identity to the nearest training chain, to detect memorization.
> 5. Write `results/transfer.parquet` and `reports/T6_transfer.md`.

**Acceptance:** transfer matrix complete; ≥2 additional residue types run;
confound interpretation addressed in prose.

---

## T7 — Aggregation, figures, and write-up

**Depends on:** T1–T6.

Prompt:

> Produce the final analysis.
>
> 1. `analysis/aggregate.py`: load all Parquet outputs, validate the schema, and
>    emit one tidy table plus all summary statistics with bootstrap 95% CIs
>    (resample at the **chain** level, not the residue level — residues within a
>    chain are not independent).
> 2. Figures, each as both PDF and PNG, colour-blind-safe, light and dark
>    variants:
>    - F1: joint success rate vs. α, one line per condition, with the random
>      control band and a horizontal line for the T1 ceiling.
>    - F2: the tradeoff curve — rotamer-change rate on x, identity-preservation
>      on y, parameterized by α, one trace per condition.
>    - F3: χ1/χ2 density evolution across α (2D histograms), with native and
>      reconstruction densities as reference panels, to show flip vs. smear.
>    - F4: geometry validity and clash rate vs. α, against native and
>      reconstruction baselines.
>    - F5: on-target vs. collateral change (specificity) vs. α.
>    - F6: fit-stratum × test-stratum transfer heatmap.
> 3. `reports/FINAL.md`: methods, results, and an explicit limitations section
>    covering the 8-dim bottleneck, β = 1e-4, the conditional-mean decoder, and
>    decoder non-locality.
> 4. **Framing.** Do not write this as pass/fail. Given 8 dimensions shared
>    between identity and all side-chain coordinates, and an almost
>    unregularized latent, a clean separation would be surprising. A partial
>    success with a well-characterized tradeoff curve, an honest ceiling, and a
>    specificity ratio is the expected and publishable outcome. Write the
>    conclusion to report what the latent does and does not support, with
>    numbers, and avoid any claim the controls in T5 do not license.

**Acceptance:** all six figures produced; CIs bootstrapped at chain level;
limitations section addresses all four architectural constraints.

---

## Global guardrails for Claude Code

- Never report a success rate without (a) its matched random-perturbation control
  and (b) the T1 reconstruction ceiling for the same rotamer class.
- Never collapse a step-size sweep to a single α in a headline claim.
- Never treat Cα invariance as evidence the backbone is unchanged; N/C/O/Cβ are
  decoded.
- Never drop `outlier` rotamers to make numbers look cleaner; they are the
  smearing signal.
- Bootstrap at the chain level.
- If a result looks surprisingly strong, check for identity leakage (T3 step 5)
  and label leakage (T5 step 2) before writing it up.
