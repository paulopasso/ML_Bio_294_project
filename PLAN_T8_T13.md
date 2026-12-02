# Part B — How identity and conformation share eight dimensions

Follow-on to `PLAN.md` (T0–T7). Same conventions, same repo, same caches.
Read `reports/FINAL.md` before starting: Part A's results are the premises here.

## The hypothesis under test

Part A established that identity and rotamer state are **provably not** linearly
separable in this latent (19 identity logit contrasts span R⁸, null space empty),
yet a single fitted direction flips leucine rotamers at 0.983 with identity
preserved at 1.000. Those two facts are only compatible if the latent is not
partitioned into an identity subspace plus a conformation subspace, but
**fibered**: identity selects a region of R⁸, and within-region variation
encodes that residue type's own degrees of freedom.

The fibered picture makes four predictions, each a task below:

1. Conformation is readable at the coordinate head independently of identity,
   because the head emits all 37 atom slots and identity only selects among
   them (T8).
2. Within-class effective dimensionality scales with the number of χ angles the
   type possesses — floor at GLY/ALA, ceiling at LYS/ARG (T9).
3. Steerability is predicted by identity margin divided by the identity gradient
   along the edit direction; VAL's failure and MET's success follow from this
   quantity rather than from χ count (T10).
4. GLY and ALA, having no χ angles, carry a latent payload that is by
   construction non-conformational — and the decoder needs it, because it
   receives only Cα and must place N, C, O (T11).

T12 is a separate question: whether any of the budget is wasted on physically
meaningless atom-ordering bookkeeping.

## Standing conventions (in addition to `PLAN.md`)

- **Everything is computed in the canonical frame.** Part A measured global-frame
  cosines as low as −0.49 and a global-frame rotamer probe at chance. Any
  measurement in this part reported in the global frame must be labelled as such
  and is a control, never a result.
- Reuse the T1 latent cache (`cache/latents/*.npz`, encoder posterior mean) and
  the T1 rotamer labeller unchanged. Do not refit either.
- χ counts for stratification: 0 — GLY, ALA; 1 — VAL, SER, CYS, THR;
  2 — LEU, ILE, ASP, ASN, PHE, TYR, HIS, TRP; 3 — MET, GLU, GLN;
  4 — LYS, ARG. **PRO is excluded from all χ-count regressions** (ring closure
  constrains χ1/χ2 non-independently) and reported separately.
- New columns, fixed here and never renamed: `shadow_type, shadow_chi1,
  shadow_chi2, shadow_bond_len, fiber_dim, between_rank, margin_native,
  margin_gradient, alpha_break_pred, alpha_break_obs, swap_displacement,
  payload_r2`
- Chain-level bootstrap, 2,000 replicates, as in Part A.

---

## T8 — Shadow-atom readout: is conformation type-agnostic at the coordinate head?

**Depends on:** T0 (API notes), T1 (latent cache, rotamer labeller).

`FINAL.md` records that the decoder's coordinate and identity heads are
independent linear maps off one trunk, so the decoded sequence selects atom37
slots but does not enter the coordinates. If that is exact, the coordinate head
emits positions for **every** atom37 slot, including atoms absent from the
decoded residue. Those are the shadow atoms, and they are free: one decode pass,
no steering, no retraining.

The test is well-posed because atom37 gives the γ position of different residue
types **different slots** — CG (LEU, MET, PHE, …), CG1 (VAL, ILE), OG (SER),
OG1 (THR), SG (CYS). All of them are emitted from the same latent at the same
time, so they can disagree.

Prompt:

> Read out and analyse shadow atoms.
>
> 1. **Gate first.** Confirm in source that the coordinate head produces the full
>    `[L, 37, 3]` tensor before any residue-type masking, and obtain the
>    pre-selection tensor without patching if possible. Verify numerically that
>    the slots for the *native* residue type are bit-identical to the atoms the
>    normal decode path returns. If masking happens inside the head rather than
>    after it, **stop and report** — the premise of this task fails and T8 must be
>    redesigned, not worked around.
> 2. For every leucine in the T1 set, decode the unedited latent and record all
>    37 slots. Using each residue type's own χ-atom definitions, compute
>    `shadow_chi1` (and `shadow_chi2` where defined) for every type whose χ1
>    atoms are present in atom37.
> 3. **Headline comparison.** Across shadow types, is χ1 the same angle?
>    Report the circular standard deviation of `shadow_chi1` across types, per
>    residue, and its distribution over residues. Two outcomes, both
>    publishable, and they must be stated as a pre-registered dichotomy:
>    - low spread (say, circular SD < 15°) → conformation is encoded
>      **type-agnostically**; identity merely selects which atoms render the same
>      underlying geometry. The factorization absent in the latent is present at
>      the readout.
>    - high spread → conformation is genuinely **type-conditional**, and the
>      fibered picture is the right one at the coordinate head too.
> 4. **Bond-length diagnostic.** Identity does not enter the coordinate head, so
>    the head cannot know the residue type except through z. Check whether each
>    shadow slot respects type-specific covalent geometry — CB–OG ≈ 1.42 Å,
>    CB–SG ≈ 1.81 Å, CB–CG ≈ 1.52 Å. If it does, the trunk is recovering type
>    from the latent and placing each slot accordingly, which is evidence for
>    fibering. If all γ slots sit at a common radius, the head is placing a
>    generic γ position and type information is not reaching the coordinates.
> 5. **Steering cross-check.** Repeat steps 2–3 on T3's edited latents at the
>    operating dose. If type-agnostic, the shadow χ1 of every type should track
>    the edit together — meaning the fitted LEU direction would also steer MET,
>    VAL and SER without refitting. Test that directly against T6's per-type
>    results, which fitted each type separately. Agreement would mean one
>    direction suffices for all types; disagreement bounds the transfer.
> 6. Write `results/shadow.parquet` and `reports/T8_shadow.md`.

**Acceptance:** gate passed and documented; shadow slots verified identical to
native-path atoms for the native type; the dichotomy in step 3 answered with a
number and a CI; bond-length diagnostic reported.

---

## T9 — The budget: scatter decomposition and fiber dimension

**Depends on:** T1.

Prompt:

> Measure how the eight dimensions are divided.
>
> 1. Over all residues of all 20 types in the canonical frame, compute the
>    between-class scatter `S_b` and pooled within-class scatter `S_w`.
>    Report both eigenspectra, and the **effective rank** of each by two
>    measures: participation ratio, and the count of components reaching 95%
>    of variance. The effective rank of `S_b` is how many of the eight
>    dimensions identity actually consumes; report `8 − rank(S_b)` as the
>    nominal remainder and state plainly that the subspaces are not orthogonal,
>    so this is a budget heuristic and not a decomposition.
> 2. **Fiber dimension per type.** For each residue type separately, compute the
>    within-class covariance and its participation ratio → `fiber_dim`.
>    Regress `fiber_dim` on χ count (PRO excluded, reported separately).
>    Report slope, R², and a permutation test. **This is the central test of the
>    fibered hypothesis.** A positive slope with GLY/ALA at the floor and
>    LYS/ARG at the ceiling confirms it; a flat relationship refutes it and the
>    VAL/MET anomaly then needs a different explanation.
> 3. **Payload accounting.** Within each type, regress the latent on rotamer
>    class, then additionally on φ/ψ, relative SASA and DSSP class. Report
>    variance explained cumulatively (`payload_r2`) and the residual. The
>    residual is latent variation attributable to none of the properties
>    measured so far, per type — quantify it before speculating about it.
> 4. **Confusion geometry.** Build the 20×20 matrix of Mahalanobis distances
>    between class centroids under pooled `S_w`. Correlate it against: residue
>    volume difference, hydrophobicity difference, BLOSUM62, and — the one that
>    matters — **the empirical confusion matrix of identity failures under
>    random perturbation from T5**. Part A found broken VAL edits decode as ALA
>    or GLY. Test whether latent geometry predicts that systematically: for each
>    type, is the nearest centroid the type it actually decays into? Report
>    top-1 and top-3 agreement.
> 5. **Dimension-wise attribution.** Per latent dimension, report mutual
>    information with identity and with rotamer class (discretised, with a
>    bias-corrected estimator). Expect no clean split; the point is to show
>    whether any dimension is close to dedicated.
> 6. Write `results/budget.parquet` and `reports/T9_budget.md`.

**Acceptance:** both eigenspectra and effective ranks reported; the χ-count
regression run with a permutation test; confusion-geometry agreement quantified
against T5 rather than asserted.

---

## T10 — The steerability law

**Depends on:** T3, T6, T9.

Part A found that steering into a dominant rotamer is easy and out of one is
hard, that VAL loses identity while MET does not, and that identity survives on
a margin of ~16.5 logits. Turn that from a set of observations into a predictor.

Prompt:

> Build and test a quantitative predictor of steerability.
>
> 1. For every residue, compute `margin_native` from the **decoder's own
>    sequence head** (not the T2 probe — the decoder's head is what actually
>    gates atom selection): native-type logit minus best competitor.
> 2. Compute `margin_gradient`: the derivative of that margin with respect to α
>    along the fitted rotamer direction. Use autograd through the trunk if the
>    graph permits; otherwise central finite differences at small α, with a
>    step-size convergence check. The trunk is nonlinear, so **do not** assume
>    the gradient is constant in α — report it at α = 0 and at the operating
>    dose, and use the conservative value.
> 3. Predict the identity-break dose: `alpha_break_pred = margin_native /
>    |margin_gradient|`. Predict the reach dose from T9 geometry: the distance
>    between within-type class-conditional rotamer means along the direction,
>    in units of the step scale `s`.
> 4. **The law:** a transition is steerable iff `alpha_reach < alpha_break`.
>    Compute both for every (type, transition) pair you have data for, and plot
>    predicted against observed `alpha_break_obs` from T3/T6. Report R² and rank
>    correlation.
> 5. **Out-of-sample test.** Fit nothing on VAL or MET. Check whether the law,
>    calibrated on LEU alone, predicts VAL's failure (0.515, identity breaks) and
>    MET's success (0.948, identity holds). This is the task's real deliverable:
>    a prediction made before looking, not a fit after.
> 6. Extend to at least four types not yet run — pick to span χ count and size:
>    e.g. SER (1 χ, small), ILE (2 χ, β-branched), GLN (3 χ), LYS (4 χ).
>    Predict first, record the predictions in the report, then measure.
> 7. Explain the asymmetry: show whether `margin_gradient` or `alpha_reach`
>    accounts for "into a dominant rotamer is easy, out of one is hard."
> 8. Write `results/steerability.parquet` and `reports/T10_law.md`.

**Acceptance:** predictions for the four new types recorded in the report
**before** their measurements; R² reported for predicted vs observed break dose;
the dominant-rotamer asymmetry attributed to one term or the other.

---

## T11 — GLY and ALA as the non-conformational null probe, and the backbone payload

**Depends on:** T1, T9.

GLY and ALA have no χ angles. Any structure in their latent clouds beyond
identity is therefore, by construction, not side-chain conformation. And the
decoder receives only Cα while having to place N, C, O and Cβ — so some of the
budget must be backbone, or else the transformer is inferring it from the
neighbouring Cα trace. Separate those two.

Prompt:

> Isolate the non-conformational payload and measure the backbone share.
>
> 1. On GLY and ALA latents only, fit linear probes for: φ, ψ (as sin/cos pairs,
>    with circular error reporting), DSSP class, relative SASA, B-factor,
>    neighbour identity at i±1, and local Cα-trace curvature. Report accuracy
>    and, for each, a shuffled-label control. Compare each against the same
>    probe fitted on LEU and MET latents — if φ/ψ reads out *better* on GLY/ALA,
>    that is the budget competition made visible.
> 2. **Capacity ablation.** Decode with z replaced by (a) the class-conditional
>    mean for the native type, which keeps identity and destroys all
>    residue-specific detail, (b) zero, (c) a prior sample. For each, measure
>    N/C/O RMSD, Cβ deviation, φ/ψ error and identity recovery, broken out by
>    residue type and by secondary structure. The gap between (a) and the
>    unedited reconstruction is the **backbone information carried by the
>    latent**; what survives in (b)/(c) is what the Cα trace alone determines.
>    Report both as explicit fractions of total N/C/O accuracy.
> 3. **Per-dimension ablation.** Zero one dimension at a time (and, separately,
>    resample it from the marginal), and attribute the resulting damage to
>    backbone placement versus side-chain placement versus identity. Produce an
>    8 × 3 attribution table. Cross-check against T9 step 5's mutual-information
>    attribution; disagreement between the two methods is itself worth
>    reporting.
> 4. **Loop vs helix.** Backbone orientation is more predictable from the Cα
>    trace in regular secondary structure than in loops. Test whether the
>    latent's backbone share is correspondingly larger in loops — a positive
>    result would show the latent is spending capacity *adaptively*, which is
>    the backbone analogue of fibering.
> 5. Write `results/payload.parquet` and `reports/T11_payload.md`.

**Acceptance:** GLY/ALA probes reported with shuffled-label controls; the
backbone share stated as a fraction with a CI; 8 × 3 per-dimension attribution
table produced and reconciled with T9.

---

## T12 — Symmetry degeneracy: is any of the budget spent on bookkeeping?

**Depends on:** T1.

Several side chains have terminal atoms that are physically indistinguishable
but arbitrarily ordered in deposition: PHE/TYR χ2 is 180°-periodic (CD1/CD2),
ASP χ2 (OD1/OD2), GLU χ3 (OE1/OE2), ARG (NH1/NH2). ASN, GLN and HIS are **not**
symmetric — their terminal atoms are chemically distinct — and serve as negative
controls.

Prompt:

> Test whether the latent encodes physically meaningless atom ordering.
>
> 1. **Direct invariance test, no probe needed.** For each symmetric type, encode
>    the native structure, then encode it again with the degenerate atom pair
>    swapped, and measure `swap_displacement = ||z_swapped − z|| / ||z||` at the
>    affected residue. A physics-respecting latent gives ≈ 0. Run the identical
>    procedure on ASN/GLN/HIS with their (chemically distinct) terminal atoms
>    swapped as a positive control — displacement there *should* be large.
>    Report both, and a GLY/ALA no-op control for numerical noise.
> 2. **Probe test.** After canonicalising χ into the degenerate-equivalent range,
>    fit a probe for the deposited ordering label. Above-chance accuracy means
>    the arbitrary label is encoded. Include a shuffled-label control.
> 3. **Decoder behaviour.** Does the decode reproduce the input ordering, or does
>    it emit a canonical one? Report the rate, and whether swapped input yields
>    swapped output.
> 4. **Cost.** If ordering is encoded, estimate the variance along the
>    swap-sensitive direction as a fraction of that type's within-class variance
>    — i.e. how much of the eight-dimensional budget is spent on a label with no
>    physical content. Relate it to the `fiber_dim` numbers from T9.
> 5. **Consequence for Part A.** If ordering is encoded, re-examine whether any
>    T3 "rotamer change" for PHE/TYR-like types was in fact a degenerate relabel
>    rather than a real conformational change. Recompute those success rates
>    under degeneracy-aware labelling and report any correction.
> 6. Write `results/symmetry.parquet` and `reports/T12_symmetry.md`.

**Acceptance:** swap-displacement reported for symmetric types, asymmetric
positive controls and a no-op control; any correction to Part A's rates
explicitly stated.

---

## T13 — Synthesis

**Depends on:** T8–T12. Mirrors T7's structure and standards.

Prompt:

> Produce `reports/FINAL_PART_B.md` and figures.
>
> 1. Answer the fibered hypothesis directly: confirmed, refuted, or partially —
>    with the T9 χ-count regression as the primary evidence and T8's shadow
>    spread as the secondary.
> 2. State the budget as a table: dimensions consumed by identity, by backbone,
>    by side-chain conformation, by symmetry bookkeeping, and unexplained. Carry
>    the caveat that these are non-orthogonal shares, not a partition, in the
>    table caption rather than a footnote.
> 3. Report the steerability law with its out-of-sample verdict on VAL and MET,
>    and its predictions for the four new types alongside their measurements.
> 4. Figures (PDF + PNG, light + dark, colour-blind safe):
>    - G1: shadow χ1 agreement across types, per residue, with the 15° decision
>      line.
>    - G2: fiber dimension vs χ count, one point per residue type, PRO flagged.
>    - G3: `S_b` and `S_w` eigenspectra on one axis.
>    - G4: predicted vs observed identity-break dose, with the LEU-calibrated
>      line and VAL/MET marked as out-of-sample.
>    - G5: latent centroid distance matrix beside the T5 perturbation-confusion
>      matrix.
>    - G6: backbone share of the latent by secondary-structure class.
> 5. Limitations, in the same spirit as Part A: the shadow readout assumes the
>    head independence verified in T8 step 1 and says nothing about types whose
>    χ1 atoms share a slot; fiber dimension via participation ratio is a
>    heuristic on 8 dimensions with limited samples for rare types; the
>    steerability law is calibrated on one checkpoint and one frame; everything
>    inherits Part A's out-of-distribution cost (X-ray evaluation, AFDB
>    training) and the absence of an independent clashscore.
> 6. Do not write this as a confirmation. If T9's regression is flat, say the
>    fibered hypothesis failed and report what the VAL/MET anomaly then demands
>    instead.

**Acceptance:** all six figures produced; budget table carries its
non-orthogonality caveat; a stated verdict on the hypothesis either way.

---

## Guardrails for Part B

- Canonical frame always; any global-frame number is labelled a control.
- T8 has a hard gate. If the coordinate head masks internally, stop and report —
  do not reconstruct shadow atoms by a workaround and present them as the same
  measurement.
- T10's four new types get their predictions written down **before** measurement.
- Every probe gets a shuffled-label control; every invariance test gets both a
  positive control and a no-op control.
- Chain-level bootstrap. PRO excluded from χ-count regressions and reported on
  its own. Rare types (pp-class populations, n < 50) reported with counts and
  explicitly marked as underpowered.
- Nothing in Part B may restate a Part A number without its Part A control and
  ceiling attached.
