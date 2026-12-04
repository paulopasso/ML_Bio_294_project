# Preregistration: which bottleneck limits La-Proteina's chemical controllability?

Branch `research/chemical-feasibility-and-representation`, based on
`research/hilbert-bundle-latent-geometry` @ `1124dec` (which contains the
latent-knob infrastructure plus the HilbNets/DLS findings).

Written **before** any Phase A or Phase B measurement in this round. Phases C–E
will be preregistered in amendments, each written before that phase's first
measurement, because each is conditional on the previous phase's outcome.

---

## 0. Audit of the brief's premises

Three premises were checked against the code before anything was planned. Two
hold. **One does not, and it changes what Phase A must do.**

### 0.1 VERIFIED — the Phase C downstream numbers

`results/hb/hb11_place.parquet` + `hb13_place_analysis.json`:

| | brief | repo | agrees |
|---|---:|---:|:--:|
| `Jᵀ` surf_ratio gain | +0.0621 | +0.0621 | ✓ |
| `Jᵀ` H-bond change | −31.0% | −30.97% | ✓ |
| `Jᵀ` exposed hyd. SASA | +14.2% | +14.24% | ✓ |
| DLS surf_ratio gain | 0.0000 | 0.0000 | ✓ |
| DLS H-bond change | ~unchanged | −0.30% | ✓ |
| DLS exp. hyd. SASA (**"verify from logs"**) | — | **+0.60%** | — |
| random surf_ratio gain | −0.0143 | −0.0143 | ✓ |
| random H-bond / SASA | −2.0% / +0.5% | −1.97% / +0.48% | ✓ |
| DLS physical displacement per unit latent | 0.44% | 0.44% | ✓ |
| decoder Jacobian median κ | ~212 | 212.2 | ✓ |
| canonicalisation map κ | 4.93 | 4.93 | ✓ |

The one item flagged "verify from logs" is **DLS exposed hydrophobic SASA
= +0.60%**, against `Jᵀ`'s +14.24%. Consistent with DLS doing nothing.

### 0.2 VERIFIED — spectral flooring removes 72.5%

`hb12_floor_analysis.json`: gap +0.1636 → +0.0450, change +0.1186
[+0.1033, +0.1352]. Confirmed, **with the standing caveat that this is in the
local χ1 intervention setting only** (κ≈4.9 canonicalisation map), which is
precisely why it did not transfer.

### 0.3 **FALSIFIED PREMISE — "hydrogen-bond counts reduced by ~31%"**

The metric behind every "H-bond" number in this project is
`scripts/audit_structural.py:analyse()`, reached via `a4_projection.contacts()`.
Read directly (lines 95–106), it computes, for residue *i*:

```python
pol = [k for k in POLAR_SC if am[i, k]]        # SIDE-CHAIN polar atoms only
for k in pol:
    for j in neighbours(i):                     # |i-j| >= 3, CB-CB < 12 A
        if any(||X[j, q] - X[i, k]|| <= 3.5 for q in N/O atoms of j):
            part += 1                           # counts RESIDUES, not atoms
```

with `POLAR_SC = [OG, OG1, ND1, ND2, OD1, OD2, NE, NE1, NE2, OE1, OE2, NH1,
NH2, OH, NZ]`, and `N`/`O` backbone atoms verified **absent** from that list.

Therefore the quantity is **not a hydrogen-bond count**. It is a
*side-chain-polar-atom-to-any-polar-atom contact count*, and specifically:

1. **It has no angular criterion at all** — pure 3.5 Å heavy-atom distance. A
   genuine H-bond requires donor–H–acceptor geometry; a 3.5 Å contact at 90°
   is not an H-bond.
2. **Backbone–backbone H-bonds are excluded by construction**, because the
   focal atom must be a side-chain polar atom. All α-helix and β-sheet
   backbone hydrogen bonding — the large majority of a protein's H-bonds, and
   the part that holds the fold together — is **invisible to this metric**.
3. **`|i−j| ≥ 3` excludes** the i→i+2 and closer contacts.
4. It counts partner *residues* per focal atom, so one Ser OH between two
   polar residues scores 2.

**Consequence for the brief.** Task A1 asks to decompose the change into
backbone–backbone, backbone–side-chain and side-chain–side-chain H-bonds. With
the existing metric the backbone–backbone term is **identically zero for all
arms**, so the requested decomposition cannot be performed on it. A1 therefore
*requires* a new, angular, validated H-bond definition, and the headline
"−31%" must be re-measured under it before any of it is interpreted.

This is a measurement-definition problem, not a result, and it is pre-declared
here so that whatever the new definition shows cannot be presented as a
discovery made after the fact.

---

## 1. Phase A — what does the intervention actually damage?

### A-E1. Re-measure the damage under a real H-bond definition

**Hypothesis A-H1.** A substantial part of the recorded −31% is an artifact of
the distance-only, side-chain-only definition. Under an angular definition the
*total* H-bond loss is materially smaller than 31%.

- **Supports:** total H-bond loss (all classes, angular criterion) is less
  than 20% while the legacy metric reproduces ≈−31% on the same structures.
- **Falsifies:** total angular H-bond loss is ≥ 25%, i.e. the legacy metric was
  approximately right by accident.
- **Alternatives:** the new definition could be wrong. Controlled by validating
  it on **natural crystal structures**, where it must recover the known
  ≈0.7–1.2 backbone H-bonds per residue and a helix/sheet pattern, and by
  reporting the legacy metric side by side on every arm.
- **Cheapest next:** none cheaper; this is pure re-analysis of structures that
  cost ~1 decode each to regenerate.

**Definition, frozen now.** Baker–Hubbard-style, heavy-atom donor/acceptor:
donor–acceptor distance ≤ 3.5 Å **and** the angle at the donor
(antecedent–donor–acceptor) ≥ 90°. Applied to all N/O atoms, backbone and
side-chain, with `|i−j| ≥ 2` for backbone–backbone (to admit i→i+4 helical
bonds and exclude trivial neighbours). Identical code path for every arm.

**Primary decomposition:** bb–bb, bb–sc, sc–sc × buried/exposed ×
targeted/untargeted residues × lost/formed. Reported as counts per residue and
as geometry (distance and angle distributions), not binary counts alone.

### A-E2. Structural-quality audit

**Hypothesis A-H2.** The intervention's damage is concentrated in
*objective-adjacent* quantities (side-chain polar contacts, exposed hydrophobic
SASA) and is small in *objective-independent* structural validity (bond
lengths, bond angles, backbone torsion plausibility, clashes, secondary
structure).

- **Supports:** clashes, bond/angle outliers and secondary-structure identity
  change by < 5% relative while the chemistry objective moves by its recorded
  +0.062.
- **Falsifies:** independent validity metrics degrade comparably to the
  chemistry gain.
- **Alternatives:** our validity metrics may be insensitive. Noted as a limit;
  partially controlled by including bond-length/angle terms that the decoder
  has no reason to respect.

Pre-declared: **a reduction in total H-bonds is not interpreted as reduced
stability.** No stability claim will be made from any of these metrics.

### A-E3. Unintended backbone movement

**Hypothesis A-H3.** Because the decoder reconstructs N, C and O from the
latent while only Cα is pinned, latent editing moves backbone atoms, and this
accounts for a substantial share of the damage.

- **Supports:** backbone N/C/O RMSD > 0.1 Å at the recorded operating point,
  and a hybrid structure that keeps the edited side chains on the *original*
  backbone recovers a substantial part of the lost H-bonds.
- **Falsifies:** backbone heavy-atom RMSD < 0.05 Å, i.e. the damage is purely
  side-chain.
- **Alternatives:** hybrids may be chemically invalid. They will be
  connectivity-checked (peptide C–N 1.329 ± 0.1 Å, no new clashes) and used
  **only as diagnostics**, never scored as valid proteins.
- **Cheapest next:** the hybrid is free given the saved structures.

### A-E4. Audit of the DLS failure

**Hypothesis A-H4.** The DLS inactivity is real and correctly explained by the
spectrum mismatch, not by an implementation error.

Checks, all cheap: analytic (autograd) vs finite-difference Jacobian; FD step
sensitivity (ε ∈ {1e-3, 1e-2, 1e-1}); coordinate units (Å vs nm); λ vs λ²
convention; block-diagonal vs full Jacobian; predicted `‖J d‖` vs observed
coordinate RMSD; per-singular-direction decomposition of the update; the
normalization rule.

- **Supports:** predicted and observed displacement agree within ~10%, and the
  update's energy sits in the smallest singular directions.
- **Falsifies:** any check reveals a units, convention or dispatch error.
- **This is not an attempt to rescue DLS.** If an error is found, the Phase C
  conclusion from the previous round is retracted and corrected, and DLS is
  still not developed further.

---

## 2. Phase B — is the chemistry physically achievable at all?

**This is the central experiment.** Fixed sequence, fixed *all* backbone heavy
atoms (not only Cα), fixed length and topology, fixed targets, the same
`surf_ratio` objective and evaluation definitions. Only side-chain torsions may
move.

**Hypothesis B-H1 (primary).** A surf_ratio gain comparable to `Jᵀ`'s +0.062 is
attainable by side-chain conformational change alone, with substantially less
collateral damage.

- **Supports:** some physical-space arm reaches ≥ +0.045 surf_ratio gain (≥ 3/4
  of `Jᵀ`'s) while losing **less than half** as many H-bonds as `Jᵀ` at matched
  achieved gain, and not increasing clashes or buried unsatisfied polars.
- **Falsifies:** no arm exceeds +0.02 gain under valid geometry, across all
  weight settings and all initializations.
- **Alternatives:** a failed search is not physical impossibility. Controlled by
  multiple random initializations, a weight sweep, and a *diagnostic upper
  bound* arm that optimizes chemistry with validity constraints switched off —
  if even the unconstrained arm cannot reach the gain, the limit is the
  sequence/backbone, not the search.
- **Cheapest next:** if fixed-sequence search fails, a clearly separated
  limited-sequence-redesign arm distinguishes conformational from sequence
  limits.

**Hypothesis B-H2.** Ordinary repacking alone does not deliver this objective.
The repo already shows `baseline_repack.py` at a 3.2 Å cutoff is
indistinguishable from natural side-chain *coordination*
(−0.0028 [−0.0076, +0.0023]), but coordination is not surface chemistry.

- **Supports:** plain repacking gives < +0.01 surf_ratio gain.
- **Falsifies:** plain repacking already gives ≥ +0.045 — in which case the
  whole latent-intervention programme was solving an already-solved problem,
  and that is the finding.

### Arms (frozen)

| arm | what it is |
|---|---|
| `P0` | unmodified La-Proteina sample |
| `P1` | the `Jᵀ` latent intervention (Agent 4 / hb11, 30 iters) |
| `P2` | ordinary repacking, `baseline_repack.py`, 3.2 Å cutoff |
| `P3` | targeted side-chain torsional optimization of the objective |
| `P4` | randomized but sterically valid side-chain changes, matched displacement |
| `P5` | diagnostic upper bound: `P3` with validity constraints off |

Fixed-sequence packing (`P2`–`P5`) is reported **separately** from any
sequence-redesign arm; they are never pooled.

### Frozen statistics for all phases

- **Unit of inference: the protein.** Independent cluster counts reported with
  every estimate. Residue-level CIs are never quoted as protein-level evidence.
- Paired bootstrap over proteins, 4000 resamples; Holm correction within a
  hypothesis family.
- **Comparison at matched achieved chemistry gain**, by interpolating each
  arm's own trajectory — not at matched iterations or matched displacement.
- **The DLS trap is a pre-declared failure mode:** an arm that preserves
  structure because it makes negligible physical change is classified as a
  failure, exactly as DLS was. Every arm reports physical displacement
  alongside its chemistry gain, and any arm with < 10% of `Jᵀ`'s displacement
  is reported as inactive regardless of its damage metrics.
- Dose-zero guard (0-iteration/unmodified arms must be bit-identical across
  arms) and coordinate-unit guard (CA–CA ≈ 3.8 Å; the bank's `ca` is in **nm**)
  retained from the previous round, where a units bug invalidated a whole run.
- Arm-dispatch guard retained: no two arms may produce identical outputs.
- Failed optimizations, invalid structures and exclusions counted and reported.
- Exploratory analyses labelled as such, separately from these preregistered
  tests.
- **No claim that matching a natural distribution establishes function,
  stability or experimental designability.**

### Cost control

No ESMFold, no refolding, no large model downloads in Phase A or B. Disk is
under pressure on this machine. Phase A is re-analysis of ~250 cheap decodes.
Phase B is CPU-only torsional search. Costs are estimated before each run and
reported.

---

## 3. What would be novel, and what would not

From the literature review (§11 of the brief):

**Not novel.** Damped least squares (Buss, inverse kinematics). Gradient
projection for multi-objective conflict. Fixed-backbone side-chain packing
(Rosetta, PIPPack, FlowPacker, DiffPack). Surface hydrophobic patch penalties
(Rosetta `hpatch`, `design_hpatch.wts`). Buried-unsatisfied-polar penalties
(Coventry & Baker 2021, 3BOP). Inference-time reward-guided search over
La-Proteina's own latent generator — **Proteina-Complexa already does this**,
with beam search and Feynman–Kac steering, and explicitly does not require a
differentiable reward. Any "guided latent search" proposal from this project
must be positioned against Proteina-Complexa, not presented as new.

**Potentially novel.** A quantified decomposition of where chemical
controllability fails in a *partially latent* protein generator — separating
decoder representation capacity, encoder inference, the flow model's
conditional sampling, and local latent accessibility, using the autoencoder's
own reconstruction as the reference. The general phenomenon (aggregate-posterior
/ prior-hole mismatch, reconstruction quality exceeding sample quality) is
well established in the VAE literature; what is not established is a
measurement of it for a partially latent protein generator, with chemistry as
the probe. **That is a diagnosis, not a method**, and it is the only novelty
this round will claim.

---

## 4. Decision rule, fixed in advance

Outcomes A–E as defined in the brief. The mapping from evidence to outcome is
fixed now:

- Phase B fails (no valid physical improvement) → **Outcome E**, and Phases C–E
  are not run.
- Phase B succeeds, Phase C retains the improvement, Phase E finds accessible
  directions → **Outcome A**.
- Phase B succeeds, encoder loses it, latent fitting recovers it → **Outcome B**.
- Phase B succeeds, neither encoder nor latent fitting recovers it →
  **Outcome C**, stated with the explicit caveat that optimization failure is
  not excluded.
- Phase B and C succeed and generated latents differ systematically from
  encoded-improved/encoded-natural latents under *conditional* comparison →
  **Outcome D**, contingent on the anti-circularity control: a shift that
  follows by construction from the objective is not evidence about the flow
  model.

Multiple outcomes may coexist; relative contributions quantified where the
evidence permits. **No positive outcome will be forced.** If the honest answer
is that the objective itself is a poor proxy, that is Outcome E and it will be
reported as the result.

---

# Amendment 1 — Phases C, D and E

Written before any S\*-based encode–decode measurement. Phase B's outcome was
**not** yet read when this was written; the Phase C design below is therefore
stated conditionally, with its gate fixed in advance.

## A1.0 Disclosure: what was already measured

`cf7_cycle.py` ran **before** this amendment. It measured two things, and they
must be accounted for differently:

1. **The cycle's noise floor** — how much `D(X, E(S))` differs from `S` for
   structures that already existed (`p0`, one cycle, two cycles, natural
   crystals). This is a property of the frozen autoencoder, not an outcome of
   any hypothesis here, and it was run because **if the cycle's own effect
   exceeds the improvement we want to detect, Phase C has no resolution** and
   should not be run at all. Treating this as exploratory and prior.
2. **`R_F` for the `jt30` structure through one cycle.** This *is* a Phase
   C2-style measurement, on the only "improved" structure that existed before
   Phase B. It is declared **exploratory**, it is reported as such, and it does
   **not** count as the confirmatory test of C-H1 below.

The C-H1/C-H2 hypotheses are stated against **Phase B's** `S*` structures,
which did not exist when `cf7` ran.

## A1.1 Phase C gate

Run Phase C only if Phase B yields `S*` with **(a)** a surf_ratio gain whose
protein-level CI excludes zero and whose point estimate is ≥ +0.02, and
**(b)** no degradation in clashes or buried unsatisfied polars versus `P0`.
If the gate fails, the classification is **Outcome E** and Phases C–E are not
run. Recorded here so the gate cannot move.

**C-H1.** The improvement survives the frozen encoder and decoder:
`R_F ≥ 0.5` under the paired cycle-controlled form, with the protein-level CI
on the **absolute** numerator excluding zero.

- **Supports:** `R_F ≥ 0.5` and the absolute improvement
  `F(D(X,E(S*))) − F(D(X,E(S0)))` has a CI excluding zero.
- **Falsifies:** the absolute numerator's CI spans zero, i.e. nothing survives.
- **Interpretation guard:** `R_F` is only reported when the denominator
  `F(S*) − F(S0)` is itself ≥ +0.02 with a CI excluding zero. A ratio with a
  small or noisy denominator is uninterpretable and will be withheld, not
  reported with a caveat. **Absolute changes are the primary evidence.**
- **Alternatives:** the encoder's input preprocessing could differ from
  training. Controlled by the C1 audit (units, centering, masks, determinism
  — all verified exactly) and by the natural-protein reconstruction arm, which
  bounds how well the cycle can do on *any* realistic structure.

**C-H2 (C3, only if C-H1 fails).** Latent fitting recovers what the encoder
loses: `z_fit = argmin_z L(D(X,z), S*)`, initialised from `z0`, `E(S*)` and
`E(S0)`, fixed budget, same loss for every initialisation.

- **Encoder bottleneck (Outcome B):** `z_fit` reconstructs the improvement
  while `E(S*)` does not.
- **Decoder limitation (Outcome C):** neither does — stated **with** the
  caveat that optimization failure is not excluded. Failure of a fitting
  procedure is not a proof of impossibility and will not be described as one.

## A1.2 Phase D

Only if the improvement is representable. `δz_total = E(S*) − z0` versus the
cycle-controlled `δz_correction = E(S*) − E(S0)`; both reported, never conflated.

**D-H1.** Corrections are smoothly accessible: decoding `z(t)` along the path
shows monotone chemistry gain with no intermediate worse than both endpoints
on validity.

**D-H3 (the distribution hypothesis).** Generated latents differ
systematically from latents of realistic/improved structures **under
conditional comparison** (matched residue identity, local environment,
backbone geometry) — not from marginal PCA.

- **Anti-circularity control, binding:** the comparison must also hold for
  **encoded natural proteins and encoded repacked structures**, which were not
  produced by our objective. A shift seen only for `E(S*)` is a shift our own
  objective constructed and is **not** evidence about the flow model. Declared
  now because this is the easiest place in the whole project to fool oneself.

## A1.3 Phase E

Diagnostic only. `g_F = ∇_z F`, `g_H = ∇_z H` with `H` chosen from Phase A's
findings — so **not** a raw H-bond count, since Phase A shows the legacy count
is dominated by angle-free side-chain contacts and that backbone–backbone
bonding is what actually holds the fold. `H` will combine peptide-bond geometry
(`cn_bad`, which Phase A showed *does* degrade), clashes, and buried
unsatisfied polars.

**E-H1.** Meaningful attainable chemistry remains after projection:
`g_safe = g_F − (g_Fᵀg_H/‖g_H‖²)g_H`, applied only where the gradients
conflict, with near-zero `‖g_H‖` handled by skipping the projection.

- **The DLS trap, pre-declared again:** if projected directions preserve
  structure only by producing negligible physical displacement, that is a
  **failure**, classified exactly as DLS was. Every projected arm reports its
  physical displacement, and the comparison against the unprojected direction
  is made at **matched achieved chemistry gain**, never at matched latent norm.
- Linear predictions validated against actual decoder interventions before any
  conclusion is drawn from them.
- No iterative constrained optimizer will be built unless these diagnostics
  show meaningful local feasibility.

---

# Amendment 2 — Phase B re-run after an invalid first attempt

## A2.0 What went wrong

The first Phase B run (`cf5_phaseB.py`, `results/cf/cf5_phaseB.parquet`) is
**invalid and is retained only as a documented failure**. Its validity penalty
evaluated `clash_score` on a **strided subset of residues (every 4th)**, which
I had labelled "a cheap proxy". That left **74%** of the structure unpenalised,
and the greedy rotamer search exploited it:

| | P0 | P3 | P5 (unconstrained) | natural |
|---|---:|---:|---:|---:|
| surf_ratio | 0.496 | 1.33 | **1.41** (max 1.70) | 0.59–0.69 |
| clash (reported metric) | 0.034 | 0.52 | **0.70** (max 2.02) | 0.002 |

A surf_ratio of 1.4 against a natural 0.6, bought with a 20× clash increase,
is metric gaming, not feasibility. The `P4` "sterically screened random" arm
used the same strided screen and is invalid for the same reason (clash 0.19).

**The generalisable lesson, recorded because it nearly produced a false
positive:** a search objective must be evaluated on exactly the quantity the
report will show, over the whole structure. A subsampled penalty is an
invitation, and a greedy search will accept it.

`cf_clash.py` now computes clash and near-contact counts over every atom pair,
**validated to match `a4_projection.geom` exactly** (0.015625 vs 0.015625;
0.937500 vs 0.937500), at 21.7 ms.

## A2.1 Corrected design, frozen before the re-run

Validity becomes a **hard rejection constraint**, not a soft penalty, so no
weight can be traded against structural validity:

a move is admissible iff `clash ≤ clash_cap` **and** `hb_total ≥ hb_floor`,
both evaluated on the whole structure.

| level | clash_cap | hb_floor | meaning |
|---|---|---|---|
| `C0` | `clash₀` | `hb₀` | no worse than the start on either |
| `C1` | `clash₀ + 0.01` | `0.98·hb₀` | marginal slack |
| `C2` | `clash₀ + 0.03` | `0.95·hb₀` | moderate slack |
| `C3` | ∞ | 0 | unconstrained diagnostic upper bound |

`C3` is **not** a candidate method. It exists to bound what rotamer choice can
reach when validity is ignored, and its first run already showed that bound is
reached by wrecking the structure.

## A2.2 A second objective arm, from the brief's own warning

The brief says: *"Do not treat increased hydrophobic exposure as inherently
beneficial."* The first run demonstrated why — `surf_ratio` is **unbounded
above** and maximising it walks past natural values to 1.4. Agent 4's
intervention never revealed this because it was too small to reach the regime.

So a second arm, `T`, maximises `min(surf_ratio, 0.649)` — the AFDB natural
value — i.e. it treats natural chemistry as a **target to match, not a
quantity to maximise**. Both arms are reported. This is a deviation from
"optimise the same objective as Agent 4" and is declared as such: the
unmodified objective is still run (`C0`–`C3`), and `T` is reported beside it.

**Pre-declared interpretation.** If the constrained arms cannot reach `Jᵀ`'s
+0.062 while the unconstrained arm overshoots natural by wrecking validity,
the honest reading is **Outcome E — the objective is an inadequate proxy** —
and not "physical space cannot do it".

## A2.3 Analysis bugs found in `cf6`, fixed before re-reading

1. **`B-H2` verdict logic was inverted.** It declared repacking "DELIVERED" the
   objective from a gain of **+0.0277 with CI [−0.0343, +0.1121], p = 0.518** —
   an estimate indistinguishable from zero. The test now requires the CI lower
   bound to exceed the minimum effect, not the upper bound to fall below it.
2. **Index misalignment** produced `NaN` gains for three of the five weights
   (`sel` was re-indexed by `idxmax` while `base_sr` was not).
