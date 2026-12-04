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
