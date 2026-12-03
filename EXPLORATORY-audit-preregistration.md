# Pre-registration: comprehensive audit of LD1's structural deficiencies

> Written and committed **before** the audit was run. The reason is concrete:
> in the previous round a clash cutoff of 3.0 A gave "repacking leaves 17% of
> coordination unrecovered" and 3.2 A gave "indistinguishable from natural".
> Choosing that number after seeing the answer would have produced whichever
> conclusion was wanted. Every threshold below is fixed here, with its source,
> and the audit reports whatever it finds against them.

## Populations

| arm | n | construction | what a difference means |
|---|---|---|---|
| `experimental` | ~90 | cached RCSB crystals, 40-320 residues, standard 20 aa | ground truth |
| `ae_recon` | ~90 | **the same** structures encoded then decoded | AE round-trip error, **paired** with `experimental` |
| `generated` | 80 | existing LD1 bank, `results/knob_samples.npz` | AE error + generation error |
| `repacked` | 80 | **the same** samples, greedy chi1 repack | **paired** with `generated` |

The decomposition this licenses, stated in advance:

* `experimental` vs `ae_recon` (paired) = **autoencoder** deficiency
* `ae_recon` vs `generated` (unpaired, needs controls) = **generation** deficiency
* `generated` vs `repacked` (paired) = **what repacking fixes**
* `experimental` vs `repacked` = **what survives repacking**

No new correction method is to be developed in this round.

## Fixed thresholds

Chosen from standard practice, not tuned. Any sensitivity analysis is declared
here in advance and reported whatever it shows.

| quantity | threshold | source / note |
|---|---|---|
| hydrogen bond | heavy-atom donor-acceptor <= **3.5 A** | conventional; atom37 carries **no hydrogens**, so this is distance-only and the angular criterion is unavailable. Declared as a limitation, not worked around. |
| salt bridge | carboxylate O to basic N <= **4.0 A** | conventional |
| hydrophobic contact | side-chain C to C <= **5.0 A** | conventional |
| buried | RSA < **0.25** | the project's existing `buried` definition in `laprot/features.py` |
| near-clash (pairs) | side-chain min distance < **3.0 A** | as used in `diag_packing2.py` |
| coordination clash penalty | overlap below **3.2 A** | as fixed in `diag_coordination.py`. **Declared sensitivity: 3.0 A also reported.** |
| rotamer outlier | chi1 > **40 deg** from the nearest of -60/180/+60 | fixed here; not Dunbrack-exact, and not a MolProbity rotamer outlier |
| repack configuration | **3 passes, 3.2 A cutoff, seed 0** | fixed here so the repack arm cannot be re-tuned |
| bootstrap | **4000 draws, resampling PROTEINS** | residues and pairs within a protein are not independent |
| triples | 3 residues mutually within **8 A** CB-CB, pairwise `|i-j| >= 3` | extends the pair criterion unchanged |

## Metrics

1. **Torsions chi1-chi4.** Marginal `P(well | aa)` per torsion, mean total
   variation against `experimental`, computed per residue type so composition
   is controlled. Reported per torsion index, with n, because chi3/chi4 exist
   for few residue types and will be underpowered.
2. **Pairwise coordination.** `C_clash` from `diag_coordination.py`, with its
   independence null.
3. **Higher-order coordination.** The same construction on **triples**: 27
   well combinations, scored by total pairwise overlap, alternatives drawn from
   the arm's own marginals. Null is the same independent redraw.
4. **Hydrogen bonds.** Side-chain-involving donor-acceptor pairs per residue,
   and the recognised red flag: **buried unsatisfied polar atoms** (buried
   side-chain N/O with no partner within 3.5 A).
5. **Salt bridges.** Count per residue, and **buried unpaired charges**
   (buried charged side chain with no counter-ion within 4.0 A).
6. **Hydrophobic packing.** Hydrophobic contacts per hydrophobic residue, and
   **exposed hydrophobic fraction** (hydrophobic residues with RSA >= 0.25).
7. **Sequence-structure compatibility.** Burial-hydrophobicity association:
   the odds ratio that a hydrophobic residue is buried. A structure whose
   sequence does not match its fold loses this association. No inverse-folding
   model is installed, so this stands in for one and is labelled as such.
8. **Conformational diversity.** Rotamer entropy per residue type, and
   within-arm structural diversity. Repacking must not collapse it.
9. **Covalent geometry.** Bond-length and bond-angle deviation against
   `results/sidechain_geometry.npy`; backbone omega planarity; Ramachandran
   favourability.

## Validity gates, pre-registered

* **G-A (attribution).** A metric may only indict *generation* if `ae_recon`
  is close to `experimental` on it. Where the AE itself fails a metric, that
  metric cannot separate generation from reconstruction, and no such claim is
  made.
* **G-B (positive control).** Any coordination or dependence metric must read
  its null value on the constructed independence null. A metric failing this
  is reported as broken and its numbers are not interpreted.
* **G-C (power).** Any metric with fewer than ~5 events per protein on average
  is declared underpowered; n is always reported and no conclusion is drawn
  from a comparison of two near-zero counts.
* **G-D (matching).** Where arms differ in composition or pair geometry,
  comparisons are stratum-reweighted to the `experimental` distribution.
  Unweighted numbers are shown alongside so the effect of weighting is visible.
* **G-E (no retrospective thresholds).** The table above is final. If a result
  depends on a threshold, that is reported as a sensitivity, not resolved by
  picking the better value.

## Hypothesis under reassessment

> LD1 insufficiently learns spatial dependencies between residues.

Previous evidence for: pairwise coordination at ~50% of natural with the AE at
99%. Previous evidence against: LD1's **marginals** are also wrong (TVD 0.126
vs a 0.017 floor), so "dependencies specifically" was already too narrow.

The audit challenges it three ways: (a) if marginal and per-torsion errors
account for most of the gap, the dependency framing is wrong; (b) if the
deficiency appears equally in metrics that involve **no** inter-residue
dependence (covalent geometry, single-residue torsions), it is a general
fidelity problem rather than a coordination problem; (c) if repacking restores
every dependency metric, the deficiency is real but solved.

## Expected outcome if the null is true

If LD1's only problem is already solved by repacking, then `repacked` is
indistinguishable from `experimental` on every metric except the marginals,
and the honest report is that there is no unsolved problem. That conclusion is
to be stated explicitly rather than hedged.

---

# Addendum: pre-registration of the adversarial implementation audit

Written before the audit below was run. Two scoring errors already occurred in
this project (a min-distance coordination score that rewarded separation, and a
clash cutoff that flipped a conclusion), so the audit is treated as a test that
the findings can FAIL, not as a formality.

## What would invalidate each headline finding

| finding | invalidated if |
|---|---|
| burial/hydrophobicity odds ratio 29.2 vs ~4.3 | an independently implemented SASA (Biopython Shrake-Rupley, not mdtraj) moves the generated odds ratio below ~10, or the gap vanishes once composition is matched |
| exposed hydrophobic fraction 0.135 vs 0.337/0.455 | reproduced below 2x the natural value with independent SASA |
| 57x fewer chi1 rotamer outliers | an independently computed chi1 (explicit vector algebra, not `laprot.features.dihedral`) disagrees with the stored chi1 by more than 0.1 deg on any residue |
| repack destroys 42% of H-bonds | a donor/acceptor-aware H-bond definition (not the distance-only N/O-to-N/O count) shows a drop smaller than 15% |
| hydrophobic contacts 3.17 vs 2.04 | explained by missing side-chain atoms in the crystal arm |

## Primitives that must pass exact synthetic tests

`dihedral` on constructed quadruples with known answers; the chi1 rotation
operator (rotating by d degrees must change chi1 by exactly d and must move no
backbone atom); `rotamer_state` at well centres and at bin boundaries; the
saturating clash penalty at exactly the cutoff; RSA of a lone residue in
vacuum, which must be ~1.

A primitive failing any of these voids every result that depends on it, and the
dependency is to be stated rather than patched over.

## Why the earlier bugs escaped, and the strengthened check

The min-distance score escaped unit-level checking because **no unit test can
catch a mis-specified objective**: the score was computed correctly and meant
the wrong thing. What caught it was gate G2, a *semantic* control requiring
natural proteins to beat the null. The lesson is that every new statistic needs
a positive control whose expected direction is known in advance from biology,
not only a null whose expected value is known from construction. A null alone
reads 0.5 whether or not the score means anything.

Accordingly this audit adds, for each metric, a **known-sign biological
control** -- a manipulation whose effect direction is not in doubt -- and a
metric that fails it is reported as broken.
