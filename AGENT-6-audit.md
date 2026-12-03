# Agent 6 — independent adversarial audit

Branch `latent-knob`. I am the auditor: my job is to break the other arms'
claims, not to confirm them. Everything below the pre-registration line was
written **before** I ran any measurement, and is committed separately from the
results so the order is checkable in `git log`.

Scope: targets A (circular metrics), B (headline claims), C (statistical
artifacts), D (unfair comparisons), E (implementation errors) of my brief.

---

## 0. PRE-REGISTRATION (written before any number was computed)

### 0.1 My own implementations, and what counts as "independent"

I reimplement each metric from the primary data (PDB files on disk,
`results/*.npz` banks) without importing any project metric code. Specifically:

| quantity | project implementation | mine (must be independent) |
|---|---|---|
| SASA | `mdtraj.shrake_rupley` | `Bio.PDB.SASA.ShrakeRupley` |
| RSA denominator | `laprot.constants.MAX_ASA` | Tien et al. 2013 theoretical table typed in by hand, then diffed against theirs |
| structure parsing | `laprot.features.load_atom37` | my own PDB ATOM-record parser |
| patch clustering | hand-rolled BFS in `diag_hydrophobic_patches.patches` | `scipy.sparse.csgraph.connected_components` |
| bootstrap | `ci()` helpers in each script | my own, protein-level, seeded separately |

Importing `laprot.constants.ATOM37` (an atom-name ordering) and
`openfold.residue_constants.restype_atom37_mask` (which atoms a residue type
has) is unavoidable and is *data*, not metric logic. I diff the MAX_ASA table
against the published values rather than trusting it.

### 0.2 Controls with a direction known in advance from biology

A null whose value is known from construction is not enough — that is what
let the rho = 0.821 artifact through. Each control below has a direction fixed
by biology or by geometry before I look at the output. **Gate: all must pass,
or my own implementation is the thing that is broken and no verdict below it
is readable.**

- **C1 (positive, inflation).** Scaling a real structure's coordinates by 1.5x
  about its centroid must *raise* the exposed-hydrophobic fraction, because
  every residue becomes solvent-exposed. Expected direction: up, strongly.
- **C2 (negative, sequence shuffle).** Permuting the sequence labels onto a
  fixed structure must collapse the burial/hydrophobicity odds ratio toward
  1.0. Expected: OR -> ~1.
- **C3 (negative, patch shuffle).** Permuting *which* exposed residues are
  hydrophobic, holding the count and the burial profile fixed, must *reduce*
  the largest patch in real proteins. Expected: real > shuffled.
- **C4 (positive, patch geometry).** Synthetic point sets with hand-computed
  single-linkage answers, including the 8.0 A cutoff exactly on the boundary
  and at 8.01 A.
- **C5 (positive, burial sign).** Buried residues must be more hydrophobic
  than exposed ones in experimental structures. This is the strongest known
  sign in the whole subject; failing it means the RSA pipeline is wrong.
- **C6 (negative, hydrophobic relabel).** Declaring a *random* 9-of-20 residue
  set "hydrophobic" must collapse `surf_ratio` toward 1.0 in every arm,
  including generated. If generated's low `surf_ratio` survives a random
  relabelling, the metric is reading composition, not chemistry.
- **C7 (positive, SASA cross-validation).** My Biopython SASA must agree with
  mdtraj's to within 5% mean relative error per residue on >= 10 real
  structures. Disagreement beyond that invalidates my reimplementation, not
  theirs.

### 0.3 Reproduction verdicts — thresholds fixed now

For each headline claim I state in advance what counts as reproduced. I use
the *claim's own* units.

| claim | claimed | REPRODUCED if | FAILS if |
|---|---|---|---|
| R1 P(largest exposed hyd patch >= 6), generated bank | 0.025 (2/80) | my estimate within +/- 0.05 absolute | outside, or the bank's own n differs |
| R2 same, crystal / AFDB | 0.378 / 0.656 | each within +/- 0.08 absolute | outside |
| R3 `surf_ratio` LD1 / crystal / AFDB | 0.16 / 0.59 / 0.65 | each within +/- 0.08, and LD1 < both with a protein-level bootstrap CI excluding both | the ordering breaks, or LD1's CI overlaps a natural arm |
| R4 ProteinMPNN fixed-backbone split | ~43% assignment / ~57% backbone | my recomputed split within +/- 12 percentage points **and** the qualitative claim "backbone >= assignment" holds | the split crosses 50/50 the other way, or the MPNN-on-crystal control (0.6122 vs native 0.6051) fails |
| R5 functional-site enrichment | OR 2.385 [1.918, 2.925] | a *pooled* (Mantel-Haenszel) OR with no protein dropped, CI excluding 1.0, point estimate within +/- 0.6 | pooled OR CI includes 1.0, or the point estimate moves by > 0.6, or it does not survive RSA stratification |
| R6 noise effect | 6/30 vs 0/30, Fisher p = 0.0237 | exact counts reproduce from the cached samples and p within +/- 0.01 | counts differ by >= 1 in either arm |

### 0.4 Pre-stated adversarial tests (I say what would falsify, before looking)

- **A1 circularity of RSA.** RSA is computed from side-chain atoms, so any arm
  that changes side chains changes its own denominator. **Test:** recompute
  every headline arm with a *backbone-only* RSA (N, CA, C, O, CB only — the CB
  position is fixed by backbone geometry and carries no identity information)
  and with the identity-free CB-neighbour-count burial. **The claim fails if
  the LD1 deficit disappears or halves under either identity-free burial.**
- **A2 the MPNN arm's burial denominator.** In
  `exp_correction_noise.py::measure`, if the SASA numerator and the MAX_ASA
  denominator come from different sequences, the MPNN comparison arm is
  mis-measured. **Test:** recompute the MPNN arm with a consistent
  (backbone-only) burial for *all* arms. **Material if the MPNN arm's
  `surf_ratio` or P(>=6) moves enough to change the Fisher verdict or the
  "noise beats MPNN" ordering.**
- **A3 length and n matching.** Patch size grows with surface area. **Test:**
  compare each arm's L distribution, and recompute R1/R2 restricted to a
  common L window. **Material if the deficit shrinks by more than half.**
- **A4 arithmetic-mean-of-ratios.** `surf_ratio` and the functional OR are
  both ratios averaged across proteins. The mean of a ratio is not the ratio
  of means and is upward-biased by small denominators. **Test:** recompute
  both as pooled/aggregate statistics and as geometric means.
- **A5 zero-cell selection.** `exp_functional_sites.py` keeps a protein only
  if `min(a,b,c,d) > 0`. That drops proteins with *no* functional exposed
  hydrophobic — precisely the evidence against enrichment. **Test:**
  Haldane-Anscombe (+0.5) on all proteins.
- **A6 the burial confound in the functional claim.** Ligand pockets are
  concave, so functional "exposed" residues may simply be *less* exposed than
  non-functional ones. Hydrophobicity rises as RSA falls. **Test:** stratify
  the functional/non-functional comparison inside narrow RSA bands, and report
  the two groups' RSA distributions. **The functional claim fails if the
  enrichment vanishes within RSA bands.**
- **A7 tune-on-seed-0 discipline.** Check in code and in git history whether
  any arm's configuration was chosen using seeds 1 or 2.
- **A8 pairing.** `mpnn_redesign` is built from the *same* backbones as
  `baseline`, so the two arms are paired, yet Fisher's exact (an unpaired
  test) is used. **Test:** McNemar / exact binomial on discordant pairs.
- **A9 bootstrap unit.** Confirm every reported CI resamples proteins, not
  residues.
- **A10 altloc / hydrogen leakage.** `exp_functional_sites.py::Keep.accept_atom`
  reads `a.element != "H" and not a.is_disordered() or True`, which by Python
  precedence is always `True`. **Test:** whether hydrogens or duplicate altloc
  atoms reach the SASA calculation, and the measured effect on RSA.

### 0.5 What I will NOT claim

- I will not call a design concern a bug.
- I will not report a bug without a measured impact, or an explicit statement
  that I could not measure it.
- A claim that reproduces gets one line and no further commentary.

---
