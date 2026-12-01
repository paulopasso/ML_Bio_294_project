# T4 — the metric module

`latentrot/metrics.py`. Unit tests: `scripts/test_metrics.py`, 23 assertions,
all passing. Every function takes a decoded structure and its native
counterpart and returns a flat dict of scalars, so one row of
`results/*.parquet` is a dict merge and no metric is ever computed only in
memory.

Three of these tests are worth naming, because each caught a real error while
this module was being written:

- A hand-placed "plausible" leucine put CG 2.19 Å from its own backbone C.
  The clash metric reported it, correctly — that is a genuine 1-4 contact.
  The isolated-residue test now uses a real leucine from 1UBQ, so the claim
  under test is the one that matters: *a physically valid side chain scores
  zero*.
- OpenFold's `rigid_group_atom_positions` are expressed **per rigid group, in
  each group's own local frame**. Stacking them into one coordinate array
  superimposes three frames and produces a 2.9 Å self-overlap. They are usable
  for the ideal-Cβ check (N, CA, C, CB are all in group 0) and not for
  anything spanning χ1.
- An early version of the clash exclusion dropped *every* intra-residue pair.
  That is conservative for leucine, which has no 1-5 pairs, but it would have
  silently hidden MET's CE colliding with its own N — exactly the kind of
  self-intersecting side chain a conditional-mean decoder can produce. The
  exclusion is now per pair on the real covalent graph.

## Provenance of the reference tables

| table | source | used for |
|---|---|---|
| bond lengths and angles, per residue type, with σ | Engh & Huber, via the vendored `openfold/resources/stereo_chemical_props.txt` | `geometry_validity` z-scores |
| covalent bond graph | the same table | clash exclusion, all 21 types |
| peptide bond C(i)–N(i+1) | `residue_constants.between_res_bond_length_c_n` = 1.329 Å (trans), σ 0.014 | `peptide_bond_z` |
| van der Waals radii | MolProbity/Reduce: C 1.70, N 1.55, O 1.52, S 1.80 Å; asserted equal to `residue_constants.van_der_waals_radius` at import | `clashes` |
| rotamer wells | penultimate rotamer library (Lovell et al., *Proteins* 40:389, 2000) | `rotamers.classify` |
| max-ASA | Tien et al. 2013 theoretical | relative SASA |

Taking the geometry table from the vendored OpenFold rather than hand-copying
a subset means every side-chain z-score here is a real Engh–Huber z-score for
that residue type, with that type's own σ, and there is no table whose values
rest on this project's say-so.

## Definitions

### 1. `rotamer_state` — χ angles and class
χ1 = N-CA-CB-CG, χ2 = CA-CB-CG-CD1 for leucine, IUPAC sign convention, degrees
in (−180, 180]. Reuses `latentrot/rotamers.py` unchanged, so a class here and
a class in `results/ceiling.parquet` cannot disagree.

**Two labels, both always kept.** `rotamer` is the nearest library well,
accepted only if *every* χ is within ±40° of it, else `outlier`. `bin` is the
staggered p/t/m string (p = [0,120°), t = |χ| ≥ 120°, m = [−120°,0)), which is
a partition of the torus and never fails. The ±40° half-window is just under
half the ~120° spacing between staggered χ1 wells, so two classes differing in
one χ cannot both accept the same side chain.

Keeping both is what makes the smearing analysis possible: a side chain at
χ = (−121°, 120°) has a perfectly well-defined bin (`tt`) and is 45° from the
nearest well, i.e. `outlier`. An edit that moves the bin without landing in a
well has pushed the side chain across a boundary rather than into a state.
`mode_dist` — the largest per-χ deviation from the nearest well — is the
continuous version of that and is reported at every dose.

### 2. `backbone_displacement`
- `bb_rmsd_NCO` (Å): RMSD over N, C, O at the edited residue. Cα is excluded
  because it is copied, not predicted.
- **Cα invariance is asserted, not assumed.** The function raises if any Cα
  moved by more than 10⁻³ Å. Measured round-off is 1.8×10⁻⁶ Å, so the
  tripwire sits three orders of magnitude above the noise: it catches a wiring
  mistake, not a precision limit. The whole "backbone held fixed" claim rests
  on this one line.
- `cb_dev` (Å): distance from the native Cβ. `cb_dev_ideal` (Å): distance from
  the position the *decoded* backbone implies, via the standard
  AlphaFold/trRosetta construction — the MolProbity CBETADEV quantity, which
  does not need the native side chain to exist. Flagged an outlier above
  0.25 Å.
- `phi_shift`, `psi_shift` (°): wrapped |Δφ|, |Δψ| at the edited residue;
  `*_nb` is the maximum over the ±2 neighbours.

### 3. `geometry_validity`
Engh–Huber z-scores, `|z| = |measured − ideal| / σ`, for every bond and bond
angle of the residue whose atoms are present. Reported as max and mean |z|
over bonds and over angles separately, and again restricted to side-chain
bonds (`bond_z_max_sc`, `angle_z_max_sc`) — a decoder that places the backbone
well and the side chain badly is a different failure from one that does both
badly.

**This is the function that catches the trap.** The decoder emits a
conditional mean over a factorized unit-variance Gaussian, so it can produce a
side chain that lands inside a rotamer window while being covalently
impossible. A rotamer-class rate reported without these z-scores beside it is
not a measurement of conformation.

`cb_improper` is the N-C-CA-CB improper dihedral, which fixes the L-amino-acid
chirality; `cb_chirality_ok` is its sign.

### 4. `clashes`
MolProbity-style. For each heavy-atom pair,
`overlap = r_vdw(a) + r_vdw(b) − d(a,b)`; `n_clashes` counts
`overlap > 0.4 Å` and `max_vdw_overlap` records the largest.

Exclusions, and why they are what they are:

- **Inside the edited residue**, pairs at covalent graph distance ≤ 2 (bonded
  and 1-3) are excluded, per pair, on the real topology for that residue type.
  1-4 and longer pairs are counted, which is MolProbity's rule and which is
  what lets a self-intersecting side chain register.
- **Across residues**, nothing is excluded. The shortest covalent path from a
  side-chain atom to any atom of another residue is 1-4 or longer, so there is
  no bonded or 1-3 pair to exclude. This is stated rather than assumed because
  it is the kind of thing that is easy to get wrong in the other direction, by
  excluding the sequence neighbours wholesale and so hiding a real backbone
  collision.

No MolProbity or Phenix binary is available in this environment, so the
independent clashscore the plan asks for as a second measure is **not**
reported. The geometry z-scores are an independent check of a different kind
(covalent rather than steric), and the native baseline below is what makes the
clash numbers interpretable.

`clash_partner_resi` records which residue the worst overlap is against, which
is what distinguishes "the side chain hit its own backbone" from "it hit the
protein".

### 5. `rotamer_outlier`
Per residue, `decoded_rotamer == "outlier"`. `rotamer_outlier_fraction`
aggregates over a structure, with unclassifiable residues (ALA, GLY, PRO)
excluded from the denominator rather than counted as non-outliers — the
all-ALA unit test pins that behaviour.

## Reference distributions

Both reference columns are computed with these same functions, on the same
residues, and are printed by `analysis/baselines.py` into
`results/summary/baselines.csv`:

- **native** — the deposited crystal structure. A real 2.0 Å structure has
  nonzero clashes and nonzero geometry z-scores; "the edit introduced no
  clashes" means nothing without this column.
- **reconstruction** — the unedited round trip, α = 0, which is T1's ceiling
  row. This is the floor for every edited number, because it contains
  everything the autoencoder costs before any steering happens.

Every T3 number is reported against both, never as a bare absolute. The α = 0
row is present in every sweep for every residue, so the comparison is paired
per residue rather than against a pooled average.

The measured values are in [T1_ceiling.md](T1_ceiling.md) §baselines and in
`results/summary/baselines.csv`.
