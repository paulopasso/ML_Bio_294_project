# Research log: chemical feasibility and representation

Branch `research/chemical-feasibility-and-representation`, worktree
`/private/tmp/claude-501/s/763464698222/scratchpad/chemfeas`, based on
`research/hilbert-bundle-latent-geometry` @ `1124dec`.

Environment: CPU only, macOS. `.venv`, `checkpoints`, `data`, `vendor/*`
symlinked from the main checkout and gitignored. Disk is under pressure on this
machine, so no model downloads.

---

## Setup

`git worktree add -b research/chemical-feasibility-and-representation`. One
mistake worth recording: symlinking `results/a4_samples.npz` from the main
checkout clobbered a **tracked** file (git reported a type change `T`). Reverted
with `git checkout --`; `results/` is tracked in this repo and must not be
symlinked. Only the gitignored heavy directories are.

## Verification of the brief's premises

Every number in §2 of the brief was checked against
`results/hb/hb11_place.parquet`, `hb13_place_analysis.json`,
`hb12_floor_analysis.json`. All reproduce. The one item marked "verify from
logs" — DLS exposed hydrophobic SASA — is **+0.60%**, against `Jᵀ`'s +14.24%.
Details in `PREREG-chemical-feasibility.md` §0.1.

**One premise did not survive.** See below.

---

## Experiment 1 — the H-bond definition (`cf_hbond.py`, `cf2_validate_hbond.py`)

### Why

The brief's A1 asks for a decomposition into backbone–backbone,
backbone–side-chain and side-chain–side-chain H-bonds. Reading
`audit_structural.analyse` showed that is impossible on the existing metric:
its focal atom must be in `POLAR_SC`, a list of 15 side-chain atoms with
backbone `N` and `O` verified absent, so **backbone–backbone bonding is
identically zero for every arm**. The metric also has **no angular criterion**
and counts partner *residues* per focal atom. It is a side-chain polar contact
count, not an H-bond count — and it is the source of every "H-bond" number in
the project, including the −31% headline.

### First attempt, which failed

Heavy-atom criterion: donor–acceptor ≤ 3.5 Å plus
angle(antecedent–donor–acceptor) ≥ 90° for all donors. **Rejected by its own
validation** on 30 natural crystal structures:

- backbone–backbone separation spectrum peaked at **|i−j| = 2**, not the
  α-helical i→i+4;
- removing the angular term changed the count by only **+3.1%**, i.e. the
  criterion was barely filtering anything.

A 90° cut on the heavy-atom antecedent angle is far too permissive. Recorded
here rather than quietly replaced.

### What is implemented now

Two cases, split by how well the hydrogen's position is determined:

- **Backbone N–H donors:** construct the amide hydrogen,
  `H = N + 1.01·unit(−(unit(C_prev−N) + unit(CA−N)))`, then require
  donor–acceptor ≤ 3.5 Å and **angle(N–H···A) ≥ 120°**.
- **Side-chain donors** (rotatable hydroxyls, planar-ambiguous amines): the
  hydrogen cannot be placed reliably, so the heavy-atom surrogate
  **angle(antecedent–D–A) ≥ 110°**.

Cross-checked against the **Kabsch–Sander (DSSP)** electrostatic criterion,
`E < −0.5 kcal/mol`, independently implemented.

### Validation result, 30 natural crystals

| check | expectation | result | |
|---|---|---|:--:|
| bb–bb per residue | 0.4–1.2 | **0.591** | PASS |
| separation peak | i→i+4 | **4** (40.9% of bb–bb) | PASS |
| DSSP agreement | — | Jaccard **0.762**, recall **0.800** | — |
| effect of the angular term | large | **+83.0%** inflation without it | — |
| legacy metric, same structures | — | 0.390/residue vs 0.817 angular | — |

The 83% figure is the false-positive load a distance-only rule carries, and it
is why the legacy metric's −31% could not be taken at face value.

**Cost:** 50 ms per SASA call, 3.2 ms per H-bond evaluation. Negligible.

---

## Experiment 2 — regenerating the structures (`cf1_structures.py`)

`hb11` saved only summary metrics, so the structures behind the −31% no longer
existed. Reran the identical descent (same bank, objective, step rule, α,
decoder, seeds) saving coordinates: `p0`, `jt{5,10,20,30,40}`, `rand30`, plus
the `hybrid` diagnostic (jt30 side chains on p0's backbone, 0 peptide-bond
violations). 8 proteins, 229 s.

**Unit guard retained and passed:** mean consecutive CA distance in the bank is
0.3828, i.e. nanometres; it is passed to the decoder unscaled. A previous round
was invalidated by dividing it by 10 again.

**Fidelity check:** the legacy metric on these regenerated structures gives
**−30.97%**, matching Agent 4's −29.7% and hb13's −31.0%. The regeneration is
faithful, so everything measured on it bears on the original result.

---

## Experiment 3 — Phase A (`cf3_phaseA.py`)

One bug found and fixed mid-analysis: the targeted/untargeted partition was
being recomputed per arm, so `p0` had an empty targeted set and the comparison
divided by zero (`nan`) and compared different partitions. Fixed by defining
the partition **once** from `jt30` and sharing it across all arms.

Results in `FINDINGS-chemical-feasibility.md` §1.

---

## Experiment 4 — Phase A4, the DLS audit (`cf4_dls_audit.py`)

Two of my own thresholds were wrong and were corrected before reading the
verdict:

1. **Predicted-vs-observed displacement.** I had scored every arm on a
   0.5–2.0 ratio band. DLS's step moves atoms by ~0.005 Å, where second-order
   terms dominate and a ratio tests nothing; its 2.06 is noise, not an error.
   The test now applies to `Jᵀ` (ratio 1.010, agreement to 1%) and DLS is
   reported as "both predicted and observed say nothing moved".
2. **Autograd vs finite difference.** Relative norm error 0.138 looked large,
   but `block_jacobians` perturbs every residue simultaneously, so its estimate
   legitimately contains cross-residue coupling that a per-residue autograd
   column does not. The cosine, 0.990, is the meaningful comparison.

A new result came out of this that I had not had before: with the frozen
**per-residue** λ rule, heavier damping never recovers `Jᵀ` (λ = 10·σ_max still
gives only 0.079× the displacement), because each residue is divided by its own
σ_max² and that re-weights residues against one another. A **global constant**
λ does recover `Jᵀ` exactly (1.0000×) as λ→∞. The previous round's explanation
was right but incomplete on this point.

---

## Experiment 5 — Phase B (`cf5_phaseB.py`), in progress

Discrete χ1/χ2 rotamer search, fixed sequence and fixed *all* backbone heavy
atoms. Arms P0–P5 as preregistered, weight sweep {0, 0.25, 0.5, 1, 2} with
w = 0 as the unconstrained upper bound, 2 initialisations (one from the
original rotamers, one random), 2 passes.

Baseline `surf_ratio` across the 8 proteins: 0.4963
(0.533, 0.558, 0.170, 0.572, 0.696, 0.381, 0.434, 0.626). Natural references
from `EXPLORATORY-overidealisation.md`: experimental 0.590, AFDB 0.649. So
the target direction is *upward* and `Jᵀ`'s +0.062 (→ 0.558) moves toward the
experimental value, not past it.

**Limitation declared in advance:** the action space is discrete rotamer wells,
the same as the repacking baseline. It is a floor for the physical-space
family, not a ceiling; a continuous-torsion or full-energy packer could do
better. P5 (w = 0) bounds what rotamer choice alone can reach.
