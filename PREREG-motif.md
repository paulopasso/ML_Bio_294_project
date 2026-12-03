# Pre-registration: latent noise on LD4 all-atom motif scaffolding

**Frozen 2026-12-03, before any experimental arm was run.** Written against
amendments 63-64 (pipeline verified, audited, motif placement saturated on the
design side) and the benchmark-criteria review. Any deviation after this point
is recorded as an amendment with its reason, not edited into this file.

## 1. Hypothesis

**H1 (primary).** Raising La-Proteina's latent noise scale
`local_latents.sc_scale_noise` (eta_z) above its default 0.1, with backbone
noise `bb_ca.sc_scale_noise` (eta_x) held at 0.1, increases the **refolded**
motif-scaffolding success rate on side-chain-critical tasks.

**H0 / counter-hypothesis (given equal weight).** Explicit motif conditioning
already solves the placement problem, so additional latent randomness is
unnecessary or actively harmful. Amendment 63d already confirmed this for the
DESIGN-side half of the task; H1 survives only if the refolded half behaves
differently.

**Pre-registered direction.** H1 predicts higher refolded success on tiers 1-2
(1QJG, 1QJG_NATIVE, 7MRX_85, 7MRX_128, 5YUI) **without** reducing success on
1BCF_AA, which serves as the degradation sentinel. **1BCF going down is a
falsification of the combined claim, not a nuisance to be explained away.**

## 2. Primary metric

**La-Proteina's own Appendix F.4 "refolded" criterion.** All four clauses
conjunctive, per sample:

1. motif sequence recovery **= 100%** (generated aatype vs native `seq_motif`)
2. motif **CA RMSD < 1.0 A**
3. motif **all-atom RMSD < 2.0 A**
4. whole-protein **all-atom scRMSD < 2.0 A**

with clauses 2-4 measured on **ESMFold of the model's OWN co-generated
sequence**. ProteinMPNN is NOT part of this criterion -- upstream's motif
success metric uses the co-generated sequence, so there is **one ESMFold call
per sample** and no sequence-sampling budget to match.

**No scTM gate and no pLDDT gate**, because upstream uses neither
(paper 4.1: "our co-designability filter does not use a pLDDT cutoff"). This
differs deliberately from this project's LD1-era U1/U2 gates, which do not
apply here.

**Secondary, reported alongside and acknowledged as saturated:** the direct
(Appendix F.3 / Table 3) protocol, with clauses 2-3 measured on the generated
backbone. Amendment 63 measured 0.022 A CA and 0.155 A all-atom against
thresholds of 1.0 and 2.0 -- saturated by 6-10x. It is reported for
comparability with published tables, never as evidence of an improvement.

**Reported separately and never folded into the headline:** motif sequence
recovery, because all-atom RMSD silently drops side-chain atoms when a residue
identity is wrong (the `gen_mask * motif_mask` intersection, amendment 64b).

## 3. Primary statistic

**Raw success fraction with a Clopper-Pearson interval**, per task and pooled.

**Unique-cluster counts are NOT the primary statistic** and will not be
compared to upstream's published counts: cluster counts grow sub-linearly in
n, and our n is 50-200 against their 200. Clustering is reported only as a
within-our-own-arms diversity measure, reproduced with `tmtools` at
TM = 0.5 plus greedy representative selection, documented as an approximation
to Foldseek `easy-cluster --single-step-clustering` (greedy, not
single-linkage; Foldseek is not installed).

**Uncertainty.** Paired per-task comparisons between arms; hierarchical
(task-level, then sample-level) resampling for pooled numbers. **No
per-protein-only bootstrap will be quoted** -- amendment 48/58 established
that it structurally cannot see task- or seed-level variance, which is how
three earlier claims acquired defensible-looking intervals while being wrong.
Every headline number carries its **per-task breakdown** as a matter of
format.

## 4. Task sets, frozen now

**Pilot / tuning set.** All configuration choices are made here. Results from
these tasks are never reported as evidence for H1.

| task | L | n per config |
|---|---|---|
| 1YCR_AA | ~61 | 20 |
| 6E6R_AA_SHORT | ~48 | 20 |
| 4ZYP_AA | ~45 | 20 |

`1YCR_AA` is **already contaminated** -- amendment 63 brought the sampler up
on it -- so it stays in the pilot set and is barred from evaluation. The other
two are deliberately NOT side-chain-critical (6E6R's motif is helix alpha-2 of
the R26E Bfd mutant, not the Fe-S site; 4ZYP is a beta-hairpin whose strand
register is the feature), so tuning on them cannot select for the effect H1 is
about.

**Held-out evaluation set.** Touched once per final arm. n frozen here and
**not extended after seeing results**.

| task | L | motif res | role | n | upstream refolded % |
|---|---|---|---|---|---|
| 1QJG_AA | ~78 | 3 | side-chain core (KSI triad) | 50 | 14.5 |
| 1QJG_AA_NATIVE | ~126 | 3 | length/segment-order control | 50 | 11.5 |
| 7MRX_AA_85 | ~85 | 22 | hot-spot interface (barstar) | 50 | 12.5 |
| 7MRX_AA_128 | ~128 | 22 | largest usable refold gap (84%) | 100 | 4.5 |
| 5YUI_AA | ~81 | 11 | known-hard, CA-II Zn site | 200 | 1.0 |
| 1BCF_AA | ~124 | 31 | degradation sentinel / ceiling | 50 | 72.0 |

`5AOU_QUAD_AA` (L~241, retro-aldolase tetrad) is **conditional on an ESMFold
memory check at L~240 passing**; if it OOMs it is dropped, not worked around.

**Excluded, with reasons recorded so they are not revisited:** `7K4V_AA` --
`pdb_train_motif_aa.yaml:34 max_length: 256` and every length draw for this
task exceeds 256, so **AE3/LD4 were never trained at this length** and every
sample is out of distribution. `4JHW_AA` -- unsolvable by the evaluation
pipeline rather than hard: the native scaffold itself scores scRMSD 16.4 A.
`5WN9_AA` -- 0/0 for La-Proteina in both protocols, no gradient.
`2KL8_AA`, `6VW1_AA`, `1BCF` as a diversity measure -- unique = 1 for every
method in every setup. `1PRW_AA`, `5AOU_AA` -- saturated (0% and 5% gaps).
`5TRV_*`, `6E6R_*` as evaluation tasks -- not side-chain-critical.

## 5. Arms

Frozen as a ladder, run in this order, each at matched per-sample cost
(generation + one ESMFold):

1. **LD4 default** -- eta_x 0.1, eta_z 0.1 (the official configuration)
2. **eta_z raised** -- eta_x 0.1, eta_z 1.0 (the LD1-era finding, transferred)
3. **intermediate** -- eta_x 0.1, eta_z 0.4
4. **matched backbone control** -- eta_x 1.0, eta_z 0.1 (isolates WHICH
   channel the noise has to enter; without this, "more noise helps" is
   unattributable)
5. **both raised** -- eta_x 1.0, eta_z 1.0

Arms 2-5 are evaluated only if the pilot shows a usable effect. **If the
pilot shows nothing, the eval set is not touched** and the result is reported
as a negative one.

## 6. Stopping rules

* Pilot first, at ~0.4 h per configuration. Proceed to the eval set only if
  some arm beats default by a margin whose paired per-task interval excludes
  zero on the pilot tasks.
* The eval set is run **once per arm**. No arm is re-run with eval knowledge,
  and n is not extended.
* If every arm ties or loses to LD4 default, that is the result. Per brief 10
  section 10 and the standing rule from brief 7 section 8: **consolidate the
  negative finding; do not manufacture a positive one.**
* Compute ceiling: ~7.6 h per arm on the eval set. Only arms that clear the
  pilot gate get that budget.

## 7. Known limitations, stated now rather than discovered later

* **All 19 benchmark PDBs are stripped of HETATM records.** Every Zn2+, Fe,
  Ca2+, heme and Fe-S cluster that DEFINES these sites has been deleted, and
  the metric never checks coordination. "All-atom motif RMSD < 2 A" on 5YUI or
  1BCF certifies that three imidazoles are roughly correctly placed, **not
  that a metal would bind**. No claim of biological activity follows from any
  success count here.
* **1BCF's vendored contig omits His54**, one of six metal ligands, and
  differs from the paper's Table 2 (`A47-53/17-31` vs `A47-54/16-30`, 31 vs 32
  motif residues). Four other task families (5IUS, 5WN9, 5TRV, 6E6R) differ
  likewise because the shipped PDBs genuinely lack those residues. Per-task
  comparability to published numbers is imperfect for 1BCF; the other five
  evaluation tasks match the paper's contigs exactly.
* **1QJG is ESMFold-inflated.** MotifBench dropped it because ESMFold raises
  its success rate relative to AF2. Our protocol is ESMFold, identical to
  La-Proteina's, so within-protocol comparison is valid; no absolute
  designability claim is made for 1QJG.
* **Upstream's ESMFold configuration is never stated in the paper.** We use
  `facebook/esmfold_v1` with `NUM_RECYCLES=3` (4 trunk passes, equal to the
  shipped `max_recycles=4`) and `CHUNK_SIZE=64`, which affects memory and not
  results.
* **Citations are to arXiv:2507.09466 v2**, which differs materially from v1
  (e.g. indexed all-atom unique 1YCR 38->45, 5TPN 1->9, and v1 reports 0/0 for
  all three 6E6R variants where v2 reports 83/64/26).
* Upstream reports a **single run of 200 per task with no error bars**, so
  published per-task rates carry unknown run-to-run variance.
