# Can La-Proteina's latent space be used to improve its output?

> **Exploratory. Nothing here is on `main` and nothing here is claimed as a
> result of the course project.** Three directions were proposed: using latent
> round-trip inconsistency to detect and correct defects, exploiting decoder
> anisotropy to accelerate flow integration, and diagnosing side-chain
> coordination. Each was given a hypothesis, a counter-hypothesis and a
> validity gate *before* it was run. Two were abandoned when their premise was
> contradicted. The third produced a real finding whose practical fix turns out
> to owe nothing to the latent space.

Every number below names the script that produced it and the artifact it was
read from. Where a comparison is weighted, the weighting is stated, because
three defensible weightings of the same quantity differ in the third decimal
and quoting them interchangeably would be misleading.

## Outcomes

| direction | premise | outcome |
|---|---|---|
| 2. decoder-aware acceleration | 3 of 8 latent directions carry the atomic motion | **abandoned** -- the quiet directions carry sequence identity, and the saving would be zero anyway |
| 1. inconsistency as predictor and correction | `r = \|\|E(D(z)) - z\|\|` flags real defects and correcting along it helps | **abandoned as a correction** -- no structural gain at any step size, wrong sign; survives only as a weak diagnostic, and only in decoder-aware form |
| 3. spatial coordination | LD1 under-coordinates neighbouring side chains | **confirmed**, and localised; but the fix that works is conventional repacking, not a latent edit |

---

## 1. Decoder anisotropy cannot be exploited (abandoned)

`scripts/diag_anisotropy.py` -> `results/diag_anisotropy.parquet`
(60 residues, 2 step sizes, 960 rows)

Perturbing along each eigendirection of the pullback metric `J^T J` at a
matched latent step, the anisotropy is real and stronger than the figure that
motivated the direction: **99.2% of atomic movement sits in 3 of 8
directions**. The counter-hypothesis is what kills it.

| `J^T J` rank | eigenvalue share | cumulative | atom displacement (A) | identity-flip rate |
|---|---|---|---|---|
| 0 | 0.605 | 0.605 | 0.52 | 0.400 |
| 1 | 0.304 | 0.909 | 0.58 | 0.183 |
| 2 | 0.084 | **0.992** | 0.41 | 0.258 |
| 3 | 0.0071 | 0.999 | 0.28 | **0.333** |
| 4 | 0.0007 | 1.000 | 0.15 | **0.208** |
| 5 | 0.0002 | 1.000 | 0.04 | 0.017 |
| 6 | 0.0001 | 1.000 | 0.02 | 0.017 |
| 7 | 0.0000 | 1.000 | 0.01 | 0.000 |

Rank 3 carries **0.7% of the atomic movement and flips the amino-acid identity
33% of the time** -- a higher flip rate than ranks 1 and 2. Rank 4 is 0.07% of
the movement and 21% flips. The atom-movement metric is blind to this precisely
*because* the decoder's atom mask is indexed by the predicted identity: a
residue that changes type moves almost no atoms while the sequence changes
underneath. Only ranks 5-7 are genuinely inert.

A second, independent reason to stop: the integration cost per step is one
transformer evaluation, not a per-dimension cost, so treating 3 of 8 latent
dimensions coarsely **saves nothing**. A speedup would have to remove *steps*,
and no decoder-aware criterion can license that while identity is still moving
in the geometrically silent directions.

## 2. Latent inconsistency: not a correction, and barely a diagnostic

`scripts/diag_consistency.py` -> `results/diag_consistency.parquet`
(13,024 residues, 80 generated samples)
`scripts/diag_consistency_report.py` -> `results/diag_consistency_report.csv`
`scripts/exp_correction.py` -> `results/exp_correction.parquet`

The headline discrepancy replicates: **mean relative round-trip discrepancy
0.192** on generated latents.

### It does not predict defects in raw form

Spearman rho, CIs from resampling proteins, and the same correlation recomputed
*within residue type* -- because both `r_J` and bond/angle deviation grow with
side-chain size, so residue identity alone can manufacture a correlation.

All seven predictor x defect pairs are listed; none is dropped.

| predictor | defect | pooled rho | within residue type | verdict |
|---|---|---|---|---|
| `r` | clash | -0.004 | +0.014 [-0.010, +0.046] | **vanishes** |
| `r` | worst_bond | -0.161 | -0.016 [-0.032, +0.005] | **vanishes** |
| `r` | worst_angle | -0.331 | -0.046 [-0.061, -0.031] | survives, shrinks 7x |
| `r` | well_dist | -0.043 | +0.031 [+0.013, +0.047] | **sign flips** |
| `r_J` | worst_bond | +0.193 | **+0.167 [+0.086, +0.254]** | survives |
| `r_J` | worst_angle | +0.267 | **+0.161 [+0.069, +0.249]** | survives |
| `r_J` | well_dist | -0.035 | -0.101 [-0.201, -0.004] | survives, marginal |

The last row cuts slightly *against* the reading of `r_J` as a badness
detector -- a larger decoder-aware discrepancy goes with chi1 sitting closer
to a rotamer well -- and its interval only just excludes zero. It is reported
because the other six are.

The raw discrepancy's apparent correlations are **composition artifacts**: they
collapse or flip sign once residue type is held fixed, and what remains points
the *wrong way* (more inconsistency, better geometry). Only the decoder-aware
`r_J = ||J d||` -- the part of the discrepancy the decoder actually responds to
-- predicts local strain in the hypothesised direction, and it survives the
type control nearly intact.

Adjacent-clash prevalence is 0.0021, too rare to correlate against; the
pair-level metric in section 3 is the usable clash measure. This is recorded
rather than quietly dropped.

### Correcting along it does nothing

`z' = z + a(E(D(z)) - z)`, scored on the independent structural metric of
section 3 (stratum-weighted near-clash rate), never on latent consistency --
which is trivially improvable and proves nothing.

| a | correction | random, matched norm |
|---|---|---|
| 0.00 | 0.0383 | 0.0383 |
| +0.25 | 0.0384 | 0.0385 |
| +0.50 | 0.0385 | 0.0395 |
| +1.00 | 0.0390 | 0.0421 |
| -0.50 | **0.0380** | 0.0399 |

The correction moves the metric by at most 0.0007 on a base of 0.0383, and
`a = -0.5` is marginally the *best* value. **Pre-registered gate G4 (the sign
must matter) fails in the direction that kills the hypothesis.** The experiment
is not underpowered: a matched-norm random displacement clearly degrades the
metric at `a = +1`.

The mechanism is visible in the backbone column of the same run. At `a = +1`
the correction shifts backbone atoms **0.005 A** while matched-norm random
shifts **0.020 A**, 4x more. The discrepancy vector is preferentially aligned
with directions the decoder barely responds to, which is the counter-hypothesis
written into the script header before the run. It is near-null directions of
`J`, not a signal about structural error -- and it is the same geometry that
killed direction 1's cousin in section 1.

Identity retention is 1.0000 and backbone shift is ~0, so gates G1 and G2 pass
trivially; they were never the binding constraint.

## 3. LD1 under-coordinates neighbouring side chains

### The measurement

`scripts/diag_packing.py`, `scripts/diag_packing2.py`
-> `results/diag_packing.parquet`, `results/diag_packing_pairs.parquet`
(132,817 neighbour pairs, 185 proteins)

Coordination metric: for residue pairs with CB-CB < 8 A and `|i-j| >= 3` (so
sequence-local geometry cannot explain it), the minimum heavy-atom distance
between the two side chains, and the fraction of such pairs below 3.0 A.

Three populations, chosen so reconstruction error and generation error are
separated rather than confounded:

* `experimental` -- 105 cached RCSB crystal structures;
* `ae_recon` -- **the same structures**, encoded then decoded, so the backbone
  and sequence are identical and any difference is AE round-trip error;
* `generated` -- 80 LD1 samples.

The validity gate was that `ae_recon` must sit close to `experimental`, or the
generated arm says nothing about LD1. It passes decisively.

Generated proteins are **denser** (489 neighbour pairs vs 446 at a shorter mean
length), and density mechanically produces near contacts, so the headline is
stratified by the pair's own CB-CB distance and by how many of the two residues
are large. Weights are the experimental distribution; the statistical unit is
the protein.

| | stratum-weighted difference vs experimental |
|---|---|
| `ae_recon` | **+0.0002 [-0.0019, +0.0023]** -- indistinguishable |
| `generated` | **+0.0164 [+0.0136, +0.0193]** |

The AE round trip explains **none** of the gap. The deficiency is generation
error. It is also distance-dependent, which is the part that looks like a
coordination failure rather than a general sloppiness:

| CB-CB | experimental | generated | ratio |
|---|---|---|---|
| <5 A | 0.0517 | 0.0699 | 1.35x |
| 5-6 A | 0.0240 | 0.0338 | 1.41x |
| 6-7 A | 0.0177 | 0.0419 | **2.37x** |
| 7-8 A | 0.0133 | 0.0369 | **2.77x** |

Worst case is two large residues at 7-8 A: 0.0175 -> 0.0543, **3.1x**. Pairs
whose CB atoms are far apart but whose side chains must *reach* into shared
space are exactly the ones requiring coordination, and that is where LD1 fails
hardest. Residues already packed close together it handles nearly correctly.

### What fixes it -- and it is not the latent space

`scripts/baseline_repack.py` -> `results/baseline_repack.parquet`

No repacker is installed here (no PyRosetta, SCWRL, FASPR), so this is a
minimal reimplementation of the conventional idea: rigid chi1 rotation to the
three discrete rotamer wells, greedily chosen to minimise steric overlap, with
the **backbone frozen**. It must be read as a *floor* for that family of
methods, not as SCWRL's performance.

| arm | stratum-weighted near-clash rate | mean distance to nearest chi1 well |
|---|---|---|
| generated | 0.0383 | 8.5 deg |
| **repacked** | **0.0193** | **6.8 deg** |
| crystal reference | 0.0225 | -- |

Paired over 80 proteins: **-0.0191 [-0.0222, -0.0159]**. Three passes of greedy
chi1 selection -- no network evaluation, no gradients, no training -- remove
the entire gap and land *below* the crystal rate, while rotamer plausibility
improves rather than degrades.

So the answer to the question the direction was posed to settle is negative for
latent space: **operating in the latent space offers no advantage here.** The
trivial discrete alternative wins outright, and the latent correction of
section 2 does nothing at all.

An unplanned benefit: because the repack **holds the generated backbone
completely fixed** and changes only chi1, it is also the control that localises
the defect. The deficiency is in side-chain placement *given* the backbone, not
in backbone geometry -- which no other arm of this design could separate.

### Adversarial checks on that result

`scripts/baseline_repack_checks.py`
-> `results/baseline_repack_bands.csv`, `results/baseline_repack_seeds.csv`

The repack optimises the same `<3 A` quantity the evaluation reports and lands
*below* the crystal rate, which is exactly how a gamed metric looks. Real
proteins have legitimate contacts near 3 A, so a method that merely pushed side
chains apart would beat reality here while making structures less protein-like.

| distance band | crystal | generated | repacked |
|---|---|---|---|
| 0-2.5 A (hard clash) | 0.0033 | 0.0085 | **0.0017** |
| 2.5-3.0 A | 0.0192 | 0.0276 | 0.0161 |
| 3.0-3.5 A (real contacts) | 0.0595 | 0.0944 | **0.1009** |
| 3.5-4.0 A | 0.2232 | 0.1823 | 0.1777 |
| >5 A | 0.4530 | 0.4248 | 0.4443 |

The repack **enriches** the 3.0-3.5 A contact band rather than depleting it,
and the median minimum distance barely moves (4.64 -> 4.72 A against crystal
4.67). It relocates pairs out of the clash bands into the crystal-like contact
region instead of pushing side chains apart. Hard clashes below 2.5 A drop
**5x**, to below the crystal rate -- and 2.5 A is not the threshold it
optimises. The over-separation hypothesis is rejected.

Seed and budget sensitivity, first 40 samples: across 3 seeds x {1, 3} passes
the result spans **0.0197 to 0.0216** against 0.0397 uncorrected. A *single*
pass already reaches 0.0210. The gain does not depend on the random residue
order and does not need iteration to appear.

One honest residual: the 3.5-4.0 A band stays depleted in both `generated` and
`repacked` (0.18 against crystal 0.22). chi1-only repacking does not reproduce
crystal packing statistics in full.

## 4. What this would support

A defensible, narrow claim with a practical recommendation:

1. La-Proteina's generated structures carry a real side-chain coordination
   deficiency, **+0.0164 [+0.0136, +0.0193]** excess near-clash rate after
   controlling for density and composition, rising to **2.4-2.8x** at 6-8 A
   CB-CB separation.
2. The deficiency belongs to the **flow model, not the autoencoder**: AE
   reconstructions of crystal structures are statistically indistinguishable
   from the crystals themselves (+0.0002).
3. It belongs to **side-chain placement, not backbone geometry**: freezing the
   generated backbone and rotating chi1 only is sufficient to remove it.
4. It is **remediable for free**: one pass of greedy chi1 repacking takes
   samples below the crystal near-clash rate, cuts hard clashes 5x, and
   *improves* rotamer plausibility. This is a recommendation anyone sampling
   from La-Proteina can apply.
5. Two rigorous negative results bound the latent-space story: decoder
   anisotropy cannot be exploited for acceleration, and latent round-trip
   correction does not improve structural quality -- with a shared mechanism,
   that the quantities involved live in directions the decoder barely responds
   to.

## 5. Confounders and limits not eliminated

* **One checkpoint, one length regime.** 80 generated samples at a mean length
  of 163; AE1_ucond_512 only. Nothing here speaks to other sizes or the
  conditional models.
* **The repack is a floor, not a baseline from the literature.** The field
  standard would be SCWRL4, FASPR or AttnPacker, and the field-standard metric
  would be MolProbity clashscore and rotamer outliers, not this near-clash
  fraction. Proteina-Atomistica (arXiv 2512.01976) already reports MolProbity
  numbers for all-atom generators; this work does not connect to that scale.
* **chi1 only.** chi2 and beyond are untouched by both the repack and the
  earlier steering work, and the 3.5-4.0 A residual shows that is not
  sufficient for crystal-like packing.
* **No homology separation.** The crystal set is independent of the generation
  process, so the headline comparison needs no split; but AE1 was trained on
  AFDB structures, and no homology filter separates its training data from
  these 105 crystals. The `ae_recon` arm could therefore be flattered.
* **Crystal artifacts.** The experimental arm contains side-chain pairs as
  close as 1.04 A, which is not physical for heavy atoms and is most likely
  alternate conformations. The crystal baseline's extreme lower tail is
  therefore not trustworthy, though the banded comparison does not depend on
  it.
* **`r_J` rests on 472 residues**, 13 residue types, with per-type rho ranging
  from -0.40 to +0.48. The within-type CI excludes zero but the quantity is
  heterogeneous and the Jacobian costs 16 decodes per residue -- far more than
  the repack that actually fixes the problem. It is not actionable.
* **Multiple comparisons.** Section 2's correlation table reports 7 predictor x
  defect pairs and section 3 stratifies 4 x 3 ways. No family-wise correction
  is applied; the surviving effects are read for direction and rough size, and
  the two conclusions that carry weight (+0.0164 and -0.0191) rest on intervals
  far from zero rather than on threshold-crossing.

## Code and artifacts

| script | artifact | what it establishes |
|---|---|---|
| `scripts/diag_anisotropy.py` | `results/diag_anisotropy.parquet` | quiet latent directions carry identity |
| `scripts/diag_consistency.py` | `results/diag_consistency.parquet` | the 0.192 discrepancy, per-residue defects |
| `scripts/diag_consistency_report.py` | `results/diag_consistency_report.csv` | raw `r` correlations are composition |
| `scripts/exp_correction.py` | `results/exp_correction.parquet` | the correction does nothing |
| `scripts/diag_packing.py` | `results/diag_packing.parquet` | three-population split, gate passes |
| `scripts/diag_packing2.py` | `results/diag_packing_pairs.parquet` | the controlled +0.0164 |
| `scripts/baseline_repack.py` | `results/baseline_repack.parquet` | chi1 repack removes the gap |
| `scripts/baseline_repack_checks.py` | `results/baseline_repack_bands.csv`, `results/baseline_repack_seeds.csv` | not metric gaming, not seed luck |
