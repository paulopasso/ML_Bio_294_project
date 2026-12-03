# Does LD1 fail at the JOINT distribution of side chains?

> **Exploratory. Nothing here is on `main`.** The hypothesis under test was
> that La-Proteina learns individual side-chain conformations correctly but
> fails to capture the statistical dependencies between spatially neighbouring
> residues. Half of that is right. The dependency deficit is real, large, and
> belongs to the flow model rather than the autoencoder -- but the marginals
> are wrong too, and the deficit turns out to be fully repairable by ordinary
> clash-only repacking, so it supports a diagnostic rather than a new method.

## What was measured, and why not mutual information

Conditional mutual information is the obvious statistic and a bad primary
choice here. It is biased upward at small n, the arms differ in composition,
burial and packing density, and a raw MI gap between populations would be
confounded by all three. Published work on dihedral MI handles the bias with a
scrambled-data baseline; the same idea is used below, but attached to a
statistic that conditions on far more.

For each neighbouring pair -- CB-CB < 8 A and `|i-j| >= 3`, so sequence-local
geometry cannot explain anything -- enumerate all **9 chi1 well combinations**
by rigid rotation, holding the backbone, both residue identities and the rest
of the structure FIXED. Score each combination, then report

    C = P[ a marginally-drawn alternative combination is WORSE than the
           observed one ]

with alternatives drawn from **each population's own** `P(well | aa)`. Under
exact marginal independence `E[C] = 0.5` by construction. Every one of the 9
cells is scored at the well centre, the observed one included, so a real
structure earns no credit for sub-rotamer relaxation.

This conditions on the pair's exact geometry, both identities, and the
population's own marginal preferences, which is what makes it immune to the
confounders that would wreck a raw MI comparison. The marginal error measured
in section 3 therefore cannot drive it.

### The score had to be fixed once

The first version scored a combination by the **minimum distance** between the
two side chains, treating larger as better. That is wrong: real packing sits at
van der Waals contact (~3.5-4 A), not at maximum separation, so the score
conflated "avoids a clash" with "runs away" and read **C = 0.4976 [0.4935,
0.5017]** on crystal structures -- i.e. it claimed natural proteins show no
coordination at all. Replacing it with a **saturating clash penalty** (overlap
below 3.2 A only, zero once nothing clashes) reverses the finding. Both are
reported in the script output rather than the broken one being quietly
dropped, because the reversal is the reason to trust the second number.

Pairs where every combination is clash-free carry no steric information and
force C to 0.5 for every arm alike, so the statistic is computed on
**contended** pairs: those where the choice changes whether anything clashes.
That is half of all pairs (0.500).

## 1. The estimator validates, and natural coordination exists

`scripts/diag_coordination.py` -> `results/diag_coordination.parquet`
(164,885 pairs; 90 crystal structures, 80 LD1 samples)
`scripts/diag_coordination_report.py` -> `results/diag_coordination_report.csv`

The independence null is the brief's requirement and the estimator's own
validity gate: take each crystal structure and **redraw every chi1
independently from its own residue type's marginal**. Individual rotamer
preferences are preserved exactly; coordination between neighbours is
destroyed.

Stratified by the pair's CB-CB distance and by how many of the two residues
are large, every arm reweighted to the **experimental** stratum distribution,
protein-level bootstrap throughout:

| arm | `C_clash` | above null | % of natural | vs experimental |
|---|---|---|---|---|
| `exp_independent` (null) | **0.5016 [0.4984, 0.5048]** | -- | -- | -- |
| `experimental` | 0.5700 [0.5656, 0.5741] | +0.0683 | 100% | -- |
| `ae_recon` | 0.5694 [0.5650, 0.5735] | +0.0678 | **99.2%** | -0.0006 [-0.0068, +0.0055] **indistinguishable** |
| `generated` | 0.5355 [0.5321, 0.5390] | +0.0339 | **49.6%** | -0.0345 [-0.0400, -0.0289] **differs** |

**G1 passes.** Data built to be independent reads 0.5016. The estimator is not
manufacturing dependence.

**G2 passes.** Crystal structures sit far above the null, so natural proteins
genuinely do coordinate neighbouring chi1 rotamers to avoid clashes. There is
something real to be deficient in.

**The deficit.** LD1-generated proteins retain **about half** of natural
pairwise coordination. Autoencoder reconstructions of the same crystal
backbones retain **all** of it and are statistically indistinguishable from the
crystals themselves. The failure is the flow model's, not the autoencoder's --
the same split the near-clash analysis found, now at the level of the joint
distribution rather than of clash counts.

By separation, reweighted within bin:

| CB-CB | experimental | ae_recon | generated | null |
|---|---|---|---|---|
| <5 A | 0.6281 | 0.6230 | 0.6043 | 0.4922 |
| 5-6 A | 0.5734 | 0.5710 | 0.5412 | 0.5012 |
| 6-7 A | 0.5386 | 0.5402 | 0.5130 | 0.5044 |
| 7-8 A | 0.5219 | 0.5257 | **0.4910** | 0.5013 |

At 7-8 A generated proteins fall **below the independence null**: at long range
their neighbouring rotamer pairs are not merely uncoordinated but worse than
independent draws from their own marginals.

## 2. But the marginals are wrong too

Mean total variation of `P(chi1 well | aa)` against experimental, computed
per residue type and averaged, so composition is controlled:

| arm | n residues | TVD vs experimental |
|---|---|---|
| `ae_recon` | 12,553 | 0.0056 |
| `exp_independent` (sampling floor) | 12,554 | 0.0172 |
| `generated` | 12,021 | **0.1256** |
| `repacked` | 12,021 | 0.1343 |

**The hypothesis's first clause is refuted.** LD1 does not get individual
rotamer preferences right: its marginals sit at 0.126 TVD against a 0.017
sampling floor, while the autoencoder reproduces them almost exactly. This is
not "correct marginals, broken joint" -- both are broken.

The two failures are nonetheless **separately measured**, because `C_clash`
draws its alternatives from each arm's own marginals. A model with wrong
marginals but perfect coordination would still score 0.5700. So the 49.6%
figure is a joint-structure deficit over and above the marginal error, not a
restatement of it.

Repacking does not fix the marginals and mildly worsens them (0.1343): it moves
chi1 to well centres chosen for steric fit, with no rotamer-preference term.

## 3. Ordinary repacking already restores the dependencies

`scripts/exp_coordination_fix.py` -> `results/exp_coordination_fix.csv`

Two explanations for any residual after repacking, implying different fixes:
an **optimisation** failure, where greedy iterated conditional modes gets stuck
and a proper joint repacker would do better; or an **objective** failure, where
minimising clashes is simply the wrong target because natural packing also
rewards contact.

| arm | `C_clash` | % of natural | near-clash rate |
|---|---|---|---|
| `generated` | 0.5355 | 50.6% | 0.0383 |
| `clash3` (3 passes) | **0.5671** | **95.5%** | **0.0182** |
| `clash10` (10 passes) | 0.5672 | 95.5% | 0.0191 |
| `contact5` (clash + contact reward) | 0.5380 | 54.1% | **0.0475** |
| `experimental` / crystal | 0.5703 | 100% | 0.0225 |

**Not an optimisation failure.** Ten sweeps is identical to three.

**The contact-reward idea fails and is discarded.** It gained no coordination
and drove the near-clash rate to 0.0475, *worse than doing nothing*. Gate G1
fails: it reintroduced the clashes it was meant to coordinate around.

**The clash cutoff matters, and it explains an earlier wrong number.** A
greedy clash-only repack is indistinguishable from natural coordination at a
3.2 A cutoff but not at 3.0 A:

| | reweighted `C_clash` | vs experimental |
|---|---|---|
| `experimental` | 0.5700 | -- |
| repack, 3.0 A cutoff (`baseline_repack.py`) | 0.5584 | -0.0115 [-0.0167, -0.0061] differs |
| repack, 3.2 A cutoff | 0.5671 | **-0.0028 [-0.0076, +0.0023] indistinguishable** |

An intermediate run using the 3.0 A cutoff suggested repacking left ~17% of
natural coordination unrecovered, and that this residual was headroom for a
better method. **It was not: it was the cutoff.** At 3.2 A the residual is
statistically indistinguishable from zero.

### Consequence for requirement 3

There is **no demonstrated advantage available over conventional repacking**.
Repacking restores the natural statistical dependencies rather than merely
eliminating clashes -- which is exactly the question the brief posed, answered
in the direction that closes the opportunity. The one lightweight
coordination-aware correction tried here was worse than the baseline on both
gates. A novel correction would have to beat a method that is already
statistically at the natural level on this measure, using no network and no
training.

## 4. What this supports

A diagnostic contribution, not a method:

1. **A cheap, estimator-validated statistic for side-chain coordination in
   generative models.** It conditions on the pair's exact geometry and both
   identities, draws its null from the model's own marginals, and reads 0.5016
   on data constructed to be independent. It needs no network and no rotamer
   library. The literature search found MI on dihedrals with scrambled
   baselines and rotamer libraries conditioned on spatial neighbours, but no
   statistic of this form and none applied to a generative model.
2. **A new empirical fact.** La-Proteina's side-chain failure is a
   joint-distribution failure: ~50% of natural pairwise coordination, falling
   *below* independence at 7-8 A separation, and absent from the autoencoder
   (99.2%). Aggregate clash counts do not reveal this -- the same samples carry
   only ~1.7x the hard-clash rate.
3. **It separates two failures that look like one.** Marginal error (TVD
   0.126) and joint-structure error (50% of natural) are independently
   measured, and the autoencoder is exonerated of both.
4. **A negative result that matters practically.** The joint deficit is fully
   repairable post hoc by clash-only greedy chi1 repacking, with the cutoff
   mattering more than the search budget. Anyone sampling from La-Proteina gets
   natural-level coordination for free; nobody needs a coordination-aware
   latent method.

## 5. Confounders and limits

* **chi1 and pairs only.** The statistic ignores chi2+ and is pairwise; genuine
  many-body packing is not measured. A model could score 0.5700 pairwise and
  still misplace triples.
* **"Coordination" here means steric clash avoidance**, operationalised as a
  saturating overlap penalty below 3.2 A. Hydrogen bonding, salt bridges and
  solvation are not represented, and the contact-reward arm shows that naive
  attempts to add an attractive term can make things worse.
* **The cutoff is a free parameter** and it moved the headline conclusion from
  "differs" to "indistinguishable". 3.2 A is a defensible heavy-atom overlap
  threshold but it was not chosen by any independent criterion, and no
  correction for having examined two values is applied.
* **MolProbity was not used.** No MolProbity, PyRosetta, SCWRL, FASPR or
  AttnPacker is installed locally, so the field-standard clashscore and
  rotamer-outlier metrics are absent and the repacker remains a floor for its
  method family rather than a published baseline.
* **No homology separation.** 90 crystal structures, independent of the
  generation process, but AE1 was trained on AFDB and no homology filter
  separates its training set from them, so `ae_recon` may be flattered.
* **One checkpoint, one length regime.** 80 generated samples, mean length
  ~163, AE1_ucond_512 only.
* **Non-independence** is handled by making the protein the statistical unit
  throughout; pairs within a protein share residues and are never treated as
  independent. Stratum reweighting uses the experimental distribution, so
  arms are compared on a common mix of pair geometry and composition.
* **Multiple comparisons.** Five arms, four distance bins, two scores and two
  cutoffs are reported. The conclusions that carry weight (-0.0345 for
  generated, -0.0028 for the 3.2 A repack) rest on intervals far from or
  comfortably covering zero rather than on threshold crossing.

## Code and artifacts

| script | artifact | what it establishes |
|---|---|---|
| `scripts/diag_coordination.py` | `results/diag_coordination.parquet` | the statistic, 5 arms, both scores, the independence null |
| `scripts/diag_coordination_report.py` | `results/diag_coordination_report.csv` | stratum-reweighted comparison, 49.6% / 99.2% |
| `scripts/exp_coordination_fix.py` | `results/exp_coordination_fix.csv` | optimisation vs objective; the contact arm fails |
