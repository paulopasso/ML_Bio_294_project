# Comprehensive audit: what is actually wrong with LD1's structures?

> **Exploratory. Nothing on `main`.** Thresholds and gates were fixed in
> [EXPLORATORY-audit-preregistration.md](EXPLORATORY-audit-preregistration.md)
> and committed **before** the audit ran. No new correction method is proposed
> here, as instructed.

## Headline

The working hypothesis -- *LD1 insufficiently learns spatial dependencies
between residues* -- **survives only as a minor component and is the wrong
frame for the dominant failure.** The largest, best-controlled deficiencies are
**distributional**: generated proteins are over-idealised, over-compact and
over-segregated, with narrowed conformational diversity. The coordination
deficit is real but smaller, has **no distinct higher-order component**, and is
the one deficiency repacking does fix.

And conventional repacking does **not** resolve the deficiencies. It fixes the
steric subset, leaves every distributional deficiency untouched, and
**actively destroys hydrogen bonds and salt bridges** -- which corrects a
recommendation made earlier in this project on the strength of clash metrics
alone.

## Populations

`experimental` 90 RCSB crystals | `ae_recon` the same 90 through AE1 (paired)
| `afdb` 90 AFDB monomers, mean pLDDT >= 80 | `generated` 80 LD1 samples |
`repacked` the same 80, 3 passes / 3.2 A (paired)

55,976 + 13,940 residues. `scripts/audit_structural.py`,
`scripts/audit_afdb_control.py`, `scripts/audit_triples.py`,
`scripts/audit_report.py`.

### Why the AFDB arm decides the biggest question

Two confounders could have explained the headline hydrophobic result, and one
of them would have invalidated using crystals as the target at all:

1. **Crystal interfaces.** `load_atom37` keeps chain A only, so subunit
   interfaces look exposed when they are buried in the biological assembly.
2. **The wrong reference distribution.** La-Proteina trains on **AFDB**, not
   the PDB. If AFDB monomers looked like the generated proteins, LD1 would be
   reproducing its training distribution faithfully and there would be no
   deficiency to report.

AFDB monomers have no crystal partners and *are* the training distribution.
They match crystals on the odds ratio (4.20 vs 4.51, n.s.) and sit even
further from the generated proteins on exposure. **Both confounders are
eliminated and the effect is larger against the training distribution than
against crystals.**

## A. Deficiencies that survive every control

### A1. Hydrophobic over-segregation -- the largest effect in the audit

| metric | crystals | AFDB | generated | repacked |
|---|---|---|---|---|
| burial/hydrophobicity odds ratio | 4.506 | 4.204 | **29.208** | 27.679 |
| exposed hydrophobic fraction (RSA >= 0.25) | 0.3369 | 0.4552 | **0.1350** | 0.1485 |
| hydrophobic contacts per hydrophobic residue | 2.044 | 1.889 | **3.173** | 3.087 |
| mean RSA | 0.2862 | 0.3481 | 0.2759 | 0.2905 |

`generated - afdb`: odds ratio **+25.00 [+19.94, +31.04]**, exposed fraction
**-0.3202 [-0.3586, -0.2825]**, contacts **+1.2838 [+1.0844, +1.4833]**, RSA
**-0.0721 [-0.0876, -0.0570]**. `afdb - experimental` is n.s. for the odds
ratio and for contacts.

LD1 builds a **cartoon of a protein**: a hydrophobic core segregated from the
surface about **7x** more sharply than either real or predicted proteins
manage. Natural proteins leave a third to a half of their hydrophobic residues
exposed -- functional sites, interfaces, imperfect packing. LD1 leaves 13.5%.
Mean RSA shows this is not merely global compaction: the overall burial level
is in range, it is the **assignment of residue type to burial** that is
exaggerated. This is the sequence-structure compatibility metric, and it fails
by being *too* compatible.

Repacking does not touch it (odds ratio 27.7; the paired change is n.s.).

### A2. Narrowed conformational diversity

| metric | crystals | AFDB | generated | repacked |
|---|---|---|---|---|
| within-protein chi1 entropy (nats) | 0.7756 | -- | **0.5816** | 0.6430 |
| chi1 sd within wells m / t / p (deg) | 15.4 / 13.4 / 17.8 | -- | **8.4 / 6.5 / 16.7** | -- |
| chi1 rotamer outliers (>40 deg) | 0.0344 | 0.0104 | **0.0006** | 0.0005 |
| chi2 outliers | 0.1082 | -- | 0.0326 | 0.0326 |

`generated - ae_recon` entropy **-0.1896 [-0.2232, -0.1557]**; repacking
recovers part of it (**+0.0614 [+0.0488, +0.0751]**) but not to natural
(**-0.1326 [-0.1646, -0.0990]** vs experimental).

Generated side chains sit at textbook rotamer wells and almost never deviate:
**57x fewer chi1 outliers than crystals**, and the spread *within* a well is
roughly half as wide. Real proteins carry strained side chains; LD1 does not
produce them.

**Partly inherited, and the AFDB arm is what shows this.** AFDB is itself
already 3x more idealised than crystals (0.0104 vs 0.0344), so training on
AlphaFold models explains part of the gap -- but generated amplifies it a
further **17x** beyond its own training distribution, so most of it is the
model's.

### A3. Marginal torsion error grows with side-chain depth

Mean TVD of `P(well | aa)` against experimental, per residue type:

| torsion | n | types | ae_recon | generated | repacked |
|---|---|---|---|---|---|
| chi1 | 49,149 | 18 | 0.0056 | **0.1256** | 0.1297 |
| chi2 | 40,663 | 14 | 0.0235 | **0.1444** | 0.1444 |
| chi3 | 17,213 | 5 | 0.0298 | **0.2040** | 0.2040 |
| chi4 | 8,186 | 2 | 0.0330 | **0.3443** | 0.3443 |

Error worsens monotonically from chi1 to chi4 in **both** the autoencoder and
the generator. chi3/chi4 are declared underpowered by gate G-C (5 and 2
residue types), so the trend is reported and the magnitudes are not leaned on.
This is a **marginal** failure, not a dependency failure, and repacking is
blind to all of it beyond chi1 -- where it mildly *worsens* things, since it
chooses wells for steric fit with no rotamer-preference term.

### A4. Electrostatics that are too good

| metric | crystals | AFDB | generated |
|---|---|---|---|
| salt-bridge partners per charged residue | 0.3173 | 0.3167 | **0.4022** |
| buried charges with no counter-ion | 0.5720 | 0.4943 | **0.3642** |

More salt bridges than natural and fewer unpaired buried charges. In isolation
this reads as "better", which is the point: it is the same over-optimisation
signature as A1 and A2, in a different observable.

### A5. Previously established, and unchanged by this audit

Excess near-clashes (+0.0164 controlled) and pairwise rotamer coordination at
~50% of natural with the autoencoder at 99%.

## B. Things that are NOT deficiencies

* **No distinct higher-order failure.** 60,635 triples, 27 well combinations
  each. On the *same* triples, `generated` retains **71.9%** of natural 3-body
  coordination and **70.6%** of pairwise. The null reads 0.5036 / 0.5007, so
  gate G-B passes. The 3-body deficit is exactly what the pairwise deficit
  predicts; there is no evidence of a coordination failure specific to triples.
  (Unweighted and over denser-region pairs, so not comparable with the
  reweighted 49.6% figure; the internal C3-vs-C2 contrast is the valid one.)
* **Hydrogen bonding is near-natural.** 0.4331 partners per residue against
  0.4204 (crystals); buried unsatisfied polar atoms 0.0905 against 0.0881.
  The recognised design red flag does not fire.
* **Backbone geometry is fine.** Non-GLY phi > 0 at 0.0149 against 0.0269;
  |omega - 180| at 3.71 deg against 3.52 (n.s. vs experimental after
  repacking). Generated backbones are not the problem.
* **Covalent geometry is better than crystals** -- worst angle deviation 1.76
  deg against 3.03. But see C1: gate G-A blocks attributing this to generation.

## C. Attribution

### C1. What the autoencoder causes: covalent strain, and only that

| metric (paired, same structures) | experimental | ae_recon | difference |
|---|---|---|---|
| worst side-chain bond deviation (A) | 0.0263 | 0.0703 | **+0.0440 [+0.0408, +0.0473]** |
| worst side-chain angle deviation (deg) | 3.029 | 4.455 | **+1.4261 [+1.1954, +1.6625]** |
| \|omega - 180\| (deg) | 3.521 | 5.317 | **+1.7964 [+1.4861, +2.1064]** |

Reconstruction introduces real covalent strain. **Generation does not** --
generated structures score 0.0297 / 1.764 / 3.713, i.e. *better* than crystals
on angles. The explanation is that the decoder emits idealised geometry: asked
to reproduce a *specific* real structure it must distort to fit, but left to
generate freely it produces its own clean output. Because `ae_recon` fails this
metric, **gate G-A forbids using covalent geometry to indict generation**, and
no such claim is made.

On everything else the autoencoder is near-perfect: hydrophobic metrics, burial
odds ratio, chi1 entropy (-0.0044, n.s.), H-bonds, salt bridges, pairwise
coordination (99.2%), 3-body coordination (99.3%), chi1 marginals (0.0056).
**Every deficiency in section A is therefore attributable to generation, not
to the autoencoder.**

### C2. What composition, backbone and training data explain

* **Composition**: controlled throughout -- marginals are computed per residue
  type, pair statistics are stratum-reweighted to the experimental
  distribution, and the coordination null draws from each arm's own marginals.
* **Backbone geometry**: not the cause. phi/psi and omega are in range, and the
  repack arm holds the backbone *fixed* while removing the entire clash excess.
* **Training distribution**: explains **part of A2 only** (AFDB is already 3x
  more idealised than crystals) and **none of A1** (AFDB matches crystals on
  the odds ratio).

### D. What repacking fixes, leaves, and breaks

| | generated | repacked | verdict |
|---|---|---|---|
| near-clash rate | 0.0383 | 0.0182 | **fixed** |
| pairwise coordination | ~50% of natural | indistinguishable from natural at 3.2 A | **fixed** |
| chi1 entropy | 0.5816 | 0.6430 | partly recovered, still -0.13 vs natural |
| chi1-chi4 marginals | 0.126-0.344 | unchanged / slightly worse | **untouched** |
| rotamer outliers | 0.0006 | 0.0005 | **untouched** |
| burial odds ratio | 29.2 | 27.7 | **untouched** (n.s.) |
| exposed hydrophobic | 0.1350 | 0.1485 | **untouched** |
| **side-chain H-bonds** | 0.4331 | **0.2505** | **BROKEN, -42%** |
| **salt bridges** | 0.4022 | **0.2518** | **BROKEN, -37%** |
| **buried unsatisfied polar** | 0.0905 | **0.1113** | **BROKEN, +23%** |

**This is the audit's most consequential correction.** Earlier rounds of this
project measured only clashes and coordination, concluded that greedy chi1
repacking was a free post-hoc fix, and recommended it. Measured across the
full battery, that repack **trades polar interactions for sterics**: it
destroys two-fifths of side-chain hydrogen bonds and over a third of salt
bridges, and leaves more buried polar atoms unsatisfied than the untouched
samples did. The recommendation was wrong as stated, and the cause is that the
objective contains no polar term -- the same objective-specification problem
that made the earlier contact-reward experiment fail, now visible from the
other side.

## E. Reassessment of the hypothesis

> LD1 insufficiently learns spatial dependencies between residues.

**Partly true, badly incomplete, and not the main story.**

* **For it**: pairwise coordination is at ~50% of natural while the
  autoencoder is at 99%, and the excess-clash result is real.
* **Against it, (a) scope**: the marginals are wrong at *every* torsion depth
  (chi1 0.126 to chi4 0.344). A marginal error is not a dependency failure.
* **Against it, (b) magnitude**: the hydrophobic over-segregation (7x) and the
  diversity collapse (57x fewer rotamer outliers, half the within-well spread)
  are far larger effects than the coordination gap, and neither is a
  dependency between neighbouring residues in the sense the hypothesis meant.
* **Against it, (c) specificity**: there is **no distinct higher-order
  failure**. If LD1 were failing to model inter-residue dependence as such,
  3-body structure should degrade faster than pairwise. It does not: 71.9% vs
  70.6%.
* **Against it, (d) solubility**: the dependency deficit is the *one* thing
  ordinary repacking already fixes.

**The better description**: LD1 generates structures that are locally too
clean and globally too tidy -- idealised rotamers, narrowed conformational
spread, exaggerated hydrophobic segregation, over-satisfied electrostatics --
while simultaneously getting the torsion marginals wrong and packing
neighbours more loosely than nature. "Distribution narrowing with marginal
drift" fits the evidence better than "fails to learn spatial dependencies."

## F. Is there a meaningful unsolved problem?

**Yes, and it is not a coordination problem.**

The unsolved problem is **distributional over-idealisation**: a generative
model whose samples are individually plausible and collectively too perfect.
Repacking cannot address it, not because repackers are weak but because they
are not aimed at it -- they are post-hoc geometry optimisers, and the defect
is in the generated distribution. Nor would a better repacker help: the
defect is visible in quantities a repacker holds fixed or actively worsens.

Two things follow for any future work, neither attempted here as instructed:

1. Any correction must act on the **distribution**, not on individual
   structures -- which is a sampling or training-time question, not a
   post-processing one.
2. Any post-hoc geometry step for La-Proteina samples needs a **polar term**
   in its objective, or it will buy sterics with hydrogen bonds. The audit
   measured the size of that trade: -42% H-bonds, -37% salt bridges.

## G. Limits

* **MolProbity, SCWRL, FASPR, AttnPacker and PyRosetta are all unavailable
  locally.** Clashscore, the MolProbity rotamer-outlier definition and a
  published repacking baseline are therefore all absent. The rotamer-outlier
  threshold used here (40 deg from the nearest well) is pre-registered but is
  *not* the MolProbity criterion, and the repacker remains a floor for its
  method family.
* **No hydrogens.** atom37 carries none, so hydrogen bonds are distance-only
  at 3.5 A with no angular criterion. Counts are comparable *across arms*
  (identical treatment) but are not absolute H-bond counts.
* **The Ramachandran check is a proxy** (fraction of non-GLY with phi > 0),
  not a contour-based outlier rate.
* **chi3/chi4 are underpowered** by gate G-C: 5 and 2 residue types.
* **One checkpoint, one length regime**: AE1_ucond_512, 80 samples, mean
  length ~163.
* **No homology separation** between AE1's AFDB training data and either the
  crystal or AFDB evaluation arms, so `ae_recon`'s near-perfect scores may be
  flattered.
* **Multiple comparisons**: ~20 metrics x 5 arms x 4 contrasts. No family-wise
  correction. The conclusions leaned on (odds ratio +25.0, exposed fraction
  -0.32, H-bonds -42%) have intervals far from zero; the marginal ones
  (`afdb - experimental` contacts, omega after repacking) are reported as n.s.
  and not interpreted.
* **Diversity is measured within proteins** (chi1 entropy across residues of a
  type), not across samples. Cross-sample structural diversity is not
  comparable here because the arms contain different protein sets.

## Code and artifacts

| script | artifact |
|---|---|
| `scripts/audit_structural.py` | `results/audit_residues.parquet` |
| `scripts/audit_afdb_control.py` | `results/audit_afdb.parquet` |
| `scripts/audit_triples.py` | `results/audit_triples.parquet` |
| `scripts/audit_report.py` | printed report over the above |
