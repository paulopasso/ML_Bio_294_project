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

## 1. Controls: all seven pass, and one caught a bug in MY code

`scripts/a6_controls.py`, `results/a6_controls.parquet`. Run before any
verdict was formed; the script exits non-zero on any failure.

| control | result |
|---|---|
| C0a MAX_ASA vs hand-typed Tien 2013 | **20/20 identical** |
| C0b aatype ordering vs openfold | **FAILED on the first run — my bug** |
| C0c `laprot.AA3` vs openfold ordering | identical |
| C4 patch clustering, 7 synthetic cases incl. the 8.0 A boundary | 7/7 |
| C7 my Biopython SASA vs their mdtraj SASA | **1.00% mean relative deviation** over 12 structures |
| C5 buried more hydrophobic than exposed | 0.5991 vs 0.2760 |
| C1 inflate 1.5x raises exposed-hydrophobic fraction | 0.369 -> **1.000** |
| C2 sequence shuffle collapses burial OR | 3.241 -> **0.918** |
| C3 real largest patch beats count-matched shuffle | **+0.716 [+0.032, +1.412]** |
| C6 random 9-of-20 "hydrophobic" relabel collapses surf_ratio | generated 0.159 -> **0.913**; crystal 0.596 -> 0.986 |

**C0b is worth recording because it failed against me.** I had assumed the
openfold/AlphaFold `aatype` ordering is alphabetical by one-letter code
(`ACDEFGHIK...`). It is alphabetical by **three-letter** code
(`ALA ARG ASN ASP CYS...`, i.e. one-letter `ARNDCQEGHILKMFPSTWYV`). With my
wrong table every generated residue identity was scrambled, and the scrambled
run gave generated `surf_ratio` = 0.383 — a plausible-looking number, roughly
twice the truth, that I would have reported as a partial failure to reproduce.
A table diff caught it in seconds; no amount of staring at the output would
have. Fixed in `scripts/a6_lib.py`; the corrected run gives 0.159.

---

## 2. Reproduction verdicts

| claim | claimed | my independent value | verdict |
|---|---|---|---|
| **R1** P(largest exposed hyd patch >= 6), LD1 bank | 0.025 | **0.0250** [0.000, 0.0625] | **reproduces exactly** |
| **R2** same, crystal / AFDB | 0.378 / 0.656 | **0.3778** / **0.6556** | **reproduces exactly** |
| **R3** `surf_ratio` LD1 / crystal / AFDB | 0.19 / 0.59 / 0.65 | **0.1906** / **0.5920** / **0.6496** | **reproduces exactly** |
| **R4** MPNN split ~43% assignment / ~57% backbone | 43.4 / 56.6 | arithmetic reproduces; the **directional** claim does not — see F2 | **partly fails** |
| **R5** functional-site OR 2.385 [1.918, 2.925] | 2.385 | their estimator **2.410**; the defensible estimator **1.600 [1.363, 1.872]** | **direction holds, magnitude inflated ~50%** — see F3 |
| **R6** noise effect 6/30 vs 0/30, Fisher p = 0.0237 | 0.0237 | **6/30 vs 0/30, p = 0.0237** | **reproduces exactly** |

R1, R2, R3 and R6 came out of a completely separate code path — my own PDB
parser, Biopython Shrake-Rupley instead of mdtraj, a hand-typed Tien table,
scipy connected components instead of their BFS — and landed on the same
numbers to three or four decimal places. Those four claims are solid as
computed, and I spent no further effort on them beyond the attacks below.

Secondary checks that also passed and need no discussion:
- **A3 length matching.** Arm lengths are well matched already (crystal 166.3,
  AFDB 154.9, generated 162.8). Restricting to common windows leaves the
  deficit intact: L in [100,200] gives 0.325 / 0.558 / 0.021.
- **A4 mean-of-ratios for `surf_ratio`.** Pooled vs mean-of-ratios differ by
  at most 0.020 in any arm under any burial definition. Not a problem here.
  (It *is* a problem for the odds ratio — F3.)
- **A9 bootstrap unit** is protein-level everywhere except
  `exp_fixed_backbone.py` — see F2.
- **E checks.** No non-finite and no exactly-zero coordinates at any
  mask-included atom, in either the 80-protein bank (109,104 atoms) or any of
  the ten cached correction arms. `aatype` never reaches the UNK index 20, so
  no `restype_atom37_mask` mis-indexing. Protocol gate V1 recomputed in full
  (mean **and** sd, see F6): all three power arms pass.

---

## 3. The k-sweep the coordinator asked for, first because it is urgent

`scripts/a6_ksweep.py`, `results/a6_ksweep.parquet`. Agent 5 found an arm that
passes the pre-registered test at k=6 and nowhere else. The question is
whether the two numbers already built on `P(largest patch >= k)` have the same
fragility. **They do not.** Both are robust across k=3..10, and both are in
fact *stronger* away from k=6.

### H1, the population claim — robust (my own patch implementation, n=90/90/80)

| k | crystal | AFDB | generated | crystal/gen | Fisher gen vs crystal |
|---|---|---|---|---|---|
| 3 | 0.856 | 0.944 | 0.250 (20/80) | 3.4x | 3.9e-16 |
| 4 | 0.600 | 0.856 | 0.125 (10/80) | 4.8x | 8.2e-11 |
| 5 | 0.489 | 0.744 | 0.075 (6/80) | 6.5x | 1.2e-09 |
| **6** | **0.378** | **0.656** | **0.025 (2/80)** | **15.1x** | 2.8e-09 |
| 7 | 0.256 | 0.556 | 0.025 | 10.2x | 1.5e-05 |
| 8 | 0.156 | 0.467 | 0.025 | 6.2x | 3.5e-03 |
| 9 | 0.111 | 0.356 | 0.025 | 4.4x | 3.6e-02 |
| 10 | 0.100 | 0.311 | 0.013 | 8.0x | 2.0e-02 |

Significant at **every** k, and the threshold-free versions agree: mean largest
patch **5.300 [4.644, 5.967]** / **8.678 [7.522, 9.933]** / **2.275 [1.762,
3.000]**, patches>=3 2.033 / 3.089 / 0.388, all CIs disjoint.

**One correction to the way it is stated.** The "15-26x deficit" is the ratio
at *exactly* the k where it peaks, because generated plateaus at 2/80 from k=6
through k=9 while the naturals keep falling. Across the sweep the ratio runs
3.4x–15.1x, and on the threshold-free mean it is 2.3x (crystal) / 3.8x (AFDB).
Quote the sweep or the mean, not the maximum of a ratio.

### H2, the correction claim — robust, and k=6 is its WEAKEST point

| k | baseline | noise 1.0 | Fisher p | vs alpha=0.025 | vs alpha=0.0125 |
|---|---|---|---|---|---|
| 3 | 5/30 | 23/30 | 3e-05 | PASS | **PASS** |
| 4 | 2/30 | 18/30 | 4e-05 | PASS | **PASS** |
| 5 | 0/30 | 13/30 | 2e-04 | PASS | **PASS** |
| **6** | **0/30** | **6/30** | **0.0237** | PASS | **fail** |
| 7 | 0/30 | 6/30 | 0.0237 | PASS | fail |
| 8 | 0/30 | 4/30 | 0.1124 | fail | fail |
| 9 | 0/30 | 2/30 | 0.4915 | fail | fail |

Threshold-free: **delta mean largest patch +2.800 [+1.933, +3.667]**. Held-out
seeds 1+2 only (seed 0 chose the arm): k=5 gives 10/20 vs 0/20, p = 0.0004.

So the effect is overwhelming at k=3-5 and marginal at k=6 — the pre-registered
primary metric picked the least favourable threshold in the whole range. See F5
on why this matters for the Bonferroni alpha.

### Agent 5's artifact diagnosis: CONFIRMED, and the reason is a comparator error

Verified independently from `results/a5_proteins.parquet`. The right comparison
for B2 is against its own control (high noise, unrefined), not against B0:

| high/rosetta vs high/none | k=3 | k=4 | k=5 | **k=6** | k=7 | k=8 | k=9 |
|---|---|---|---|---|---|---|---|
| counts | 23v23 | 19v18 | 13v13 | **9v6** | 6v6 | 4v4 | 3v2 |
| Fisher p | 1.000 | 1.000 | 1.000 | **0.552** | 1.000 | 1.000 | 1.000 |

Rosetta's own increment is **not significant at any k**, including 6. Mean
largest patch moves **+0.200**. The mechanism is confirmed: +0.0091 mean RSA on
the generated arm, and the crystal control moves **further** (+0.0138 RSA,
+102.1 A^2 exposed hydrophobic SASA) — so it is the tool inflating RSA, not the
arm gaining patches. Agent 5 is right.

**What produced the 9/30 vs 0/30, p = 0.0019 figure is a comparator error, not
a threshold error.** It compares B2 against **B0** (the shipped default), and
essentially all of it is the noise that B1 already delivers. Protocol section 6
forbids exactly this: "an arm wins only if it Pareto-dominates the best
baseline, not over default La-Proteina." Against B1 the arm does nothing.
Contrast the discriminator: noise_global_1.0 moves the continuous metric
+2.800 [+1.933, +3.667], the Rosetta increment +0.200 [-0.133, +0.600] — a 14x
difference with one CI excluding zero and the other including it. The
continuous metric separates a real effect from a threshold flip; the k-sweep
confirms it. **Recommend: make the continuous metric (mean largest patch,
protein-level bootstrap) the primary and keep P(>=k) as the sweep.**

### The coordinator's V3 recalibration: correct, with one caveat

Independently recomputed with my own parser (n=90 per arm, `a6_lib.read_pdb`):

| arm | Rg/L^0.38 | frac > 2.45 | frac > 3.00 |
|---|---|---|---|
| crystal | **2.3174** [2.2446, 2.4086] | 0.156 | 0.067 |
| AFDB (pLDDT >= 80) | **2.7241** [2.6153, 2.8494] | 0.622 | 0.233 |
| LD1 bank | 2.1297 [2.1127, 2.1471] | 0.000 | 0.000 |

(a) **2.734 is right** — I get 2.7241 on 90 structures with an independent
parser against Agent 5's 2.734 on 30. (b) The old window [1.95, 2.45] did
reject real AFDB: 62% of individual AFDB structures and the arm mean both sit
outside it. The diagnosis is correct. (c) The new window [1.90, 3.00] admits
AFDB at the arm-mean level (2.724) and still rejects incoherent 25-step output
(3.288), so it does its job. (d) **What was silently affected:** the AFDB
reference arm itself, which carries `gates = False` in `a5_summary.parquet` and
fails **only** V3 — ca_mean 3.8399, ca_sd 0.0410, clash 0.0012, mean RSA 0.3474
all pass. No *generated* arm was affected: every LD1-derived arm sits at
2.08–2.41, inside the old window too. So the miscalibration cost nothing except
marking the correct reference population invalid.

**Caveat, so nobody over-reads a V3 PASS:** the new window is 1.10 wide and
spans everything from LD1's compact output through crystal to beyond AFDB. V3
is now a backstop against gross incoherence, and V1 already catches that
(25-step output has CA-CA sd 6.29). "V3 PASS" is no longer evidence that an
arm is protein-like in compactness. Fine as a gate; not a finding.

---

## 4. Ranked findings

Ranked by whether they change a conclusion. Each is labelled
**(i)** invalidates a conclusion, **(ii)** a bug with measured-small impact, or
**(iii)** a design concern that is not a bug.

### F1 **(i)** — 60% of the "surface hydrophobic deficit" is side-chain placement, not identity assignment

`scripts/a6_circularity.py`, `results/a6_residues.parquet` (41,928 residues).

RSA is computed from a residue's own side-chain atoms, so it cannot tell
"a polar residue was assigned to an exposed position" from "a hydrophobic
residue was assigned to an exposed position and then folded its side chain
back against the protein". Every project claim is phrased as the first. I split
them with two conditional probabilities on the same residues, using the
backbone-exposed tercile (backbone-only SASA, identity-free) as the
conditioning set:

| | crystal | AFDB | generated | natural/gen |
|---|---|---|---|---|
| **circular metric** P(hyd \| RSA>0.5)/own hyd frac | 0.5936 | 0.6697 | 0.1845 | **3.63x** |
| **step 1, assignment** P(hyd \| bb-exposed)/own hyd frac | 0.7793 | 0.8330 | 0.5018 | 1.66x |
| step 1', same with CB-neighbour tercile | 0.5945 | 0.6761 | 0.2698 | 2.51x |
| **step 2a** P(RSA>0.5 \| **hyd** AND bb-exposed) | 0.3863 | 0.5400 | **0.1930** | 2.80x |
| **step 2b** P(RSA>0.5 \| **polar** AND bb-exposed) | 0.5236 | 0.6964 | **0.5417** | 1.29x |
| **step 2, placement** = 2a/2b | 0.7379 | 0.7754 | **0.3563** | 2.18x |

Log-scale decomposition of the RSA deficit:

| reference | total | assignment | placement | residual |
|---|---|---|---|---|
| AFDB | +1.2890 | +0.5067 (**39%**) | +0.7778 (**60%**) | +0.0045 (0%) |
| crystal | +1.1683 | +0.4401 (38%) | +0.7281 (62%) | +0.0000 (0%) |

Row 2b is the control that makes this readable: LD1's **polar** residues at
backbone-exposed positions reach RSA > 0.5 at **0.5417**, slightly *above*
crystal's 0.5236. So this is not an arm that is globally tighter. It is
specifically LD1's hydrophobic side chains, at backbone positions that are
exposed, that report themselves buried — at 0.193 against crystal's 0.386.

**Not an attenuation artifact.** The obvious objection is that identity-free
burial measures are blunter and shrink every effect. The CB-neighbour measure
has essentially the *same* dynamic range as RSA on natural proteins (distance
from the shuffle null: crystal 0.405 vs 0.406, AFDB 0.324 vs 0.330) and still
gives 2.51x rather than 3.63x. The backbone-SASA measure *is* blunter (0.221 /
0.167) and gives 1.66x, which is why I report the CB-neighbour number as the
honest identity-free estimate.

**Not a rotamer error either, and this is Agent 5's contribution not mine.**
FASPR repacks side chains physically with chi1 accuracy 0.837 on deposited
crystals; on LD1 structures it moves 12.7% of chi1 angles and changes
`surf_ratio` by **+0.002** (0.1607 -> 0.1628). So LD1's inward-folded
conformations are the physically preferred ones given its backbone. The
placement term is real structure, not a bad rotamer choice.

**What has to change:**
1. EXPLORATORY-overidealisation section 6, confirmed item 6 — "The deficit is a
   **count** deficit, not a placement deficit" — is **contradicted**. 60% of it
   is placement.
2. The same section's item 3, "It is an **assignment** phenomenon", was already
   softened to 43/57; my independent estimate (39% assignment under RSA, or
   equivalently 2.51x of 3.63x surviving identity-free burial) agrees, which is
   reassuring for R4's *magnitude*.
3. The residual that section 2 of the retraction called "a property of their
   local surface geometry, not their overall compactness, and **not yet
   identified**" **is now identified**: it is hydrophobic side-chain burial
   forced by the backbone at positions whose backbone is exposed.
4. It explains, mechanistically, why no sequence-level intervention can close
   the gap, which the project had established empirically but not explained.

### F2 **(i)** — "the backbone is the larger cause" is not supported; and every MPNN CI is 1.6-1.8x too narrow

`scripts/a6_split_audit.py`, `results/a6_split_audit.parquet`. No model re-run:
all of this is visible in the committed `results/fixed_backbone.parquet`.

**(a) Bootstrap unit.** ProteinMPNN was asked for 4 sequences per temperature
per backbone, so each MPNN cell holds **160 rows from 40 proteins**, and
`exp_fixed_backbone.py::ci` resamples the rows. Four sequences off one backbone
are not four independent observations. That violates the script's own gate G3
("protein-level bootstrap CIs throughout") and protocol section 3.

| cell | rows | proteins | row bootstrap (upstream) | protein bootstrap | CI width |
|---|---|---|---|---|---|
| crystal/mpnn T=0.1 | 160 | 40 | 0.6122 [0.5898, 0.6342] | 0.6122 [0.5759, 0.6481] | **1.63x** |
| afdb/mpnn T=0.1 | 160 | 40 | 0.7665 [0.7363, 0.7951] | 0.7665 [0.7135, 0.8197] | **1.81x** |
| generated/mpnn T=0.1 | 160 | 40 | 0.3908 [0.3574, 0.4239] | 0.3908 [0.3358, 0.4509] | **1.73x** |

Point estimates are unaffected. The counter-hypothesis control still survives
the corrected bootstrap: crystal native 0.6051 [0.5622, 0.6477] vs MPNN T=0.1
0.6122 [0.5759, 0.6481], so **ProteinMPNN is still not biased low on natural
backbones** and that control holds.

**(b) The split depends on two unregistered choices.**

| reference | T | total gap | assignment | backbone |
|---|---|---|---|---|
| MPNN on crystal bb | 0.1 | 0.3916 | **43.4%** | 56.6% |
| MPNN on crystal bb | 0.3 | 0.3722 | **54.5%** | 45.5% |
| MPNN on AFDB bb | 0.1 | 0.5458 | **31.2%** | 68.8% |
| MPNN on AFDB bb | 0.3 | 0.5334 | **38.0%** | 62.0% |

31.2% to 54.5% across four equally defensible cells, and the reported one
(crystal, T=0.1) is the choice that maximises the backbone share. The project
argues elsewhere that AFDB is the correct reference because it is LD1's
training distribution; using it moves the answer. With the protein-level
bootstrap, the split is **43.5% [32.3%, 57.1%]** — the CI **includes 50%**.

**Verdict:** the arithmetic reproduces and "both causes are real and
comparable in size" stands. The directional claim in commit 78d8a92,
"the backbone is the larger cause", does not. It should read: *the two causes
are of comparable size, 43% [32%, 57%] assignment, and the data do not
establish which is larger.*

**(c) (iii)** The decomposition is sequential and order-dependent: swap the
designer first, then the backbone. The other ordering needs LD1's designer on
a crystal backbone, which cannot be run, so only one of the two orderings is
computable and the number is not a Shapley value. Worth one sentence in the
write-up.

### F3 **(i for the number, not the direction)** — the functional-site OR is inflated ~50% by an arithmetic-mean-of-ratios estimator

`scripts/a6_functional.py`, `results/a6_functional_or.parquet`. 123 usable raw
entries, my own parser and SASA. The known-sign gate passes on this population
(P(hyd\|buried) 0.5915 vs P(hyd\|exposed) 0.2691).

| estimator | n | OR |
|---|---|---|
| arithmetic mean of per-protein ORs, zero-cell proteins dropped — **upstream** | 70 | **2.410** [1.918, 2.996] |
| geometric mean of ORs, same subset | 70 | 1.751 [1.456, 2.097] |
| geometric mean, Haldane-Anscombe, ALL proteins | 123 | 2.111 [1.870, 2.379] |
| **Mantel-Haenszel pooled, ALL proteins** | 123 | **1.600 [1.363, 1.872]** |
| Mantel-Haenszel pooled, upstream's own subset | 70 | 1.627 [1.386, 1.889] |

My replication of their estimator gives 2.410 against their reported 2.385, so
the estimator is identified correctly. The arithmetic mean of a ratio is not
the ratio of means and is driven upward by proteins with small denominators.

**The selection is NOT the problem, which is worth being precise about.**
`if min(a,b,c,dd) > 0` drops 53 of 123 proteins, 52 of them because a == 0
(no exposed functional hydrophobic at all) — the evidence against enrichment.
But MH on their subset (1.627) and on all 123 (1.600) barely differ, so the
dropping costs almost nothing. **The inflation is entirely the estimator.**

**H1 survives**: every estimator's CI excludes 1.0. The claim should be stated
as **OR ~1.6 [1.36, 1.87]**, i.e. a ~1.6-fold enrichment, not "2.4-2.6x". The
per-class figures (ligand 2.605, interface 2.461) carry the same inflation and
should be recomputed the same way.

**My own hypothesis here was wrong and I report it as refuted.** I pre-stated
(A6) that ligand pockets are concave, so "functional exposed" residues might
simply be less exposed, making the enrichment a burial gradient. Measured:
mean RSA 0.4541 (functional) vs 0.4660 (non-functional), paired difference
only -0.0143 [-0.0261, -0.0025]; and the RSA-stratified Mantel-Haenszel OR is
**1.798** against a crude 1.784, ratio **1.007 [0.994, 1.021]**. The burial
confound explains **none** of the enrichment. The functional signal is real.

### F4 **(iii)** — "functional patches are bigger" is 87% induced by its own definition

`scripts/a6_functional.py --patches`,
`results/a6_patch_function_{obs,null}.parquet`. This is the same failure mode
as the retracted rho = 0.821: a statistic produced by its own construction.

A patch is called functional if **any** of its residues touches an annotation,
so a larger patch has more chances to be called functional. Control: keep every
protein's annotation **rate** and every patch, randomise *which* exposed
residues are annotated.

| | share called functional | mean size, functional | mean size, non-functional | difference |
|---|---|---|---|---|
| observed | 30.2% (77/255) | 6.08 | 3.98 | **+2.09** |
| null (30 draws) | 35.9% | 5.78 | 3.97 | **+1.81 [+1.60, +2.02]** |

**87% of the size difference is induced.** The observed functional share is
also *below* the null's, so once size is accounted for, annotations are if
anything slightly anti-associated with hydrophobic patches.

**Why it matters, and why it is only (iii).** "Functional patches average 5.88
residues" is what justifies **k = 6** as the functional patch size, and k = 6
is the protocol's primary metric. The threshold rests on a near-entirely
induced statistic. But the k-sweep in section 3 shows the deficit is present
and significant at every k, so **no measured conclusion flips**. What must go
is the sentence "it lands precisely on the size class that carries function" —
size does not demonstrably discriminate function here. The OR result (F3) is
the surviving evidence that the suppressed population is functionally
enriched, and it does not depend on size.

### F5 **(i)** — the noise result does not clear the protocol's own Bonferroni alpha, and k = 6 is the worst threshold to have chosen

Three separate problems with the same headline, all quantified in section 3:

1. **Alpha.** `exp_correction_power.py` pre-registered alpha = 0.025
   (Bonferroni over 2 comparisons) and got p = 0.0237 — clearing by 0.0013.
   Protocol section 3 says "Bonferroni over the number of arms compared against
   the baseline". The benchmark has five arms with B0 as baseline, so four
   comparisons and **alpha = 0.0125**. At k = 6, p = 0.0237 **fails**.
2. **Tuning-seed leakage.** Seed 0 selected noise = 1.0 among {0.3, 0.6, 1.0}
   and is then pooled into the final 30. On the two held-out seeds alone:
   5/20 vs 0/20, p = 0.0471 at k = 6 — fails both alphas. (Protocol section 6
   does sanction pooling all three seeds, so this is leakage the protocol
   permits, not a violation.)
3. **But the effect itself is robust and k = 6 is simply the wrong place to
   test it.** At k = 5: 13/30 vs 0/30, p = 2e-04 — clears alpha = 0.0125 by a
   factor of 60, and on the held-out seeds alone 10/20 vs 0/20, p = 0.0004.
   The threshold-free metric moves +2.800 [+1.933, +3.667].

**Verdict:** the correction effect is real and large; the *reported statistical
claim* is the weakest available version of it. Recommend re-reporting on the
continuous metric with the k-sweep alongside, at alpha = 0.0125, rather than
defending p = 0.0237.

### F6 **(ii)** — four implementation defects, measured

**(a) `scripts/exp_correction_noise.py::measure`, the `seq=` path.** The SASA
numerator comes from LD1's side chains (`am` and the written PDB are built from
`aa`) while the MAX_ASA denominator and the hydrophobic label come from
ProteinMPNN's `seq`. RSA is a ratio of two different sequences. Affects only
the `mpnn_redesign` arm, which is the project's existing-method comparator, so
a bias there flatters the proposed arm. Measurement in section 5.

**(b) `scripts/exp_correction_noise.py::validity` implements half of V1.** It
tests `ca_sd <= 0.10` but never `mean in [3.75, 3.85]`. Recomputed in full:
baseline 3.8157, noise 1.0 3.8235, mpnn 3.8157 — **all pass anyway**, so no
reported verdict changes. Agent 5's `a5_report.py::gates` implements V1
correctly, so the defect is confined to the older scripts.

**(c) `scripts/exp_functional_sites.py::Keep.accept_atom`** reads
`a.element != "H" and not a.is_disordered() or True`. By Python precedence this
is `(... ) or True`, i.e. **always True** — the atom filter is a no-op.
Measured: 13 of 140 raw entries carry hydrogens (up to 757 H atoms reach the
written chain file) and 48 of 140 carry altlocs. Effect on mean residue SASA:
**+1.0% to +1.2% on the 13 hydrogen-bearing entries and 0.00% on every other
entry.** Negligible; the OR finding does not turn on it.

**(d) `scripts/exp_correction_power.py` uses an unpaired test on paired arms.**
`mpnn_redesign` is built from the *same* 30 baseline backbones, so the two arms
are matched, yet Fisher's exact (unpaired) is used. McNemar / exact binomial on
discordant pairs is the right test. Direction of the error is not obvious a
priori; measurement in section 5. At 3/30 vs 0/30 it cannot change the "not
significant" verdict either way.

### F7 **(iii)** — `rot_tvd` is composition-induced, and real crystals score as badly as LD1 on it

Agent 3's `a3_metrics.py::chi1_diversity` and Agent 5's `rot_tvd_afdb` pool
chi1 rotamer states across residue types and compare against a pooled AFDB
reference. Per-type chi1 preferences are not remotely similar — VAL is 80% t,
SER 54% p, ILE 84% m, against a pooled 0.575/0.141/0.285 — so changing the
composition alone moves the TVD.

Measured: hold every residue type's AFDB rotamer distribution **fixed** and
change only the composition. The shipped LD1 default's composition induces
TVD = **0.0730**; the noise-1.0 composition induces **0.0154** (and the AFDB
composition, as a sanity check, induces exactly 0.0000). Against measured TVDs
of 0.0956 (low) and 0.0682 (high), that is ~76% and ~23% of the respective
values, and the *difference between the arms* runs in the direction that
composition alone predicts — noise 1.0 would look like it had better rotamer
fidelity purely because its composition is closer to AFDB.

Corroborating internal check: **deposited crystal structures score
rot_tvd = 0.0723** against AFDB — as "bad" as LD1's 0.0956. A diversity metric
on which experimental structures are indistinguishable from the model cannot
discriminate arms.

Fix: compute the TVD **per residue type** and average, or composition-match the
comparison. Not a bug in either script; the metric definition is the problem.
Note the protocol's Pareto criterion uses chi1 **entropy**, not TVD, so no
success verdict currently depends on this.

### F8 **(iii)** — FASPR and Rosetta arms pass covalent-geometry metrics by construction

In `results/a5_summary.parquet`, `worst_bond` after FASPR is 0.0325 / 0.0323 /
0.0310 / 0.0316 for crystal / AFDB / low / high, with CIs about 0.0002 wide,
against 0.0846 / 0.0203 / 0.1189 / 0.1735 unrefined. Repackers rebuild side
chains from an ideal-geometry library, so bond and angle deviation become
constant by construction and cannot discriminate a refined arm. V1 and V2
(backbone CA-CA, heavy-atom clashes) are unaffected and remain informative.
State this so "FASPR improves covalent geometry" is never read as a quality
win — it is a tautology of how the tool builds atoms.

### F9 **(iii)** — count and area metrics are not length-normalised

Agent 5's arms sit at crystal L = 169.3, AFDB L = 159.8, and low/high at
exactly L = 128. `n_exposed_hyd` and `exposed_hyd_sasa` scale with chain
length, so:

| | crystal | AFDB | high | low |
|---|---|---|---|---|
| exposed hyd SASA, raw | 1718 | 2691 | 1356 | 429 |
| **per residue** | **11.77** | **18.63** | **10.59** | **3.35** |

The crystal/low ratio falls from 4.01x to 3.51x, and crystal/high from 1.27x to
**1.11x** — i.e. the high-noise arm is much closer to crystal per residue than
the raw number suggests. `P(largest >= k)` is *not* materially
length-confounded (checked directly: L in [100,200] gives 0.325 / 0.558 /
0.021, essentially the unrestricted values). Report per-residue, or restrict
to L in [120, 140].

### F10 **(iii)** — protocol amendment 2 gives the secondary metric only to post-hoc-selected arms

Answering the coordinator's item 3 directly. Amendment 2 assigns the secondary
metric to "B0 default, **the strongest baseline**, and **the best proposed
arm**" — and both of those are identified *after* the primary results are in.
The consequence is a selection asymmetry: the only arm that receives a second,
independent quality measurement is the one that already looked best on the
first, and the only baseline it is measured against is the one that already
looked strongest on the first. An arm that is mediocre on the primary but would
dominate on standard self-consistency can never demonstrate it, and a baseline
that is weak on the primary but strong on the secondary never gets to beat the
winner.

**Budget-neutral alternatives**, both inside the approved 288 refolds:
- **2 sequences x 24 proteins x 5 arms = 240 refolds (~2.3 h)**, which removes
  the post-hoc selection entirely and leaves 48 refolds of slack; or
- **3 x 24 x 4 arms = 288 refolds**, dropping only the weak greedy reference
  arm, which is named in advance in the protocol rather than chosen from
  results.

If neither fits, the honest alternative is amendment 2's own fallback — drop
the secondary metric and report that — rather than report it for a winner
chosen by the primary.

### F11 **(ii/iii)** — Agent 2's designability gate reproduces; one of my three suspicions was right and it was the small one

`scripts/a6_designability_audit.py`,
`results/a6_designability_audit.parquet`. Per amendment 1 I did **not** run
ESMFold; everything is recomputed from `results/a2_validation.parquet` and from
the PDB files.

| check | claimed | mine | verdict |
|---|---|---|---|
| D1 mean scTM, bootstrap CI | 0.934 [0.873, 0.975] | **0.9341 [0.8732, 0.9739]** | reproduces exactly; 11/12 >= 0.8; L<=130 subset n=6 mean 0.9739 min 0.9478 |
| D2 max pairwise sequence identity | 0.297 | **0.3101** (1PDO vs 1D02) | non-redundancy confirmed, 0/66 pairs above 0.40; the 0.013 gap is alignment parameters |
| D3 r(pLDDT, scTM) | 0.949 | **0.9487** | reproduces; **my leverage concern is refuted** |
| D4 1D02 attributed to a DNA-clamped dimer | — | **supported** | see below |
| D5 n = 12 inclusion | — | post-hoc rule, conservative direction | see below |

**D3 — I was wrong and say so.** I pre-stated that an r computed on 12 points
with 2 low outliers is leverage-fragile. It is not: partial r controlling for
chain length is **0.929**; leave-one-out never drops below 0.9472; and among
the **10 passing structures alone**, whose scTM range is only 0.948–0.991,
r = **0.857** (partial 0.910). The screen is not an artifact of its own
failures. It is usable as amendment 3 describes.

**D4 — the attribution is supported, not convenient.** `data/crystal_raw/1D02.pdb`
holds protein chains A (197 residues) and B (200), **plus two 10-nucleotide
nucleic-acid chains C and D**. Of chain A, 65 residues (**33%**) lie within
5 A of another chain, and **43% of its exposed residues** do. Refolding chain A
as an isolated monomer should fail, and 0.627 is what that looks like.

**New, and worth adding to Agent 2's write-up:** the *other* low point, 1JM1
(scTM 0.872, pLDDT 68.2), is genuinely monomeric with **zero** interface
residues — but it carries **4 FES (iron-sulfur) clusters and 1 MG**. Its fold
depends on metal cofactors ESMFold does not model. So both low points have an
independent structural explanation and neither indicates a pipeline defect.

**D5 and the limitation that actually bounds everything.** The identity < 0.40
rule was written after a first candidate set was found 98-99% redundant, so it
is post-hoc — but it makes the gate strictly *harder*, so the direction is
conservative and I do not count it against the result. The real bound is one
the protocol owns, not Agent 2: **every gate structure is a pre-2010 PDB entry,
i.e. inside ESMFold's training distribution.** The gate therefore establishes
that the *pipeline* is correct — parsing, chain selection, TM normalisation,
residue correspondence, pLDDT scaling — and cannot establish ESMFold's accuracy
on *generated* sequences, which is the quantity every designability claim in
this benchmark actually needs. Amendment 3 states this; I am confirming it is
the right caveat and that it is load-bearing.

**Code review of `scripts/a2_refold.py`, answering the coordinator's three
specific questions.** I found nothing wrong.
- *One-residue offset?* Impossible by construction: `compare()` hands both CA
  traces to `tmtools.tm_align`, which computes its own correspondence; there is
  no index-paired assumption to shift. And `tm_score_indexed` is carried
  alongside as a register-shift cross-check, which is the right instinct.
- *Right reference coordinates?* `read_pdb` reads `data/crystal`, keeps the
  first altloc per atom name, drops residues lacking CA, and when several
  chains are present keeps the largest — and the same `order` list builds both
  `seq` and `ca`, so the sequence handed to ESMFold and the coordinates
  compared against always refer to the same residues.
- *Missing atoms / chain breaks in the denominator?* `compare` uses CA only, so
  absent side-chain atoms cannot change anything; `tm` is normalised by the
  reference length, which is the designability convention. Residues without CA
  leave both arrays together, never one.
- The `refold()` tokenizer-id assertion deserves specific credit: it guards the
  single failure mode that would fold a scrambled sequence and still return
  plausible coordinates.
- **One genuine gap, not currently biting.** `read_pdb` returns the
  **observed** sequence, so an entry with unobserved internal residues would be
  folded as a fused contiguous chain and compared against a broken reference.
  All 12 gate entries have `n_gaps = 0` and `max_gap <= 3.92 A`, so the gate
  set is clean — but that is observed, not enforced. Recommend asserting
  `n_gaps == 0` (or excluding on it) before the pipeline is pointed at new
  references.

### F12 **(iii)** — Agent 4's guidance is only meaningful after t ~ 0.15, and its own data says so

From `results/a4_gate2_cleanpred.parquet`: the decoded **clean prediction** has
CA-CA mean 0.41 A and 491 clashes per residue at t = 0.0023, and 2.18 A with
3.5 clashes at t = 0.039. It first becomes protein-like at t = 0.158 (CA-CA
3.73, clash 0.14) and is clean from t = 0.357 (3.78, 0.055). The protocol
already warns that a mid-trajectory `x_t` is not a sample; this measures the
same thing for the *clean prediction*, which is what Agent 4 guides on. A
gradient taken on a structure with 491 clashes per residue is not a physical
gradient. Recommend gating the guidance window at t >= 0.15 on this measured
threshold rather than guiding from step 0, and reporting the window used.

### F13 **(iii)** — Agent 3's realised sweep already departs from its pre-registration

`results/a3_arm_config.json` and `results/a3_samples.npz` currently hold six
cells of the pre-registered 3x3 backbone x latent grid at L = 128 seed 0
(`bb0.1_lat0.1`, `bb0.1_lat0.5`, `bb0.1_lat1`, `bb0.5_lat0.1`, `bb0.5_lat0.5`,
`bb0.5_lat1`) plus one cell that is **not in the grid at all**:
`bb0.5_lat1_bbscore1` at **L = 64, n = 2**. Section 1 of `AGENT-3-sampling.md`
pre-registers a 3x3 grid over two knobs at L = 128, n = 8; `bbscore` is a third
knob and L = 64 is not a protocol length (section 3: 128 primary, 200
secondary). Agent 5 has already pulled that cell into `a5_proteins.parquet` as
an arm. Most likely a probe rather than a sweep cell — but it needs to be
labelled as a probe and excluded from the sweep, or the pre-registration needs
amending in writing, before any selection is made on it. The `bb0.5_lat0.5`
cell is also missing from the metrics table, so the 3x3 screen is incomplete as
of this writing and the sweep is still in flight.

---

## 5. The MPNN burial mismatch, measured (F6a and F6d)

`scripts/a6_mpnn_burial.py`, `results/a6_mpnn_burial.parquet`. ProteinMPNN
re-run on the same 30 cached baseline backbones, written out by me as
**backbone-only, GLY-labelled** PDBs so no identity information reaches the
designer at all. MPNN changed the identity at **47.4%** of positions.

**The clean proof that the defect is real.** In
`results/correction_power.parquet`, `baseline` and `mpnn_redesign` are the same
30 structures — `ca_sd`, `ca_mean`, `clash` and `rg` agree to **exactly 0.0e+00**
in every protein. The SASA is computed from LD1's atoms in both arms, so the
SASA numerator is identical too. Yet `mean_rsa` differs by **+0.0305**
(per-protein range +0.0007 to +0.0966). That entire difference is the MAX_ASA
denominator being taken from a different sequence. My independent
reconstruction gives **+0.0323**, the same thing.

| burial definition | arm | surf_ratio | P(>=6) | k/n | patches>=3 |
|---|---|---|---|---|---|
| **upstream, mismatched num/denom** | MPNN | 0.5474 [0.4596, 0.6334] | 0.167 | 5/30 | 1.267 |
| self-consistent LD1 RSA | LD1 | 0.1602 [0.1159, 0.2049] | 0.000 | 0/30 | 0.167 |
| backbone-only SASA, identity-free | MPNN | 0.6129 [0.5601, 0.6674] | 0.467 | 14/30 | 1.933 |
| backbone-only SASA, identity-free | LD1 | 0.4409 [0.3963, 0.4861] | 0.233 | 7/30 | 1.200 |
| CB-neighbour tercile, identity-free | MPNN | 0.4275 [0.3634, 0.4948] | 0.067 | 2/30 | 0.700 |
| CB-neighbour tercile, identity-free | LD1 | 0.1968 [0.1596, 0.2367] | 0.000 | 0/30 | 0.000 |

**I pre-stated the direction of this bias and I got it backwards.** I expected
the mismatch to *depress* the MPNN arm (large hydrophobics have large MAX_ASA,
so placing one on a small LD1 side chain deflates its RSA) and therefore to
flatter the proposed noise arm. Measured, MPNN's mean denominator is *smaller*
than LD1's (197.9 vs 206.9, ratio 0.957), so the net effect **inflates** the
MPNN arm's RSA by +0.032, classifying more positions as exposed.

**Consequence, stated plainly: the bug flatters the comparator, not the
proposed method.** The reported `mpnn_redesign` surf_ratio of 0.5277 — quoted
as *higher* than noise 1.0's 0.4871 — is inflated by this; and the MPNN arm was
nevertheless not significant (3/30, p = 0.2373). Correcting the bug makes the
baseline weaker, so **the project's conclusion that MPNN redesign does not
reach significance is safe, and if anything understated.** What must be
withdrawn is the comparison of the two arms' `surf_ratio` point estimates,
because one of them is measured on a different denominator from the other.

**F6d, the paired test.** With the matched test the picture changes in the
opposite direction: discordant pairs 5 MPNN-only vs 0 LD1-only gives an exact
binomial **p = 0.0625**, against upstream's unpaired Fisher **p = 0.2373** on
comparable counts. Using an unpaired test on paired arms **cost power** and
understated the MPNN arm. So F6a and F6d push in opposite directions and
partly cancel; neither flips the "not significant at alpha = 0.025" verdict.

**Recommended fix for the benchmark**, since B4 (MPNN redesign) is a required
literature baseline: either repack the MPNN sequence onto the backbone with
FASPR — Agent 5's pipeline already does exactly this and is validated at chi1
recovery 0.837 — and then measure RSA self-consistently, or measure every arm
on the identity-free CB-neighbour burial. Do not mix numerator and denominator.

---

## 6. What I tested and did not find

Reported so the audit is not only a list of hits. These were pre-stated
attacks (section 0.4) that **failed**, which is information.

- **A6, the burial confound in the functional claim — refuted.** RSA-adjusted
  OR 1.798 vs crude 1.784, ratio 1.007 [0.994, 1.021]. Functional exposed
  residues are only 0.0143 RSA less exposed than non-functional ones. This was
  my best hypothesis going in and it is wrong.
- **A3, length matching — no problem.** Arm lengths are already well matched
  (166.3 / 154.9 / 162.8) and restricting to common windows leaves P(>=6)
  essentially unchanged. Only Agent 5's *count* metrics need normalising (F9).
- **A4 for `surf_ratio` — no problem.** Pooled vs mean-of-ratios differ by at
  most 0.020 in any arm under any of three burial definitions. The
  mean-of-ratios bias is real only for the odds ratio (F3).
- **A5, zero-cell selection — real but almost costless.** 53 of 123 proteins
  are dropped, 52 for a == 0, but Mantel-Haenszel on the kept subset (1.627)
  and on all 123 (1.600) barely differ. The estimator, not the selection, is
  what inflates the OR.
- **D3, leverage in r(pLDDT, scTM) — refuted.** Partial r | length = 0.929;
  r = 0.857 among the 10 passing structures alone.
- **E, implementation traps — none found in the sampled data.** No non-finite
  and no exactly-zero coordinates at any mask-included atom across 109,104
  bank atoms and all ten cached correction arms; `aatype` never reaches the UNK
  index; V1 recomputed in full passes for every power arm.
- **A7, tune-on-seed-0 — honoured.** `exp_correction_noise.py` sweeps six arms
  at `SEED = 0` only and `exp_correction_power.py` adds seeds 1 and 2 to the
  two arms chosen from that screen. Agent 3's `AGENT-3-sampling.md` pre-states
  its selection rule and its freeze step before any sweep number. The only
  leakage is that seed 0 is pooled into the final estimate, which protocol
  section 6 explicitly permits (F5 quantifies it: on held-out seeds alone the
  k = 6 result is p = 0.0471, and the k = 5 result p = 0.0004).
- **The crystal-control pattern the coordinator asked about.** Agent 5 applies
  it (FASPR costs -12.2% of H-bonds on deposited structures, so the loss is
  intrinsic to rotamer-library repacking). Checking the others: Agent 3 has a
  natural reference in `a3_reference.csv`; Agent 2's whole gate *is* a crystal
  control; Agent 4's gates are self-referential (clean prediction vs noisy
  `x_t`) and would benefit from one — a crystal structure pushed through the
  same objective and gradient step, to show the step does not degrade a
  structure that is already correct. **That control is missing and I recommend
  it.** The place it is most clearly missing historically is
  `exp_correction_noise.py`'s MPNN arm, which had no crystal control and whose
  denominator bug a crystal control would have exposed immediately: run the
  same mismatched measurement on a crystal structure with a permuted sequence
  and the mean RSA shifts for no physical reason.

---

## 7. Verdict summary

**Survive independent reproduction, unchanged:**
- P(largest exposed hydrophobic patch >= 6) = 0.025 / 0.378 / 0.656 — exact,
  and robust across k = 3..10 and on the threshold-free mean.
- `surf_ratio` 0.19 / 0.59 / 0.65 — exact, under three burial definitions,
  three hydrophobic sets, and a random-relabel control.
- The noise effect, 6/30 vs 0/30, Fisher p = 0.0237 — exact counts and p.
- ProteinMPNN is not biased low on natural backbones (the control that could
  have sunk the project) — survives with the corrected protein-level bootstrap.
- Agent 2's designability gate: mean scTM 0.9341 [0.8732, 0.9739], the
  non-redundancy claim, the pLDDT screen, and the 1D02 attribution.
- Agent 5's diagnosis of its own PyRosetta arm as an artifact.
- The coordinator's V3 recalibration (AFDB really is at 2.724).

**Do not survive as stated:**
- "The deficit is a count deficit, not a placement deficit" — **60% of it is
  placement** (F1).
- "The backbone is the larger cause" — the split is 43.5% **[32.3%, 57.1%]**,
  which includes 50%, and moves to 31-55% across unregistered choices of
  reference population and MPNN temperature (F2).
- Functional-site OR "2.385 [1.918, 2.925]" — the defensible pooled estimate is
  **1.600 [1.363, 1.872]** (F3).
- "LD1's suppression lands precisely on the size class that carries function" —
  87% of the functional-vs-non-functional size gap is induced by the
  annotation rule (F4).
- "p = 0.0237 clears the corrected bar" — at the benchmark's own alpha of
  0.0125 it does not; but the same effect clears it by a factor of 60 at k = 5
  (F5).
- The `mpnn_redesign` vs `noise_global_1.0` surf_ratio comparison, because the
  two arms are measured on different denominators (F6a, section 5).
- "The residual backbone term is not yet identified" — it is (F1).

**My own errors, for the record:** my aatype ordering was wrong and control C0b
caught it; my backbone-only PDB writer had a one-column field shift that made
ProteinMPNN fail on all 30 inputs; and two of my three pre-stated attacks (the
burial confound A6, and the direction of the MPNN denominator bias A2) were
wrong. The controls and the pre-registration are what made each of those
visible as my error rather than as a finding.

---

## 8. Addendum — later landings, checked after section 7 was written

### F14 **(i, if not fixed now)** — there are now TWO B0 banks, and the two halves of the Pareto comparison are being computed on different proteins

`results/a2_designability.parquet` measures arm `B0_default` from
`src_key in {baseline, baseline_s1, baseline_s2}`, i.e. the older
`results/correction_samples.npz` banks (10 per seed). Agent 3's
`results/a3_samples.npz` contains an independently generated default cell,
`bb0.1_lat0.1|L128|s0`, and Agent 5 has already pulled the a3 cells into
`a5_proteins.parquet` as arms.

So B0 currently exists twice, from two different generation drivers. If
designability (the quality axis) is measured on the `correction_samples` B0 and
diversity (the other axis) on the `a3_samples` B0, then **the Pareto comparison
that decides the project's success criterion is assembled from two different
sets of proteins** — and protocol section 3's matched-seed rule ("arm A seed 1
must be compared against arm B seed 1") is satisfied in name while being
violated in substance. This is cheap to fix now and expensive later: pick one
B0 bank, in writing, and make every agent key off it. I flag it as (i) because
if it is not fixed it invalidates the headline comparison rather than any
individual number.

Related and benign: `a2_designability.parquet` is at n = 23 (10 + 10 + 3), i.e.
seed 2 is mid-run, not a V5 failure. Worth re-checking at completion.

### Agent 2's designability of B0, first read

n = 23 so far: **scTM 0.9282**, scRMSD 2.200, pLDDT 83.77, ptm 0.857.
Two things worth saying now:
- **The register-shift diagnostic works and shows nothing.**
  `max |scTM - scTM_indexed| = 0.0324` across all 23, so TM-align's free
  alignment and a forced 1:1 index correspondence agree. The coordinator's
  concern about a silent one-residue offset is answered empirically, not only
  by argument.
- **The two designability metrics disagree in emphasis and both should be
  quoted.** scTM 0.928 is excellent, but 3 of 23 proteins are below
  scTM 0.8 (min 0.424) and only 87% are under the conventional scRMSD < 2 A.
  Reporting the mean scTM alone would make B0 look uniformly designable when
  13% of it is not. The success criterion in protocol section 6 keys on scTM,
  so this should be stated rather than left to the mean.

### F8 extended — PyRosetta too

With the Rosetta arms now landed, `worst_bond` is **0.0455 +/- 0.0002 in every
single arm** after PyRosetta (crystal 0.04547, AFDB 0.04551, low 0.04559, high
0.04549, and all five a3 cells between 0.04533 and 0.04565), against unrefined
values spanning 0.0203 to 0.1735. FASPR is the same at 0.0310-0.0325. Both
repackers pin covalent geometry to their library's ideal values, so
`worst_bond` and `worst_angle` carry **zero** information about a refined arm.
F8's recommendation stands and now covers both tools.

### F1 corroborated by a second independent repacker

My F1 argument leans on FASPR not raising LD1's `surf_ratio`. PyRosetta,
validated independently at chi1 recovery **0.8383** against FASPR's **0.8346**
(the two tools agree to 0.004 on 40 deposited crystals, which is the kind of
cross-tool agreement that makes a pipeline believable), does the same thing:

| arm | none | FASPR | PyRosetta | greedy |
|---|---|---|---|---|
| low (LD1 default) | 0.1607 | 0.1628 | **0.1512** | 0.1501 |
| high (noise 1.0) | 0.4871 | 0.5055 | **0.4684** | 0.4331 |
| crystal | 0.5946 | 0.5986 | **0.5351** | 0.5582 |

Neither physics-based repacker raises LD1's surface-hydrophobic ratio, and
PyRosetta *lowers* it — including on deposited crystals, by more (-0.060) than
on LD1 (-0.010), which is the crystal control doing its job again. So the
placement term in F1 is not a bad-rotamer artifact that repacking can undo: it
is the conformation the backbone dictates. (Note this also means the earlier
chi1 recovery figure I quoted as 0.837 for FASPR is **0.8346** measured
directly from `results/a5_faspr_validation.parquet`; the difference is
immaterial to any argument here.)

---

## 9. Gate validation: do V1, V2 and V4 reject real proteins?

`scripts/a6_gate_validation.py`, `results/a6_gate_validation.parquet`
(260 proteins), `results/a6_gate_battery.parquet`. Crystal n=90, AFDB n=90
(pLDDT >= 80), LD1 bank n=80, all measured with my own parser and SASA.

**Short answer: V1 is miscalibrated in exactly the way V3 and V6 were. V2 is
not, but 98% of what it counts in real proteins is disulfide bonds. V4 is
redundant, length-confounded, and decidable by sequence labels alone — I
recommend dropping it.**

### G1 **(i)** — V1 rejects 26.7% of real crystals, and the crystal arm passes it by 0.005

| arm | per-protein reject, as written | mean out | sd out | arm-mean verdict |
|---|---|---|---|---|
| crystal | **26.7%** | 6.7% | 25.6% | PASS (3.8052, sd 0.0952) |
| AFDB | 6.7% | 2.2% | 4.4% | PASS (3.8389, sd 0.0379) |
| generated | 0.0% | 0.0% | 0.0% | PASS (3.8149, sd 0.0180) |

**Cause: chain breaks — the identical mechanism that broke V6.** 20% of
crystals carry at least one CA-CA step above 4.5 A (an unobserved loop), up to
**10.07 A**. One such junction destroys both statistics while every real
peptide bond in the structure is ideal:

| structure | breaks | max step | as written | break-excluded |
|---|---|---|---|---|
| 1GP3 | 1 | 10.07 A | mean 3.852, **sd 0.552** | mean 3.803, **sd 0.014** |
| 1A3C | 2 | 9.66 A | mean 3.858, sd 0.495 | mean 3.807, sd 0.026 |
| 1FKM | 9 | 8.92 A | mean 3.877, sd 0.446 | mean 3.808, sd 0.012 |

Excluding steps > 4.5 A drops crystal rejection from 26.7% to 7.8%. **This is
miscalibration, not pathology.**

**And V1 is a coin flip on the natural reference population.** The crystal arm
clears the sd bound by **0.0048** (0.0952 against 0.10). A protein-level
bootstrap of that arm mean gives [0.0719, 0.1216] and
**P(the crystal reference arm FAILS V1) = 0.354.** Whether the experimental
population is eligible depends on which 90 crystals were drawn. Break-excluded,
the margin is 0.0534 and that probability is ~0.

**Proposed V1'**, with its calibration data:
> Drop consecutive CA-CA steps above **4.5 A** as chain breaks. Then require
> **mean in [3.74, 3.86]** and **sd <= 0.14 A**.

Calibration on 180 real proteins, break-excluded: ca_mean min **3.7425**,
p0.5 3.7636, p50 3.8247, p99.5 3.8501, max **3.8501**; ca_sd p50 0.0258,
p95 0.1003, p99 0.1278, max **0.1366**. The bounds are the observed real range.

| | crystal | AFDB | generated |
|---|---|---|---|
| V1' rejection | **0.0%** | **0.0%** | **0.0%** |

**Loosening sd to 0.14 costs no detection power** — verified on the battery,
which still rejects 6/6 for inflated 1.5x, collapsed 0.75x, jittered 1.5 A,
and jittered **0.5 A** (median break-excluded sd 0.522, i.e. 3.7x the proposed
bound). A 0.5 A coordinate perturbation is far below anything a broken sampler
produces, so the bound is not loose in any practically relevant sense.

### G2 **(ii)** — V2 rejects no real protein, but 98% of what it counts in crystals is disulfide bonds

V2 is **not** the V3/V6 failure mode: per-protein rejection is 0.0% for both
crystal and AFDB (and 3.8% for generated). Nothing already reported changes.
But the metric is not measuring what it says.

| arm | proteins with an SG-SG pair < 2.2 A | SG-SG pairs | share of all counted clashes |
|---|---|---|---|
| crystal | 25.6% | 85 | **97.8%** |
| AFDB | 10.0% | 12 | **100.0%** |
| generated | 0.0% | 0 | 0.0% |

An SG-SG disulfide is 2.05 A and its two cysteines are far apart in sequence,
so it passes the `|i-j| <= 1` filter and lands under the 2.2 A cut. Excluding
SG-SG pairs takes the crystal arm mean from 0.0069 to **0.0002** — a factor of
30. Two consequences: every clash figure reported for a natural reference arm
is ~30x too high, and an arm that **produced** disulfides would be penalised
for a correct structural feature. No current arm is affected, because LD1
generates **zero** SG-SG pairs — consistent with the project's existing note
that CYS is nearly absent from its output.

**Separately, 2.2 A is not a steric-overlap test.** A C-C van der Waals
contact is ~3.4 A; 2.2 A detects gross interpenetration only, and the bound of
0.10 per residue is 14x the natural crystal rate.

| arm | pairs/residue < 2.2 A | < 2.8 A | < 3.0 A |
|---|---|---|---|
| crystal | 0.0069 | 0.164 | 0.627 |
| AFDB | 0.0008 | 0.124 | 0.582 |
| generated | 0.0347 | 0.258 | **0.871** |

**Proposed V2'**: exclude SG-SG pairs from the 2.2 A count (keep the bound),
and add the protocol's own **3.0 A near-clash** as the discriminating metric.
Calibration on 180 naturals: p95 0.735, p99 0.801, **max 0.938**.

| bound on clash/residue < 3.0 A | crystal | AFDB | generated |
|---|---|---|---|
| <= 0.95 (the real maximum) | 0.0% | 0.0% | **30.0%** |
| <= 1.00 | 0.0% | 0.0% | 11.2% |
| <= 1.10 | 0.0% | 0.0% | 6.2% |

And it is **not** re-testing compactness, which I expected it might:
Pearson(Rg/L^0.38, clash30) on naturals = **-0.193**. So this is a gate with
real teeth that is calibrated entirely on real structures and would fail
~30% of LD1's default output. **That is the coordinator's call, not mine** —
it is a defensible gate and also a substantive negative finding about LD1, and
it should be adopted deliberately rather than as a side effect.

### G3 **(i)** — V4 is redundant, length-confounded, and movable by relabelling residues. Drop it.

Per-protein rejection: AFDB **6.7%**, crystal 1.1%, generated 1.2% — all the
natural rejections from *above* 0.45.

**It is a length gate wearing a burial label.** Mean RSA is a surface-to-volume
ratio:

| arm | Pearson(L, mean RSA) |
|---|---|
| crystal | **-0.777** |
| AFDB | -0.594 |
| generated | -0.898 |

Real proteins with L <= 80 have mean RSA 0.3997 and **25.0% of them are
rejected**; real proteins with L >= 200 have 0.2712 and **0%** are rejected.
The gate is applied to arms at different lengths (generated arms at L=128 or
L=64, naturals at L=54-316), so it penalises short arms for being short.

**It is redundant.** Across 180 real proteins, V4 rejects **0** that
V1'/V2'/V3 accept. On the pathology battery it never catches anything alone:

| case | V1 | V2 | V3 | V4 | caught by |
|---|---|---|---|---|---|
| native (must PASS) | 1/6 | 0/6 | 2/6 | 0/6 | nothing |
| inflated 1.5x | 6/6 | 0/6 | 6/6 | 6/6 | V1, V3, V4 |
| collapsed 0.75x | 6/6 | 6/6 | 4/6 | 4/6 | V1, V2, V3, V4 |
| jittered 1.5 A | 6/6 | 6/6 | 2/6 | 2/6 | V1, V2 |
| residue order shuffled | 3/6 | 6/6 | 2/6 | 0/6 | V2 |

**And the decisive objection: V4 can be decided by sequence labels with the
geometry held exactly fixed.** In `results/correction_power.parquet`,
`baseline` and `mpnn_redesign` are the *same 30 structures* — `ca_sd`,
`ca_mean`, `clash` and `rg` agree to **0.0e+00** in every protein — yet their
mean RSA differs by **+0.0305**, entirely through the MAX_ASA denominator
(F6a, section 5). A validity gate on protein geometry must not be movable by
renaming residues, and V4 is.

**Recommendation: drop V4.** V3 already provides the "not exploded, not
collapsed" check geometrically and identity-free. If it is kept, it must be
length-stratified and recalibrated to the real population: p0.5 = 0.2077,
p50 = 0.3096, p99.5 = 0.4962, i.e. a window of **[0.205, 0.50]**.

### G4 **(iii)** — the systematic weakness, stated generally

Three of six gates have now failed against real structures (V1, V3, V6), and
two of the three failed for the *same* reason: **the gate statistic is a MEAN
over a per-residue quantity, and a mean is destroyed by a single outlier that
real deposited structures routinely contain** — an unobserved loop, a flexible
terminus, a chain junction. Generated structures never contain those, so a
threshold calibrated on generated output is systematically too tight for real
ones, and tightest against arms that move toward nature.

Two concrete rules, which would have caught all three in advance:
1. **Every per-residue gate statistic either excludes breaks explicitly (a
   distance cut, as Agent 5 did for V6 and as V1' does here) or uses a robust
   statistic (median, or a high quantile) instead of a mean and sd.**
2. **Every bound is stated as a quantile of the REAL population, with the
   quantile written down** — e.g. "mean in [3.74, 3.86], the observed range of
   180 real proteins" rather than a round number. A gate no real protein fails
   is the minimum bar; a gate the *reference arm* passes by 0.005 is not a
   gate.

One more thing to make explicit, because it is currently ambiguous: **V1-V5
are ARM-MEAN gates, not per-sample filters.** V3's new window passes every arm
mean but still rejects **6.7% of individual crystals and 23.3% of individual
AFDB structures**, so applying any of these per-protein — to filter a bank, for
instance — reintroduces the bias the widening was meant to remove.

---

## 10. The Rg-vs-patch confound: Agent 5 is right, and the asymmetry is sharper than stated

`scripts/a6_rg_confound.py`, `results/a6_rg_confound.parquet`.

**Their number reproduces exactly.** On Agent 5's own 60 naturals and their own
columns I get Spearman **0.711** (reported 0.711) and a slope of **5.89**
patch residues per unit Rg (reported 5.67). On my 180 naturals with my own
patch implementation and my own Rg: Spearman 0.564, Pearson 0.631, slope
**6.12 [4.56, 7.84]**, R^2 = 0.399. Same trend, same magnitude.

**Their choice of covariate was the right one, and it mattered.** Raw Rg is
confounded with chain length — Pearson(L, raw Rg) = **+0.581** — and largest
patch also grows with length, so a correlation quoted against raw Rg would be
substantially a length effect. Rg/L^0.38 is nearly length-free
(Pearson(L, ·) = -0.182), and the partial correlation controlling for L is
0.643. Had they used raw Rg this would have been a fourth induced statistic.

**The adjusted deficit survives, and the natural arms sit on the trend, which
is the control that makes the adjustment readable:**

| arm | n | Rg/L^0.38 | largest patch | residual at its own Rg |
|---|---|---|---|---|
| AFDB | 30 | 2.734 | 8.67 | **+0.37 [-1.17, +2.04]** |
| crystal | 30 | 2.337 | 5.53 | **-0.33 [-1.20, +0.58]** |
| B0 default (`low`) | 30 | 2.122 | 1.53 | **-3.02 [-3.34, -2.66]** |
| high noise (latent 1.0) | 30 | 2.111 | 4.33 | -0.15 [-0.90, +0.64] |

My -3.02 [-3.34, -2.66] against their -3.22 [-3.65, -2.74]: same conclusion.

**The decisive test confirms the knob asymmetry, more sharply than stated:**

| arm | knob | dRg | dpatch | explained by Rg | residual |
|---|---|---|---|---|---|
| lat 0.1 -> 0.5 | latent | -0.010 | +0.50 | -0.06 (**-12%**) | +0.56 |
| lat 0.1 -> 1.0 | latent | -0.017 | **+2.00** | -0.10 (**-5%**) | **+2.10** |
| high vs low | latent | -0.022 | +1.71 | -0.14 (-8%) | +1.84 |
| bb 0.1 -> 0.5 | **backbone** | **+0.235** | +0.88 | +1.44 (**+165%**) | **-0.57** |
| bb 0.5, L=64 probe | **backbone** | +0.192 | +1.38 | +1.18 (+86%) | +0.20 |

Latent noise buys patch size at **constant compactness** — the Rg term explains
-5% of a +2.00 gain. Backbone noise buys it **only** by decompacting, and buys
*less* than its own expansion predicts: the Rg term over-explains at 165%, so
the residual is **negative**. The new bb=1.0 arms settle it — `bb1_lat0.1`
reaches Rg/L^0.38 **2.879**, beyond AFDB's 2.734, and still sits
**-4.80 [-7.32, -2.02]** below the natural trend.

**So I agree with Agent 5: the bb* arms' patch numbers are an expansion
artifact, and backbone noise is strictly worse per unit expansion than a
natural protein of the same compactness.** They should not enter the benchmark
on the patch metric without the Rg-adjusted residual reported beside the raw
number.

**Two honest qualifications.**
- Rg is a *proxy*; the mechanism is that expansion raises RSA and so enlarges
  the exposed set patches are drawn from. Mean RSA is closer to it
  (Pearson 0.515 with largest patch; 0.670 partialling out L). Under a
  mean-RSA adjustment every residual is more negative (low -3.73, high -1.05,
  crystal -0.07, AFDB +0.40) and the conclusion is unchanged, which is the
  robustness check that matters.
- Adjusting instead for the number of exposed **hydrophobic** residues would
  erase the finding by construction, because the deficit *is* a count deficit.
  Reported as a bound, not applied: largest_patch / n_exposed_hyd is 0.2597
  (crystal), 0.2889 (AFDB), 0.3284 (low), 0.2632 (high). Note this is the
  *clustering* sense of placement and does **not** contradict F1, which is
  about side-chain burial at exposed backbone positions: what few exposed
  hydrophobics LD1 places do cluster normally, and separately its hydrophobic
  side chains are folded inward. Both are true and they are different
  statements.

---

## 11. The frozen U3 bounds (Task A/D), and the combination arm

Scripts: `scripts/a6_u3_calibration.py`, `scripts/a6_comb_attack.py`,
`scripts/a6_comb_hyd6.py`. Data: `results/a6_u3_bounds.json`,
`results/a6_u3_natural.parquet`, `results/a6_u3_arms.parquet`,
`results/a6_comb_placement.parquet`, `results/a6_comb_hyd6.parquet`,
`results/a6_join_audit.parquet`, `results/a6_comb_ksweep.parquet`.

### 11.1 U3 — the six bounds, from 90 crystals + 90 AFDB only

Break cuts as specified: 4.5 A for CA-CA, 2.0 A for C-N.

| per-protein quantity | p1 | p99 | min | p50 | max | side |
|---|---|---|---|---|---|---|
| CA-CA mean (break-excl) | 3.7668 | 3.8490 | 3.7425 | 3.8247 | 3.8501 | both |
| CA-CA sd (break-excl) | 0.0130 | 0.1278 | — | 0.0258 | 0.1366 | ceiling |
| clash/res <2.2 A, SG-SG excl | 0.0000 | 0.000667 | 0.0 | 0.0 | — | ceiling |
| **clash30/res <3.0 A** | **0.3748** | **0.8012** | — | 0.6337 | 0.938 | **both** |
| Rg / L^0.38 | 2.0185 | 4.5649 | — | 2.2193 | — | both |
| C-N mean (break-excl 2.0 A) | 1.3144 | 1.3371 | — | 1.3292 | — | both |

The **clash30 floor owed from amendment 17a is 0.3748**, calibrated on
crystal + AFDB and on no generated arm. Agent 4's proposed ~0.5 was derived
from its own arms; 0.5 would reject 7.8% of real proteins on its own, so the
natural floor is lower than Agent 4's guess and the right number to freeze.

**F15 (i, a design defect in U3 as written).** U3 is a *conjunction* of six
two-sided 1-99% windows, so it rejects real proteins at roughly
1 - 0.98^k even when every bound is perfectly calibrated. Measured:
**U3 as specified rejects 10.56% of real proteins** (19/180; crystal 15.6%,
AFDB 5.6%) against an independent-metric prediction of 9.60%. This is the
multiple-comparison problem wearing a validity-gate costume, and it is the
*same* failure mode as G4 — a bound stated per metric without regard for how
many metrics there are. Widening every per-metric quantile to **0.5-99.5**
brings the joint rejection to **5.00%** and is the loosest setting that does;
tightening further than that buys nothing, because the residual 5% is five
real proteins each failing a *different* term. Recommend freezing the
joint-calibrated set and stating U3's intended natural pass rate (95%) in the
protocol, so the number of terms can be changed later without silently
changing the gate's strictness.

| quantity | joint-calibrated (q=0.005) |
|---|---|
| CA-CA mean | [3.7636, 3.8501] |
| CA-CA sd | <= 0.1338 |
| clash/res, SG-SG excl | <= 0.003947 |
| clash30/res | [0.3380, 0.8880] |
| Rg / L^0.38 | [2.0041, 5.0548] |
| C-N mean | [1.3027, 1.3385] |

**On amendment 14e.** The distinction is sound. 14e forbade applying the
*arm-mean* gates per protein, and it was right to: V1's sd bound and V3's
window were calibrated so an arm *average* would pass, and I showed in G1/G4
that applying those numbers per protein rejects 26.7% of real crystals. The
defect was never "per protein" — it was "a bound calibrated on means, or on
generated output, used on individuals". U3 fixes both: the quantities are
per protein and the quantiles come from the per-protein natural distribution.
The one bias that does carry over is F15's: the conjunction. Fix that and
the per-protein set is better founded than the arm-mean set it supplements.

### 11.2 U3 against the artifact battery

| arm | n | rejected by U3 (1-99) | binding terms |
|---|---|---|---|
| `proj_at` | 8 | **100.0%** | clash 100%, **clash30 100%**, C-N 12% |
| `proj_at_late` | 8 | **87.5%** | clash 75%, **clash30 50%**, C-N 38% |
| `proj_ca` | 8 | 100.0% | clash 100%, clash30 88%, C-N 50% |
| `hinoise` | 24 | 100.0% | clash 100%, clash30 67% |
| LD1 bank | 80 | 88.8% | clash 88%, clash30 69% |
| `ph_proj` / `ph_proj_c` | 24 / 24 | 58.3% / 62.5% | clash, clash30 |
| `grad_rep` | 8 | 37.5% | clash 38% |

**U3 is fit for purpose on this battery.** `proj_at` is rejected 8/8 and
`proj_at_late` 7/8, and the **clash30 floor is what does it**: `proj_at`
averages clash30 = 0.159 against a natural floor of 0.375, and
`proj_at_late` 0.380 — right on the floor, which is why one of its eight
slips through. The floor is exactly the term amendment 17a was missing: both
arms pass every *ceiling*, because a partially unfolded structure has
*too few* contacts, not too many. Under the joint-calibrated bounds the
rejection is unchanged for `proj_at` (8/8) and `proj_at_late` (7/8).

The remaining 1/8 of `proj_at_late` says the floor is necessary but not
sufficient. It is caught by H-bonds at -62%, which U3 does not measure;
Agent 7's joint metric should carry that term.

### 11.3 The join behind the headline yield — VERIFIED CORRECT

`scripts/coord_joint_yield.py` joins `a5_b4.parquet` to
`a2_designability.parquet` by order. Sequence redesign and FASPR packing
change no backbone atom, so the correctly matched pair must share backbone
geometry exactly — a fingerprint the files carry independently of the join.

- Nearest-neighbour match on (ca_mean, ca_sd) **reproduces the by-order
  permutation 30/30 in all six arms.** Matched distance 0.0053-0.0072 against
  0.168-0.204 for the second nearest: a 28-32x separation, so the match is
  not close to ambiguous.
- `a5.rg` equals `a2.gen_rg_norm` to **8e-6** (not `gen_rg`, which is the
  unnormalised radius — the 11.8 A discrepancy there is a definition
  difference, not a mismatch). `L` equal in every row.
- `mpnn_i` labels cannot be checked by geometry, since both sequences share a
  backbone. Checked against `identity_to_ld1`, which both files carry:
  straight pairing agrees **exactly, 60/60** in both arms; crossed pairing
  disagrees on 58/60 and 56/60. The arm mapping and the `refiner == "faspr"`
  selection are also as intended.

So the headline is not a join error. One asymmetry the script does introduce:
generated arms are taken at `refiner == "faspr"` while crystal and AFDB have
only `refiner == "none"`, so **U5 (SAP) compares FASPR-idealised side chains
against native ones.** Measured impact is small (b0 sap_max 0.168 faspr vs
0.187 none; high 0.590 vs 0.597) and it flatters the naturals, so it does not
threaten the result — but the column should say which packing it used.

### 11.4 F16 (i) — the patch gain is alanine, not hydrophobicity

`a5_b4.py:205` is `sel_free = hyd & (nb <= nbr_cut)`. The **burial** term is
identity-free; the **selection** term reads the sequence. The docstring at
`a5_b4.py:90-97` claims the metric is "the same for LD1's labels as for
MPNN's", and that is only half true. Confirmed both ways: `largest_patch_free`
is **bit-identical** between `refiner == "none"` and `refiner == "faspr"`
(3.967 vs 3.967 on b0; 7.667 vs 7.667 on high), so it is genuinely immune to
*repacking* — but it is fully exposed to *relabelling*, and MPNN relabels 62%
of residues here.

`hyd` is HYD9 = {ALA VAL LEU ILE MET PHE TRP PRO CYS}. **ALA is in the set.**

Composition, measured (fraction of residues):

| | ALA | HYD9 | HYD6 |
|---|---|---|---|
| crystal (n=90) | 0.078 | 0.430 | 0.289 |
| AFDB (n=90) | 0.070 | 0.433 | 0.311 |
| LD1 default (B0 parents) | 0.050 | 0.371 | 0.305 |
| LD1 high-noise parents | 0.090 | 0.455 | 0.334 |
| **MPNN on default (B4)** | 0.095 | 0.443 | 0.318 |
| **MPNN on high-noise (comb)** | **0.143** | **0.488** | **0.306** |

MPNN puts **1.8x the natural alanine fraction** into high-noise backbones,
and 1.5x what it puts into default backbones. Its strict-hydrophobic content
(HYD6 0.306) is *natural-like and lower than B4's 0.318.* So the combination
arm's entire HYD9 composition advantage over B4 (+0.045) is alanine (+0.048),
and its HYD9 advantage over *natural* (+0.058) is alanine too.

Re-running the patch metric with the only change being whether ALA, PRO and
CYS count as hydrophobic — same backbones, same virtual-CB burial, same 8 A
linkage, my own implementation:

| arm | HYD9 patch | HYD6 patch | ratio |
|---|---|---|---|
| crystal | 10.033 | 5.233 | 1.92 |
| AFDB | 15.389 | 8.922 | 1.73 |
| LD1 default | 3.967 | 3.333 | 1.19 |
| LD1 high-noise | 7.667 | 4.967 | 1.54 |
| MPNN on default (B4) | 6.550 | 4.033 | 1.62 |
| **MPNN on high-noise (comb)** | **9.650** | **3.867** | **2.50** |

- comb-minus-B4 gain: **+3.100 under HYD9, -0.167 under HYD6.** The sign flips.
- MPNN over *its own parent*: **+1.983 under HYD9, -1.100 under HYD6.** On the
  strict set, redesigning a high-noise backbone *destroys* exposed hydrophobic
  patches. On default backbones it still helps (+0.700), so this is specific
  to the combination arm.
- Gap closed against crystal: comb **93.7% -> 28.1%**; B4 **42.6% -> 36.8%**.
  **Under the strict set B4 beats the combination arm.**
- Per-backbone best-of-2 at the pre-registered k=6: HYD9 24/30 vs 17/30
  (p = 0.0946); **HYD6 7/30 vs 7/30 (p = 1.0000).**
- comb's HYD9/HYD6 ratio of 2.50 is the only one above natural's 1.92. Every
  other arm sits at or below it.

Three independent lines agree and all three disagree with the HYD9 patch:

1. **Composition-matched permutation null.** Permuting the sequence within each
   protein holds composition and backbone exactly fixed and destroys only the
   correspondence, so observed-minus-null is placement and nothing else.
   Null difference comb-minus-B4 is **+3.638 = 117% of the +3.100 raw gain**;
   the composition-matched excess is **-0.538**. Adjusted onto the natural
   trend of excess on hydrophobic fraction (n=180, slope +12.9, r = +0.109,
   so the adjustment is mild), residuals are LD1-default **-1.84**, LD1
   high-noise **-3.55**, B4 **-3.95**, **comb -5.07 [-6.54, -3.50]**. The
   combination arm is the furthest of the four from natural placement, and
   MPNN redesign moves placement the wrong way on *both* parent sets.
2. **SAP falls because the added residues are not hydrophobic.** sap_max
   0.590 (parent) -> 0.465 (comb), and sap_hyd_max 0.990 -> 0.806, against
   crystal 0.982 and AFDB 1.313. I tested and **refuted** my own first
   explanation, that expansion dilutes SAP: across 60 naturals rho(Rg/L^0.38,
   SAP_max) = **+0.624**, positive, and comb shares its parent's backbone
   exactly (Rg/L^0.38 2.1105 for both), so Rg cannot be the mechanism.
   The mechanism is that alanine has low hydrophobicity.
3. **The strict-set re-test above.**

**This reverses the reading of the SAP result.** "SAP down while patch up" was
offered as the strongest refutation of the aggregation worry. It is the
opposite: it is the signature that the patch gain is not hydrophobic. A real
surface-hydrophobic patch raises SAP — that is what SAP is for, and it is what
the naturals do (rho(patch, SAP) positive across 60 naturals).

To be fair to the arm: HYD9 is the project's long-standing set and every
earlier headline uses it, so this is not a new bug in Agent 5's code. It is a
**proxy that this particular method games**, which is why ALA-insensitivity
belongs in Agent 7's metric requirements. And the yield comparison, scTM and
pLDDT results are untouched by it.

### 11.5 F17 (i) — the yield advantage does not survive U3

The quoted 20/30 vs 14/30 is U1,U2,U4,U5 without U3. Applying the frozen
bounds to the same joined rows:

| arm | U3 pass | usable (U1,U2,U4,U5) | **usable, all five** | binding U3 terms |
|---|---|---|---|---|
| comb_i0 | 0.400 | 20/30 | **9/30** | clash 50%, clash30 30% |
| comb_i1 | 0.333 | 19/30 | **8/30** | clash 53%, clash30 27% |
| b4_i0 | 0.533 | 14/30 | **9/30** | clash 40%, clash30 27% |
| b4_i1 | 0.467 | 13/30 | **9/30** | clash 40%, clash30 20% |
| b0 | 0.233 | 2/30 | **0/30** | clash 53%, clash30 57% |
| high | 0.233 | 10/30 | **2/30** | clash 63%, clash30 43% |

**20 vs 14 becomes 9 vs 9.** Under the joint-calibrated bounds, 10 vs 10. The
combination arm passes U3 at a *lower* rate than B4 (40.0% vs 53.3%), so the
U4/U5 advantage is bought partly with geometry that U3 rejects. The B0-vs-B4
and B4-vs-default orderings survive; the combination-vs-B4 ordering does not.

The binding term is the clash rate, and it is **not** a FASPR artifact —
FASPR *reduces* clashes four-fold (b0 0.0294 -> 0.0073; high 0.0328 ->
0.0083) and the structures still fail, so this is the generator's clash and
U3 would be more binding without the packer. Generated clash/res after FASPR
is still ~11x the natural p99. Genuine pathology, not miscalibration.

Caveat stated plainly: U3 rejects ~50-60% of *every* generated arm, so it is
now the dominant filter in the criterion, and the usable-design rate is more
sensitive to clash than to anything about surface hydrophobicity. That is a
defensible criterion — an unusable structure is unusable — but it should be
reported as such, with the U3-conditional yields alongside the raw ones.

### 11.6 F18 (ii) — the statistics

The coordinator's conservatism is **correct, and for the right reason**.

- Pooled 60-vs-60 gives p = 0.0431, and the rows are not independent:
  within-backbone correlation of usability is **+0.489 (comb) and +0.530
  (B4)**, so the design effect is 1 + rho = 1.49 and the effective n per arm
  is **40, not 60**. The pooled p is anti-conservative. Right to drop it.
- The correct clustered tests, on the backbone as the unit (n=30):
  best-of-2 **23/30 vs 17/30, OR 2.51, p = 0.1702**; both-of-2 16/30 vs
  10/30, p = 0.1923; mpnn_i=0 20/30 vs 14/30, p = 0.1923; mpnn_i=1 19/30 vs
  13/30, p = 0.1954. Cluster bootstrap on the yield difference, resampling
  backbones: **+0.200 [+0.000, +0.400]** — the interval touches zero.
- So **no clustered test reaches 0.05**, and the honest summary is that the
  yield difference is a point estimate of +20 percentage points with a CI
  whose lower bound is zero. "Not significant" is the right call.
- On the instability across the two sequences (MWU p = 0.0073 vs 0.0998):
  that is the expected behaviour of two correlated draws from one backbone,
  not a separate finding. Report the per-backbone best-of-2 or both-of-2 and
  the instability disappears as a question.
- k-sweep, comb vs B4 per backbone, best-of-2 under HYD9: p = 1.0000, 0.2373,
  0.1042, 0.0946, 0.0596, 0.0352, 0.0379, 0.0370 for k = 3..10. **It is not
  significant at the pre-registered k=6**, reaches nominal 0.05 only at
  k >= 8, and **nothing survives Bonferroni across the eight k** (0.00625).
  The counts Agent 5 reports do reproduce; it is the separation that does not.

### 11.7 Correction to 11.4, and where amendment 23 is right

Amendment 23 (commit `bce4326`) anticipated this objection and declared it
refuted. Having opened the patches and counted their residues
(`scripts/a6_patch_composition.py`, `results/a6_patch_composition.parquet`),
**part of amendment 23 is right and part of 11.4 was overstated.** Both
corrections belong on the record.

Residue content of the largest exposed HYD9 patch:

| | patch size | % ALA | % strong (VLIMFW) | strong residues in patch |
|---|---|---|---|---|
| crystal | 10.03 | 22.8 | 58.9 | 6.22 |
| AFDB | 15.39 | 15.5 | 70.6 | 10.87 |
| LD1 default | 3.97 | 1.2 | 87.9 | 3.49 |
| LD1 high-noise (parent) | 7.67 | 19.8 | 70.5 | **5.47** |
| MPNN on default (B4) | 6.55 | 21.6 | 67.3 | **3.95** |
| MPNN on high-noise (comb) | 9.65 | **32.9** | **52.0** | **4.27** |

**Amendment 23 is right that** total exposed hydrophobic SASA is essentially
unchanged by redesign (parent 1335.2 A^2 -> comb 1346.6 A^2) while the count
rises and area per residue falls (83.8 -> 73.1). Its "extent versus
intensity, total held constant" description of the mechanism is factually
correct, and I confirm it independently.

**Where 11.4 was overstated.** Two things:

1. Crystals carry **22.8% ALA** in their own largest exposed patch, so
   counting ALA is not illegitimate in itself, and comb's 32.9% is above
   crystal only **marginally (MWU p = 0.0629)**. "The metric should not count
   alanine" is not an argument I can make; HYD9 stands.
2. comb's largest patch contains slightly **more** strong hydrophobics than
   B4's (4.27 vs 3.95), so comb-versus-B4 is not a clean loss on strong
   hydrophobic content. The HYD6 *patch-size* statistic (3.87 vs 4.03) and
   the strong-residue *count* statistic (4.27 vs 3.95) point opposite ways,
   and both differences are small. The honest reading is that comb and B4 are
   **indistinguishable on strong hydrophobics**, not that comb is worse.

**What survives, and it is still the finding.** A **+3.10** gain in the
headline metric corresponds to at most **+0.32** strong hydrophobic residues.
The other ~2.8 residues of the gain are alanine and other weak members of
HYD9. So the metric moved; the physical quantity it stands in for did not.

And on the one pair amendment 23 itself identifies as the site of the
dissociation — the combination against **its own parent**, same backbones,
paired — the direction is unambiguous and against the amendment's reading:

- strong hydrophobics in the largest patch **5.47 -> 4.27**
- ALA share of that patch **19.8% -> 32.9%**
- strong share **70.5% -> 52.0%**
- HYD6 patch **4.97 -> 3.87**
- area per exposed hydrophobic residue **83.8 -> 73.1**, against crystal 79.3
  and AFDB 89.7 — so the "broad mild" surface is *less* natural on this axis,
  not more

Amendment 23 calls that "the direction one wants". Measured against the
naturals it is not: crystals hold **6.22** strong hydrophobics in the largest
patch and comb's parent holds 5.47, so **redesign moves the parent away from
crystal (5.47 -> 4.27), not toward it.** The amendment's own stated reason —
that the hydrophobic fraction is higher — is circular, because the fraction is
HYD9 and the suspected filler is in HYD9; replacing it with the strict set
reverses the sign (0.334 -> 0.306).

**Net verdict unchanged for the headline, with a narrower basis:** the
combination arm's U4 advantage is a weak-residue effect, it does not survive
the strict hydrophobic set (28.1% of the gap closed against B4's 36.8%), it
does not survive U3 (9/30 against B4's 9/30), and no clustered test of the
yield reaches p = 0.05. The division of labour amendment 23 describes — noise
creates the surface, MPNN reorganises it and pays the designability bill — is
real, but the reorganisation makes the surface *milder than its parent's and
milder than natural*, and it is the reorganisation that the headline is
crediting.

---

## 12. The H-bond term, the Agent 5 contradiction, and the negative result

Script: `scripts/a6_u3_hbond.py`. Data: `results/a6_u3_hbond_natural.parquet`,
`results/a6_u3_hbond_arms.parquet`, `results/a6_set_sensitivity.parquet`.

### 12.1 The H-bond term does NOT close the hole — do not adopt it

I calibrated a **backbone-only** H-bond density (N(i)...O(j) <= 3.5 A,
|i-j| >= 2, per residue), deliberately identity-free so no relabelling can
move it. On 180 naturals: p0.5 **0.5464**, p50 **1.1714**, p99.5 **2.3055**
(crystal 1.1999, AFDB 1.1560). The term alone rejects 1.11% of naturals.

**It catches nothing.** `proj_at_late` scores **0.8564**, which is the
**18.3rd percentile of the natural distribution** — **33 of 180 real
proteins have fewer backbone H-bonds per residue than it does.** Its
best-scoring member sits at the natural 1.7th percentile. Adding the term
raises natural rejection from 5.00% to **6.11%** and leaves `proj_at_late`
at 87.5% and every other arm unchanged. A term that costs 1.1 points of
natural rejection and rejects nothing should not be adopted.

I also tested **H-bonds per 3.0 A contact** — the ratio that should expose a
structure whose contacts are not H-bonded. `proj_at_late` scores 2.4948, the
**83.9th percentile**, *above* the natural median. That fails too.

So Agent 4's **-62%** is not reproducible on an identity-free backbone
definition; on this definition the deficit is -28.6% and comfortably inside
the natural range. The -62% figure must come from a side-chain-inclusive
count, which is not usable as a per-protein gate because its natural spread
swallows the signal.

**What does close it, and at what price.** Running F15's conjunction problem
in reverse: instead of more hard bounds, count how many terms sit outside an
inner 5-95 band and reject on the count. `proj_at_late` fails nothing
decisively but is marginal on **2.88 terms on average**, against a natural
median of 0 and p95 of 2.

| rule | natural rejection | `proj_at_late` | `proj_at` |
|---|---|---|---|
| hard bounds only (7 terms) | 6.11% | 87.5% | 100% |
| hard OR **>= 2** terms outside 5-95 | **17.78%** | **100%** | 100% |
| hard OR >= 3 terms outside 5-95 | 7.22% | 87.5% | 100% |

**The hole can be closed, at a price of rejecting one real protein in six.**
That is a judgement call about how much natural yield to spend, and it is
yours, not mine. My recommendation: do **not** buy it. Leave U3 at six terms
and 5.00%, record that `proj_at_late` passes 1/8, and let Agent 7's joint
score carry the marginality signal — accumulating marginal evidence across
correlated terms is exactly what a continuous score does well and a
conjunction of hard bounds does badly.

### 12.2 U3's intended natural pass rate — the protocol text

Adopt this wording, so the term count can change without silently changing
strictness:

> **U3 is calibrated to pass 95% of natural structures.** Its per-metric
> bounds are quantiles of the per-protein crystal+AFDB distribution, chosen
> jointly so that the *conjunction* rejects 5% of that population. Any
> change to the set of terms requires re-deriving the per-metric quantile to
> hold the 95% joint pass rate. Bounds may not be calibrated on generated
> output, and no bound derived from an arm-mean gate may be reused here.

Two facts that make the wording necessary. Adding a seventh term at the same
per-metric quantile moves natural rejection 5.00% -> 6.11% — **a term can
tighten the gate by 22% without anyone choosing to tighten it.** And the
5.00% is a **floor, not a knob**: widening the quantile from 0.005 to 0.001
leaves it at exactly 5.00% (and the 7-term version at 6.11%), because the
residual nine proteins are real structures with a genuinely extreme value on
one term — the chain-break and disorder cases from G1. Below 5% is not
reachable by widening, and anyone who tries will conclude the gate is broken.

### 12.3 F19 — Agent 5 and I do not conflict, and neither result supports the combination

Both numbers are right. They measure different things, and **both show the
same thing once the parent is in the table.**

`surf_ratio_free` is a **first-order enrichment rate**: the fraction of
backbone-exposed positions that are hydrophobic, divided by the arm's own
hydrophobic fraction. My placement residual is a **second-order clustering**
statistic: observed patch size minus a composition- and backbone-matched
permutation null. A sequence can put hydrophobics at exposed positions at a
natural rate while failing to organise them into natural clusters, and that
is exactly what happens.

Agent 5's number reproduces exactly — comb_i0 is **0.0928** from the
crystal+AFDB mean of 0.7503. But:

| arm | surf_ratio_free | distance from natural |
|---|---|---|
| b0 | 0.3789 | 0.3714 |
| B4 | 0.5280 | 0.2223 |
| **high (the parent alone)** | 0.6518 | **0.0984** |
| **comb** | 0.6575 | **0.0928** |
| crystal | 0.6954 | 0.0549 |

**The high-noise parent is already 0.0984 from natural. Redesign adds
+0.0057.** So "best of everything on distance from natural" is a property of
the backbone, not of the combination. The same holds on every other axis
measured across the redesign step, on identical backbones:

| statistic | parent | comb | change |
|---|---|---|---|
| surf_ratio_free distance from natural | 0.0984 | 0.0928 | **-0.006** |
| total Kyte-Doolittle hydrophobicity in largest patch | 22.740 | 22.898 | +0.158 |
| strong hydrophobics (VLIMFW) in largest patch | 5.47 | **4.27** | **-1.20** |
| HYD6 patch size | 4.97 | **3.87** | **-1.10** |
| placement residual vs natural trend | -3.55 | **-5.07** | **-1.52** |
| KD per patch residue (crystal 2.612, AFDB 2.815) | 2.966 | **2.373** | **-0.59** |

**No contradiction: enrichment is preserved across the redesign step, while
identity and spatial organisation degrade.** Total hydrophobicity in the
largest patch is flat (+0.158) while the residue count rises by 2 — which is
amendment 23's extent-versus-intensity, now in hydrophobicity units, and
showing the total did **not** rise. And comb's per-residue patch intensity
(2.373) is **below both naturals** (2.612, 2.815), while its parent's (2.966)
is above them.

**For the write-up:** report `surf_ratio_free` as a composition-normalised
enrichment rate and state that the high-noise *backbone* reaches 0.098 of
natural on it. It is not evidence for the combination. The discriminating
statistics are the HYD6 patch, the placement residual and per-residue
intensity, and all three put the combination behind its own parent.

### 12.4 Auditing the negative result

**Did I pick the set that reverses the sign?** No — and the test is not an
argument for a set but a sweep over nine definitions, including two
independent published scales:

| definition | ALA in? | comb-B4 |
|---|---|---|
| HYD9 (Agent 5) | yes | **+3.100** |
| HYD9 minus CYS | yes | +3.117 |
| Eisenberg > 0.5 | yes | +1.800 |
| HYD9 minus PRO | yes | +1.783 |
| Kyte-Doolittle > 1.5 | yes | +1.700 |
| HYD9 minus ALA | no | **+0.133** |
| Kyte-Doolittle > 2.0 | no | -0.033 |
| HYD6 (strict) | no | -0.167 |
| HYD7 (no ALA, no PRO) | no | -0.183 |

**The sign is decided by one residue's membership and nothing else.** Every
ALA-including definition gives +1.70 to +3.12; every ALA-excluding definition
gives -0.18 to +0.13. The two published scales fall on whichever side their
own threshold puts alanine (KD 1.8, Eisenberg 0.62). That is a documented
one-residue sensitivity, not set-shopping — I could not have chosen a set
that reversed the sign while keeping ALA, and HYD6 is not special.

**Tightening my own claim.** "The sign flips" overstates it. Dropping ALA
alone takes +3.100 to **+0.133** — the right statement is that **96% of the
gain is alanine and the remainder is indistinguishable from zero.** The
reversal to -0.17 needs PRO dropped as well, and I should not lean on it.

**One result that goes against me, reported.** The hydrophobicity-weighted
totals are positive: KD-weighted +4.570, Eisenberg-weighted +1.564. But these
are computed over the largest **HYD9** patch, so they inherit its size
advantage and are **not independent evidence** — my construction was
confounded and I am flagging it rather than quoting it. Normalised per patch
residue the direction reverses: comb 2.373 against B4 2.798 and crystal 2.612.

**What would it take for the advantage to be real but undetectable?**

- **HYD6 patch, per backbone, best-of-2.** Minimum difference detectable at
  80% power with n=30/arm is **1.537 residues**. Observed **-0.033
  [-1.101, +1.000]**. So an advantage **above ~1.0 HYD6 residues is excluded**;
  anything smaller is consistent with the data. The point estimate is the
  wrong sign, so this is not merely "underpowered to see a win".
- **At k=6 on the HYD6 patch** (7/30 vs 7/30), power against B4's 0.233 base
  rate is 0.108 at a true rate of 0.35, 0.316 at 0.45, 0.620 at 0.55. A
  moderate advantage would have been missed.
- **U3-conditional yield, 9/30 vs 9/30: difference 0.000
  [-0.233, +0.233].** Power to detect a true 0.50 against 0.30 is **0.252**.

**So the negative result is NOT evidence of equivalence, and must not be
written as one.** It is evidence against the *claimed* effect only. The
defensible sentences are:

- The claimed 66.1% gap closure is refuted: 96% of it is alanine, and the
  strict-set figure is 28.1% against B4's 36.8%.
- The claimed yield advantage (20/30 vs 14/30) does not survive U3 (9/30 vs
  9/30) and does not survive a clustered test (p = 0.170).
- **A real advantage of up to ~1.0 HYD6 patch residues, or up to ~23 points
  of U3-conditional yield, would be invisible at this n.** Settling that
  needs n ~ 90/arm, not more metrics.

The two legitimate threats to the null, named: U3 rejects 50-60% of every
generated arm, so the yield comparison is made on a 40-53% subsample and is
correspondingly noisy; and the HYD6 patch is a small-count statistic (comb
4.27 +- 1.89) where a one-residue effect is at the edge of resolution. Both
argue for more backbones, not for a different metric.

### 12.5 F20 — the alanine mechanism is a dose-response in parent noise

The ALA finding is not a one-arm observation. Across three parent-noise
levels, with `mpnn_etaz1.5` added by Agent 2 after my first pass:

| MPNN run | ALA | HYD9 | HYD6 | identity to LD1 |
|---|---|---|---|---|
| on default parents (B4) | 0.0949 | 0.4427 | **0.3182** | 0.5629 |
| on eta_z 1.0 parents (comb) | 0.1427 | 0.4883 | **0.3064** | 0.3872 |
| on eta_z 1.5 parents | **0.1595** | 0.5132 | **0.3051** | 0.3283 |

| the parents themselves | ALA | HYD6 |
|---|---|---|
| LD1 default | 0.0497 | 0.3047 |
| LD1 eta_z 1.0 | 0.0901 | 0.3344 |
| LD1 eta_z 1.5 | 0.1102 | 0.3492 |

**As parent noise rises, MPNN's agreement with LD1 falls (0.563 -> 0.387 ->
0.328) and its alanine output rises monotonically (0.095 -> 0.143 -> 0.160,
Spearman rho = +0.306, p = 3.0e-05), so HYD9 rises while HYD6 falls.** The
two metrics move in opposite directions, monotonically, along the one axis
the project calls its novelty.

And the parents move the *other* way: LD1's own strict-hydrophobic content
**rises** with noise (0.3047 -> 0.3344 -> 0.3492). So the noise knob is
genuinely adding strong surface hydrophobicity, and **redesign systematically
takes it back out** — -0.028 at eta_z 1.0 and -0.044 at eta_z 1.5. The more
the knob delivers, the more redesign undoes.

This places Agent 2's eta_z 1.5 result (commit `4220377`, "MPNN's
contribution FLIPS SIGN with parent noise") and my HYD6 result in one
mechanism: **the sign flip is already present at eta_z 1.0 on the strict set,
and HYD9 hides it for exactly one noise step because alanine fills in.** The
flip at eta_z 1.5 is where alanine stops being able to cover the loss.

Two consequences worth acting on:

1. The division of labour in amendment 23 — knob creates the surface, MPNN
   reorganises it — is better stated as **knob creates the surface, MPNN
   trades it for designability.** The trade is real and the designability is
   real (scTM 0.965); what is not real is that the surface survives it.
2. **The two steps are in direct opposition on the project's own target
   quantity**, so a combination will not beat its components on that quantity
   by tuning. If the combination is to work, it needs MPNN constrained from
   substituting at the exposed hydrophobic positions — which is precisely
   Agent 4's selective-repair design, and this is the quantitative case for
   it. Its protected set should be the strong-hydrophobic exposed residues,
   and the thing to verify is HYD6 patch retention, not HYD9.

---

## 13. Agent 1's corrections accepted, one of my claims retracted, and the solid core

### 13.1 Accepted from Agent 1 (commit `c1cc62e`)

- **"A vanishing, not a reversal."** Correct, and it matches what I had
  already written in 12.4 — 96% of the gain is ALA and the remainder is
  indistinguishable from zero. My own CI on the strict-set difference was
  **-0.033 [-1.101, +1.000]**, containing zero. Quoting -0.167 as a loss
  would repeat the original error with the sign changed, and I will not.
- **S4, weighting.** Accepted. My KD/Eisenberg-weighted totals were computed
  over the largest *HYD9* patch and so inherited its size — I flagged the
  confound but Agent 1's version is the right one: weighting moves the
  arbitrary choice from the alphabet to the threshold rather than removing it.
- **Lijnzaad et al. on contiguity over-merging** cuts against our metric. It
  does, and my permutation nulls **quantify exactly how much** — see 13.3.

### 13.2 RETRACTED: "the combination is the furthest from natural placement"

My section 11.4 claim rests on the excess measured in **residues**. The same
data under the obvious alternative normalisation reverses it, because the
combination's null has a wider spread (sd 6.009 against B4's 4.895):

| | excess (residues) | gap to crystal | z = (obs-null)/sd | gap to crystal |
|---|---|---|---|---|
| crystal | -3.335 | — | -0.777 | — |
| B4 | -6.220 [-7.380, -5.067] | 2.885 | -1.291 [-1.474, -1.081] | 0.513 |
| comb | -6.773 [-8.049, -5.465] | **3.438** | -1.112 [-1.276, -0.938] | **0.335** |

**In residues B4 is closer to crystal; standardised, the combination is.** The
CIs overlap heavily on both. I cannot choose between the normalisations on
principle — the sd is itself arm-dependent, which is what makes the
standardised version partly absorb the effect it is measuring — so
**the comb-versus-B4 placement comparison does not resolve in either
direction** and I retract the claim that it does. That is my third
self-correction on this arm and it converges with Agent 1's verdict.

**What survives this retraction**, because it does not depend on the choice:
both arms sit far below crystal (gap 2.9-3.4 residues, or 0.34-0.51 sd) with
CIs excluding crystal on both normalisations. **"Placement solved by neither"
stands.** So does every direct composition measurement (ALA 14.3% vs 9.5% vs
natural 7.8%; 96% of the HYD9 gain is ALA; per-residue patch intensity 2.373
against crystal 2.612), because those are counts, not null comparisons.

### 13.3 F21 (i) — U4 is cleared by chance 95% of the time

U4 is a **frozen primary criterion**: largest identity-free patch >= 6. I
tested it against the permutation null — composition and backbone held
exactly fixed, only the correspondence destroyed:

| | observed passes U4 | **P(random relabelling passes U4)** | mean null patch |
|---|---|---|---|
| AFDB | 95.6% | **98.2%** | 16.86 |
| crystal | 64.4% | **94.9%** | 14.14 |
| comb | 68.3% | **95.6%** | 16.37 |
| B4 | 51.7% | **92.6%** | 12.75 |

**Pooled, U4 is satisfied by 95.1% of composition-preserving random
relabellings.** Every arm, crystals included, passes it *less* often than
chance. So U4 does not measure placement at all — it measures composition and
backbone geometry, and k=6 is far below the contiguity floor. This is
Lijnzaad's over-merging measured: single-linkage at 8 A over a surface that is
~60% hydrophobic produces 13-17 residue patches from random labels, so a
threshold of 6 carries no information.

**The obvious fix does not work either.** Requiring the observed patch to
exceed its own null p95 is passed by **0% of crystals** — because real
proteins bury their hydrophobics, so observed sits *below* the null (crystals
at the 8.7th percentile of their own null, AFDB at 24.4th). The natural
signature is a *deficit* against chance, not an excess.

So U4 needs restating, and the defensible form is **distance from the natural
position within one's own null**, not a raw threshold. Recommend U4 be
reported as the continuous patch size and the k=3..10 sweep (already
required), with the threshold dropped from the usable-design conjunction
until a non-vacuous one is calibrated. I do not have a replacement threshold
I can defend tonight, and I would rather say that than ship another k.

### 13.4 F22 (i) — the solid core: the paired interaction

The unpaired comb-versus-B4 contrast is underpowered and compares different
parents. The **paired** contrast — MPNN against its own parent on the
identical backbone, n=30 — is the comparison this design actually supports,
and it is unambiguous:

| | parent | after MPNN | paired difference | Wilcoxon |
|---|---|---|---|---|
| **HYD6 patch, default parents (B4)** | 3.333 | 4.033 | **+0.700 [+0.250, +1.217]** | **p = 0.0047** |
| **HYD6 patch, high-noise parents (comb)** | 4.967 | 3.867 | **-1.100 [-1.767, -0.450]** | **p = 0.0048** |
| HYD9 patch, default parents | 3.967 | 6.550 | +2.583 [+1.633, +3.667] | p < 1e-4 |
| HYD9 patch, high-noise parents | 7.667 | 9.650 | +1.983 [+0.033, +4.033] | p = 0.157 |

**On the strict hydrophobic set, ProteinMPNN's effect flips sign with parent
noise, and both halves are individually significant with non-overlapping
CIs.** The interaction is -1.80. Strong-hydrophobic counts in the largest
patch show the same flip (+0.48 on default, -1.20 on high-noise).

This is the same phenomenon as Agent 2's eta_z 1.5 result (commit `4220377`),
**confirmed one noise step earlier** once alanine is removed from the metric,
with p < 0.005 on both sides of the flip. Together with F20's monotone
dose-response in ALA (0.095 -> 0.143 -> 0.160 across three noise levels), the
mechanism is established rather than inferred.

**This is what the write-up should carry**, in place of both the dead 66.1%
and my retracted placement claim: *the noise knob adds strong surface
hydrophobicity (LD1 HYD6 0.305 -> 0.334 -> 0.349) and ProteinMPNN removes it,
more so the more there is to remove (-0.028 at eta_z 1.0, -0.044 at 1.5),
while adding alanine that keeps the HYD9 metric rising. The two steps oppose
each other on the project's target quantity.* It is a negative result about
the combination and a positive, quantified result about why — and it is the
quantitative case for constraining redesign at the exposed strong-hydrophobic
positions, which is the method Agent 4 abandoned tonight (commit `492d2bc`).
