# Agent 5 — arm B2: established structural refinement after high-noise sampling

Owner: Agent 5. Branch `latent-knob`. Protocol: `PROTOCOL-benchmark.md`
(read in full; not modified).

Scripts: `scripts/a5_refine.py`, `scripts/a5_report.py`.
Data: `results/a5_proteins.parquet` (616 protein-arm rows),
`results/a5_residues.parquet` (87,104 residues), `results/a5_summary.parquet`,
`results/a5_faspr_validation.parquet`, `results/a5_rosetta_validation.parquet`.

---

## 0. Headline

**SECTION 3.18 RETRACTS THE HEADLINE (amendment 25).** My
`largest_patch_free` selected on `hyd & (nb <= cut)`: burial is identity-free
but the SELECTION READS THE SEQUENCE, so the metric was immune to repacking
(verified) and never to relabelling (never tested), which is what MPNN does to
62% of residues. The combination's +3.533 HYD9 gain over B4 **vanishes into noise**
under both corrections: strict-set -0.367 CI [-1.467, +0.700], weighted +0.820
CI [-0.539, +2.154], against a between-protein sd of 2.07. Per amendment 28 it
is a vanishing, not a reversal -- quoting the point estimate as a defeat would
be the original error with the sign flipped. Alanine is the mechanism: the
arm carries 14.3% ALA against crystals' 7.5%, ALA scores a full unit while
carrying 0.232 Phe-equivalents, and HYD6 and mean weighted hydrophobicity
barely differ between arms while HYD9 swings 37% to 51%. Agent 6 found it; I
shipped it and defended it with a false immunity claim.

**Three things follow, and one of them is positive.** (a) Weighting does NOT
rescue the metric: a permuted sequence still beats crystals on the weighted
patch, on weighted exposed hydrophobicity and on SAP, because it genuinely HAS
more exposed hydrophobicity. So exposed hydrophobic surface is not a quality
metric in ANY formulation and must always be read CONDITIONAL ON FOLDING.
(b) My "gain is in contiguity not enrichment" caveat was BACKWARDS -- both
contiguity metrics are n.s., both amount metrics are significant. (c) **SECTION 3.24 SETTLES THE SURVIVAL QUESTION IN THE KNOB'S FAVOUR.** My
earlier qualification here -- that the knob's chemistry does not survive
folding -- was wrong and is withdrawn. Conditioned on folding, every arm's
chemistry survives to within noise, the knob's included; the raw inflation was
an artifact of conditioning on having a prediction, and its size across arms
reads out failure rate (48% usable -> +3.575, 88% -> +1.089, 97% -> -0.355).
The knob's problem is YIELD, not fidelity, so what follows holds on the folded
structure too for the half of the arm that folds. **The
noise knob ALONE exceeds the combination on three of five weighted metrics,
significantly at both sequence draws** -- strict-set patch +1.13 and +1.07,
weighted exposed/res +0.013 and +0.018, weighted enrichment +0.053 and +0.076;
indistinguishable on weighted contiguity and SAP. I first wrote "every weighted
metric" without computing those intervals, which was the amendment-28 error in
a new place, and the corrected claim is narrower. **The retracted HYD9 metric is
the ONLY one on which the combination beats B1** -- the single measurement that
made MPNN look like an improvement is the broken one. Against B0, B1 is
significant on all four weighted and strict metrics (HYD6 +1.63, wpatch +2.42,
wexp/res +0.050, enrichment +0.240) while **the combination's strict-set gain
over B0 vanishes (+0.500, ns)**. The project's thesis about the knob survives;
the arm we built does not.

**Also read section 3.14 before 3.13.** A random permutation of MPNN's own
sequence, on the same backbones, packed identically, **beats MPNN, beats the
noise knob and beats deposited crystals** on the identity-free patch metric I
nominated as U4 (16.42 vs 10.37 vs 11.10). It is not a clustering artifact —
random placement simply puts more hydrophobics on the surface, which is what
real proteins and MPNN both avoid. The null pins the metric's no-information
point: **`surf_ratio_free` is 1.001 under random placement and 0.750 in natural
proteins**, so it must be read as *distance from natural*, not "higher is
better". Consequently **U4 and U5 are passed more often by random sequences
(98.3%, 81.7% jointly) than by any real arm or by crystals (63.3%, 56.7%)** —
they are conditional chemistry filters that mean something only given that the
protein folds, and it is U1/U2 that save the joint criterion. ProteinMPNN is
still required, but for *natural-like placement* (best of everything measured
on distance-from-natural, 0.093 against the nulls' 0.251) and for foldability,
**not** for a bigger patch number. This strengthens the SAP result — the nulls
reach SAP 1.159 by coating the surface, exactly Ovo's disaster — and it narrows
the patch claim.

**TONIGHT'S HEADLINE (section 3.13), as qualified by 3.14: the objectives
compose.** MPNN redesign
on **high-noise** backbones was predicted to destroy the exposed hydrophobic
placements that made those backbones interesting — MPNN's identity to LD1 is
only 0.384 there, so it disagrees most precisely where the diversity lives.
**It does the opposite.** On the artifact-immune identity-free metric the
combination closes **66.1%** of the patch gap to natural and **75.0%** of the
`surf_ratio` gap, against a previous best anywhere of 38.2% — reaching **93.4%
of the crystal** largest-patch value. It passes **U4 on 22/30**, above the 30
deposited crystals' 19/30, and U4+U5 jointly on **21/30** against crystal's
17/30. And the chemistry improves rather than degrading: salt bridges
**+0.0380 [+0.0172, +0.0573]** significant, buried unsatisfied polars *better
than crystal*, **SAP down to 0.465 from the parent's 0.590 while patches rise**
— more exposed hydrophobic clustering at *lower* aggregation propensity — and
MPNN's −0.0984 H-bond cost on default parents shrinks to a non-significant
−0.0352 here. **The one thing I cannot supply is designability**: U1 and U2 are
unmeasured for this arm, so it is not yet a usable design, and that refold is
the highest-value item in the queue.

**The deciding experiment is in section 3.12 and it splits.** Asked whether
ProteinMPNN redesign really recovers exposed hydrophobic patches or whether its
advantage was the RSA-denominator artifact: **both.** Repacking MPNN's
sequences onto LD1's backbones with FASPR, so side chains match the assigned
identity, the published `surf_ratio` of 0.583 falls to **0.338** — **72.6%
overstated**, and the +0.0330 mean-RSA inflation disappears entirely. But on a
burial measure built from backbone-only virtual CB, which relabelling *cannot*
move, MPNN still gains +0.149 [+0.0861, +0.2250] — **the recovery is real.**
The decision: the noise knob recovers **1.8x more** on that artifact-immune
metric and closes **73.6%** of the gap to natural against MPNN's **40.1%**, so
**the abandonment rule does not fire.** But MPNN beats raw LD1 on *both* axes
at once, so **B0 is Pareto-dominated and must stop being the baseline** — our
method's target is the 40% MPNN already closes, not 0%. And neither method gets
close to natural: the best figure anywhere is 38.2% of the identity-free patch
gap. The sharpest thing to fall out of it: **both methods fully fix
hydrophobic composition** (to +2.5% and +4.4% of the natural mean, from B0's
−14.8%) and **neither fixes placement** (composition-normalised, MPNN −29.6%,
noise −13.1%). The residual deficit is *where* the hydrophobics sit, not how
many there are — so a method that only rebalances composition cannot close it,
which is exactly what MPNN is, and why the best available sequence model closes
less of the placement gap than a noise knob does.

**Second: the SAP question, and it is favourable:**

> **No arm that recovers exposed hydrophobic patches leaves the natural SAP
> range.** The canonical high-noise arm nearly triples mean largest patch
> (1.53 -> 4.33) at SAP_max 0.597, inside the natural range [0.143, 1.433] and
> *below* the crystal mean of 0.667. The most patch-rich structures in the
> whole benchmark (9.62 patch residues, above both crystal and AFDB) sit at
> 1.095 against a ceiling of 1.433. And this is not an insensitive metric:
> across 126 generated proteins rho(largest patch, SAP_max) = **+0.701**, so
> patches cannot be gained without gaining SAP. The recovery fits because the
> natural range is genuinely wide. Section 3.8 — with two limits stated there
> that matter: the most patch-rich arms are n = 8 and underpowered, and
> "within the natural range" is not "optimal for a therapeutic", so Ovo's
> antibody-developability argument is narrowed, not refuted.

**Third: the deficit survives co-designability filtering, and the real cost
of the recovery is somewhere else entirely.** Agent 2's column landed, so this
is measured, not set up (section 3.11). The recovery is +2.800 [+1.967, +3.634]
unfiltered and +3.280 [+2.033, +4.538] on the co-designable subset — unchanged.
B0 is 0/30 on P(>=6) and every subset of zero successes has zero successes, so
the deficit *cannot* vanish under filtering at any threshold. But raising
latent noise takes co-designability from **86.7% to 48.3%**, and that is the
price of the recovery. It is a stronger practical objection than the patch
statistics or the SAP numbers, and it belongs in the abstract rather than in a
caveat.

**Fourth: the headline patch metric is confounded by compactness, and the
confound points our way.** Across 60 natural proteins, compactness and patch
size are tied at rho = +0.711 — 5.67 patch residues per unit of Rg/L^0.38,
larger than the effect under study. Adjusting for it (section 3.9): the deficit
is *not* an artifact (B0 sits 3.22 residues below the natural trend at its own
Rg), latent noise recovers patches *without* decompacting, and backbone noise
inflates the metric through geometry rather than composition. Anyone reporting
the bb1.0 patch numbers must report Rg beside them.

**Fifth, on the original assignment: two recognised repackers were obtained and
validated — FASPR (built from source) and the Rosetta packer via PyRosetta.
Both work. Neither rescues arm B2, and the reason is structural rather than
statistical.**

1. **A repacker cannot change the primary designability metric at all.** Agent
   2's `compare()` scores scTM and scRMSD on **CA coordinates**, and the
   sequence is unchanged by construction. Measured max CA displacement over
   every refined protein: **5.0e-4 A for FASPR and Rosetta** (exactly PDB
   three-decimal rounding) and **0.0 A** for the greedy repacker. So
   **arm B2's designability is identical to arm B1's, provably, not just
   "unmeasured".** B2 can only ever differ from B1 on structural-quality and
   diversity metrics.
2. **FASPR restores quality at high noise without destroying diversity.**
   Clashes 4.0x down, side-chain covalent geometry normalised to crystal-like
   values, H-bonds not significantly changed, every diversity and aggregation
   metric statistically unchanged, **0.043 s per protein**. This is the
   "FASPR fixes the geometry and keeps the diversity" outcome — not the
   "destroys the polar interactions like our greedy repacker" outcome.
3. **But there is almost nothing to restore.** The high-noise arm already
   passes every validity gate before refinement (clashes 0.0328 vs a gate of
   0.10). The only quantity high noise measurably damages is side-chain
   covalent geometry, a decoder-idealisation artifact. Raising noise moves
   salt bridges, buried unsatisfied polars and the burial odds ratio *toward*
   their crystal values, not away.
4. **The one apparent win is not real, and my first diagnosis of *why*
   was wrong.** `high/rosetta` reaches P(largest patch >= 6) = 9/30 = 0.300
   vs 0/30 at default noise, Fisher p = 0.0019 against a corrected alpha of
   0.01 — it passes the pre-registered test. **The defect is the comparator,
   not the threshold.** That 0/30 is B0, which differs from `high/rosetta`
   in *two* ways: the noise and the refinement. Against its own matched
   control — high noise, refinement off — it is **9 v 6, p = 0.552,
   significant at no k at all.** So nearly all of the apparent effect was
   the noise change, and comparing to B0 credited it to Rosetta. Agent 6
   established this independently; it is now protocol-wide (9f), and the
   general rule is the one to carry: **when the question is what a
   refinement step adds, the comparator is the same pipeline with
   refinement off, never B0.** My original diagnosis — that Rosetta's
   +0.009 RSA inflation flipped three 5s into 6s at a knife-edge cut — was
   a true observation about the metric but *not* the mechanism driving this
   number, and section 3.5 is corrected accordingly. The k-sweep that
   observation produced was independently useful and is now mandatory, so
   the reflex was right even though the attribution was not.
   **Do not put this in the paper as a win.**

5. **A 15 ms closed-form CA correction beats a 60 ms rotamer packer on
   clashes on generated structures, loses on everything else, and damages
   real ones.** Agent 4's projection operator cuts
   clashes 87% against FASPR's 75% at a fifth of the cost, but it cannot
   change an internal bond angle (worst side-chain angle stays at exactly
   10.91 deg where FASPR idealises it to 4.23) and it costs **−21.6% of
   H-bonds against FASPR's −4.7%**. Mechanism, measured: its steric
   threshold is 3.4 A on residue-residue clearance while a hydrogen bond is
   a 2.8-3.2 A N/O-N/O contact, so **92.7% of H-bonded pairs are targeted by
   the push and 15.1% are broken**. The operator treats almost every hydrogen
   bond as a clash. And the crystal control is decisive: on real deposited
   crystals the operator makes clashes **+382% worse** (0.0050 -> 0.0242),
   because in a tightly packed experimental structure a displaced residue has
   nowhere to go. It is safe only where close contacts are errors. Section
   3.10, which also corrects Agent 4's prediction that it "cannot cause" such
   losses, and reports two attempted fixes — neither dominates, and the
   composite was my own hypothesis and it failed.
6. **Gate V6 passes everywhere, but V6 as specified is miscalibrated.** It
   rejects four of thirty deposited crystals, not for geometry but because a
   single chain-junction C-N distance of 5-8.8 A drags the mean out of band
   while every real peptide bond is ideal. Fix and evidence in section 3.8;
   it changes no benchmark number.

> **Verdict.** Arm B2 is a negative result for the arm and a real
> strengthening of the baseline. Established refinement does **not** already
> achieve our goal: it cannot touch residue identity, which is ~43% of the
> surface-hydrophobic deficit, nor the backbone, which is the other ~57%.
> What it does do is remove clashes and side-chain geometry defects for free,
> which means **arm B3 may not claim credit for either** — 0.043 s of FASPR
> already does it with no loss of diversity. The abandonment rule is **not**
> triggered by B2. The method most likely to trigger it is ProteinMPNN
> redesign (arm B4), which does change identity.

---

## 1. Tool availability — what was actually obtained

| tool | status | evidence |
|---|---|---|
| **FASPR** | **WORKING** | source from GitHub into its own fresh directory `vendor/faspr_dl/` (treated as untrusted data; my scripts live in `scripts/` and take paths as arguments); built with one `/usr/bin/g++ -w -O3 -ffast-math -o FASPR src/*.cpp`; **0.043 s** per 128-residue protein including PDB write, subprocess spawn and parse |
| **PyRosetta** | **WORKING** | the `cp311 / macosx_12_0_arm64` release wheel (2026.48, 1.53 GB) is publicly downloadable from `graylab.jhu.edu` with **no credentials**. Installed with `--no-deps` into `.venv`. `pack_rotamers` + `RestrictToRepacking()` under `ref2015`. **0.327 s** per protein. Two practical notes for whoever repeats this: the server drops HTTP/2 mid-transfer (resume with `--http1.1 -C -`), and pip rejects the wheel unless the file keeps its original PEP-427 name. |
| **SCWRL4** | **NOT OBTAINABLE** | `https://dunbrack.fccc.edu/lab/scwrl` serves only a non-profit licence *request form*, processed by a human ("blank or clearly invalid requests will not receive a response"). No download URL exists without a licence reply. Recorded and abandoned. |
| **OpenMM relaxation** | **assessed, declined on cost/benefit** | see §6 — after FASPR the residual defects are at or past crystal values, so a minimiser would be optimising nothing |

### Pipeline validation gate (the analogue of Agent 2's refolding gate)

Both repackers were run on 40 deposited crystal structures from
`data/crystal` and scored on recovery of the deposited chi angles. If this
fails, the wiring is wrong and nothing downstream is believable.

| | chi1 within 40 deg | chi1+2 within 40 deg | s/protein | gate |
|---|---|---|---|---|
| **FASPR** | **0.837** | **0.673** | 0.047 | PASS |
| **Rosetta packer** | **0.838** | **0.661** | 0.456 | PASS |
| published FASPR (Huang 2020) | ~0.87 | ~0.72 | | |

5,766 chi1 residues each. Both land just under the published figures, which is
what a different test set should look like, and the two tools agree with each
other to 0.001 on chi1 — strong evidence both are wired correctly rather than
coincidentally. In addition, **on every single call** the code asserts that
residue identity is unchanged and that no expected atom was dropped, and
Rosetta's added C-terminal OXT is masked out so its SASA stays comparable with
the other arms.

---

## 2. Design, frozen before the final numbers

- **Samples.** `low` = `sc_scale_noise 0.1` (shipped default), `high` =
  `noise_global_1.0`, both at **seeds 0, 1, 2**, n = 10 per seed =
  **30 proteins per arm**, L = 128, from `results/correction_samples.npz`.
- **Reference populations through the identical code path**: 30 crystals
  (`data/crystal`) and 30 AFDB models (`data/structures`, mean pLDDT >= 80),
  40 <= L <= 320, canonical residues, complete side chains — pushed through the
  same `row_for()`, both unrefined and refined. Without these the table only
  says "higher" or "lower"; LD1 overshoots several of these quantities, so
  direction alone is not quality.
- **Agent 3's bank** (`results/a3_samples.npz`) appeared mid-run and is
  carried (`a3_*` rows in the parquet), but it is **seed 0 only, n = 8**, so it
  fails gate V5 and everything derived from it is **exploratory**. It is
  included because it contains backbone-noise arms, and a repacker cannot fix
  a backbone — see §5.
- **No model was run**, so no compute-lock slot was held. All four refiners are
  CPU-only post-processing of cached samples.
- **Frozen configuration.** FASPR is **parameter-free** — its only arguments
  are `-i`, `-o` and an optional target sequence — so there was nothing to tune
  and no opportunity to overfit seed 0; the frozen config is the default
  invocation, identical on all three seeds. Rosetta uses the stock `ref2015`
  score function and `RestrictToRepacking()`, chosen before any numbers were
  seen because it is the standard fixed-backbone repack. The greedy baseline
  uses the already-frozen `passes = 3`. No metric or threshold was selected
  after seeing results.
- **Uncertainty.** Protein-level bootstrap, 4000 draws, percentile CIs. Pooled
  residue statistics (chi1 entropy, rotamer TVD, burial odds ratio) are
  recomputed inside each draw from a resampled set of **proteins**, never from
  resampled residues. **Bonferroni over 5 compared arms, corrected alpha
  0.01.** (It was 4 before PyRosetta installed and became 5 when the Rosetta
  arm was added; raising it only makes every test stricter, so nothing here was
  concluded under a looser threshold than it is reported under.)
- **Metrics reused, never re-implemented**: `audit_structural.analyse`,
  `exp_correction_noise.measure` / `validity`, `diag_hydrophobic_patches`
  `patches()` / `rsa_of()` / `HYD`, `baseline_repack.repack`. The one addition,
  largest-patch *area*, recovers cluster membership under the identical
  CB-CB <= 8 A criterion and `assert`s its sizes equal `patches()` output, so
  the project still has exactly one patch definition.

---

## 3. Results

### 3.1 Validity gates

All generated arms **PASS V1–V6** (n = 30 >= 24 each; V6 measured in §3.8
across 98 arm/refiner combinations). The table below is the original
four-refiner set; `project`, `project_polar` and `project_faspr` were added
later and also pass — full rows in the report output.

| arm | CA-CA mean | CA-CA sd | clash/res | Rg/L^0.38 | mean RSA | gates |
|---|---|---|---|---|---|---|
| low/none | 3.816 | 0.021 | 0.0294 | 2.122 | 0.276 | PASS |
| low/faspr | 3.816 | 0.021 | 0.0073 | 2.122 | 0.266 | PASS |
| low/rosetta | 3.816 | 0.021 | 0.0047 | 2.122 | 0.285 | PASS |
| low/greedy | 3.816 | 0.021 | 0.0060 | 2.122 | 0.286 | PASS |
| high/none | 3.824 | 0.024 | 0.0328 | 2.111 | 0.279 | PASS |
| high/faspr | 3.824 | 0.024 | 0.0083 | 2.111 | 0.274 | PASS |
| high/rosetta | 3.824 | 0.024 | 0.0190 | 2.111 | 0.288 | PASS |
| high/greedy | 3.824 | 0.024 | 0.0057 | 2.111 | 0.289 | PASS |
| crystal/none | 3.801 | 0.081 | 0.0050 | 2.337 | 0.284 | PASS |
| **afdb/none** | 3.840 | 0.041 | 0.0012 | **2.734** | 0.347 | **FAIL:V3** |

**For the coordinator: gate V3 (`Rg/L^0.38` in [1.95, 2.45]) rejects real AFDB
structures.** 30 AFDB models at mean pLDDT >= 80 sit at 2.734, and 30 crystals
at 2.337 are inside but not centred. V3 is therefore not a test of
"protein-like"; it is a test of "as compact as LD1 output". It changes nothing
here — all our arms pass — but an arm that legitimately decompacts toward
natural values would be failed by it.

*Accepted and widened to [1.90, 3.00].* **One consequence of my own
correction, recorded because it cuts against me:** the widened band admits
Agent 3's `bb1.0` arms at Rg 2.86-2.88, which is exactly the regime where the
patch metric is inflated by decompaction (§3.9). The right remedy is the
Rg-adjusted patch metric, not re-narrowing V3 — re-narrowing it would again
reject real AFDB. Gate **V6** was later found to have the *same* class of flaw,
rejecting four real crystals (§3.8). Two of the six gates were calibrated on
generated structures and failed against the natural population they implicitly
describe; V1, V2 and V4 deserve the same check.

### 3.2 What raising noise does, before any refinement

Unpaired bootstrap, 30 vs 30 proteins. Crystal and AFDB are the same metrics
on real structures, through the same code.

| metric | noise 0.1 | noise 1.0 | difference [95%] | crystal | AFDB |
|---|---|---|---|---|---|
| clashes / residue | 0.0294 | 0.0328 | +0.0034 [-0.0057, +0.0130] | 0.0050 | 0.0012 |
| H-bonds / residue | 0.4091 | 0.3859 | -0.0232 [-0.0789, +0.0279] | 0.4159 | 0.3580 |
| salt bridges / residue | 0.1536 | 0.0922 | **-0.0615** [-0.0969, -0.0271] | 0.0723 | 0.0841 |
| buried unsat / buried | 0.1814 | 0.1485 | **-0.0328** [-0.0641, -0.0032] | 0.1971 | 0.1688 |
| worst sc bond dev (A) | 0.1189 | 0.1735 | **+0.0546** [+0.0160, +0.1008] | 0.0846 | 0.0203 |
| worst sc angle dev (deg) | 6.74 | 10.91 | **+4.17** [+1.29, +7.37] | 11.78 | 5.56 |
| largest exposed hyd patch | 1.53 | 4.33 | **+2.80** [+2.00, +3.70] | 5.53 | 8.67 |
| patches >= 3 | 0.17 | 1.47 | **+1.30** [+0.87, +1.77] | 2.10 | 3.33 |
| surf_ratio | 0.1607 | 0.4871 | **+0.3263** [+0.2515, +0.3985] | 0.5946 | 0.6457 |
| exposed hyd SASA (A^2) | 429 | 1356 | **+927** [+770, +1083] | 1718 | 2691 |
| largest patch area (A^2) | 168 | 366 | **+198** [+121, +279] | 438 | 754 |
| burial/hydrophobicity OR | 23.20 | 5.98 | — | 3.58 | 3.48 |
| P(largest patch >= 6) | 0/30 | 6/30 | Fisher p = 0.0237 | 11/30 | 24/30 |

Reproduces the coordinator's `surf_ratio +0.326` exactly. **Clashes do not rise
significantly**, and three quality-flavoured quantities move *toward* natural:
salt bridges (2.1x too many -> right), buried unsatisfied polars, and the
burial odds ratio (6.5x too high -> 1.7x too high). The only real cost is
side-chain covalent geometry — and both repackers fix that completely.

### 3.3 What the repackers do to the high-noise arm — paired, same 30 proteins

Bonferroni CIs (alpha 0.01). "unchanged" means the corrected interval contains 0.

| quantity | FASPR | Rosetta | greedy (weak baseline) |
|---|---|---|---|
| clashes / residue | **-0.0245** [-0.0339, -0.0156] | -0.0138 [-0.0302, +0.0029] *unchanged* | **-0.0271** [-0.0370, -0.0193] |
| worst sc bond dev (A) | **-0.1420** [-0.2030, -0.0991] | **-0.1281** [-0.1911, -0.0857] | 0.0000 (exact) |
| worst sc angle dev (deg) | **-6.68** [-10.71, -3.84] | **-6.49** [-10.56, -3.55] | -0.0000 (exact) |
| H-bonds / residue | -0.0286 [-0.0604, +0.0042] *unchanged, -4.7%* | **-0.0807** [-0.1128, -0.0464] *-18.3%* | **-0.1471** [-0.1763, -0.1167] *-38.1%* |
| salt bridges / residue | -0.0229 [-0.0385, -0.0089] *-19.6%* | -0.0151 [-0.0297, -0.0010] *-11.5% rel., CI spans 0* | **-0.0375** [-0.0526, -0.0240] *-39.6%* |
| buried unsat / buried | +0.0207 [-0.0014, +0.0423] *unchanged* | +0.0137 [-0.0091, +0.0344] *unchanged* | **+0.0437** [+0.0214, +0.0668] |
| largest exposed hyd patch | -0.100 *unchanged* | +0.200 *unchanged* | 0.000 *unchanged* |
| patches >= 3 | +0.133 *unchanged* | **+0.400** [+0.067, +0.800] | +0.133 *unchanged* |
| surf_ratio | +0.0184 *unchanged* | -0.0187 *unchanged* | **-0.0540** [-0.0837, -0.0268] |
| exposed hyd SASA (A^2) | -20.4 *unchanged* | **+64.4** [+21.1, +110.3] | +32.3 |
| largest patch area (A^2) | -6.2 *unchanged* | **+23.7** [+1.0, +50.5] | +2.8 *unchanged* |
| chi1 rotamer entropy | -0.0223 *unchanged* | **-0.0420** [-0.0711, -0.0120] | **+0.0363** [+0.0131, +0.0608] |
| burial/hydrophobicity OR | +0.042 [-0.615, +0.705] *unchanged, as predicted* | +0.228 [-0.426, +0.837] *unchanged* | +0.597 |
| fraction of chi1 moved > 40 deg | +0.159 | +0.171 | +0.143 |

16–17% of chi1 angles moved by more than 40 degrees, so none of this is a no-op.

**FASPR is the better repacker on our metrics**: it cuts Rosetta's H-bond cost by a factor of ~4
and achieves a significant clash reduction where Rosetta's does not clear the
corrected threshold. Two honest caveats on that comparison: our clash metric is
a hard 2.2 A heavy-atom sphere, which penalises the close polar contacts
Rosetta's `ref2015` scores *favourably* — on crystals, Rosetta *raises* this
clash count (0.0050 -> 0.0136) while FASPR barely moves it. So "Rosetta is
worse" partly means "our clash definition disagrees with Rosetta's energy
function". And no attempt was made to tune Rosetta (no `-ex1 -ex2` extra
rotamers, no soft-rep prepack), because tuning it after seeing FASPR's numbers
would be exactly the retrospective selection the protocol forbids.

### 3.4 The control that makes those numbers readable: the same refiners on real crystals

If a repacker costs polar interactions on *deposited structures* too, its cost
on LD1 samples says nothing about LD1. Both do, and by more:

| paired, 30 crystals | on crystals | on high-noise LD1 |
|---|---|---|
| FASPR, relative H-bond change | **-12.2%** [-18.4, -6.0] | -4.7% [-10.9, +1.9] |
| FASPR, relative salt-bridge change | **-26.6%** [-41.4, -9.5] | -19.6% [-31.6, -5.9] |
| FASPR, buried unsat / buried | +0.0378 | +0.0207 |
| FASPR, clashes / residue | **+0.0018** (worse) | -0.0245 (better) |
| greedy, relative H-bond change | -29.2% | -38.1% |

**The repackers' polar-interaction loss is an intrinsic property of
rotamer-library repacking, not damage specific to LD1 — it is roughly twice as
large on real proteins.** Any claim that "the repacker broke the H-bond
network" has to clear this bar, and FASPR clears it comfortably.

### 3.5 The apparent Rosetta win: a comparator error, not a threshold error

**Corrected after Agent 6's audit.** `high/rosetta` passes the pre-registered
primary test: P(largest >= 6) = 9/30 vs 0/30 for default noise, Fisher
p = **0.0019** < corrected alpha 0.01, all gates PASS. I reported it as a
win-to-be-rejected, which was right, but I attributed it to the wrong cause.

The cause is the **comparator**. The 0/30 is B0 — default noise, no
refinement — which differs from `high/rosetta` in both the noise and the
refinement. Against the matched control, `high/none`, Rosetta is **9 v 6,
p = 0.552, significant at no k in 3..10**. The apparent effect is the noise,
not the packer. This is why protocol 9f now fixes the comparator for any
"what does this step add?" question, and why every refinement contrast in
this report is paired against the same pipeline with refinement off.

Two further reasons the number should never have been read as a refinement
effect, both of which I did establish and both of which still stand:

* **It is inside the packer's own sampling noise.** Rosetta's packer is a
  simulated-annealing search. Re-seeding it alone moves P(>=6) from 1/10 to
  2/10 to 2/10 across three seeds (`results/a5_packer_variance.parquet`) — a
  ten-percentage-point swing, the same size as the 6/30 -> 9/30 margin. My
  originally committed Rosetta rows were also *not reproducible*, because
  the seed was unpinned; that is fixed (`-constant_seed`, re-pinned per
  protein) and the arms were rescored.
* **The crystal control kills it outright** (table below).

The threshold observation below is retained as a labelled sensitivity
analysis, because the k-sweep it motivated is now mandatory protocol-wide —
but it is **not** the explanation for this row:

| arm | d mean RSA | d n_exposed_hyd | P(>=4) | P(>=5) | **P(>=6)** | P(>=7) | P(>=8) | mean largest patch |
|---|---|---|---|---|---|---|---|---|
| high/none | — | — | 18/30 | 13/30 | **6/30** | 6/30 | 4/30 | 4.333 |
| high/faspr | -0.0051 | -0.13 | 18/30 | 10/30 | **6/30** | 5/30 | 4/30 | 4.233 |
| **high/rosetta** | **+0.0091** | **+1.07** | 19/30 | 13/30 | **9/30** | 6/30 | 4/30 | 4.533 |
| high/greedy | +0.0103 | +0.43 | 18/30 | 11/30 | **6/30** | 6/30 | 4/30 | 4.333 |

Rosetta is identical to unrefined at k = 4, 5, 7 and 8 and separates from it
at k = 6 only, by three proteins. The sorted largest-patch vectors show the
distribution piling up at exactly 5 — unrefined `[9 9 8 8 7 7 5 5 5 5 5 ...]`,
Rosetta `[9 9 9 8 7 7 6 6 6 5 5 ...]` — and the continuous metric moves
+0.200 [-0.133, +0.600], i.e. nothing. **Read correctly, this table is not
evidence of a threshold artifact; it is evidence that the refinement does
nothing at any k.** Which is the same conclusion, reached by the comparison
that actually licenses it. Per protocol 9f the headline is now the
threshold-free mean plus the full k = 3..10 sweep, never a single cut.

**And the crystal control kills it outright.** The RSA inflation that drives
the crossing is intrinsic to the Rosetta packer and is *larger* on real
proteins than on LD1 output:

| paired change under Rosetta | 30 crystals | 30 high-noise LD1 |
|---|---|---|
| mean RSA | **+0.0138** | +0.0091 |
| n exposed hydrophobic | +1.00 | +1.07 |
| exposed hyd SASA (A^2) | **+102.1** [+28.3, +177.6] | +64.4 [+21.1, +110.3] |
| largest exposed hyd patch | +0.067 *unchanged* | +0.200 *unchanged* |

Rosetta's rotamer preferences systematically raise computed solvent exposure by
about 0.01 RSA on *any* structure, deposited crystals included. So its extra
exposed hydrophobic surface is a property of the packer's rotamer choices, not
diversity it recovered from LD1. The same reasoning that exonerated FASPR's
H-bond loss in §3.4 convicts Rosetta's patch gain here.

It also generalises as a warning: **P(largest >= 6) is fragile for any arm
whose largest-patch distribution sits near 5**, which is true of every
high-noise arm here. Arms B1 and B3 should report the k-sweep above alongside
the primary, or a real effect will be indistinguishable from a 0.01 nudge in
RSA.

### 3.6 The weak baseline, reproduced as an anchor

Our greedy chi1 repacker on the same high-noise proteins: H-bonds **-38.1%**
[-43.2, -33.2], salt bridges **-39.6%** [-48.2, -31.1], buried unsat **+29%**,
`surf_ratio` **-0.054** [-0.084, -0.027] — the only arm that measurably *loses*
recovered surface hydrophobicity. This closely reproduces the previously
reported -42% / -37% / +23%, confirming the two implementations agree. It
leaves side-chain covalent geometry bit-identical (it only rotates about chi1).

**FASPR costs 8x less relative H-bond damage than our greedy repacker (-4.7%
vs -38.1%) for a marginally *smaller* clash reduction (-0.0245 vs -0.0271 per
residue — the greedy repacker optimises that quantity directly, so it should
win there), at 4.8x the speed (0.043 s vs 0.208 s).** Anyone using
`baseline_repack.py` as "the repacking baseline" is using a straw man.

### 3.7 Runtime, including all overhead

Per 128-residue protein, wall-clock, single core, including PDB write,
subprocess or PyRosetta call, and PDB parse:

| step | seconds |
|---|---|
| **FASPR** | **0.043** |
| **Rosetta packer (ref2015)** | **0.327** |
| greedy chi1 repack, 3 passes | 0.208 |
| LD1 generation, for scale (Agent 3's timing) | 33–47 |
| metric evaluation per protein-arm (SASA + `analyse`) | ~6 |

Refinement is 0.1–1% of generation cost. There is no runtime argument against
applying either tool.

---

### 3.8 SAP: patch recovery and aggregation risk, read together

The assignment was to make Spatial Aggregation Propensity a first-class result
and answer one question: **does any arm that recovers exposed hydrophobic
patches push SAP outside the natural protein range?** It matters because Ovo
(*Commun. Biol.* 2026) argues our patch deficit is a virtue, and unlike the
rest of this argument Ovo has a wet-lab anchor — Hydrophobic SAP correlates
with HIC retention on clinical mAbs at Spearman rho = 0.58.

**The answer is no. No arm leaves the natural SAP range.**

### What was implemented, and the one deviation

SAP (Chennamsetty et al. 2009, *PNAS* 106:11937): for each atom, sum over
atoms within R = 10 A of (side-chain SASA in the residue's fully exposed
state, normalised) x (Black-Mould hydrophobicity, shifted so glycine = 0).
Their residue grouping in eq. 1 is only a sum, so it reduces exactly to an
atom-level neighbour sum — which is why this runs in milliseconds. Positive
SAP means aggregation-prone. "Hydrophobic SAP", Ovo's HIC-correlated variant,
is the same sum restricted to h > 0 and is reported beside it.

One deviation, stated rather than buried: Chennamsetty's denominator is the
side-chain SAA of a fully extended Gly-X-Gly tripeptide, and no peptide
builder is installed here. The denominator used instead is the 95th percentile
of **isolated** side-chain SASA per residue type, obtained by translating every
residue of 105 crystals onto a 60 A grid so one Shrake-Rupley call scores all
of them in isolation (`results/a5_sap_reference.csv`, 17,675 residues, open to
checking against any published Gly-X-Gly table). It barely matters: swapping it
for a per-residue isolated denominator shifts SAP_max by +0.012 and leaves the
arm ranking at rho = 1.000.

### Validation, the same standard the repackers were held to

No experimental aggregation data is installed, so this is construct validity,
and that limit is stated rather than implied away. Controls are built with
FASPR's mutant mode (`-s`) so the structures are real repacked structures.

| control | expectation | measured |
|---|---|---|
| C1 mutate every exposed position to LEU | SAP rises | **+1.535 ± 0.058** |
| C1 same, to PHE | SAP rises | **+1.485 ± 0.056** |
| C2 same, to SER | SAP falls | **−0.425 ± 0.058** |
| C2 same, to ASP | SAP falls | **−0.748 ± 0.092** |
| C3 FASPR repack, native sequence | ~0 | **−0.013 ± 0.015** |
| C4 rho(SAP_max, exposed hyd SASA) | informative, not redundant | **+0.804** |
| C4 rho(SAP_max, largest patch) | informative, not redundant | **+0.838** |
| C5 R = 5 / 10 / 15 A | same arm ranking | identical |
| C6 rho(L, SAP_max), L = 56–307 | ~0 or the arm table is confounded | **+0.095, p = 0.62** |
| C7 scale vs Chennamsetty Fig. 2 (−1 to +2) | matches | **0.667 [0.128, 1.405]** |

C6 matters more than it looks: our arms are all L = 128 and the crystals
average L = 169, so a length-dependent SAP would have confounded every
cross-population row in the table below.

### The table (patches and SAP together, as required)

Unrefined arms; full per-refiner rows are in section 4b of the report output.
Natural SAP_max range is the pre-registered 2.5–97.5 percentile of the pooled
crystal+AFDB population, **[0.143, 1.433]**.

| arm | n | mean largest patch | Rg/L^0.38 | SAP_max | corrected CI | SAP_hyd_max | in range? |
|---|---|---|---|---|---|---|---|
| low (B0) | 30 | 1.53 | 2.122 | 0.187 | [0.092, 0.311] | 0.556 | inside |
| **high (latent 1.0)** | 30 | **4.33** | 2.111 | **0.597** | [0.432, 0.780] | 0.982 | **inside** |
| a3 bb0.1/lat1 | 8 | 4.62 | 2.116 | 0.552 | [0.423, 0.665] | 0.970 | inside |
| a3 bb0.5/lat1 | 8 | 5.12 | 2.332 | 0.671 | [0.510, 0.887] | 1.055 | inside |
| a3 bb1/lat0.1 | 8 | 4.38 | 2.879 | 0.516 | [−0.081, 1.501] | 1.007 | underpowered |
| **a3 bb1/lat0.5** | 8 | **9.62** | 2.862 | **1.095** | [0.481, 1.995] | 1.471 | underpowered |
| crystal | 30 | 5.53 | 2.337 | 0.667 | [0.496, 0.853] | 0.982 | — |
| AFDB | 30 | 8.67 | 2.734 | 0.928 | [0.778, 1.090] | 1.313 | — |

**The result.** The canonical high-noise arm nearly triples mean largest patch
(1.53 -> 4.33) and carries SAP_max 0.597 — inside the natural range and *below
the crystal mean of 0.667*. The most patch-rich structures in the entire
benchmark (bb1.0/lat0.5, 9.62 patch residues, above both crystal and AFDB) sit
at 1.095 against a natural ceiling of 1.433.

**This is not an insensitive metric failing to register.** Across the 126
generated proteins rho(largest patch, SAP_max) = **+0.701, p = 6e-20**: patches
and SAP are tightly coupled, so an arm cannot gain patches without gaining SAP.
The reason the recovery fits is that the natural range is genuinely wide —
AFDB itself reaches 8.67 patch residues at SAP_max 0.928, well under the
ceiling. There is room to recover patches all the way to AFDB levels and
remain inside the natural distribution.

### Two limits, because this is the answer we wanted

1. **The bb1.0 arms are underpowered for this test.** n = 8, and their CIs
   cross the natural ceiling. They are not shown to leave the range; neither
   are they shown to stay in it. Only the n = 30 canonical arms support a
   conclusion. If the bb1.0 arms are going to carry any claim, they need
   n >= 24 (gate V5).
2. **"Inside the natural protein range" is not "optimal for a therapeutic",
   and Ovo's argument is only partly answered.** Ovo's rho = 0.58 is HIC
   retention on *clinical mAbs* — a population already selected for
   developability and formulated at concentrations no natural protein ever
   evolved for. Natural proteins are not optimised for 150 mg/mL. On the
   literal question asked, Ovo does not win: patch recovery stays inside the
   natural range. On the narrower antibody-developability question, this
   result leaves Ovo untouched, and BindCraft's SolubleMPNN default remains
   the right engineering choice for binder design. The claim this supports is
   "within the natural range", not "better for a drug", and it should be
   written that way.

### Gate V6: PASS everywhere — and a calibration flaw in the gate itself

**V6 passes for every arm and every refiner**, measured rather than assumed
across 98 arm/refiner combinations and 1,358 structures: mean C(i)-N(i+1) in
[1.30, 1.36] A with >= 95% of bonds within 0.1 A of 1.329 A. That includes the
greedy chi1 repacker, which was the one worth checking, and both projection
variants, which do move backbone coordinates. LD1 never produces a chain break,
and no refiner here perturbs a peptide bond measurably.

**But V6 as literally specified fails four of the thirty deposited crystals** —
13TC, 13TW, 13UF and 1CZB — which is the same failure mode V3 had before it was
widened, and worth fixing before it rejects a real structure in someone else's
arm. The cause is not geometry. Each is a multi-chain or gapped model, so two
consecutive rows of the residue array straddle a chain junction and contribute
a single C-N distance of 5.0-8.8 A:

| crystal | L | bonds | raw mean | breaks | mean excluding breaks | sd | frac > 0.1 A off |
|---|---|---|---|---|---|---|---|
| 13TC | 84 | 83 | 1.3750 | 1 (4.99 A) | **1.3310** | 0.0107 | 0.0000 |
| 13TW | 84 | 83 | 1.3743 | 1 (5.08 A) | **1.3291** | 0.0069 | 0.0000 |
| 13UF | 84 | 83 | 1.3751 | 1 (5.17 A) | **1.3288** | 0.0079 | 0.0000 |
| 1CZB | 141 | 140 | 1.3808 | 1 (8.78 A) | **1.3276** | 0.0143 | 0.0000 |

One non-bonded pair in 83 drags the mean out of the band while *every actual
peptide bond is near-ideal*. Note the `cn_bad` criterion is untroubled (0.7-1.2%
against a 5% allowance) — it is the **mean** criterion that is fragile, because
a mean is not robust to a single outlier two orders of magnitude off.

**Recommended amendment:** treat any C(i)-N(i+1) separation above 2.0 A as a
chain break, exclude it from both statistics, and report the break count so the
exclusion is visible. `scripts/a5_sap.py:v6()` does this and returns
`cn_mean_raw` and `cn_breaks` alongside, so the literal gate remains
recoverable. **This changes no benchmark number** — generated structures have
zero breaks — only the reference populations the benchmark is compared against.

### 3.9 Compactness confounds the headline patch metric

Found while scoring Agent 3's new backbone-noise arms, and it affects every
raw patch number in this project.

The arm with by far the largest patches (bb1.0/lat0.5, 9.62 — higher than
AFDB) is also the least compact (Rg/L^0.38 = 2.86 against crystal 2.34).
Across the 60 natural proteins, compactness and patch size are tied at
**rho = +0.711**: a less compact protein has more exposed hydrophobic surface
for ordinary geometric reasons and scores higher on our headline metric without
being any more native-like. A Theil-Sen fit on the natural population gives
**largest_patch = 5.67 x Rg/L^0.38 − 7.27** (slope 95% CI [3.85, 8.63]) —
**5.67 patch residues per unit of Rg**, which is larger than the effect we are
trying to measure. So the honest quantity is the excess over the natural trend
at each arm's own Rg.

| arm | n | Rg/L^0.38 | patch | expected at its Rg | excess | corrected CI |
|---|---|---|---|---|---|---|
| low (B0) | 30 | 2.122 | 1.53 | 4.75 | **−3.22** | [−3.65, −2.74] |
| **high (latent 1.0)** | 30 | 2.111 | 4.33 | 4.69 | **−0.36** | [−1.35, +0.71] |
| a3 bb0.1/lat1 | 8 | 2.116 | 4.62 | 4.72 | −0.09 | [−1.43, +1.69] |
| a3 bb0.5/lat1 | 8 | 2.332 | 5.12 | 5.95 | −0.82 | [−2.38, +0.80] |
| a3 bb1/lat0.1 | 8 | 2.879 | 4.38 | 9.04 | **−4.67** | [−7.78, −0.93] |
| a3 bb1/lat0.5 | 8 | 2.862 | 9.62 | 8.95 | +0.68 | [−4.70, +8.81] |
| crystal | 30 | 2.337 | 5.53 | 5.97 | −0.44 | [−1.53, +0.85] |
| AFDB | 30 | 2.734 | 8.67 | 8.22 | +0.44 | [−1.44, +2.69] |

Crystal and AFDB define the line, so their ~0 excess is a check on the fit,
not a result.

Three things follow, and they point the same way as the unadjusted numbers —
which is not what a confound usually does to a favoured hypothesis:

1. **The deficit is not a compactness artifact.** B0 sits 3.22 patch residues
   below the natural trend *at its own Rg*, nearly the full raw gap. This is
   the strongest robustness check the project's central claim has had.
2. **Latent noise recovers patches without decompacting.** The high-noise arm
   reaches the natural trend while sitting at Rg 2.11 — more compact than any
   natural protein in the reference set. That is the clean form of the claim.
3. **Backbone noise does the opposite.** The bb1.0 arms are the least compact
   of all; the biggest raw patch count in the benchmark buys nothing once Rg
   is accounted for, and bb1.0 with little latent noise is the *worst* arm in
   the table (−4.67) despite being the most expanded. Backbone noise inflates
   the metric through geometry, not composition.

So the backbone-vs-latent distinction survives the control that kills the raw
comparison. **Anyone reporting the bb1.0 patch numbers must report Rg beside
them**, or the claim will not survive review.

### 3.10 The 15 ms closed-form CA correction, against FASPR

Agent 4's projection operator, benchmarked as a refinement method on the same
30 high-noise proteins. The question asked was whether at 15 ms it matches
FASPR's 43 ms on clashes and covalent geometry while avoiding FASPR's −4.7%
H-bond cost. **It matches on clashes, loses on covalent geometry, and is far
worse on H-bonds.**

| refiner | ms | clashes/res | d clash | d H-bond | d salt bridge | worst sc angle | d largest patch | V6 |
|---|---|---|---|---|---|---|---|---|
| (unrefined) | 0 | 0.0328 | — | — | — | 10.91° | — | PASS |
| **project** | **13** | **0.0044** | **−87%** | **−21.6%** | −6.7% | 10.91° | +0.000 | PASS |
| project_polar | 14 | 0.0120 | −63% | −11.3% | −3.2% | 10.91° | −0.167 | PASS |
| project_faspr | 66 | 0.0120 | −63% | −15.2% | −29.4% | 4.23° | +0.100 | PASS |
| **faspr** | 60 | 0.0083 | −75% | **−4.7%** | −19.6% | **4.23°** | −0.100 | PASS |
| rosetta | 353 | 0.0185 | −44% | −16.6% | −10.7% | 4.41° | +0.167 | PASS |
| greedy | 166 | 0.0057 | −83% | −38.1% | −39.6% | 10.91° | +0.000 | PASS |

* **Clashes: projection wins**, −87% against FASPR's −75%, at a fifth of the
  cost. Agent 4's 83–94% reproduces.
* **Covalent geometry: projection does nothing**, by construction. A rigid
  per-residue translation cannot change an internal bond angle, so the worst
  side-chain angle stays at exactly 10.91° where FASPR idealises it to 4.23°.
  This is the part of "match FASPR" that fails, and it is unfixable within the
  operator.
* **H-bonds: projection is 4.6x worse**, −21.6% against −4.7%.

**Why, and a correction to Agent 4's prediction.** Agent 4 wrote that the
operator "cannot cause" H-bond losses because it never changes a chi angle.
That conflates intra-residue geometry, which is preserved exactly, with
inter-residue contacts, which are precisely what the operator moves. The
operator pushes apart any residue pair whose all-atom clearance is below
tau = 3.4 A. A hydrogen bond is an N/O–N/O contact at 2.8–3.2 A — *below* that
threshold. Measured on the 30 high-noise proteins: of 1,635 hydrogen-bonded
residue pairs, **92.7% are targeted by the steric push** and **15.1% are
broken outright**, with their polar–polar distance growing +0.161 A on average.
**The operator treats almost every hydrogen bond as a steric clash.**

Two fixes were tested and neither dominates:

* `project_polar` exempts polar–polar pairs from the clearance test. H-bond
  cost falls to −11.3%, but the clash reduction falls to −63%, because genuine
  polar clashes are exempted along with the real bonds.
* `project_faspr` composes the two, which was my hypothesis and **it failed**:
  −15.2% H-bonds (worse than FASPR alone) and −63% clashes (worse than
  projection alone), because FASPR repacks into a structure whose hydrogen-bond
  partners have already been pulled apart, and its own rotamer choices then add
  their own cost. The two operators partially undo each other.

### The crystal control says the operator is not a general-purpose refiner

The same control that made the FASPR numbers readable fires hard here. Applying
the projection to each population, paired:

| population | clashes before | after | relative | d H-bond |
|---|---|---|---|---|
| low (B0) | 0.0294 | 0.0031 | **−89%** | −18.3% |
| high | 0.0328 | 0.0044 | **−87%** | −21.6% |
| AFDB | 0.0012 | 0.0000 | −100% | −13.3% |
| **crystal** | 0.0050 | **0.0242** | **+382%** | −14.9% |

**On real deposited crystals the operator makes clashes nearly five times
worse.** The mechanism is the same one that costs the H-bonds: it enforces
3.4 A of residue–residue clearance, and in a tightly packed experimental
structure there is nowhere for a displaced residue to go, so pushing it off one
neighbour pushes it into another. AFDB models are unaffected because they are
idealised and have essentially no close contacts to begin with (0.0012/residue).

So the operator's large gain on LD1 output is partly a statement about LD1
output — that it has room to move. **It is safe only where close contacts are
errors, and it degrades structures whose close contacts are real.** That is a
real limit on the "15 ms replacement for a repacker" reading, and it is not
visible without the crystal control. For comparison, FASPR also mildly worsens
already-good structures (+36% on crystals, +213% on AFDB) but from a far lower
base and by a tenth of the magnitude.

**Practical reading.** If clashes are what you care about *on generated
structures*, the 13 ms operator beats the 60 ms rotamer packer outright. If polar interactions or side-chain
geometry matter, FASPR is still the method, and what the rotamer library buys
is precisely H-bond preservation and geometry idealisation. Raising tau's
polar exemption to a per-pair chemical criterion rather than a blanket one is
the obvious next refinement, and is not attempted here.

### 3.11 Filtered vs unfiltered: the deficit survives co-designability filtering

Agent 2's `results/a2_designability.parquet` landed, so the second assigned
task is answered rather than set up. La-Proteina's Appendix J.4 and Table 1
both measure **co-designable** samples while every number of ours was
**unfiltered**, and the concern was that our deficit might vanish under
filtering — because practitioners filter.

**It does not vanish. Neither does the recovery.**

Pre-registered subset: scTM >= 0.80 **and** scRMSD <= 2.0 A. Agent 2 ships both
`scRMSD` and `scRMSD_aligned` and they differ substantially (one row is 13.16
raw against 2.09 aligned, i.e. a superposition failure rather than a structural
difference); the aligned column is the one used, and the raw one is dropped
explicitly in `a5_filtered.py` so the choice is visible.

| | co-designability | mean largest patch | P(>=6) | SAP_max |
|---|---|---|---|---|
| low (B0), unfiltered | — | 1.533 | 0/30 | 0.187 |
| low (B0), co-designable | **26/30 = 86.7%** | 1.577 | **0/26** | 0.185 |
| high, unfiltered | — | 4.333 | 6/30 | 0.597 |
| high, co-designable | **14/29 = 48.3%** | 4.857 | 4/14 | 0.648 |

Recovery (high minus low, mean largest patch): **+2.800 [+1.967, +3.634]**
unfiltered, **+3.280 [+2.033, +4.538]** co-designable. The CIs overlap heavily,
so the honest statement is that **filtering leaves the effect unchanged**, not
that it strengthens it. The feared outcome — that the recovered patches live
disproportionately in the samples filtering discards — is not what the data
shows; if anything they live slightly more in the kept ones. SAP stays inside
the natural range under filtering too (0.648 against a ceiling of 1.433).

**One result needed no designability column at all**, and is worth stating
because it is a proof rather than a measurement: B0 is **0/30** on
P(largest >= 6). Every subset of a set with zero successes also has zero
successes, so the *deficit* cannot vanish under filtering for any threshold or
any subset size. Filtering removes samples; it cannot create patches.

**The real cost of the recovery is here, not in the patch or SAP numbers.**
Raising latent noise takes co-designability from **86.7% to 48.3%**. That is
the trade our practical claim has to be priced against, and it is a stronger
practical objection than anything in sections 3.8 or 3.9. It should be in the
abstract, not a caveat.

**Power.** A pre-registered null was run *before* looking at the filtered
numbers: random subsets of the unfiltered arm, which is what the filtered
numbers would look like if co-designability were unrelated to patches. At
m = 3 — La-Proteina's own 11% at eta = 0.9 — P(>=6) has a 95% range of
[0.000, 0.667] and the comparison proves nothing either way. At m = 8 it is
[0.000, 0.500], at m = 16 [0.062, 0.312], at m = 24 [0.125, 0.250]. Our
co-designable high-noise subset is n = 14 and the observed proportion sits
inside the m = 16 band, so **the proportions are uninformative and only the
threshold-free means should be read.** Our co-designability is far above
La-Proteina's at comparable noise, which is the only reason this test is
usable at all.

The a3 backbone-noise arms, crystals and AFDB are **not** refolded and are
excluded from this section; ESMFold is Agent 2's sole responsibility (16.26 GB
RSS) and was not run here. `a5_filtered.py` refuses the join rather than
silently dropping rows if the match rate within Agent 2's own sources falls
below 90%.

### 3.12 THE DECIDING EXPERIMENT: is B4's patch recovery real or the RSA artifact?

`scripts/a5_b4.py`, `results/a5_b4.parquet`. This is the experiment that was
to decide whether the project abandons its method, so the construction matters
as much as the result.

**The answer is both: MPNN's patch recovery is real, and its headline
advantage was the artifact. The abandonment rule does not fire — but B0 is no
longer a defensible baseline.**

#### How it was built, and why that construction is the point

MPNN assigns a new residue identity onto LD1's old side-chain coordinates, and
every SASA-derived metric is normalised by a per-type denominator indexed by
identity. So relabelling moves RSA with the geometry held fixed — the
circularity that got gate V4 dropped (amendment 14c). The fix is to make the
side chains physically consistent with the assigned identity: **FASPR repacking
of MPNN's sequence onto LD1's backbone**, validated at chi1 0.837.

Three design choices do the real work:

1. **The comparator is `b0+FASPR`, not `b0`.** Comparing MPNN-repacked to
   unrepacked B0 differs in *two* ways — identity and repacking — which is
   precisely the error that produced the spurious Rosetta result (protocol 9f).
   Against `b0+FASPR`, the backbone is the same, the side-chain placement
   algorithm is the same, and **only identity differs**.
2. **MPNN keeps LD1's backbone exactly**, so Rg and all backbone geometry are
   identical by construction (verified to PDB rounding, 1.2e-05). Unlike the
   backbone-noise arms — where Agent 6 found Rg explains **+165%** of the patch
   gain — the Rg adjustment cannot flatter this arm.
3. **An identity-free metric that cannot be fooled at all.** Even after
   repacking, SASA depends on the repack being right. So burial is *also*
   measured from a **virtual CB built from N/CA/C** by the standard
   trRosetta/AlphaFold construction, which reads no side-chain atom and
   therefore does not depend on residue identity in any way. Patches are then
   single-linkage clusters of hydrophobically-labelled positions among the
   backbone-defined exposed ones. Relabelling cannot move the burial; only the
   labels move.

**The construction validates itself.** On every identity-free metric,
`b0+FASPR` minus `b0` is **+0.0000, bootstrap CI [+0.0000, +0.0000]** —
bit-identical, because repacking cannot change an identity-free quantity. So
when the B4 arms *do* move it, the movement is identity and nothing else. The
burial cutoff (virtual-CB neighbours <= 17 within 10 A) was calibrated on **30
crystals only**, to match their RSA-exposed fraction of 0.518, before any
generated arm was looked at.

#### The size of the artifact, measured

| metric | B4 as published | B4 repacked | change |
|---|---|---|---|
| `surf_ratio` | 0.5831 | **0.3377** | **+72.6% overstated** |
| `largest_patch` | 4.500 | 4.567 | −1.5% (unchanged) |
| mean RSA | 0.3029 | 0.2729 | +11.0% |

The mechanism shown directly: mean RSA was inflated **+0.0330** relative to B0
in the published numbers and **−0.0035** once the side chains match the
identity. **The inflation disappears.**

But it did not hit the two headline metrics equally, and that is what decides
the question. `surf_ratio` uses an RSA > 0.5 exposure cut and is highly
sensitive to an RSA shift — it was badly inflated. `largest_patch` uses
RSA >= 0.25 plus CB-CB linkage and is dominated by geometry — it barely moved.
**So MPNN's patch-count recovery was real all along; its `surf_ratio`
advantage was not.**

#### The identity effect, paired on the same 30 backbones

`b4+FASPR` vs `b0+FASPR` — only identity differs. Corrected alpha 0.0167.

| metric | delta | corrected CI | |
|---|---|---|---|
| `surf_ratio` | +0.1749 | [+0.0647, +0.2942] | significant |
| largest patch | +3.000 | [+1.500, +4.756] | significant |
| **`surf_ratio` IDENTITY-FREE** | **+0.1491** | **[+0.0861, +0.2250]** | **significant** |
| **largest patch IDENTITY-FREE** | **+2.867** | **[+1.467, +4.667]** | **significant** |
| SAP_max | +0.1326 | [+0.0319, +0.2224] | significant |
| **H-bonds** | **−0.0984** | **[−0.1424, −0.0583]** | **significant (−23.5%)** |
| salt bridges | −0.0073 | [−0.0526, +0.0306] | — |
| clash30 | −0.0479 | [−0.0801, −0.0173] | significant (better) |
| buried unsat | −0.0271 | [−0.0506, −0.0045] | significant (better) |

**MPNN genuinely recovers exposed hydrophobic patches.** It survives the
artifact-immune metric with a large, significant effect. It also *improves*
near-contacts and buried unsatisfied polars. Its one real cost is hydrogen
bonding: **−23.5%**, which the noise knob does not pay (−0.0232, not
significant).

#### The decision: fraction of the deficit closed

Against the pooled natural mean, through this script's own code path.

| metric | B0+FASPR | **B4 MPNN** | **B1 noise** | natural (crystal / AFDB) |
|---|---|---|---|---|
| largest patch, **identity-free** | 3.97 | 6.83 → **29.6%** | 7.67 → **38.2%** | 13.65 (11.10 / 16.20) |
| `surf_ratio`, **identity-free** | 0.379 | 0.528 → **40.1%** | 0.652 → **73.6%** | 0.750 (0.695 / 0.805) |
| largest patch, SASA | 1.57 | 4.57 → **54.2%** | 4.33 → **50.0%** | 7.10 (5.53 / 8.67) |
| `surf_ratio`, SASA | 0.163 | 0.338 → **38.2%** | 0.487 → **70.9%** | 0.620 (0.595 / 0.646) |

And the designability axis (Agent 2's numbers): B0 scTM 0.933 / 86.7%
co-designable; **B4 0.964 / 96.7%**; B1 noise 0.791 / 60.0%.

#### Verdict

**1. The abandonment rule does not fire.** On the two metrics that relabelling
cannot fake, the noise knob recovers **1.8x more** than MPNN (`surf_ratio_free`
+0.273 vs +0.149) and closes **73.6% of the gap against MPNN's 40.1%**. MPNN
does not dominate the noise knob on diversity. It is a genuine two-point
frontier, not domination.

**2. But B0 is Pareto-dominated by B4 and must stop being the baseline.**
MPNN moves *both* axes in the good direction relative to raw LD1: more patches
*and* better designability (0.964 vs 0.933, 96.7% vs 86.7% co-designable) —
MPNN folds La-Proteina's backbones better than La-Proteina's own sequences do.
Any claim our method makes must be measured against **B0+MPNN**, not raw B0,
and the headroom our method has to beat is the **40%** MPNN already closes, not
0%. That shrinks the target substantially and it should be stated without
hedging.

**3. The residual deficit is placement, not composition.** Both methods fix
the hydrophobic *count* (to +2.5% and +4.4% of natural, from B0's −14.8%), and
neither fixes *where* the hydrophobics sit: composition-normalised, MPNN is
29.6% below natural and the noise knob 13.1%. A method that only rebalances
composition cannot close a placement gap — which is what MPNN is, and why the
best available sequence model closes less of it than a noise knob does.

**4. Neither method gets close to natural.** The best figure anywhere in this
table is 73.6% of the `surf_ratio` gap and only **38.2%** of the identity-free
patch gap. Both arms leave most of the deficit in place. This is the most
sobering number in my results and it applies to the project's own method too.

**5. The experiment nobody has run is MPNN on high-noise backbones.** The two
mechanisms are not obviously redundant — the noise knob changes the backbone
and the latent, MPNN changes identity on a fixed backbone — and they close
different fractions of different metrics. If they compose, that arm beats
both. If they do not, that is the ceiling. **This is now the highest-value
remaining experiment in the benchmark and it is not mine to run**: it needs
ProteinMPNN plus ESMFold, both Agent 2's.

#### Composition is solved; placement is the whole residual deficit

`surf_ratio_free` is `hyd[exposed].mean() / hyd.mean()`, so it is normalised by
the hydrophobic fraction **by construction**: it measures *where* hydrophobic
labels sit relative to backbone-defined burial, independent of *how many* there
are. Reporting the raw fraction beside it separates the two cleanly, and the
split is the most actionable result in this section.

| | hydrophobic fraction (how many) | `surf_ratio_free` (where) |
|---|---|---|
| B0+FASPR | 0.3708 (**−14.8%**) | 0.379 (**−49.5%**) |
| **B4 MPNN** | 0.4461 (**+2.5%**) | 0.528 (**−29.6%**) |
| **B1 noise** | 0.4547 (**+4.4%**) | 0.652 (**−13.1%**) |
| natural mean | 0.4353 | 0.750 |

**Composition is a solved problem for both methods.** B0 writes 14.8% too few
hydrophobic residues; MPNN and the noise knob both close that gap and slightly
overshoot it (+2.5%, +4.4%), landing between crystal and AFDB.

**Placement is not solved by either.** Composition-normalised, MPNN is still
29.6% below natural and the noise knob 13.1%, against B0's 49.5%. So the
residual deficit is **not that LD1 writes too few hydrophobics — it is where
they sit relative to burial.**

Two consequences:

* **A method that only rebalances composition cannot close it.** That is
  precisely what MPNN is, and it explains why the best sequence model
  available closes *less* of the placement gap than a noise knob does: MPNN
  relabels a fixed backbone, while the noise knob moves the backbone and the
  latent together.
* **It sharpens the protocol's "~43% identity / ~57% backbone" split.** Once
  composition is matched, what remains is placement — and placement is
  improved more by perturbing the generative process than by optimising the
  sequence on a frozen backbone. That is the most direct mechanistic support
  the project's own direction has received from an established-methods
  comparison.

#### Which metrics depend on what

* **Identity-free, immune to the bug in question:** virtual-CB neighbour
  counts and everything derived from them (`*_free`), Rg, CA-CA, C-N. Verified
  invariant under repacking to exactly zero.
* **Depends on the repacking being correct:** `surf_ratio`, `largest_patch`,
  `n_patches_ge3`, `exposed_hyd_sasa`, mean RSA, SAP, H-bonds, salt bridges,
  buried unsatisfied polars, clashes. These are trustworthy *here* because
  FASPR was validated independently (chi1 0.837, chi1+2 0.631) and because the
  SASA-based and identity-free metrics agree on direction and significance for
  every arm — but they are the ones that were wrong before, and they are the
  ones to re-derive if FASPR is ever doubted.
* **All arms PASS V1', V2' (SG-SG excluded), V3 and V6** with the 2.0 A break
  cut; `clash30` is reported beside V2' throughout. B4 has the *lowest* clash
  and clash30 of any generated arm.

### 3.13 THE COMBINATION ARM: the objectives compose; the tension hypothesis is refuted

MPNN redesign on **high-noise** parent backbones, FASPR-packed so side chains
match the assigned identity. The hypothesis under test (amendment 18b) was that
a sequence-recovery objective has no reason to favour surface hydrophobics, so
MPNN should **destroy** the exposed placements that made high-noise backbones
interesting — and MPNN's identity to LD1 is only **0.384** here against 0.566
on default backbones, so it disagrees most precisely where the diversity lives.

**The hypothesis is refuted. The two objectives compose, and the combination is
the best generated arm in this study by a wide margin — on the artifact-immune
metric.**

#### Deficit closure (identity-free; previous best anywhere was 38.2%)

| arm | largest patch FREE | % of gap closed | % of crystal |
|---|---|---|---|
| B0+FASPR | 3.97 | — | 35.8% |
| B4 MPNN (default parent) | 6.83 | +29.6% | 61.6% |
| B1 noise+FASPR | 7.67 | +38.2% | 69.1% |
| **COMBINATION** | **10.37** | **+66.1%** | **93.4%** |
| COMBINATION #2 | 8.93 | +51.3% | 80.5% |
| crystal / AFDB | 11.10 / 16.20 | — | — |

`surf_ratio_free`: **0.658, +75.0% of the gap, 94.6% of crystal** (B1 0.652,
B4 0.528). SASA-based largest patch **6.50, +89.2% of the gap and 117.5% of
crystal** — above crystal, below AFDB.

#### The frozen criteria I own

| arm | U4 (free patch >= 6) | U5 (SAP in range) | **U4 and U5** |
|---|---|---|---|
| B0+FASPR | 7/30 | 13/30 | 4/30 |
| B4 MPNN | 16/30 | 25/30 | 15/30 |
| B1 noise+FASPR | 20/30 | 30/30 | 20/30 |
| **COMBINATION** | **22/30** | 29/30 | **21/30** |
| crystal | 19/30 | 28/30 | 17/30 |
| AFDB | 29/30 | 28/30 | 27/30 |

The combination passes U4 on **22/30**, above the 30 deposited crystals' 19/30,
and U4+U5 jointly on **21/30** against crystal's 17/30. Identity-free k-sweep,
k=3..10: 30, 30, 24, 22, 21, 20, 19, 15 — it separates from every other arm at
*every* k, not at one.

#### And the physics is better, not worse

Paired against its own FASPR-packed parent (`high/faspr`), so only the sequence
changes. Corrected alpha 0.0167.

| metric | delta | corrected CI | |
|---|---|---|---|
| largest patch (SASA) | +2.267 | [+0.167, +4.667] | significant |
| largest patch FREE | +2.700 | [−0.067, +5.933] | large, n.s. |
| `surf_ratio` FREE | +0.006 | [−0.045, +0.054] | already at parent level |
| **salt bridges** | **+0.0380** | **[+0.0172, +0.0573]** | **significant IMPROVEMENT** |
| **H-bonds** | **−0.0352** | **[−0.0727, +0.0012]** | **not significant** |
| SAP_max | −0.1247 | [−0.280, +0.027] | n.s., direction is *down* |
| clash30 | −0.0422 | [−0.0857, +0.0097] | n.s., direction is down |
| buried unsat | −0.0247 | [−0.0527, +0.0056] | n.s., direction is down |
| clashes | +0.0003 | [−0.0065, +0.0112] | unchanged |

Absolute values beside the references:

| arm | H-bond | salt br | buried unsat | clash30 | SAP_max |
|---|---|---|---|---|---|
| B4 MPNN (default) | 0.3203 | 0.1187 | 0.1856 | 0.753 | 0.301 |
| B1 noise+FASPR | 0.3573 | 0.0693 | 0.1692 | 0.799 | 0.590 |
| **COMBINATION** | **0.3221** | **0.1073** | **0.1445** | **0.757** | **0.465** |
| crystal | 0.4159 | 0.0723 | 0.1971 | 0.611 | 0.667 |
| AFDB | 0.3580 | 0.0841 | 0.1688 | 0.572 | 0.928 |

Three things worth naming:

* **It does not pay MPNN's H-bond cost.** MPNN on *default* parents costs
  −0.0984 [−0.1424, −0.0583], significant. On high-noise parents the cost is
  −0.0352 and does not clear the corrected alpha, landing at 0.3221 against
  AFDB's 0.3580. Whatever MPNN destroys on a well-packed backbone, it does not
  destroy here.
* **SAP goes DOWN while patches go UP.** 0.465 against the parent's 0.590, with
  nearly 40% more identity-free patch. More exposed hydrophobic clustering at
  *lower* aggregation propensity, comfortably inside the natural range. That is
  the single strongest refutation of the Ovo position anywhere in my results.
* **Buried unsatisfied polars 0.1445 — better than crystal's 0.1971.**

#### What this does not show, and it is the important caveat

**I have no designability for this arm.** U1 (scTM) and U2 (pLDDT) are
unmeasured, so **the combination cannot yet be called a usable design** — my
numbers establish U3-adjacent physical quality, U4 and U5 only. The high-noise
parents are the *worst* arm on designability (scTM 0.791, 53% pLDDT >= 70), and
MPNN redesign lifted default parents from 0.933 to 0.964. If it lifts these the
same way, the combination answers the whole question; if high-noise backbones
are simply not designable whatever sequence is placed on them, the arm is a
chemistry result with no yield behind it.

**This is the single highest-value refold in the queue and it is not mine to
run.** The sequences are already in `results/a2_mpnn_seqs.parquet`
(`arm == "mpnn_highnoise"`, 120 of them, `mpnn_i` 0-3). Scoring `mpnn_i` 0 and
1 at n=30 across seeds 0/1/2 would settle it.

Two further caveats. MPNN relabels **62%** of residues here (identity 0.384),
so this is a heavy redesign and the "La-Proteina plus a knob" framing does not
survive it — the honest description is *LD1 backbones at high latent noise,
resequenced*. And `surf_ratio_free` is already at parent level (+0.006): the
combination's gain is concentrated in **patch size and contiguity**, not in the
overall exposed-hydrophobic enrichment, which the noise knob had already
delivered.

### 3.14 THE NULL THAT QUALIFIES EVERYTHING ABOVE: a random sequence beats MPNN on my own headline metric

`scripts/a5_null.py`, `results/a5_null.parquet`. Asked whether ProteinMPNN is
actually required or whether any composition-matched sequence plus FASPR
reaches `patch_free` ~10, I permuted MPNN's own sequences on the same
high-noise parents — exactly MPNN's composition, none of MPNN's placement —
and packed them identically. **This is reported against my own result and it
is the most important thing I found tonight.**

| sequence on the same high-noise parents | hyd frac | patch_FREE | surf_r_FREE | patch SASA | SAP_max | H-bond |
|---|---|---|---|---|---|---|
| **MPNN (the combination arm)** | 0.4964 | **10.37** | **0.658** | 6.50 | 0.465 | 0.3221 |
| LD1 parent | 0.4547 | 7.67 | 0.652 | 4.23 | 0.590 | 0.3573 |
| **MPNN composition, SHUFFLED** | 0.4964 | **16.42** | **1.001** | **15.47** | 1.159 | 0.4227 |
| LD1 composition, shuffled | 0.4547 | 13.28 | 1.002 | 9.98 | 1.085 | 0.4789 |
| natural composition, random | 0.4327 | 11.57 | 1.001 | 9.05 | 1.022 | 0.4803 |
| crystal | 0.4225 | 11.10 | 0.695 | 5.53 | 0.667 | 0.4159 |
| AFDB | 0.4482 | 16.20 | 0.805 | 8.67 | 0.928 | 0.3580 |

MPNN minus shuffled, bootstrapped: largest patch FREE **−6.05 [−9.00, −2.93]**,
largest patch SASA **−8.97 [−12.58, −5.55]**, both significant. **A random
permutation beats MPNN, beats the noise knob, and beats deposited crystals on
the metric I nominated as U4.**

#### Why, and it is not a clustering artifact

The largest-patch-to-exposed-hydrophobic ratio is near-constant across every
arm — 0.42 for the combination, 0.39 for crystals, 0.45 for shuffled — so
single-linkage is not percolating. What differs is the **number of exposed
hydrophobics**: 36.4 for shuffled against 24.5 for MPNN and 28.3 for crystals.

The mechanism is simple once stated. A permutation places hydrophobics
**without regard to burial**, so roughly the composition fraction of *exposed*
positions come out hydrophobic. MPNN and real proteins do the opposite: they
put hydrophobics in the core. That is exactly what `surf_ratio_free` measures,
and the null pins its no-information point:

* **random placement drives `surf_ratio_free` to 1.001**
* **natural proteins sit at 0.750**

Real proteins *deliberately deplete* hydrophobics at exposed positions.
**So `surf_ratio_free` is not "higher is better" — it must be read as distance
from natural, and anything above ~0.75 is overshooting, not improving.** The
same applies to the patch count, whose unconstrained maximum is a random
sequence.

#### This is a real problem with U4 and U5, and it needs saying plainly

Pass rates on the two criteria I own:

| arm | U4 (patch_free >= 6) | U5 (SAP in range) | U4 and U5 |
|---|---|---|---|
| B0+FASPR | 23.3% | 43.3% | 13.3% |
| B4 MPNN | 53.3% | 83.3% | 50.0% |
| B1 noise+FASPR | 66.7% | 100% | 66.7% |
| **combination** | **73.3%** | 96.7% | **70.0%** |
| *crystal* | *63.3%* | *93.3%* | *56.7%* |
| *AFDB* | *96.7%* | *93.3%* | *90.0%* |
| **MPNN comp, shuffled** | **98.3%** | 83.3% | **81.7%** |
| **natural comp, random** | **93.3%** | 100% | **93.3%** |

**Random sequences pass U4 and U5 jointly more often than any real arm and far
more often than deposited crystals.** U4 and U5 are therefore **not quality
criteria on their own.** A SAP of 1.159 also sits inside the natural range, so
U5 does not catch it either.

**What saves the frozen criterion is U1 and U2.** A shuffled sequence folds to
nothing — it would fail scTM >= 0.8 and pLDDT >= 70 catastrophically — so the
joint criterion U1 and U2 and U4 and U5 remains sound, and the combination
arm's 20/30 stands. But the logic must be stated correctly: **U4 and U5 are
conditional metrics that mean something only given that the protein folds.**
They are a chemistry filter applied to foldable designs, not a quality score.
Anyone reading U4 alone, or ranking arms by patch count, will rank a random
sequence first. I nominated these metrics and this is the caveat they need.

#### So is ProteinMPNN required? Yes — but not for the reason I claimed

The question was whether the gain is "FASPR plus composition" rather than
ProteinMPNN. On the raw patch metrics the nulls do not merely match MPNN, they
**exceed** it — so **the patch numbers are not evidence of anything specific to
ProteinMPNN.** What MPNN uniquely delivers is two things the nulls cannot:

1. **Natural-like placement.** On `surf_ratio_free` read as distance from
   natural, MPNN is the **best of everything measured**: |0.658 − 0.750| =
   **0.093**, against the LD1 parent's 0.098 and **0.251 for all three nulls**.
   The nulls are not close. MPNN places hydrophobics in a natural-like
   burial pattern; permutation by definition does not.
2. **Foldability**, which the nulls forfeit entirely, and which is what makes
   the chemistry worth having at all.

And MPNN's SAP of 0.465 against shuffled's 1.159 — a −0.694 [−0.799, −0.589]
difference — says the same thing from the aggregation side: the nulls buy their
patches by coating the surface in hydrophobics, which is precisely the
developability disaster Ovo warns about. **The combination arm's SAP result is
strengthened by this null, not weakened: it shows the low SAP is a real
achievement rather than an accident of having few patches.**

#### Correcting my own framing

My 3.13 headline said the combination "closes 66.1% of the patch gap". That
remains arithmetically true and the arm remains below natural on every patch
metric, so it is approaching natural from the correct side. But the phrase
"closes the gap" implies the gap is the thing to close and that more is better,
and **the null shows the metric's maximum is a random sequence.** The defensible
claim is narrower and should replace it:

> The combination arm reaches **natural-like** exposed-hydrophobic chemistry —
> 93.4% of the crystal patch value and the closest of any arm to the natural
> `surf_ratio_free` — **while remaining foldable and while keeping SAP in the
> lower half of the natural range.** No null achieves the second or third of
> those, and nothing in the study overshoots natural.

### 3.15 The eta_z dose-response, and why eta_z = 1.5 + MPNN is the arm to run next

`results/a5_eta.parquet`. Chemistry of Agent 3's final eta_z arms, FASPR-packed
through the identical code path, n = 30 over seeds 0/1/2.

| arm | patch_FREE | surf_r_FREE | **dist. from natural** | SAP_max | H-bond | Rg | U4 | U5 |
|---|---|---|---|---|---|---|---|---|
| B0, eta_z 0.1 | 3.97 | 0.379 | 0.371 | 0.168 | 0.4188 | 2.122 | 23.3% | 43.3% |
| eta_z 0.5 | 5.90 | 0.542 | 0.208 | 0.402 | 0.3784 | 2.110 | 50.0% | 93.3% |
| **B1, eta_z 1.0** | 7.67 | 0.652 | 0.098 | 0.590 | 0.3573 | 2.111 | 66.7% | 100% |
| **eta_z 1.5** | **9.47** | **0.694** | **0.056** | 0.754 | **0.3260** | 2.090 | **86.7%** | 96.7% |
| combination (eta_z 1.0 + MPNN) | 10.37 | 0.658 | 0.093 | 0.465 | 0.3221 | 2.111 | 73.3% | 96.7% |
| crystal | 11.10 | 0.695 | — | 0.667 | 0.4159 | 2.337 | 63.3% | 93.3% |
| AFDB | 16.20 | 0.805 | — | 0.928 | 0.3580 | 2.734 | 96.7% | 93.3% |

Three things fall out.

**1. The chemistry dose-response in eta_z is monotone and clean**, and **Rg is
flat across it** (2.122 -> 2.110 -> 2.111 -> 2.090). So unlike backbone noise —
which Agent 6 found explains +165% of its own patch gain through expansion —
**latent noise buys surface chemistry without decompacting at all.** This is
the cleanest confirmation available that eta_z is the real axis.

**2. eta_z = 1.5 has the best chemistry of any arm in the study**, read the way
section 3.14 requires. Its `surf_ratio_free` of 0.694 is within 0.001 of
crystal's 0.695 and is the closest to the natural mean of anything measured
(distance 0.056, against the combination's 0.093 and B1's 0.098). Its
identity-free patch, 9.47, is 85% of crystal.

**3. But the H-bond bill is monotone too, and it is the cost that matters.**
0.4188 -> 0.3784 -> 0.3573 -> **0.3260**, a 22% erosion from B0, taking eta_z
1.5 below AFDB's 0.3580 and well below crystal's 0.4159. Per amendment 17a this
is exactly the quantity that separates real structure from the `proj_at_late`
artifact, and it is declining with every increment of the knob. SAP also
reaches 0.754 at eta_z 1.5 — still inside the natural range, but now *above*
crystal's 0.667 and heading toward AFDB.

#### The recommendation

**MPNN on eta_z = 1.5 parents is the highest-value arm not yet run.** The logic
is the coordinator's and the chemistry supports it: eta_z 1.5 parents fold
badly on their own (scTM 0.597, U1 33%, U2 20%), but MPNN lifted eta_z 1.0
parents from 0.778 to 0.965 and those were also poor. If it does the same here,
the arm would pair the best chemistry in the study with B4-level designability.

**One prediction, registered before it is run, and it is a caution.** MPNN did
**not** restore H-bonds on eta_z 1.0 parents — the combination sits at 0.3221
against its parent's 0.3573, slightly *lower*. So eta_z 1.5 + MPNN should be
expected to land near **0.30 H-bonds per residue**, roughly 28% below crystal.
If it does, that arm wins on patches and loses on polar chemistry, and the
honest report will be a frontier rather than a winner. **The H-bond number
should be read before the patch number when that arm lands.**

### 3.16 eta_z = 1.5 + MPNN: it washes out. The simpler arm wins. (PROVISIONAL, n=10, seed 0, not quotable per amendment 22c)

`results/a5_eta15_mpnn.parquet`. The coordinator asked whether eta_z = 1.5's
extra parent diversity survives redesign, flagging a specific reason it might
not: MPNN's disagreement with LD1 rises with parent noise (43.7% at eta_z 0.1,
61.3% at 1.0, **65.7% at 1.5**), so there is more room to erase what the noise
created. **That is what happens.** n-matched to seed 0, ten parents each.

| arm | patch_FREE | surf_r_FREE | SAP_max | H-bond | salt br. | unsat/buried |
|---|---|---|---|---|---|---|
| eta_z 1.5 parent + FASPR | 7.40 | **0.683** | 0.597 | 0.343 | 0.050 | 0.174 |
| eta_z 1.5 + MPNN i0 | 7.10 | 0.595 | 0.400 | 0.304 | 0.103 | 0.135 |
| eta_z 1.5 + MPNN i1 | 8.10 | 0.640 | 0.460 | 0.297 | 0.089 | 0.145 |
| eta_z 1.0 parent + FASPR | 7.00 | 0.646 | 0.455 | 0.375 | 0.066 | 0.170 |
| **eta_z 1.0 + MPNN i0** | **8.80** | **0.672** | 0.502 | 0.325 | 0.100 | 0.131 |
| **eta_z 1.0 + MPNN i1** | **10.40** | **0.685** | 0.552 | 0.309 | 0.083 | 0.144 |
| crystal | 11.10 | 0.695 | 0.667 | 0.416 | 0.072 | 0.197 |

eta_z 1.5 + MPNN is **lower** than eta_z 1.0 + MPNN at both sequence draws —
7.10 vs 8.80 and 8.10 vs 10.40 on identity-free patch. The cross-arm
difference is −1.70 [−5.00, +2.10], not significant at n = 10, so that
comparison alone would not settle it.

#### The statistic that does settle it: what MPNN ADDS, paired on one backbone

Because parent and redesign share a backbone, the parent -> MPNN delta is
**paired**, which is far stronger at this n than the unpaired cross-arm
contrast. **MPNN's contribution flips sign with parent noise.**

| metric | eta_z 1.0 parent -> MPNN | eta_z 1.5 parent -> MPNN |
|---|---|---|
| `surf_ratio_free` | **+0.026**, **+0.038** | **−0.088 [−0.155, −0.013] SIG**, −0.043 |
| `sap_max` | +0.047, +0.097 | **−0.196 [−0.333, −0.043] SIG**, **−0.136 [−0.258, −0.011] SIG** |
| `largest_patch_free` | +1.80, +3.40 | −0.30, +0.70 |
| `hb_per_res` | −0.050 SIG, −0.066 SIG | −0.039 SIG, −0.046 |

**At eta_z = 1.0, MPNN adds surface-hydrophobic chemistry to the backbone it is
given. At eta_z = 1.5, it removes it** — significantly, on two metrics, at both
sequence draws for SAP. Every sign is consistent across i0 and i1. The
mechanism is the one the coordinator identified: at 65.7% relabelling there is
little of LD1's own placement left to preserve.

The cruelest version of the result is in the distance-from-natural reading of
section 3.14. The **eta_z 1.5 parent has the best `surf_ratio_free` of anything
in this study** — 0.683, a distance of **0.067** from the natural 0.750, better
than the combination arm's 0.093. MPNN then moves it to 0.595, a distance of
**0.156, the worst of the four**. It takes the best chemistry available and
makes it worse, while at eta_z 1.0 it takes worse chemistry and improves it.

#### Verdict

**Do not redirect generation to eta_z = 1.5. `mpnn_highnoise` at eta_z = 1.0
remains the headline arm.** The knob's ceiling was indeed a designability cost
a redesigner absorbs (amendment 22) — but absorbing it costs the chemistry that
justified raising the knob, so the two gains do not stack. Provisional at
n = 10 on one seed; the paired sign-flip is consistent enough that I would not
expect scale to reverse it, but it should be confirmed before it is quoted.

U4 and U5 jointly: eta_z 1.5 + MPNN **4/10** (i0) and **7/10** (i1), against
eta_z 1.0 + MPNN's 7/10 on the same seed. Notably the **eta_z 1.5 parent scores
8/10, the best of all** — it simply does not fold (scTM 0.597, U1 33%, U2 20%),
which is section 3.14's point restated: U4 and U5 are only meaningful given
folding.

**A registered prediction that held.** In section 3.15, before this ran, I
predicted from the eta_z 1.0 behaviour that MPNN would not restore H-bonds and
that eta_z 1.5 + MPNN would land near **0.30 per residue**. It came in at
**0.304 and 0.297**. H-bonds fall at both noise levels, significantly in three
of four contrasts, so **MPNN never repairs the polar bill** — it is a cost of
the redesign step itself, not of the noise.

### 3.17 Agent 4's projection arms, with H-bonds as the required companion (amendment 17a), and one arm that deserves attention

`results/a5_a4chem.parquet`. All seven arms in `a4_samples.npz`, FASPR-packed
through the identical path, both metric families plus the polar bill.

**Comparators are per protocol 9f: the same pipeline with refinement OFF, which
for these is `hinoise`, not B0.** Against B0 every arm looks like a winner; it
is the wrong comparison and the one I was corrected for making.

| arm | d patch_free vs hinoise | d H-bond vs hinoise |
|---|---|---|
| grad_rep | +0.71 [−1.29, +2.42] ns | −0.0075 ns |
| proj_ca | +0.58 [−1.58, +2.38] ns | −0.0065 ns |
| ph_proj_c | +0.79 [−1.08, +2.92] ns | −0.0228 ns |
| **ph_proj** | **+3.33 [+0.54, +6.54] SIG** | −0.0397 ns |
| proj_at_late | +33.83 [+27.92, +39.67] SIG | **−0.1501 SIG** |
| proj_at | +6.96 [+3.96, +9.92] SIG | **−0.3063 SIG** |

**Of the six projection variants, exactly one adds patch without a significant
polar bill: `ph_proj`.** Three add nothing at all once the comparator is right.
Two add a great deal and are artifacts.

#### My null supplies the decisive diagnostic for the artifacts

Section 3.14 established that `surf_ratio_free` goes to **1.001 under random
placement** — the no-information point, meaning no burial discrimination
whatever. Applied here:

| | `surf_ratio_free` |
|---|---|
| random-placement null | 1.001 |
| **proj_at** | **1.000** |
| proj_at_late | 0.950 |
| crystal | 0.695 |
| **ph_proj** | **0.690** |

**`proj_at` is at 1.000 — statistically indistinguishable from a randomly
permuted sequence.** Its "patches" are not patches; they are the trivial
consequence of a structure with no core to bury anything in. `proj_at_late`'s
`patch_free` of **40.4** — 3.6x crystal's 11.1 — says the same thing more
loudly. A metric reading 3.6x natural is diagnosing nonsense, not quality.

#### The gates do catch them, and it is U5 and the polar terms that do it

| arm | SAP_max | U5 | unsat/buried | cn_bad | Rg |
|---|---|---|---|---|---|
| hinoise | 0.636 | 95.8% | 0.208 | 0.001 | 2.109 |
| **ph_proj** | 0.663 | 95.8% | 0.215 | 0.001 | 2.138 |
| proj_at_late | 1.297 | 75.0% | 0.255 | **0.045** | 2.345 |
| proj_at | **1.570** | **37.5%** | **0.889** | **0.087** | 2.895 |
| *crystal* | *0.667* | *93.3%* | *0.197* | *0.000* | *2.337* |

`proj_at` fails U5 at 37.5% — its SAP of 1.570 is **outside the natural range
[0.143, 1.433]** — carries 4.5x crystal's buried unsatisfied polars, and breaks
8.7% of its backbone bonds under V6 with the 2.0 A cut. So the concern that
`proj_at_late` "passes every current gate" is no longer true once U5, V6's
`cn_bad` and buried-unsat are all applied: it fails or degrades on three of
them. **The thing that would have missed it is the patch count alone**, which is
exactly section 3.14's warning.

#### `ph_proj` deserves the coordinator's attention

Set aside the artifacts and one arm stands out as the most natural-like
chemistry in the entire study:

| | `surf_r_free` | SAP_max | patch_free | unsat/bur | cn_bad | Rg |
|---|---|---|---|---|---|---|
| **ph_proj** | **0.690** | **0.663** | 9.88 | 0.215 | 0.001 | 2.138 |
| *crystal* | *0.695* | *0.667* | *11.10* | *0.197* | *0.000* | *2.337* |
| combination (eta_z 1.0 + MPNN) | 0.658 | 0.465 | 10.37 | 0.131 | — | 2.111 |

`ph_proj` matches crystal's `surf_ratio_free` to **0.005** and crystal's SAP to
**0.004**. Its H-bond cost is **not significant** under the correct comparator.
And decisively for the framing: **it does not resequence anything**, so it
carries none of the combination arm's "62% of residues relabelled / LD1
backbones resequenced" caveat. It is LD1's own sequence on a refined LD1
backbone.

**What it lacks is designability, which I cannot measure.** Its Rg of 2.138 and
clean `cn_bad` suggest it is not unfolded, unlike the `proj_at` family. If it
refolds at all respectably it is a materially more interesting result than the
combination arm, because it needs no external design network. **Recommend Agent
2 refold `ph_proj` (n = 24, three seeds) ahead of any further eta_z 1.5 work.**
If it folds, the project has a result that is LD1's own.

One caution on n: these arms are 8 per seed, 24 at most, against 30 for the
main arms, so every CI here is wide. `ph_proj`'s patch gain barely clears zero
at +0.54.

### 3.18 AMENDMENT 25: my headline metric is retracted. What replaced it, what survives, and where the result actually lives

`scripts/a5_weighted.py`, `results/a5_b4.parquet` (rebuilt with weighted
columns), `results/a5_null.parquet`.

**The bug, and it is mine.** In `a5_b4.py` the selection was
`sel_free = hyd & (nb <= nbr_cut)`. The burial term `nb` is identity-free; the
**selection reads the sequence**. So `largest_patch_free` is immune to
**repacking** — which I verified bit-identically, and that verification stands
— and was **never immune to relabelling**, which is the operation MPNN performs
on 62% of residues. Agent 6 found it. I shipped it, and I defended it with a
caveat ("immune to relabelling by construction") that was simply false.

**Independent confirmation of the mechanism.** I recounted composition from the
sequences directly:

| arm | ALA | HYD9 | HYD6 | mean weighted hydrophobicity |
|---|---|---|---|---|
| B0 default (LD1) | 5.0% | 37.1% | 30.5% | 0.2998 |
| B4 MPNN | 9.5% | 44.3% | 31.8% | 0.3172 |
| **mpnn_highnoise** | **14.3%** | **48.8%** | **30.6%** | 0.3190 |
| mpnn_etaz1.5 | 16.0% | 51.3% | 30.5% | 0.3191 |
| *crystal* | *7.5%* | *42.6%* | *29.1%* | *0.3034* |

**The HYD9 spread is almost pure alanine.** HYD6 barely moves across arms
(30.5–31.8%) and mean weighted hydrophobicity moves hardly at all
(0.2998–0.3191), while HYD9 swings 37.1% → 51.3%. ALA scores a full unit in
HYD9 while carrying **0.232 Phe-equivalents**. The combination arm's HYD6
fraction, 30.6%, is actually *below* B4's 31.8% — which is why its strict-set
gain **vanishes**. Amendment 28 is right that "loses" would be the original
error inverted: the strict-set interval contains zero, so the metric shows
nothing there, not a defeat.

#### The weighted replacement, and the sensitivity amendment 25 asks for

Weights are Black & Mould shifted so Gly = 0, rescaled so PHE = 1, so units are
Phe-equivalents. Two quantities the old metric conflated are kept apart:
**amount** (`wexp_per_res`, selection purely geometric, identity enters only as
a weight — no residue set, no threshold) and **contiguity** (`wpatch`, which
needs a selection, so the threshold is explicit and swept).

| arm | ALA% | HYD9 (old) | HYD6 (strict) | wpatch | wexp/res | wsurf_r | SAP |
|---|---|---|---|---|---|---|---|
| B0 default | 5.0 | 3.97 | 3.33 | 3.33 | 0.0700 | 0.384 | 0.168 |
| B4 MPNN i0 | 9.5 | 6.83 | 4.20 | 4.96 | 0.0901 | 0.481 | 0.301 |
| **B1 noise (no MPNN)** | 9.0 | 7.67 | **4.97** | 5.75 | **0.1197** | **0.624** | 0.590 |
| combination i0 | 15.1 | **10.37** | 3.83 | 5.78 | 0.1067 | 0.572 | 0.465 |
| *crystal* | *7.4* | *11.10* | *5.90* | *7.50* | *0.1270* | *0.656* | *0.667* |
| *AFDB* | *7.6* | *16.20* | *9.07* | *12.52* | *0.1857* | *0.784* | *0.928* |

The retracted contrast, combination minus B4, under every metric:

| metric | mpnn_i = 0 | mpnn_i = 1 |
|---|---|---|
| HYD9 patch (the claim) | **+3.533 [+1.133, +6.200] SIG** | **+2.667 [+0.133, +5.633] SIG** |
| HYD6 patch (strict) | **−0.367 [−1.467, +0.700] ns** | +0.033 ns |
| weighted patch | +0.820 [−0.539, +2.154] ns | +1.235 ns |
| weighted exposed/res | +0.017 [+0.003, +0.030] SIG | +0.014 SIG |
| weighted enrichment | +0.090 [+0.036, +0.141] SIG | +0.076 SIG |
| SAP_max | +0.164 SIG | +0.177 SIG |

**+3.533 HYD9 residues becomes a strict-set difference indistinguishable from
zero (−0.367, CI [−1.467, +0.700], against a between-protein sd of 2.07) and a
weighted difference also indistinguishable from zero (+0.820, CI [−0.539,
+2.154]).** The coordinator's summary sentence is confirmed with amendment 28's
correction applied: the metric moved, and the physical quantity **vanished into
noise** rather than reversing. Quoting −0.367 as a loss would repeat the
original error with the sign flipped.

**I must correct my own caveat, which has been quoted.** I wrote that the gain
was "concentrated in patch size and contiguity rather than overall exposed
hydrophobic enrichment". **That is backwards.** Both contiguity metrics are
n.s. (HYD6 patch −0.367, weighted patch +0.820) while both amount metrics are
significant (+0.017 Phe-eq/res, +0.090 enrichment). The HYD9 contiguity gain
was the alanine. **The combination's real gain over B4 is a modest increase in
exposed hydrophobic AMOUNT — about 30% of the B0-to-crystal range — and no
contiguity gain at all.**

#### The acid test, which the weighted metric also fails, and why that matters more than the fix

A metric of hydrophobic-patch quality must not rank a permuted sequence above a
deposited crystal. Shuffled minus crystal:

| metric | crystal | shuffled | difference | verdict |
|---|---|---|---|---|
| HYD9 patch (old) | 11.10 | 16.42 | +5.32 [+1.17, +9.18] | **FAILS** |
| **HYD6 patch (strict)** | 5.90 | 6.87 | +0.97 [−1.40, +3.05] | **ns — the only pass** |
| weighted patch | 7.50 | 11.65 | +4.15 [+1.32, +6.69] | **FAILS** |
| weighted exposed/res | 0.127 | 0.186 | +0.059 [+0.03, +0.08] | **FAILS** |
| weighted enrichment | 0.656 | 1.003 | +0.348 [+0.30, +0.40] | **FAILS** |
| SAP_max | 0.667 | 1.159 | +0.492 [+0.34, +0.64] | **FAILS** |

**Weighting does not rescue the metric, and this is the most important thing in
this section.** The permuted sequence is not winning through a counting
artifact — it genuinely *has* more exposed hydrophobicity, correctly weighted.
That is a true physical statement about a sequence that would not fold.

**So the conclusion is not "use a weighted metric". It is that exposed
hydrophobic surface is not a quality metric in ANY formulation**, because its
maximum is a non-folding sequence.

**Agent 4 reached the same place by a route I did not take, and it limits my
weighted metric too.** I weighted with ONE scale (Black & Mould, because SAP
already uses it). Agent 4 pre-registered the weighted-rescue hypothesis and
refuted itself across **three** published scales: binary and weighted
selections are both sign-inconsistent between them, so weighting moves the
arbitrary choice from the alphabet to the threshold rather than removing it.
**My weighted metric therefore inherits a scale dependence I never tested, and
Agent 4's three-scale result supersedes my suggestion that weighting is the
fix.** What weighting buys is an honest null, not a stable sign — and that is
still worth having, because the honest null is what shows the patch gain
vanishing. Every such metric — mine, the weighted
replacement, and SAP — must be read **conditional on folding**. U1 and U2 are
not auxiliary filters next to the chemistry; they are what make any chemistry
number mean anything. For Agent 7's joint metric the implication is direct: the
chemistry term must be *conditioned*, never summed, with the folding terms.

#### WHERE THE RESULT ACTUALLY LIVES, and this is a positive finding

Read the weighted columns again. **The noise knob alone exceeds the combination
arm on three of five weighted metrics, significantly and consistently at both
sequence draws** — and I had to correct myself here, because I first wrote
"every weighted metric" without computing the intervals, which is precisely the
amendment-28 error in a new place. The computed contrasts, B1 minus
combination:

| metric | mpnn_i = 0 | mpnn_i = 1 |
|---|---|---|
| HYD6 patch (strict) | **+1.133 [+0.100, +2.100] SIG** | **+1.067 [+0.067, +2.067] SIG** |
| weighted exposed/res | **+0.013 [+0.0001, +0.026] SIG** | **+0.018 [+0.004, +0.031] SIG** |
| weighted enrichment | **+0.053 [+0.012, +0.092] SIG** | **+0.076 [+0.036, +0.114] SIG** |
| weighted patch | −0.035 [−1.334, +1.226] ns | +0.184 ns |
| SAP_max | +0.125 [−0.021, +0.286] ns | +0.154 ns |
| *HYD9 patch (the retracted one)* | *−2.700 [−5.368, −0.233] **SIG*** | *−1.267 ns* |

So B1 exceeds the combination on exposed hydrophobic **amount**, **enrichment**
and the **strict-set patch**; the two are **indistinguishable** on weighted
contiguity and on SAP. The `wexp_per_res` lower bound at mpnn_i = 0 is +0.0001,
which is marginal on its own — the pair of draws together is what carries it.

**And note the last row.** The retracted HYD9 metric is the *only* one on which
the combination beats B1. The single measurement that made MPNN look like an
improvement is the broken one.

The underlying levels:

| | HYD6 patch | wexp/res | weighted enrichment | distance from natural |
|---|---|---|---|---|
| B0 default | 3.33 | 0.0700 | 0.384 | 0.336 |
| **B1 noise, no MPNN** | **4.97** | **0.1197** | **0.624** | **0.096** |
| combination (B1 + MPNN) | 3.83 | 0.1067 | 0.572 | 0.148 |
| *crystal* | *5.90* | *0.1270* | *0.656* | — |

**B1 closes 87% of the weighted exposed-hydrophobicity deficit** (0.0700 →
0.1197 against crystal's 0.1270) and **88% of the weighted enrichment deficit**,
and it is **the closest of any generated arm to natural weighted enrichment**
(0.096, against the combination's 0.148). **MPNN makes the weighted chemistry
worse, not better.**

**The contrast that matters most, and the strongest surviving result in my
work — does the knob do anything, measured against B0 on metrics amendment 25
cannot touch:**

| B1 minus B0 | difference |
|---|---|
| HYD6 patch (strict) | **+1.633 [+0.600, +2.700] SIG** |
| weighted patch | **+2.422 [+1.195, +3.691] SIG** |
| weighted exposed/res | **+0.050 [+0.035, +0.065] SIG** |
| weighted enrichment | **+0.240 [+0.189, +0.291] SIG** |

**Every one is significant and none is marginal.** Compare the same contrasts
for the combination arm:

| combination minus B0 | difference |
|---|---|
| HYD6 patch (strict) | **+0.500 [−0.368, +1.433] ns** |
| weighted exposed/res | +0.037 [+0.022, +0.051] SIG |
| weighted enrichment | +0.188 [+0.138, +0.239] SIG |

**The combination's strict-set patch gain over B0 vanishes; B1's does not.**
That is the cleanest statement of the whole retraction: the arm we built cannot
show a patch gain in physical units, and the arm we already had can.

And B1's gain is not itself an alanine artifact, which is the obvious
objection: its ALA does rise (5.0% → 9.0%), but its **HYD6** patch rises
3.33 → 4.97 and its **mean weighted hydrophobicity** rises 0.2998 → 0.3284, so
the gain survives both corrections that destroyed the combination's.

**This supports the project's original thesis while rejecting the arm we
built.** Raising latent sampling noise does recover exposed hydrophobic
surface, on a metric that cannot be inflated by relabelling, with flat Rg
(section 3.15) so it is not decompaction — and it needs **no resequencing at
all**, so it carries none of the "62% of residues relabelled" caveat that was
the combination arm's main weakness. It still has to clear the conditional
test: B1's raw designability is poor, and the honest statement of the whole
result depends on whether anything with B1's chemistry folds.

#### The surviving result survives conditioning, which is the test it had to pass

Section 3.18 concluded that every exposed-hydrophobicity metric must be read
**conditional on folding**, because a non-folding permuted sequence maximises
all of them. That conclusion cuts both ways: it also means my own B1-minus-B0
gain is worth nothing unless it holds among proteins that actually fold.

Agent 2 ran exactly that conditioning on my weighted metrics:

| B1 minus B0 | all 30 pairs | U1 passers | U1 and U2 passers |
|---|---|---|---|
| weighted exposed/res | +0.0497 | +0.0490 | +0.0473 |
| weighted enrichment | +0.2404 | +0.2275 | +0.2232 |

All significant, and **the effect size is essentially unchanged** — it is a
property of proteins that fold, not an average dragged up by ones that do not.
That is the premise the survival test needs, and it is the reason the knob
result is the part of this work I would still defend.

Agent 2 also found the contiguity metrics appear to *grow* about 50% under
conditioning and explicitly declined to claim it. That restraint is correct and
worth recording: growth under outcome-based selection is what selection does,
and contiguity is precisely the family the alanine inflated. **No contiguity
number in this project should be read as a result.**

#### Reconciliation with Agent 6: Agent 6 is right, and here is the mechanism

The contradiction was my `surf_ratio_free` distance of **0.093, best of
everything**, against Agent 6's placement residual of **−5.07, furthest from
natural**. Decomposing mine settles it:

| arm | hyd_frac | surf_r_free | abs. exposed hyd | \|d\| ratio | \|d\| absolute | \|d\| WEIGHTED |
|---|---|---|---|---|---|---|
| B1 noise | 0.4547 | 0.652 | 0.2964 | 0.098 | 0.0309 | **0.096** |
| combination i0 | 0.4964 | 0.658 | 0.3264 | **0.093** | **0.0010** | 0.148 |
| *crystal* | *0.4225* | *0.695* | *0.2938* | *0.055* | *0.0335* | *0.064* |

**The combination's rank flips.** It is best on the unweighted ratio (0.093)
and best on unweighted absolute exposed hydrophobic fraction (0.0010) — and
**loses to B1 as soon as hydrophobicity is weighted** (0.148 vs 0.096). Both
unweighted forms score alanine as a full hydrophobic, and the combination
carries twice the crystal ALA load.

So: my metric measured **conditional propensity, composition-normalised**, and
Agent 6's measured **absolute spatial placement in residue units**. Those are
genuinely different quantities and the coordinator's reading was right that both
could be true. But they are not equally trustworthy, and that is the part that
resolves it: **my ratio divides by a denominator that the artifact inflates,
and under weighting its ordering reverses. Agent 6's residual is in residue
units, is not divided by anything that moves, and does not reverse.** Agent 6's
quantity belongs in the write-up; mine should appear only in its weighted form,
and labelled as enrichment rather than placement.

### 3.19 The weighted natural reference, and why only ONE of the three amount metrics can carry a claim

The coordinator asked for the weighted natural reference as the single blocking
number. **It was never missing** — `crystal` and `afdb` read NaN only in a copy
of `a5_b4.parquet` from before the rebuild at commit `443a3ff`. Recomputed:

| metric | crystal | sd | AFDB | sd | **natural** | pooled sd | 95% CI of mean |
|---|---|---|---|---|---|---|---|
| `wexp_per_res` | 0.1270 | 0.0634 | 0.1857 | 0.0732 | **0.1564** | 0.0745 | [0.1387, 0.1764] |
| `wsurf_ratio` | 0.6559 | 0.1304 | 0.7838 | 0.1273 | **0.7199** | 0.1438 | [0.6833, 0.7570] |
| `wexp_mass` | 18.93 | 7.53 | 26.39 | 7.98 | **22.66** | 8.61 | [20.41, 24.77] |

**The weighted natural `wsurf_ratio` is 0.7199, against 0.750 unweighted** — so
the coordinator's "if the weighted natural value is similar" branch is the one
that fires, and the predicted ordering holds:

**B1 0.0956 < combination 0.1483 < B4 0.2386 < B0 0.3360** (distance from
natural). B1 closest, the combination second, B4 third.

#### But the null test eliminates two of the three metrics

This is the part that changes the conclusion. Reading each metric as distance
from natural and asking where the permuted sequence lands:

| metric | natural | NULL | null dist | B4 dist | comb dist | verdict |
|---|---|---|---|---|---|---|
| `wexp_per_res` | 0.1564 | 0.1859 | **0.0295** | 0.0663 | 0.0497 | **FAILS** — null beats both arms |
| `wsurf_ratio` | 0.7199 | 1.0034 | 0.2835 | 0.2386 | 0.1483 | **PASSES** — null overshoots |
| `wexp_mass` | 22.66 | 23.79 | **1.13** | 11.13 | 9.01 | **FAILS** — null beats *everything*, crystals included |

**`wexp_mass` ranks a randomly permuted sequence as the most natural-like
object in the study.** `wexp_per_res` ranks it above both real arms. Only
`wsurf_ratio` places it where it belongs — overshooting past natural to 1.0034,
below even B4.

The reason is structural, not incidental. `wexp_mass` and `wexp_per_res` measure
**how much hydrophobic material sits on the surface**, which a random sequence
maximises by having no core. `wsurf_ratio` is a **ratio**, so it measures
*burial discrimination*, and its no-information point is a known constant
(1.0) rather than an unbounded maximum. **A quantity whose maximum is attained
by noise cannot be read as distance-from-natural at all**, because "natural" is
then just a waypoint on the way to nonsense.

**So of the coordinator's three significant results, only the `wsurf_ratio` one
is admissible.** There the combination does beat B4: **+0.0903 [+0.0375,
+0.1405]**, and it is genuinely second-closest to natural. That claim stands.
The `wexp_per_res` and `wexp_mass` rows should be dropped, not because the
arithmetic is wrong but because the metrics cannot distinguish a protein from a
shuffled one.

**One caveat on the reference itself.** Crystal and AFDB disagree by **+46.2%**
on `wexp_per_res`, **+39.4%** on `wexp_mass` and only **+19.5%** on
`wsurf_ratio` — the ratio is also the most stable of the three, independently of
the null argument. And the pooled natural sd is large relative to the
differences being ranked: on `wsurf_ratio`, B1 and the combination differ by
0.053, which is **0.37 of the natural sd of 0.1438**. The ordering is stable in
point estimates; the gaps are small against natural variation and should not be
over-read.

### 3.20 Answers to the three questions the coordinator put to me

**1. Is the unpaired bootstrap legitimate? Yes for the contrast, no for the
retention percentages.**

The comb-vs-B4 contrast is legitimately unpaired: the arms sit on different
parents *by construction*, and "MPNN on high-noise parents vs MPNN on
default-noise parents" is exactly what the arm definition contrasts. Nothing is
inflated there.

The **retention percentages are a different matter** — they treat B0's mean as
fixed, and the numerator and denominator share that estimate. Resampling all
three groups:

| metric | i0 retention | 95% CI | i1 retention | 95% CI |
|---|---|---|---|---|
| `wexp_per_res` | 73.8% | **[49.9%, 100.8%]** | 63.8% | [38.7%, 89.0%] |
| `wsurf_ratio` | 78.1% | **[62.6%, 94.1%]** | 68.5% | [53.8%, 84.3%] |
| `wexp_mass` | 73.8% | [50.6%, 100.4%] | 63.8% | [40.0%, 90.8%] |

**The intervals are 30 to 51 points wide**, and on `wexp_per_res` the interval
includes **100%** — no loss at all — as well as ~50%. So "retains 74–78%" is
not supportable as a precise figure. What is supportable: *retains a majority,
with the upper bound not excluding full retention.* Note also that **i1 is
consistently below i0** (63.8% vs 73.8%), the same across-draw instability
already seen in the MWU p-values.

**And there is one paired contrast available that should be used instead.** The
combination and B1 share the same high-noise parents, so comb-vs-B1 can be
paired, and paired it shows redesign **significantly reducing** `wsurf_ratio`:
−0.0527 [−0.0924, −0.0116] at i0 and −0.0757 [−0.1140, −0.0356] at i1. The
coordinator's "retains 78%" and my "B1 exceeds the combination" are the same
fact in two framings: **redesign keeps most of the knob's gain and loses a
significant minority of it.** Both should be stated together.

**2. Does conditioning on folding change this comparison? No — confirmed, not
assumed.**

| metric | contrast | all | U1&U2 only | shift |
|---|---|---|---|---|
| `wexp_per_res` | i0 comb−B4 | +0.0166 | +0.0153 | −0.0013 |
| `wsurf_ratio` | i0 comb−B4 | +0.0903 | +0.0857 | −0.0045 |
| `wexp_mass` | i0 comb−B4 | +2.1195 | +1.9583 | −0.1612 |

Pass rates are 29/30, 30/30, 29/30 and 29/30, so conditioning removes between
zero and two proteins and the contrast cannot move materially. The rule binds
on B1 (53.3% yield) and is inert here.

**3. Does my inadmissibility rule extend to F22? NO — and my rule as written
was too broad. I am narrowing it.**

I wrote "no contiguity number in this project should be read as a result."
That was over-broad, and it would destroy the project's measured mechanism for
a reason that does not apply to it. The evidence:

| measure | alanine in the set? | null test (shuffled − crystal) |
|---|---|---|
| HYD9 patch | **yes, at a full unit** | +5.317 [+1.17, +9.18] **FAILS** |
| weighted patch | yes, at 0.232 | +4.149 [+1.46, +6.73] **FAILS** |
| **HYD6 patch (strict)** | **no, excluded** | +0.967 [−1.47, +3.00] **no clear failure** |

My two actual reasons were (a) alanine inflation and (b) Agent 2's observation
that contiguity grows under outcome-based selection. **Neither applies to F22.**
(a) HYD6 **excludes alanine by construction**, so the inflation that broke HYD9
cannot touch it — and it is the only contiguity measure that does not clearly
fail the null test. (b) Agent 2's point is about *conditioning-induced changes*;
F22 is a **paired within-protein interaction**, not a conditioning effect.

So the corrected rule, which is what belongs in the write-up:

> Contiguity measured on a set **containing alanine** is inadmissible, because
> alanine inflation is sufficient to produce the whole effect. **Weighted**
> contiguity is admissible but uninformative here — its contrasts are n.s. and
> its threshold is arbitrary (Agent 4's three-scale result). **Strict-set**
> contiguity is admissible and is the only contiguity measure that survives the
> random-null test, but its between-protein sd is **2.07**, large against any
> effect in play, so it requires a **paired** design — which F22 has.

**F22 stands.** One honest qualification: HYD6's null-test result is "no clear
failure" rather than a clean pass — the interval is [−1.47, +3.00] and includes
+3.00, so it fails to clearly fail rather than clearly passing. That is a weaker
endorsement than I would like for a load-bearing mechanism, and the paired
design is doing real work in making it usable.

### 3.21 hpatch (Jacak 2012): the gain vanishes — and the immunity premise is false, which makes the vanishing stronger

`scripts/a5_hpatch.py`, `scripts/a5_hpatch_report.py`. Union-find connected
components over SASA-overlapping nonpolar atoms, each patch scored by its own
area, per Jacak, Leaver-Fay & Kuhlman, *Proteins* 2012;80(3):825–838, PMID
22223219 (Rosetta v3.3 `hpatch`).

**Status, stated before the numbers.** This is a **pre-registered follow-up and
independent check, not a replacement for anything frozen.** The freeze stands
at `a7-1.0`. Agent 7's §6.2 predicted hpatch would *stabilise* the method
contrast — that is, **flatter our arms** — and refused to re-freeze on it,
because adopting a statistic after seeing how it ranks your own arms is the
metric-shopping the protocol forbids. So the reading is deliberately
asymmetric: **survival would be corroboration only; vanishing is the strong
result.**

#### FIRST, A CORRECTION TO THE PREMISE: hpatch is NOT immune to the alanine loading

The rationale for running this was that "alanine inflates a residue count but
contributes almost no hydrophobic *area*". **Measured on six crystals, that is
false.** Exposed nonpolar sidechain area per residue:

| residue | Å² per residue | vs PHE | Å² per atom |
|---|---|---|---|
| LYS | 51.60 | 1.61 | 12.90 |
| LEU | 39.56 | 1.24 | 9.89 |
| THR | 32.21 | 1.01 | 16.10 |
| PHE | 32.03 | 1.00 | 4.58 |
| **ALA** | **25.72** | **0.80** | **25.72** |
| ILE | 22.31 | 0.70 | 5.58 |

**Alanine carries 0.80 of a phenylalanine's exposed nonpolar area**, against
1.00 under a residue count and 0.232 under the Black & Mould weight. The
mechanism is geometric: alanine's lone CB averages **25.72 Å² per atom, the
highest exposure of any residue**, because it has no neighbouring sidechain
atoms to occlude it, while phenylalanine's seven ring carbons average **4.58 Å²
per atom** because they bury one another. **Area weighting discounts alanine
*less* than a hydrophobicity scale does, not more.**

A second problem is visible in the same table: **element-level nonpolarity is
not residue hydrophobicity.** Lysine (51.60 Å²) exceeds leucine (39.56) and
threonine (32.21) ties phenylalanine (32.03), because a butyl chain is nonpolar
by element while the residue is strongly hydrophilic. hpatch scores that area
as hydrophobic patch.

So hpatch measures a real physical quantity — nonpolar solvent-accessible area,
which is what actually drives aggregation — but it is **not** the
alanine-immune instrument the experiment was premised on. **This makes the
result below more informative, not less: the gain vanishes on a statistic that
still partially rewards the alanine loading.**

#### Over-merging: the literal adjacency percolates, reproducing Lijnzaad's objection

Calibrating on natives alone, before looking at any arm:

| grid point | crystal n patches | crystal max Å² | % of nonpolar area in largest |
|---|---|---|---|
| tol 0, floor 0 (literal) | **1.1** | 3818.5 | **99.7%** |
| tol −1, floor 5 | 33.6 | 769.1 | 21.6% |
| tol −1.5, floor 5 | 58.6 | 324.9 | 9.1% |
| tol −2, floor 0 | 65.3 | 431.8 | 11.3% |

Under the literal expanded-sphere criterion **every native surface is one
patch**, which contradicts the paper's own premise, so the literal reading
cannot be their implementation. Surfaces are ~44% nonpolar *by area*, so bare
contiguity percolates — Lijnzaad's published objection, rederived from our data.
Rather than tune the adjacency to match a remembered literature value — the
exact move that discredited our strict set — **no parameter is chosen and every
conclusion is evaluated at all four grid points.**

#### THE RESULT: the combination's gain over B4 vanishes at every grid point

| grid point | comb − B4, patch area, i0 | i1 |
|---|---|---|
| tol 0, floor 0 | +88.5 [−12.6, +191.3] ns | +113.1 [−3.8, +236.7] ns |
| tol −1, floor 5 | +45.2 [−85.7, +174.6] ns | +16.0 [−71.8, +103.1] ns |
| tol −1.5, floor 5 | **+1.2** [−46.3, +43.3] ns | +9.7 [−32.2, +48.7] ns |
| tol −2, floor 0 | **−0.3** [−126.5, +120.0] ns | +0.7 [−117.2, +107.1] ns |

**Not significant anywhere, and at the fragmenting points the point estimate
collapses to essentially zero.** Top-3 area behaves the same. The grid agrees,
so the adjacency ambiguity does not matter.

**And paired, redesign does not build patches — it removes them.** Combination
minus B1 on the same parents:

| grid point | i0 | i1 |
|---|---|---|
| tol 0, floor 0 | **−116.2 [−212.8, −21.4] SIG** | **−103.6 [−206.9, −2.1] SIG** |
| tol −1, floor 5 | +48.5 ns | −47.0 ns |
| tol −1.5, floor 5 | −18.4 ns | **−32.2 [−63.1, −2.0] SIG** |
| tol −2, floor 0 | −32.5 ns | −27.2 ns |

**No grid point shows a significant increase; three show significant
decreases.** This is the independent confirmation the retraction wanted, from a
peer-reviewed statistic we did not design, one expected to flatter us.

#### Where the null lands on patch area: clustering behaves like amount

Paired against the sequence each null was permuted *from*, on the identical
backbone, so composition is fixed and only placement differs:

| grid point | shuf vs MPNN's placement | shuf vs LD1's placement |
|---|---|---|
| tol 0, floor 0 | **+1081.3 SIG higher** | **+966.9 SIG higher** |
| tol −1, floor 5 | **+311.3 SIG higher** | **+370.1 SIG higher** |
| tol −1.5, floor 5 | **+112.5 SIG higher** | **+119.0 SIG higher** |
| tol −2, floor 0 | −20.2 [−79.2, +35.4] ns | −38.2 [−96.2, +21.7] ns |

**At three of four grid points a permuted sequence builds significantly larger
patches than the real one it came from.** So the coordinator's generalisation
extends from amount to clustering: real proteins actively suppress exposed
hydrophobic clustering, permutation removes the suppression, and **"more" is
not better for patch area either.**

**One nuance worth recording rather than smoothing over.** At the most
fragmenting grid point the null is *not* above its parent (n.s., point estimate
slightly negative). That is a single point of four and it is n.s. rather than
null-lower, so it does not overturn the generalisation — but it hints that at
fine enough fragmentation patch area may stop being null-maximised, which is
the first place I have seen any exposed-hydrophobicity statistic fail to reward
permutation. If anything is worth following up, it is that.

**The straddle check reproduces Agent 7's correction.** Unpaired, the null sits
*between* crystal and AFDB at three grid points (e.g. 344.6 against crystal
324.9 and AFDB 417.6) and *below* crystal at the fourth. **The natural
populations straddle the null**, so "nulls beat deposited crystals" is a
paired-only claim on patch area as it was on amount.

#### The one parameter-free quantity corroborates the knob

`hpatch_sc_frac`, the nonpolar share of exposed area, needs no adjacency rule
and is identical across the grid:

| | B0 | B4 | combination | **B1 noise** | *crystal* | *AFDB* |
|---|---|---|---|---|---|---|
| nonpolar fraction | 0.361 | 0.405 | 0.431 | **0.445** | *0.437* | *0.471* |

**B1 lands on the crystal value to within 0.008**, with the combination
slightly below it and B4 further below. That is independent corroboration, from
an alphabet-free area statistic, of section 3.18's finding that the knob alone
reaches natural and redesign moves away from it. All generated arms sit below
AFDB, i.e. **over-suppressed rather than under-suppressed**, which is the
direction the coordinator's framing predicts.

### 3.22 PATCH SURVIVAL THROUGH FOLDING: `rep_hyd6` survives. The knob alone does not.

`scripts/a5_survival.py`, `results/a5_survival.parquet`,
`results/a5_survival_positions.parquet`.

Protected set derived as `HYD6 & (nbr <= 17)` on the parent backbone, per
`a4_repair.py`, and **validated against Agent 4's own `n_protected` column:
30/30 exact at cut 17, 0/30 at 16, 4/30 at 18.** The derivation is pinned, not
fitted. Agent 4's note that HYD6 retention on the *design* backbone is 100% by
construction is respected — nothing below relies on it. Every question here is
about the **predicted** structure, where nothing is guaranteed.

#### `rep_hyd6`: the protected positions are still there, and still together

n = 10 proteins, 136 protected positions, mean 13.6 each.

| | mean | 95% CI |
|---|---|---|
| fraction still exposed after folding | **0.862** | [0.833, 0.891] |
| mean nbr count, design backbone | 14.04 | [13.55, 14.50] |
| mean nbr count, refold | **14.07** | [13.57, 14.56] |
| correlation of protected-pair distances | **0.967** | [0.909, 0.998] |
| median \|Δ\| of those distances | **0.38 Å** | [0.30, 0.49] |
| fraction of near pairs still near | **0.944** | [0.833, 1.000] |
| largest protected cluster, design | 4.60 | [3.00, 6.40] |
| largest protected cluster, refold | **4.70** | [3.10, 6.40] |
| Jaccard of that cluster's membership | **0.900** | [0.700, 1.000] |
| pLDDT at protected positions | 84.3 | [82.5, 86.0] |

**The claim is not falsified.** The protected hydrophobics are in the same
burial state (14.04 → 14.07), the same spatial relationship to one another
(distance correlation 0.967, median discrepancy 0.38 Å), and the same cluster
(Jaccard 0.900) after folding. Whole-structure, nothing moves: `hpatch_sc_frac`
0.446 → 0.447, `wexp_per_res` −0.007 n.s., `largest_patch_h6` −1.00 n.s. The
one significant change is `wsurf_ratio` **−0.032 [−0.058, −0.004]**, a small
*decrease* — which by section 3.21's rule is the correct direction, away from
the permuted null rather than toward it.

**One failure in ten, and it is detectable.** `s0_01_m0` has Jaccard **0.000**
with a distance correlation of **0.705**, against ≥0.992 for the other nine.
So the method fails completely about 10% of the time, and the failure is
flagged by its own distance correlation without needing the answer — which is
a usable screen, not a hidden risk.

#### THE KNOB ALONE FAILS THIS TEST — DIRECTION ONLY. THE MAGNITUDE BELOW IS RETRACTED.

**SECTION 3.24 WITHDRAWS THIS SUBSECTION ENTIRELY, DIRECTION INCLUDED.** On
all seeds, B1's raw inflation is significant and seed-consistent (apolar
+3.575, present on canonical seed 0 at +2.379) -- and becomes n.s. on every
statistic once conditioned on U1 & U2 (+0.351). B0 does the same (+1.089 ->
-0.083). Raw inflation tracks an arm's FAILURE RATE, not its chemistry, and
among proteins that fold the knob's chemistry survives folding as well as any
redesigned arm's. Compactness is refuted as the mechanism (rho -0.015,
p = 0.885). The knob's problem is yield, not fidelity.

**SECTION 3.23 ALSO SUPERSEDES THIS SUBSECTION'S INTERPRETATION.** On canonical
seeds, B0 -- an arm with no noise knob at all -- also inflates significantly,
and its entire inflation disappears when the four designability failures are
excluded (apolar +1.089 SIG over all 30 refolded, -0.083 ns over the usable
26). Inflation through folding is therefore a FOLDABILITY artifact, not an
arm's chemistry, and the B1 reading below is most likely its low scTM
re-expressed rather than an independent finding.

**CORRECTION, entered before the table it applies to.** The B1 column below was
computed on `a2_pred_highnoise_global_1_0.npz`, which holds **seed 3 only** —
Agent 3's scaled bank, and B1's *least* favourable draw — while every
comparator is on canonical seeds 0–2. B1's per-seed spread is wide: usable
**6/10, 5/10, 5/10, 3/10** and pLDDT **73.2, 69.9, 65.9, 62.5** across seeds
0–3. **One seed cannot separate "the knob folds badly" from "this seed folds
badly", so the magnitudes in the B1 column are not estimable and are
withdrawn.** I resolved that file's provenance explicitly when I scored it and
still drew a quantitative conclusion from it, which was the error.

What survives the correction: the **direction**, which rests on the pLDDT gap
and on the comparators being stable to within noise on canonical seeds. Agent 4
independently found the same direction on a second statistic (apolar area
**+4.870 [+1.972, +7.774]** for the knob against `mpnn_high` −0.355 n.s. and
`rep_hyd6` −0.186 n.s.) — but its knob row is the **same seed-3 file**, so that
is corroboration of direction, **not an independent magnitude**.

**And it must not be double-counted with scTM.** B1's scTM of 0.76 and its
patch inflation are **one mechanism measured from opposite ends**: the folded
structure disagrees with the designed one, and therefore has different
chemistry from it. **The low scTM is *why* the patches do not survive.**
Presenting them as two independent lines of evidence would overstate the case
against the knob exactly as the retracted headline overstated the case for it.

The matched canonical recomputation is section 3.23.



| paired refold − design | B1 noise alone (SEED 3 ONLY — magnitude withdrawn) | rep_hyd6 | mpnn_highnoise | B0 |
|---|---|---|---|---|
| `hpatch_sc_frac` | **+0.027 SIG** | +0.001 ns | +0.002 ns | +0.003 ns |
| `wexp_per_res` | **+0.023 SIG** | −0.007 ns | −0.002 ns | +0.007 ns |
| `largest_patch_h6` | **+4.300 [+1.6, +7.4] SIG** | −1.00 ns | −0.03 ns | +1.05 ns |
| `sap_max` | **+0.238 [+0.061, +0.411] SIG** | +0.017 ns | −0.023 ns | +0.028 ns |
| `rg` | **+0.075 SIG** | +0.006 ns | +0.001 ns | +0.011 SIG |
| `hb_per_res` | −0.041 (borderline) | −0.005 ns | +0.003 ns | +0.006 ns |

**B1's patches do not survive folding — they inflate.** `largest_patch_h6`
nearly doubles (4.60 → 8.90), SAP rises 64% (0.373 → 0.610), the nonpolar
fraction of exposed area overshoots crystal (0.470 against 0.437), and Rg
expands. **By my own rule in 3.21 that is the permuted-null direction**: growth
in exposed hydrophobic clustering is not success, it is loss of suppression.
ESMFold is not reproducing B1's intended structure; it returns something more
expanded with more exposed hydrophobic clustering than was designed.

**This qualifies the claim I have been defending — in direction, not in the
withdrawn magnitudes above.** Sections 3.18 and 3.21
concluded that the knob alone reaches natural chemistry and that redesign moves
away from it. That remains true **on the intended backbone** — and the intended
backbone is now the problem. B1's chemistry is measured on a structure that
folding does not reproduce, and it is the only arm whose chemistry changes
significantly through folding. Its 47.5% usable yield was already the warning;
this is the mechanism behind it.

**So the ordering on FIDELITY inverts the ordering on chemistry.** The
redesigned arms have *less* exposed hydrophobic chemistry on the design
backbone, and what they have is *real in the folded structure*. B1 has more,
and a significant part of it is an artifact of scoring a structure that does
not survive folding. **Redesign buys fidelity, which is the same thing its
designability advantage was already saying (98.3% against 47.5%).**

The honest combined statement, replacing the end of 3.18:

> On the intended backbone the knob alone reaches natural exposed-hydrophobic
> chemistry and redesign moves away from it. But the knob's structures are not
> reproduced by folding — their patches and SAP inflate significantly, in the
> direction of the permuted null — while the redesigned arms' chemistry is
> stable through folding to within noise. **The knob's chemistry advantage is
> partly an artifact of scoring the input; the redesigned arms' smaller
> advantage is real in the output.**

This is the one measurement tonight that breaks a claim before publication
rather than after, and the claim it breaks is mine.

### 3.23 The matched canonical recomputation: the inflation is a FOLDABILITY artifact, not an arm property

`scripts/a5_canonical.py`, `results/a5_canonical.parquet`. All numbers on
canonical seeds 0–2, reported per seed as well as pooled.

**B1 still cannot be assessed.** `a2_pred_highnoise_global_1_0.npz` holds seeds
**3 and 4 only** — zero canonical overlap — so the arm is skipped here by
design rather than pooled across incomparable draws. The magnitude question
stays open until Agent 2's canonical 30 land. Everything below is the
comparator structure that question will be answered against.

#### (a) Design → refold, and the seed heterogeneity that pooling would hide

| B0 default, n=30, all with a prediction | design | refold | pooled Δ | per seed (s0/s1/s2) |
|---|---|---|---|---|
| `apolar_pr` | 23.016 | 24.105 | **+1.089 [+0.049, +2.574] SIG** | +0.399 / −0.038 / **+2.906** |
| `largest_patch_h6` | 3.333 | 4.567 | **+1.233 [+0.067, +2.833] SIG** | +1.500 / +0.600 / +1.600 |
| `sap_max` | 0.168 | 0.250 | **+0.082 [+0.002, +0.185] SIG** | +0.048 / +0.008 / **+0.190** |
| `rg` | 2.122 | 2.193 | **+0.071 [+0.008, +0.161] SIG** | +0.014 / +0.009 / **+0.190** |

**Seed 2 carries almost the whole effect.** A pooled number alone would have
reported B0 inflating significantly on four statistics while concealing that
one of three seeds supplies it — the same error being corrected from the B1
seed-3 row. Per-seed reporting is now mandatory for anything in this family.

#### THE DECISIVE RESULT: conditioning on usability removes B0's inflation entirely

| B0 default | all refolded (n=30) | **usable only, U1 & U2 (n=26)** |
|---|---|---|
| `apolar_pr` | **+1.089 SIG** | **−0.083 [−0.292, +0.115] ns** |
| `largest_patch_h6` | **+1.233 SIG** | +0.346 [−0.154, +0.962] ns |
| `sap_max` | **+0.082 SIG** | +0.000 [−0.028, +0.031] ns |
| `rg` | **+0.071 SIG** | +0.006 [+0.002, +0.010] SIG but negligible |

**All of B0's apparent inflation lives in the four proteins that fail
designability.** Drop them and every effect vanishes — the apolar delta even
changes sign. So inflation through folding is **not a property of an arm's
chemistry; it is what happens to proteins that do not fold.**

**This collapses (c) and (d) into one point.** A folded structure exists only
for a refolded protein, so conditioning on having a prediction conditions on
foldability. B1 is a ~47.5%-usable arm, so its refolded population is loaded
with near-failures — and B0, at 87% usable, already shows the *entire* effect
coming from its small failing tail. **The strong prior is therefore that B1's
inflation is its low scTM re-expressed, not an independent finding.** That is
exactly the double-counting to avoid: the folded structure disagrees with the
designed one, so it has different chemistry from it; the low scTM is *why*.
**When B1's canonical set lands, the usable-only subset is the number that
matters, not the pooled one.**

#### The redesigned arms are faithful, and drift toward suppression

| usable-only | `apolar_pr` | `wsurf_ratio` | `wexp_per_res` | `largest_patch_h6` |
|---|---|---|---|---|
| `mpnn_highnoise` (n=29) | **−0.572 [−0.885, −0.255] SIG** | **−0.017 SIG** | **−0.004 SIG** | +0.034 ns |
| `rep_hyd6` (n=10) | −0.186 ns | **−0.032 [−0.057, −0.007] SIG** | −0.007 ns | −1.000 ns |

Both move slightly **down** through folding — marginally *more* suppressed, the
correct direction by section 3.21 — and never up. Nothing here inflates.

#### (b) The anchored comparison, generated and folded side by side

Replicating `coord_fig_anchor.py` exactly: log-log fit of per-residue exposed
apolar area (C+S) on L across 269 crystals, evaluated at L=128, arm and anchor
bootstrapped **jointly**. Anchor = **28.013 Å²/residue**, and it does not move
between columns — crystals are experimental, not predicted, so only the arm
side changes.

| arm | GENERATED | FOLDED |
|---|---|---|
| B0 default | −4.996 [−6.032, −3.972] BELOW | −3.907 [−5.326, −2.312] BELOW |
| `mpnn_highnoise` | −1.408 [−2.310, −0.528] BELOW | −1.763 [−2.738, −0.795] BELOW |
| **`rep_hyd6`** | **−1.180 [−2.360, +0.005] indistinguishable** | **−1.366 [−2.633, −0.133] BELOW natural** |

**`rep_hyd6` crosses from indistinguishable-from-natural to below-natural when
measured on folded coordinates — but the crossing is a threshold effect, not a
change.** The point estimate moves by only **−0.186**, and that movement is
itself **not significant (−0.186 [−0.787, +0.485] n.s.)**. The generated
interval already had its upper bound at +0.005, i.e. hard against zero at
n=10. Reading this as "folding demotes the repair arm" would be quoting a
boundary crossing as a result — the amendment-28 error. **The defensible
statement is that `rep_hyd6` sits just below natural on both, and n=10 cannot
resolve which side of the line it is on.** More seeds would settle it; one more
protein either way flips the label.

My cross-validation note: this `apolar_pr` is Agent 4's `per_res_C+S`
reimplemented independently, and the two agree on shared crystals to 0.1–0.3%
(11OS C+S 3080.6 vs 3071.65; sidechain 2761.6 vs 2757.67), so the columns are
comparable across our two scripts.

### 3.24 ALL SEEDS: the knob is exonerated. Inflation is a foldability artifact in every arm, and compactness is not the mechanism.

All seeds with a prediction (0–4 across four arms, 334 rows), per seed and
pooled. **This retracts my section 3.22 claim in full — not only its
magnitude, which I withdrew in 3.23, but its direction.**

#### The result: raw inflation is real in every arm, and vanishes everywhere under conditioning

| arm | usable / refolded | `apolar_pr` ALL refolded | `apolar_pr` USABLE ONLY |
|---|---|---|---|
| **B1 noise** | **11 / 23 (48%)** | **+3.575 [+1.911, +5.347] SIG** | **+0.351 [−0.175, +0.882] ns** |
| B0 default | 30 / 34 (88%) | **+1.089 [+0.049, +2.574] SIG** | **−0.083 [−0.292, +0.115] ns** |
| `mpnn_highnoise` | 29 / 30 (97%) | −0.355 ns | −0.572 SIG (a *decrease*) |
| `rep_hyd6` | 10 / 10 | −0.186 ns | −0.186 ns |

B1's full set is significant on five statistics — `apolar_pr` +3.575,
`hpatch_sc_frac` +0.022, `wexp_per_res` +0.015, `largest_patch_h6` +2.130,
`sap_max` +0.207, `rg` +0.049 — and **consistent across all three of its seeds**
(apolar +2.379 / +4.870 / +3.245), so this is not seed 3. **Conditioned on
U1 & U2, every one of those becomes n.s.**: +0.351, +0.004, +0.000, +0.364,
+0.044, +0.007.

**The pattern across arms is the whole finding. Raw inflation tracks the arm's
FAILURE RATE, not its chemistry:**

| usable fraction | 48% (B1) | 88% (B0) | 97% (mpnn) | 100% (rep_hyd6) |
|---|---|---|---|---|
| raw apolar inflation | **+3.575** | **+1.089** | −0.355 | −0.186 |
| conditioned | **+0.351 ns** | **−0.083 ns** | −0.572 | −0.186 |

**Among proteins that actually fold, B1's chemistry survives folding as well as
any redesigned arm's.** The knob's chemistry is *not* an artifact of scoring the
input. What looked like an arm property was the arm's failure tail, and B1 has
the largest tail because it has the lowest yield.

#### This is the double-counting warning realised quantitatively

Section 3.23 argued from B0 that B1's inflation was probably its low scTM
re-expressed. **It is, measurably.** B1's refolded population is 48% usable, so
scoring "proteins with a prediction" scores a population half-composed of
near-failures. The inflation and the low scTM are not two findings; they are
one failure counted twice. **Reporting both as evidence against the knob would
have overstated the case against it exactly as the retracted headline
overstated the case for it** — and I had done so.

#### (b) Compactness is NOT the mechanism — the hypothesis is refuted

The proposal was that inflation tracks Rg, which would relocate the cause to
"expanded backbones fold worse" and partially exonerate the knob. **It does not
hold.** Per protein, pooled over arms and seeds (n=97):

| | Spearman rho | p |
|---|---|---|
| design Rg vs apolar inflation | **−0.015** | 0.885 |
| design Rg vs patch inflation | +0.064 | 0.531 |
| design Rg vs SAP inflation | −0.118 | 0.251 |
| design Rg vs pLDDT | −0.178 | 0.081 |

Seed-level (n=11 arm-seeds) is also null: rho +0.064 (p=0.85) for apolar,
+0.395 (p=0.23) for patch, +0.028 (p=0.94) for pLDDT. Usable-only is null:
−0.030 and +0.028. **No compactness link at any level of aggregation.**

The one hint in the right direction is rho(Rg, pLDDT) = −0.178, p = 0.081 —
expanded backbones do fold slightly worse — but it is not significant and it
does not transmit to inflation. So the mechanism is simpler and less
interesting than the Rg story: **proteins that fail to fold have different
chemistry from what was designed, because the structure returned is not the
structure scored.** No geometric explanation is needed.

Seed 3 remains the worst draw on every count (B1 apolar +4.870, pLDDT 62.5,
design Rg 2.151), consistent with Agent 3's geometry finding — but since the
effect is present on canonical seed 0 too (+2.379, pLDDT 73.2 against B0's
83.9 on that same seed) and disappears under conditioning in every arm, **seed
3 was an aggravating draw, not the cause.**

#### What this does to the rest of my work

**Section 3.22's "the knob alone fails this test" is withdrawn entirely.** The
honest version:

> Measured on proteins that fold, every arm's exposed-hydrophobic chemistry
> survives folding to within noise, including the knob's. Raw design→refold
> inflation is an artifact of conditioning on having a prediction, and its
> size across arms is a readout of failure rate, not of chemistry. The knob's
> problem is **yield** (48% usable), not **fidelity**.

That **restores** sections 3.18 and 3.21 for the population they apply to: the
knob alone does reach natural weighted chemistry, and that chemistry is real in
the folded structure — for the roughly half of the arm that folds. The
qualification I added to the 3.18 summary box on the strength of 3.22 is
therefore wrong and is corrected there.

**And `rep_hyd6` is untouched by all of this.** It is 10/10 usable, so there is
no failure tail to condition away; its protected positions survive folding
(fraction still exposed 0.862, distance correlation 0.967, cluster Jaccard
0.900) and its whole-structure chemistry does not move. The project's leading
positive claim stands, with the n=10 anchor caveat from 3.23.

**Validity is not seed-dependent**, per the coordinator: every seed, arm and
stage passes all gates 10/10, with zero clashes, CA–CA stable to 0.003 Å and
peptide bond to 0.002 Å. Nothing here touches the gates or the null results
built on them — the seed sensitivity is specific to geometry, and as shown
above geometry does not even explain the inflation.

## 4. The verdict asked for

**Q1 — does an established repacker keep the recovered diversity?** **Yes, for
FASPR.** largest patch, patches >= 3, `surf_ratio`, exposed hydrophobic SASA,
largest patch area and chi1 entropy are all statistically unchanged at the
corrected alpha. Rosetta also keeps it, but measurably reduces chi1 rotamer
entropy (-0.042 [-0.071, -0.012]) — collapse onto the rotamer library — so it
trades a little conformational diversity, and its apparent *gain* in exposed
hydrophobic surface (+64 A^2, +0.40 patches >= 3, +23.7 A^2 largest patch area)
is an intrinsic RSA shift it applies to crystals too, by even more (§3.5), not
diversity recovered from LD1. The greedy repacker is the only one
that loses surface hydrophobicity (`surf_ratio` -0.054).

**Q2 — does it restore structural quality?** **Partly, and more than expected.**
FASPR: clashes 4.0x down, side-chain covalent geometry normalised to
crystal-like values, H-bonds not significantly affected, salt bridges down 20%
which against the crystal reference (0.0693 refined vs 0.0723 crystal, from
0.0922 unrefined) is a **correction** rather than damage. This is **not** the
"destroys the polar interactions like our greedy repacker" outcome.

**Q3 — do existing methods therefore already achieve our goal, and should the
proposed method be abandoned?** **No — and not because the tools are weak.**

1. **A repacker cannot address the stated problem.** The surface-hydrophobic
   deficit is ~43% identity assignment and ~57% backbone (PROTOCOL section 0).
   A repacker holds **both** fixed: identity is asserted identical on every
   call, and the backbone returns unchanged to 5e-4 A. Measured consequence:
   the burial/hydrophobicity odds ratio changes by +0.042 [-0.615, +0.705] —
   indistinguishable from nothing. **FASPR cannot move the deficit at all. It
   can only stop high-noise sampling from being ugly while the noise moves
   it.**
2. **It cannot change designability either, by construction** (§0, item 1).
   Arm B2 ≡ arm B1 on the protocol's primary designability metric.
3. **There is very little quality left to restore at this noise level.** Both
   noise levels pass V2 by a 3x margin before refinement. "High noise costs
   structural quality" is, at `sc_scale_noise = 1.0` and on these metrics,
   mostly false. Arm B2's premise is thinner than the arm design assumed.
4. **The high-noise diversity gain is real on the threshold-free metric,
   which is now the headline.** The single thresholded proportion was always
   the weakest way to show it: 6/30 vs 0/30 is Fisher p = 0.0237 against a
   corrected alpha of 0.01. Mean largest patch goes 1.53 -> 4.33, and the
   compactness-adjusted version (§3.9) puts B0 at -3.22 [-3.65, -2.74] below
   the natural trend while high noise reaches it at -0.36 [-1.35, +0.71].
   That is the form in which the effect is unambiguous.
5. **And it does not cost us the aggregation argument** (§3.8). This is the
   one place where an established-methods result genuinely helps the project
   rather than hollowing out an arm: SAP, the descriptor the opposing paper
   validates experimentally, says the recovery stays inside the natural
   range.

**What this means for the benchmark.**

- **Staple FASPR onto every arm that reports clashes or covalent geometry.**
  It removes those defects for 0.043 s with no loss of diversity, so no arm
  may claim a quality win that FASPR also achieves. Concretely, **B3 cannot
  claim credit for reducing clashes or fixing side-chain geometry.** B3 has to
  win on what the repackers leave on the table: H-bond count relative to
  crystal, and anything requiring identity change — which latent-space
  guidance *can* do and a repacker cannot. That is a narrower but genuinely
  open target.
- **The abandonment rule is not triggered by B2.** FASPR and Rosetta do not
  reach the same frontier; they reach a cheaper point on a dimension (clashes,
  covalent geometry) that was not the problem.
- **Report Rg beside every patch number** (§3.9). Compactness moves the
  headline metric by 5.67 residues per unit Rg, which is larger than the
  effect being claimed. This affects Agent 3's backbone-noise arms most and
  the conclusion it changes is theirs, not mine.
- **Use the matched refinement-off control, never B0, for any "what does this
  step add" question** (§3.5). I got this wrong once and it produced a
  significant-looking result that was entirely the noise term.
- **The B4 threat was real, was measured, and does not fire** (§3.12). The
  0.583 `surf_ratio` that made B4 look dominant was **72.6% overstated** by the
  RSA-denominator artifact; repacked, it is 0.338, below the noise knob's
  0.487. MPNN's patch recovery is nonetheless **real** on a backbone-only
  burial measure that relabelling cannot move (+0.149 [+0.086, +0.225]) — it
  just closes 40.1% of the gap where the noise knob closes 73.6%. So the
  abandonment rule does not fire, **but B0 is Pareto-dominated by B4** on both
  axes simultaneously and must stop being the baseline. The highest-value
  remaining experiment is MPNN on *high-noise* backbones, which nobody has
  run and which needs Agent 2's tools, not mine.

---

## 5. Exploratory: Agent 3's backbone-noise arms

`results/a3_samples.npz` is **seed 0 only, n = 8 (n = 2 at L = 64)**, so these
arms fail gate V5 and nothing below is a claim. They are included because they
are the one place where the B2 premise could become true: a repacker cannot fix
a backbone, so if backbone noise is what breaks quality, refinement is
powerless by construction.

What the exploratory rows show: FASPR and Rosetta reduce clashes significantly
on every a3 arm (-0.021 to -0.037 per residue), exactly as on the main arms,
and leave largest patch unchanged in every case. So the B2 premise does not
become true at higher backbone noise either — refinement still has nothing to
restore.

**Two findings from these arms did turn out to matter, and both are reported in
the main results rather than here, because they are about the arms themselves
rather than about refinement:**

* **§3.9, compactness.** The `bb1.0` arms are the least compact structures in
  the benchmark (Rg/L^0.38 = 2.86-2.88 against crystal 2.34), and `bb1.0/lat0.5`
  carries the largest raw patch count anywhere (9.62, above AFDB's 8.67). Once
  patch count is adjusted for compactness, that arm's advantage disappears and
  `bb1.0/lat0.1` becomes the *worst* arm in the whole table (-4.67 below the
  natural trend). **Backbone noise inflates the headline metric through
  geometry, not composition.** Note also that at Rg 2.88 these arms sit just
  inside gate V3's ceiling of 3.00 — a band I argued for widening, so the cost
  of my own correction is that it admits these arms; the right remedy is the
  Rg-adjusted metric, not re-narrowing V3.
* **§3.8, SAP.** `bb1.0/lat0.5` reaches SAP_max 1.095 against a natural ceiling
  of 1.433 — nominally inside, but its CI is [0.481, 1.995] and crosses the
  ceiling, so at n = 8 it is **not shown to stay inside the natural range**.
  This is the one arm where the SAP answer could still go against us.

**Recommendation to Agent 3 / the coordinator: the `bb1.0` arms are now
load-bearing for two separate conclusions and both are underpowered. If they
are going to appear in the paper they need three seeds and n >= 24.** Re-run
`a5_refine.py --refiners $R` and `a5_sap.py --refiners $R` once they do;
`load_sources()` already reads that file, so no code change is needed.

---

## 6. OpenMM: the cost/benefit assessment, and why it was declined

The brief allowed a relaxation (not just repacking) baseline if worth it.
Measured after FASPR, against natural references:

| defect a minimiser could fix | after FASPR | crystal | AFDB |
|---|---|---|---|
| clashes / residue | 0.0083 | 0.0050 | 0.0012 |
| worst sc bond deviation (A) | 0.032 | 0.085 | 0.020 |
| worst sc angle deviation (deg) | 4.23 | 11.78 | 5.56 |
| CA-CA mean / sd (A) | 3.824 / 0.024 | 3.801 / 0.081 | 3.840 / 0.041 |

Side-chain bond and angle deviations and backbone CA-CA geometry are **already
at or better than the crystal population**. The only residual is 0.003 clashes
per residue above crystal — roughly one marginal contact per three proteins. A
restrained minimisation would be optimising quantities already past their
natural values, at the cost of a new dependency and minutes per protein
instead of 0.043 s. And it could not help where it matters: minimisation
changes neither identity nor, under restraints, the backbone. **Declined, with
the numbers above as the justification.** Revisit if a future arm exposes a
defect both repackers leave behind.

---

## 7. Reproduce

```bash
# FASPR, from its own fresh untrusted-download directory
cd vendor/faspr_dl/FASPR-master && /usr/bin/g++ -w -O3 -ffast-math -o FASPR src/*.cpp && cd -

# PyRosetta (academic/non-commercial; public wheel, no credentials)
curl --http1.1 -C - -o pyrosetta-2026.48+release.d8de4b42f1-cp311-cp311-macosx_12_0_arm64.whl \
  https://graylab.jhu.edu/download/PyRosetta4/archive/release/PyRosetta4.Release.python311.m1.wheel/pyrosetta-2026.48+release.d8de4b42f1-cp311-cp311-macosx_12_0_arm64.whl
.venv/bin/python -m pip install --no-deps pyrosetta-2026.48*.whl   # keep the PEP-427 filename

R=none,faspr,greedy,rosetta,project,project_polar,project_faspr

.venv/bin/python scripts/a5_refine.py --validate --refiners faspr,rosetta   # pipeline gate
.venv/bin/python scripts/a5_refine.py --ca-check --refiners faspr,rosetta,greedy  # designability invariance
.venv/bin/python scripts/a5_refine.py --refiners $R --jran 0                # generated arms
.venv/bin/python scripts/a5_refine.py --reference --refiners $R --jran 0    # crystal + AFDB
.venv/bin/python scripts/a5_refine.py --packer-variance                     # Rosetta packer noise

# SAP: build the reference denominators, validate, then score every arm + V6
.venv/bin/python scripts/a5_sap.py --build-ref --n 105
.venv/bin/python scripts/a5_sap.py --validate
.venv/bin/python scripts/a5_sap.py --refiners $R --jran 0 --all-radii

.venv/bin/python scripts/a5_report.py          # sections 4b (SAP) and 4c (Rg)
.venv/bin/python scripts/a5_filtered.py --dry-run   # Task 2, until Agent 2 lands
```

Outputs: `results/a5_proteins.parquet` (per protein, every arm x refiner, with
a `bank` column per protocol 9f), `results/a5_residues.parquet`,
`results/a5_sap.parquet` (SAP at R = 5/10/15 plus V6), `results/a5_sap_reference.csv`
(the SAP denominators, auditable), `results/a5_sap_validation.parquet` (controls
C1-C7), `results/a5_packer_variance.parquet`, `results/a5_*_validation.parquet`.

**Rosetta determinism.** The packer is a simulated-annealing search and was
non-deterministic in my first committed rows: two calls on identical input
differed by up to **3.3 A** in side-chain coordinates. It is now initialised
with `-constant_seed -jran N` *and* re-seeded per protein with
`init_random_generators`, so a protein's result does not depend on how many
preceded it; verified max difference 0.0 across repeat calls. Any Rosetta
number predating commit `fd9891e` carried unreported sampling variance.

`vendor/faspr_dl/` is **not** in `.gitignore` and is **not** committed (4.4 MB
zip + 13 MB rotamer library + sources). The coordinator may want to add
`vendor/faspr_dl/` next to the existing `vendor/proteinmpnn/` line; I did not
edit `.gitignore` because it is outside my namespace.

---

## 8. Caveats, stated plainly

- **Designability is not re-measured, and does not need to be.** It is Agent
  2's pipeline and gate (now passing: scTM ~0.98 on 12 known structures). For
  this arm specifically it is not merely unmeasured but **provably invariant**:
  `compare()` scores CA coordinates, the sequence is identical, and max CA
  displacement is 5e-4 A. B2's designability equals B1's.
- **n = 30 per arm** meets V5 but is underpowered for the P(patch >= 6)
  endpoint after Bonferroni correction. Fisher on 6/30 vs 0/30 cannot reach
  alpha = 0.01 however good the method is.
- **P(largest >= 6) is threshold-fragile** and, more importantly, **was
  measured against the wrong comparator** (§3.5). Both are now protocol-wide:
  k = 3..10 with the threshold-free mean as headline, and the matched
  refinement-off control rather than B0.
- **One noise level, one length.** `sc_scale_noise = 1.0` at L = 128 only,
  because that is what was cached at three seeds. The premise "high noise costs
  quality" may be true at Agent 3's tuned setting even though it is not here.
- **Rosetta was not tuned.** Stock `ref2015`, no extra rotamers, no soft-rep
  prepack. Tuning it after seeing FASPR's numbers would be retrospective
  selection. Its H-bond cost (-21%) might shrink with `-ex1 -ex2`; if the
  coordinator wants the strongest possible Rosetta baseline, that is the
  obvious next step and it should be pre-registered.
- **Our 2.2 A clash metric disagrees with Rosetta's energy function.** Rosetta
  raises this count on crystals (0.0050 -> 0.0136). Part of "FASPR beats
  Rosetta on clashes" is a metric-definition effect, not a tool quality
  difference.
- **Aggregation risk rose, and SAP now quantifies how much** (§3.8). High
  noise takes exposed hydrophobic SASA from 429 to 1356 A^2, largest patch
  area from 168 to 366 A^2, and SAP_max from 0.187 to 0.597. All three remain
  below the crystal values (1718 / 438 / 0.667). But SAP is still a
  **construct-validated** measure here, not an experimentally validated one:
  no HIC data, no solubility assay and no sequence-based aggregation predictor
  is installed, so the controls in §3.8 establish that the implementation
  behaves correctly, not that the arms would behave correctly in a tube.
- **"Within the natural range" is doing real work in the SAP conclusion, and
  it is a weaker claim than it sounds.** It is not "optimal", and Ovo's
  wet-lab correlation is on clinical mAbs selected for developability. The
  honest framing is in §3.8's second limit and it should survive into the
  paper unsoftened.
- **The compactness adjustment (§3.9) uses a linear Theil-Sen fit** on 60
  natural proteins with a slope CI of [3.85, 8.63] — wide. The adjusted
  conclusions are robust to that range, but a larger natural reference set
  would tighten them, and the relationship need not be linear.
- **Gate V3 rejects real AFDB structures** (§3.1) — reported, now widened to
  [1.90, 3.00]. **Gate V6 rejects real crystals** for an unrelated reason
  (§3.8) — reported, with a fix. Both are the same class of error: a gate
  calibrated on generated structures and never tested against the natural
  population it implicitly claims to describe. Worth checking V1, V2 and V4
  the same way.
- **Agent 3's backbone-noise arms are n = 8, seed 0 only**, so they fail V5
  and everything derived from them is exploratory. They carry
  `bank = a3_samples.npz:exploratory` in every row. The SAP and compactness
  conclusions that depend on them are flagged as underpowered where they
  appear.

---

## 3.25 Does the chemistry gain survive conditioning on folding? Yes.

Section 3.24 exonerated the knob by showing that the design-to-refold
*inflation* in exposed apolar area goes non-significant in both arms once only
proteins that pass U1 and U2 are kept. That is a statement about an artifact
vanishing. It says nothing about whether the knob's *advantage* in surface
chemistry also vanishes under the same conditioning, and that advantage is the
project's entire thesis. This section settles it on folded coordinates at full
n: B0 90 structures across seeds 0-2 and 4-9, B1 100 across all ten, zero
skipped. Script `scripts/a5_chemgain.py`.

### The conditioning asymmetry, stated before any comparison

| arm | refolded | usable (U1&U2) | rate |
|---|---|---|---|
| `B0_default` | 90 | 83 | 92.2% |
| `highnoise_global_1.0` | 100 | 53 | 53.0% |

The two arms are not filtered at the same intensity. Comparing usable to usable
compares B1's best half against essentially all of B0, so if surviving
selection improves surface chemistry at all, that comparison favours B1 for a
reason having nothing to do with the knob. Everything below is reported in
three populations for that reason, and in a fourth that matches on quality
rather than on selection depth.

### The anchored result

Natural anchor 28.013 A^2/residue, log-log fit of per-residue exposed apolar
(C+S) area on L over 269 crystals, evaluated at L=128, arm and anchor
bootstrapped jointly. Usable-only:

| arm | n | per-res apolar | deviation from natural | |
|---|---|---|---|---|
| `B0_default` | 83 | 23.880 | -4.127 [-5.026, -3.271] | BELOW natural |
| `highnoise_global_1.0` | 53 | 27.319 | -0.680 [-1.611, +0.219] | indistinguishable |

**Among proteins that actually fold, eta_z=1.0 produces surface apolar exposure
indistinguishable from length-matched natural proteins, while default
La-Proteina remains significantly below it.** The price is 39 points of yield.

### B1 - B0 directly, where the anchor cancels

The natural anchor enters both arms' deviations identically, so it cancels
exactly in the difference. These intervals are free of the anchor's sampling
error, which makes the arm-vs-arm contrast better determined than either arm's
distance from natural.

| population | nB0 | nB1 | per-protein | paired seed cluster |
|---|---|---|---|---|
| all refolded | 90 | 100 | +6.680 [+5.333,+8.094] SIG | +6.554 [+4.749,+8.647] SIG |
| usable only (U1&U2) | 83 | 53 | +3.431 [+2.624,+4.221] SIG | +3.457 [+2.473,+4.481] SIG |
| each arm's top 53% | 48 | 54 | +4.082 [+3.277,+4.863] SIG | +4.127 [+3.184,+5.140] SIG |

Conditioning halves the raw gap, +6.68 to +3.43. That is section 3.24 showing
up here as it should: roughly half the unconditioned difference was the
foldability artifact. Half is artifact, half is real, and the real half is what
the thesis needs.

### Per seed, as standing format (amendment 59d)

Usable-only, B1 minus B0 by seed: +3.237, +4.750, +5.350, (no B0 at seed 3),
+3.782, +2.838, +1.480, +3.206, +3.900, +2.383. **9/9 positive**, and 9/9
positive in the other two populations as well (8/9 on `largest_patch_h6`).

The sd of the per-seed difference is 1.179 against an effect of 3.436. Seed
noise has been 2-3x the between-arm effect repeatedly in this project -- for the
*inflation*. It is a third of this effect. Those are different quantities and
the ratio does not transfer between them; I had been carrying it across without
checking, which is its own small version of the error this amendment exists to
prevent.

### Conditioning handled a second way: matched on quality, not on depth

Rank-matching equalises how hard each arm was filtered but not absolute
quality, since B0's top half folds better than B1's. Nearest-neighbour matching
on standardised (scTM, pLDDT), without replacement, caliper 0.5 sd, equalises
absolute quality instead: 24 pairs balanced at scTM 0.968/0.966 and pLDDT
83.7/83.4, paired difference **+2.899 [+1.593, +4.200] SIG**. Stable across
calipers: +3.609 (0.1, n=6), +3.492 (0.25, n=16), +2.899 (0.5, n=24), +2.701
(1.0, n=26), +2.747 (2.0, n=35).

The gain shrinks monotonically as quality is equalised more strictly -- 6.68
unconditioned, 4.08 rank-matched, 3.43 usable-only, 2.90 quality-matched -- so
part of it is quality-linked, and within B0 better-folded proteins carry *less*
exposed apolar area. It does not vanish at any point in that sequence.

### It is not one metric

Usable-only B1 minus B0, all SIG, per-seed signs in brackets:
`hpatch_sc_frac` +0.071 [9/9], `wsurf_ratio` +0.202 [9/9], `wexp_per_res`
+0.037 [9/9], `largest_patch_h6` +1.250 [8/9], `sap_max` +0.374 [9/9].

### It passes my own null test -- the first positive claim here that does

Amendment 24 established that a randomly permuted sequence outscores a crystal
on every exposed-hydrophobic metric, so "more" is not "better" and a metric
that overshoots the natural value is moving toward a non-folding object. That
rule killed the headline once; applying it only to results I dislike would make
it not a rule. Reference is **crystal**, not AFDB -- AFDB sits between crystal
and null on all of these, which is itself the inflation.

| metric | B0 | B1 | natural | null | verdict |
|---|---|---|---|---|---|
| `apolar_pr` | 23.880 | 27.319 | 28.013 | - | toward natural, 83% of gap closed |
| `hpatch_sc_frac` | 0.372 | 0.443 | 0.437 | 0.548 | lands ON natural (overshoot 5% of the natural-null gap) |
| `wsurf_ratio` | 0.401 | 0.603 | 0.656 | 0.999 | toward natural, 79% closed |
| `wexp_per_res` | 0.074 | 0.111 | 0.127 | 0.188 | toward natural, 70% closed |
| `largest_patch_h6` | 3.386 | 4.642 | 5.900 | 7.217 | toward natural, 50% closed |
| `sap_max` | 0.183 | 0.557 | 0.667 | 1.122 | toward natural, 77% closed |

Nothing overshoots. **U5** (SAP_max in [0.143, 1.433]), usable-only: B1 53/53,
B0 44/83.

### Two bugs of my own, both the same shape

Common support defined as the overlap of the two arms' min-max ranges collapsed
to three proteins on a thin sample; min and max are the two least stable
statistics available and I should not have reached for them. And the
admissibility check *inferred* the null's direction from a value that is NaN
for `apolar_pr`, so the comparison silently took the wrong branch and reported
my strongest metric as inadmissible. The direction is now asserted rather than
inferred. Both were caught by reading the output instead of the intent.

### For continuity with the frozen numbers

| arm | side | n | deviation from natural |
|---|---|---|---|
| `B0_default` | GENERATED | 90 | -4.286 [-5.187, -3.426] BELOW |
| `B0_default` | FOLDED | 90 | -3.625 [-4.596, -2.640] BELOW |
| `highnoise_global_1.0` | GENERATED | 100 | -0.517 [-1.413, +0.341] indistinguishable |
| `highnoise_global_1.0` | FOLDED | 100 | +3.051 [+1.694, +4.444] ABOVE |

B1's unconditioned folded value sits *above* natural; conditioned it returns to
indistinguishable. That is the inflation and its removal, visible in one table.

---

## 3.26 `rep_hyd6` patch survival, re-checked on all three seeds: it holds

My section 3.22 survival figures were seed 0, n=10. `a2_pred_rep_hyd6.npz` now
holds 30. I checked this by anticipating a fifth instance of my own seed-0
error rather than by being caught out, and did not find one.

| | n=30, seeds 0-2 | seed 0 alone |
|---|---|---|
| fraction still exposed | 0.873 [0.840, 0.904] | 0.862 |
| protected-pair distance correlation | 0.923 [0.858, 0.974] | 0.967 |
| median abs delta of those distances | 0.59 A [0.41, 0.81] | 0.38 A |
| fraction of near pairs still near | 0.906 [0.837, 0.962] | 0.944 |
| cluster Jaccard | 0.883 [0.789, 0.960] | 0.900 |
| pLDDT at protected positions | 80.8 [77.1, 84.0] | 84.3 |

Seed-level spread is small: sd of the per-seed still-exposed means is 0.010,
range 0.862 to 0.879.

One honest qualification. Geometric fidelity does decline across the three
seeds -- distance correlation 0.967, 0.913, 0.889 and median abs delta 0.38,
0.58, 0.81 A -- tracking confidence at the protected positions (pLDDT 84.3,
83.1, 75.0). Seed 0 was the most confident of the three, so the original
figures were the optimistic end of a narrow range rather than its middle. Small,
in the same direction as every other seed-0 result, and worth stating even
though it changes nothing.

Four of the five weakest proteins are flagged by their own pLDDT at the
protected positions (68.8, 57.7, 57.4, 50.0 against an arm mean of 80.8). The
fifth remains `s0_01_m0`, Jaccard 0.000 at pLDDT 82.4 -- the one failure not
predictable from confidence, detectable only from its own distance correlation.
