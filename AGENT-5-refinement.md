# Agent 5 — arm B2: established structural refinement after high-noise sampling

Owner: Agent 5. Branch `latent-knob`. Protocol: `PROTOCOL-benchmark.md`
(read in full; not modified).

Scripts: `scripts/a5_refine.py`, `scripts/a5_report.py`.
Data: `results/a5_proteins.parquet` (616 protein-arm rows),
`results/a5_residues.parquet` (87,104 residues), `results/a5_summary.parquet`,
`results/a5_faspr_validation.parquet`, `results/a5_rosetta_validation.parquet`.

---

## 0. Headline

**Two recognised repackers were obtained and validated: FASPR (built from
source) and the Rosetta packer via PyRosetta. Both work. Neither rescues arm
B2, and the reason is structural rather than statistical.**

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

All eight generated arms **PASS V1–V5** (n = 30 >= 24 each).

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
natural values would be failed by it. Reported, not acted on.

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
4. **The high-noise diversity gain does not itself survive correction at this
   n.** 6/30 vs 0/30 is Fisher p = 0.0237 against a corrected alpha of 0.01.
   This is a power problem that applies to arms B1 and B3 equally, not a
   refinement problem.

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
- **The real threat to the project is arm B4, not B2.** ProteinMPNN redesign
  *does* change identity, and on cached numbers
  (`results/correction_noise.parquet`) it reaches `surf_ratio` 0.583 and
  P(patch >= 6) = 0.3 on the **default-noise** backbones — a stronger diversity
  result than `noise_global_1.0` achieves, without raising noise at all.
  Agents 1 and 3 own that comparison; Agent 5 flags it as where the
  abandonment rule is most likely to bite.

---

## 5. Exploratory: Agent 3's backbone-noise arms

`results/a3_samples.npz` is **seed 0 only, n = 8 (n = 2 at L = 64)**, so these
arms fail gate V5 and nothing below is a claim. They are included because they
are the one place where the B2 premise could become true: a repacker cannot fix
a backbone, so if backbone noise is what breaks quality, refinement is
powerless by construction.

What the exploratory rows show: FASPR and Rosetta reduce clashes significantly
on every a3 arm (-0.021 to -0.037 per residue), exactly as on the main arms,
and leave largest patch unchanged in every case. The `bb0.5` arms are the
interesting ones and are too small to read — `a3_bb0.5_lat0.1_L128/rosetta`
shows P(patch >= 6) = 2/8 at Fisher p = 0.0398, not significant, and
`a3_bb0.5_lat1_bbscore1_L64` has n = 2. **Recommendation to Agent 3 / the
coordinator: if the tuned arm uses backbone noise, re-run
`a5_refine.py --refiners none,faspr,rosetta,greedy` once it has three seeds and
n >= 24.** `load_sources()` already reads that file, so no code change is
needed.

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

.venv/bin/python scripts/a5_refine.py --validate --refiners faspr,rosetta   # pipeline gate
.venv/bin/python scripts/a5_refine.py --ca-check --refiners faspr,rosetta,greedy  # designability invariance
.venv/bin/python scripts/a5_refine.py --refiners none,faspr,greedy,rosetta  # generated arms
.venv/bin/python scripts/a5_refine.py --reference --refiners none,faspr,greedy,rosetta
.venv/bin/python scripts/a5_report.py
```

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
- **P(largest >= 6) is threshold-fragile here** (§3.5). This is the single most
  important methodological finding for the other agents.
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
- **Aggregation risk rose and this is not assumed to be good.** High noise
  takes exposed hydrophobic SASA from 429 to 1356 A^2 and largest patch area
  from 168 to 366 A^2. Both remain *below* crystal (1718 / 438) and well below
  AFDB (2691 / 754), so the arm does not overshoot into the aggregation-prone
  regime on these proxies — but these are structural proxies only, no
  sequence-based aggregation predictor is installed, and "closer to natural" is
  an assumption about desirability, not a measurement of it.
- **Gate V3 rejects real AFDB structures** (§3.1). Reported, not acted on.
