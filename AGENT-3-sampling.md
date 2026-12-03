# Agent 3 — sampling baselines: the two inference-noise knobs

Owner: Agent 3. Scope: make the **existing-method** baseline as strong as it
can be, so the proposed method has a hard bar. Arms **B0** (shipped default)
and **B1** (tuned noise) of `PROTOCOL-benchmark.md` section 4 are delivered
here.

Everything below follows `PROTOCOL-benchmark.md` without modification:
seeds 0/1/2, L=128 primary and L=200 secondary, n=8 per (arm, seed) = 24 per
arm, protein-level bootstrap with 4000 draws, Bonferroni over the arms
compared, validity gates V1–V5.

Files: `scripts/a3_gen.py` (generation), `scripts/a3_metrics.py` (per-protein
metrics), `scripts/a3_analyze.py` (statistics), `results/a3_samples.npz`
(coordinates + sequences, keyed `arm|L<len>|s<seed>|{X,aa,z,ca,m}`),
`results/a3_noise_sweep.parquet` (one row per protein),
`results/a3_arm_config.json` (the *realised* inference config of every arm).

## 0. What is being swept, and what is not

Two independent knobs, both shipping at 0.1:

| knob | config path |
|---|---|
| backbone | `model.bb_ca.simulation_step_params.sc_scale_noise` |
| latent | `model.local_latents.simulation_step_params.sc_scale_noise` |
| | |
| also reachable | `sc_scale_score`, `t_lim_ode`, `gt.{mode,p,clamp_val}` |

Each override is asserted after mutation inside `a3_gen.py::apply_spec`, and
the realised config of every arm is dumped to `results/a3_arm_config.json`.

**Guidance is not swept, and this costs nothing to establish.** The realised
`args` for every arm are `guidance_w = 1.0` (guidance off) and
`ag_ratio = 0.0`. Reading upstream rather than running it:
`proteinfoundation/proteina.py::predict_for_sampling` asserts
`"cath_code" in batch or "x_motif" in batch` on the `ucond` branch, so CFG
with this unconditional checkpoint raises immediately; and the `ag` branch
that autoguidance would need does not exist in that function at all
(`TODO: Need to update to include autoguidance again`), on top of
`ag_ckpt_path: null`. Guidance is structurally unavailable here, not merely
untuned. Zero samples spent.

## 1. Pre-registered sweep design (written before the numbers)

1. **Coarse screen, seed 0 only**: a 3x3 grid, backbone in {0.1, 0.5, 1.0} x
   latent in {0.1, 0.5, 1.0}, n=8, L=128. This is reported *before* any finer
   sweep is run.
2. **Fine sweep, seed 0 only**, in whichever direction the coarse screen
   indicates, including the possibility that the answer is "the default is
   already near-optimal".
3. **Freeze B1** — write the configuration into this file — and only then run
   seeds 1 and 2 for B0 and B1.
4. **L=200 secondary check** of the frozen B0/B1 pair.

Tuning uses seed 0 only. The frozen configuration is recorded in section 4
below *before* the final seeds were generated. No cell is selected post hoc
across all three seeds.

## 2. Pre-registered selection rule for B1 (written before any sweep number)

I do **not** own designability (Agent 2 does, and it may not be ready), so I
cannot select B1 on the protocol's primary quality metric. Choosing a cell by
"most diversity" alone would hand the project a baseline that is strong on the
diversity axis and silently broken on the quality axis — the opposite of my
job. So the rule is fixed in advance and is deliberately conservative:

1. **Eligibility.** The cell must pass V1–V4 on its seed-0 n=8 sample
   (V5 is a final-numbers gate, n=24). In addition, as a standing-in-for-
   designability physical guard, the near-clash rate (heavy-atom pairs < 3.0 A
   per residue) must not exceed **1.25x** the shipped default's.
2. **Objective.** Among eligible cells, maximise `surf_ratio` — the continuous
   form of the deficit this project is about. It is used rather than
   P(largest >= 6) because at n=8 a binary metric has almost no resolution;
   P(largest >= 6) is the *reporting* primary, not the *tuning* objective.
3. **Parsimony tie-break.** Among eligible cells whose mean `surf_ratio` is
   at or above the 95% bootstrap lower bound of the best cell, take the one
   with the smallest total noise `bb + lat`. Rationale: noise is known from
   the literature to buy diversity by spending designability, so where two
   cells are statistically indistinguishable on the objective, the lower-noise
   one is the safer baseline. Every cell discarded this way is reported.
4. Then **freeze**, write the config into section 4, and only then run seeds
   1 and 2.

Note on reproducibility, inherited from `NOTES-local.md`: this is an SDE
sampler and float nondeterminism under a different thread count can flip a
minority of samples (2/8 observed historically). Everything here was run at
`OMP_NUM_THREADS=MKL_NUM_THREADS=6` as the protocol requires; seeds pin the
design, not bit-exactness.

## 3. Coarse screen: the 3x3 grid on seed 0 (reported before the fine sweep)

n=8 per cell, L=128, seed 0, 72 proteins, 400 steps. Measured cost
**32.7–46.6 s/sample** (mean 41.7), the spread being contention from the other
agent holding the second lock slot. Total 46 min of wall clock for the grid.

`area` is the largest exposed hydrophobic patch in A^2, `expSASA` total exposed
hydrophobic SASA, `chi1H` the 3-state chi1 rotamer entropy in bits, `TVD` its
total variation distance from AFDB, `nclsh` near-clashes (<3.0 A) per residue.

| bb | lat | P(>=6) | largest | area A^2 | expSASA | surf_ratio | chi1H | TVD | caSd | clash | Rg/L^.38 | mean RSA | gates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.1 | 0.1 | 0.000 | 2.62 | 203 | 635 | 0.182 | 1.197 | 0.086 | 0.032 | 0.028 | 2.13 | 0.289 | PASS |
| 0.1 | 0.5 | 0.125 | 3.12 | 278 | 967 | 0.361 | 1.166 | 0.094 | 0.032 | 0.035 | 2.12 | 0.283 | PASS |
| 0.1 | 1.0 | 0.250 | 4.62 | 350 | 1471 | 0.496 | 1.256 | 0.063 | 0.034 | 0.034 | 2.12 | 0.280 | PASS |
| 0.5 | 0.1 | 0.125 | 3.50 | 302 | 880 | 0.259 | 1.196 | 0.093 | 0.021 | 0.042 | 2.37 | 0.317 | PASS |
| 0.5 | 0.5 | 0.375 | 4.62 | 364 | 1418 | 0.470 | 1.272 | 0.064 | 0.022 | 0.023 | 2.37 | 0.307 | PASS |
| 0.5 | 1.0 | 0.500 | 5.12 | 413 | 1597 | 0.532 | 1.314 | 0.050 | 0.029 | 0.035 | 2.33 | 0.308 | PASS |
| 1.0 | 0.1 | 0.250 | 4.38 | 469 | 1200 | 0.398 | 1.254 | 0.079 | 0.027 | 0.030 | **2.88** | 0.374 | **FAIL V3** |
| 1.0 | 0.5 | 0.500 | 9.62 | 895 | 2162 | 0.640 | 1.309 | 0.050 | 0.033 | 0.026 | **2.86** | 0.356 | **FAIL V3** |
| 1.0 | 1.0 | 0.750 | 14.00 | 1258 | 2781 | 0.723 | 1.363 | 0.049 | 0.029 | 0.030 | **2.78** | 0.347 | **FAIL V3** |

References: `surf_ratio` crystal 0.59 / AFDB 0.65; P(largest>=6) crystal 0.378
/ AFDB 0.656; largest patch area crystal 436 A^2 [366, 513] / AFDB 847
[705, 997] (`scripts/a3_reference.py`, and it is uncorrelated with chain
length, r = -0.06); chi1 entropy crystal 1.448 / AFDB 1.373 bits.

### 3.1 The backbone row at 1.0 is a trap, and the gate catches it

The `bb=1.0` row looks like the best result on every diversity metric —
P(>=6) = 0.750, above AFDB's 0.656; largest patch 14 residues and 1258 A^2,
*above* the AFDB mean of 847. It is not a win. **Rg/L^0.38 is 2.78–2.88
against the pre-registered V3 window [1.95, 2.45]**: the chain has
decompacted, and the hydrophobics are "exposed" because the protein has come
apart, not because the surface chemistry improved. Total SASA rises from
8109 A^2 to 10332 A^2 across that column. Per the protocol this row is
reported as **failed** and its headline numbers do not count. It is recorded
here precisely so that no one later reads the 0.750 as an achievement.

### 3.2 The two knobs are NOT interchangeable — this is the main finding

Over the nine cells:

| | correlation |
|---|---|
| backbone noise vs Rg/L^0.38 | **+0.987** |
| latent noise vs Rg/L^0.38 | **-0.069** |
| backbone noise vs total SASA | +0.93 (8109 -> 10332 A^2) |
| latent noise vs total SASA | negative (8109 -> 7222 A^2) |

**The backbone knob is largely a compactness knob; the latent knob changes
surface chemistry at fixed compactness.** Per-protein OLS over all 72
proteins, `surf_ratio` as the dependent variable:

| model | bb coeff | lat coeff | Rg coeff | R^2 |
|---|---|---|---|---|
| ~ bb + lat | +0.270 (t=4.62) | +0.331 (t=5.66) | — | 0.436 |
| ~ Rg + lat | — | +0.344 (t=5.83) | +0.233 (t=4.45) | 0.427 |
| ~ Rg + bb + lat | +0.168 (t=2.04) | +0.338 (t=5.85) | +0.127 (t=1.73) | 0.460 |

So, answering the question directly: **yes, the backbone knob matters
independently of the latent knob** — but about 38% of its effect runs through
chain expansion (+0.270 falls to +0.168 once Rg is controlled for, t=2.04,
marginal), and it is capped at bb <= 0.5 by V3. The latent knob's coefficient
is completely unmoved by controlling for Rg (+0.331 -> +0.338), i.e. it has
**no expansion confound at all**. On the surface-area-normalised metric
(exposed hydrophobic SASA / total SASA) the same ordering holds: latent
t=8.22, backbone t=2.50.

The knobs are also roughly additive rather than interacting: within the
gate-passing region, latent noise explains surf_ratio with r=0.921 and Rg only
r=0.212.

### 3.3 What this implies for the fine sweep

The latent axis is the one worth pushing, because it is free of the expansion
artefact; the backbone axis is worth a cautious *small* addition, because at
bb=0.5 it does add real signal (+0.036 surf_ratio over bb=0.1 at lat=1.0) and
even *improves* CA-CA regularity (caSd 0.029 vs 0.034), but it is already at
Rg 2.33 of a 2.45 ceiling. Fine sweep, still seed 0 only:
`lat` in {1.5, 2.0} at bb=0.1; `bb` in {0.25, 0.35} at lat=1.0; and
bb=0.25/lat=1.5 as the joint point.

## 4. Coordination corrections applied (protocol amendments 9a, V6, metrics)

**4.1 One canonical bank.** `results/correction_samples.npz` is canonical for
B0 (30 proteins, seeds 0/1/2, n=10, L=128) per amendment 9a. Every row in
`results/a3_noise_sweep.parquet` now carries `bank` and `stage`:

| bank | stage | what it is |
|---|---|---|
| `correction_samples` | `canonical` | B0, and the eta_z=1.0 arm, on the footing Agent 2's designability runs against |
| `a3_samples` | `exploratory` | this agent's noise sweep — a **selection instrument only** |

`scripts/a3_analyze.py --bank` refuses to mix them. **No exploratory sweep
number in section 3 or 5 may be quoted as a benchmark number for B1.** The
frozen configuration is regenerated on the canonical footing in section 7.

One discrepancy to flag back: the canonical bank is **n=10 per seed = 30
proteins**, while the protocol's section 3 specifies n=8 per seed = 24. I have
generated B1's final numbers at **n=10 x 3 seeds = 30** so that the protein
count matches the canonical bank exactly, which also satisfies V5 (>= 24).

**4.2 Threshold-free metrics are primary.** The headline patch metric is now
the **mean largest-patch size**, with P(largest >= k) reported as a full sweep
over k = 3..10. The k=6 proportion appears only as one column of that sweep.

**4.3 Gate V6 measured, not assumed.** `pep_mean` = C(i)-N(i+1) mean and
`pep_frac_ok` = fraction within 0.1 A of 1.329 A are computed per protein and
gated. Both pass everywhere in this report, including at the noise levels that
fail V3 — raising inference noise does not touch bond lengths, because the
decoder emits them. Reported because it was measured, not because it was safe
to assume.

**4.4 Matched one-knob controls.** `a3_analyze.py` now reports, for every arm
(bb, lat), the difference against (0.1, lat) — isolating the backbone knob —
and against (bb, 0.1) — isolating the latent knob — in addition to the
difference against the shipped default. The factorial grid makes every one of
these comparators an arm I actually generated, not a reconstruction.

## 5. Where this grid overlaps La-Proteina's published settings, and where it does not

`sc_scale_noise` is their eta (confirmed: `rdn_flow_matcher.py:370`,
`std_eps = sqrt(2 * gt * sc_scale_noise * dt)`). Note it scales the noise
**variance**, so eta 0.1 -> 1.0 is a 10x variance change but only a **3.16x
amplitude** change — worth stating, because "eta = 1.0" sounds more violent
than it is.

Beyond the coordinator's audit of the paper (Appendix J.4 sweeps eta jointly
to (0.5,0.5) and (0.9,0.9); Table 1 pins eta_z = 0.1 and varies only the
backbone noise), the **shipped configs** settle the question independently.
Every noise setting upstream ships:

| upstream config | eta_x (bb) | eta_z (latent) |
|---|---|---|
| `inference_base.yaml` (our default) | 0.1 | 0.1 |
| `inference_ucond_notri_long.yaml` (LD3/800) | **0.15** | **0.05** |
| `validation_local_latents.yaml: temp_0_*` | 0.0 | 0.0 |
| `validation_local_latents.yaml: temp_035_only_ca` | **0.35** | **0.0** |
| `validation_local_latents.yaml: temp_035_all` | 0.35 | 0.35 |

The pattern is unmistakable: **in every setting upstream ships or reports,
eta_x >= eta_z.** They have a named config that isolates the backbone knob
(`temp_035_only_ca`, backbone 0.35 with the latents on plain flow matching at
zero noise); they have no config anywhere that raises the latent noise above
the backbone noise, and Table 1 never varies eta_z at all.

So, precisely:

- **Overlapping their published range:** my (0.5, 0.5) cell is their J.4 point
  exactly; (1.0, 1.0) sits just past their (0.9, 0.9); and my whole
  `lat = 0.1` column (bb = 0.1, 0.5, 1.0) reproduces the structure of Table 1
  and the spirit of `temp_035_only_ca`.
- **Outside it:** every cell with eta_z > 0.1, and in particular the entire
  region **eta_z > eta_x**. The single most important such setting is
  **raising the latent noise alone with the backbone left at its default** —
  a setting that appears in none of their configs and none of their tables.

That is where the result lives, and it is not a lucky corner: section 3.2
shows the latent axis is the *only* one of the two that is free of the
Rg-inflation confound, and section 3's regression shows it is also the
stronger of the two. The direction upstream never explored is the direction
that works.

### 5.1 The canonical-bank result that needs no new compute

B0 and the latent-only eta_z = 1.0 arm already exist on the canonical bank, so
this is a benchmark-grade comparison, not an exploratory one (30 proteins
each, seeds 0/1/2, L=128, Bonferroni alpha 0.05 for one comparison):

| arm | n | mean largest patch | area A^2 | expSASA | surf_ratio | chi1H | TVD | Rg | pep | gates |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 (0.1, 0.1) | 30 | 1.53 | 168 | 429 | 0.161 | 1.139 | 0.100 | 2.12 | 1.320 / 1.000 | PASS |
| (0.1, 1.0) | 30 | **4.33** | 366 | 1356 | 0.487 | 1.297 | 0.074 | 2.11 | 1.325 / 0.999 | PASS |

Mean largest patch **+2.80 [+2.07, +3.57]**, significant at the corrected
alpha, and threshold-free. `surf_ratio` 0.161 reproduces the protocol's
section 0 value exactly, which is the check that my metric code agrees with
the published pipeline.

The k-sweep shows exactly what the audit warned about — the effect is large
and well-resolved at small k and decays at k=6, so k=6 was the worst possible
place to have put the headline:

| | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 | k=9 | k=10 |
|---|---|---|---|---|---|---|---|---|
| B0 (0.1, 0.1) | 0.167 | 0.067 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| (0.1, 1.0) | **0.767** | **0.600** | **0.433** | 0.200 | 0.200 | 0.133 | 0.067 | 0.000 |

Rg is **2.12 vs 2.11** across this pair: the latent knob delivers all of this
at constant compactness. Contrast the bb=1.0 rows in section 3, which reach
bigger patches only by swelling to Rg 2.8.

## 6. A problem with my own pre-registered tie-break, declared before the fine sweep resolved it

Applying section 2's rule mechanically to the coarse grid:

- Eligible cells (V1–V4, V6, and near-clash <= 1.25x the default's 0.833/res —
  no cell violates that guard; the three bb=1.0 cells fail V3 and are out).
- Best eligible by `surf_ratio`: **(0.5, 1.0)** at 0.532, 95% LB 0.436.
- Parsimony set (eligible, `surf_ratio` >= 0.436), sorted by total noise
  `bb + lat`:

| cell | bb+lat | surf_ratio | mean largest patch | Rg/L^0.38 |
|---|---|---|---|---|
| (0.5, 0.5) | 1.0 | 0.470 | 4.62 | 2.368 |
| (0.1, 1.0) | 1.1 | 0.496 | 4.62 | **2.116** |
| (0.5, 1.0) | 1.5 | 0.532 | 5.12 | 2.332 |

So the rule as literally written picks **(0.5, 0.5)**, by a margin of 0.1 in
total noise over (0.1, 1.0).

**That tie-break is wrong, and I am saying so rather than quietly swapping
it.** Its distance metric `bb + lat` assumes one unit of backbone noise costs
the same as one unit of latent noise. Section 3.2 — measured after the rule
was written — shows they are not commensurable: backbone noise moves Rg
(+0.987 correlation) and latent noise does not (-0.069). (0.5, 0.5) sits at
**Rg 2.368 against the V3 ceiling of 2.45**, on 8 proteins; (0.1, 1.0) sits at
2.116 with the same mean patch size and a *higher* `surf_ratio`. A baseline
one seed away from failing a validity gate is a bad baseline, and V3
compliance has to hold on the final 30 proteins, not on the 8 used to tune.

What I am **not** changing: the objective (maximise `surf_ratio` among
eligible cells) and the requirement to freeze before final numbers. What I am
doing instead of trusting either reading: carrying **both** candidates to the
canonical footing and letting the pre-registered gate decide at n=30. If
(0.5, 0.5) passes V3 on 30 proteins and still beats (0.1, 1.0), it becomes B1
— that is my own rule's answer and I will take it. If it drifts over 2.45, it
is disqualified and B1 is (0.1, 1.0).

## 7. Fine sweep on the latent axis — and the tie-break problem dissolves

Still seed 0, n=8, L=128. Measured 43.9–48.0 s/sample. The pre-registered
fine cells were `lat` in {1.5, 2.0} at bb=0.1, `bb` in {0.25, 0.35} at
lat=1.0, and the joint point (0.25, 1.5).

Full sweep, with `nclx` = near-clash relative to the default (my designability
guard, ceiling 1.25x) and `elig` = passes V1–V4, V6 and that guard:

| bb | lat | mean largest patch | area A^2 | surf_ratio | 95% LB | chi1H | TVD | Rg | clash | nclx | elig |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.1 | 0.1 | 2.62 | 203 | 0.182 | 0.107 | 1.197 | 0.086 | 2.133 | 0.028 | 1.00 | yes |
| 0.1 | 0.5 | 3.12 | 278 | 0.361 | 0.225 | 1.166 | 0.094 | 2.123 | 0.035 | 1.00 | yes |
| 0.1 | 1.0 | 4.62 | 350 | 0.496 | 0.384 | 1.256 | 0.063 | 2.116 | 0.034 | 1.03 | yes |
| **0.1** | **1.5** | **6.38** | **508** | **0.687** | 0.616 | 1.294 | 0.058 | **2.099** | 0.035 | 1.10 | yes |
| 0.1 | 2.0 | 9.38 | 756 | 0.744 | 0.617 | 1.319 | 0.065 | 2.104 | **0.061** | 1.15 | yes |
| 0.25 | 1.0 | 5.50 | 399 | 0.563 | 0.419 | 1.273 | 0.064 | 2.138 | 0.038 | 1.06 | yes |
| 0.5 | 0.1 | 3.50 | 302 | 0.259 | 0.140 | 1.196 | 0.093 | 2.368 | 0.042 | 0.98 | yes |
| 0.5 | 0.5 | 4.62 | 364 | 0.470 | 0.398 | 1.272 | 0.064 | 2.368 | 0.023 | 1.07 | yes |
| 0.5 | 1.0 | 5.12 | 412 | 0.532 | 0.436 | 1.314 | 0.050 | 2.332 | 0.035 | 1.07 | yes |
| 1.0 | 0.1 | 4.38 | 469 | 0.398 | 0.273 | 1.254 | 0.079 | 2.879 | 0.030 | 0.85 | **no, V3** |
| 1.0 | 0.5 | 9.62 | 895 | 0.640 | 0.497 | 1.309 | 0.050 | 2.862 | 0.026 | 0.88 | **no, V3** |
| 1.0 | 1.0 | 14.00 | 1258 | 0.723 | 0.586 | 1.363 | 0.049 | 2.783 | 0.030 | 0.93 | **no, V3** |

Best eligible by the objective: (0.1, 2.0), `surf_ratio` 0.744, 95% LB 0.617.
Parsimony set (eligible, `surf_ratio` >= 0.617): **only (0.1, 1.5) and
(0.1, 2.0)** — both with the backbone knob at its shipped default.

**So section 6's problem evaporates.** The commensurability of `bb` and `lat`
in the tie-break no longer matters, because every candidate that survives the
objective has bb = 0.1. I did not have to adjudicate my own bad metric; the
data removed the need. Lowest total noise in the set is (0.1, 1.5).

The shape of the frontier, which is the thing worth reporting:

- **The latent axis does not saturate on diversity** through lat = 2.0:
  mean largest patch 2.62 -> 3.12 -> 4.62 -> 6.38 -> 9.38, monotone and
  accelerating. `surf_ratio` rises 0.182 -> 0.744.
- **It is free all the way up on compactness.** Rg/L^0.38 is 2.133, 2.123,
  2.116, 2.099, 2.104 — flat, and if anything slightly *more* compact than
  the default. Contrast the backbone axis: 2.133 -> 2.368 -> 2.879.
- **The physical cost appears at lat = 2.0, not before.** Clashes per residue
  are flat at 0.028–0.035 through lat = 1.5, then jump to 0.061 at lat = 2.0
  (still inside V2's 0.10, but doubled). Near-clash rises monotonically,
  1.00 -> 1.03 -> 1.10 -> 1.15. **lat = 1.5 sits on the knee.**
- **Rotamer diversity improves with it, not against it:** chi1 entropy 1.197
  -> 1.294 bits (crystal 1.448, AFDB 1.373) and TVD vs AFDB 0.086 -> 0.058.
  The noise is not just scattering side chains, it is moving the rotamer
  distribution *towards* the natural one.
- The backbone knob adds a small genuine increment on top of the latent knob
  at matched latent noise — (0.25, 1.0) reaches 0.563 against (0.1, 1.0)'s
  0.496 — but it is not needed to reach the frontier and it costs compactness.

### 7.1 The overshoot, which has to be flagged rather than claimed as a win

At lat = 1.5, `surf_ratio` is **0.687, above both references** (crystal 0.59,
AFDB 0.65), and at lat = 2.0 it is 0.744. This is no longer "recovering" the
natural level; past about lat = 1.3 it is **exceeding** it. The protocol
requires that recovering exposed hydrophobic patches be tested for raised
aggregation risk rather than assumed beneficial, so, plainly:

- Largest patch **area** at lat=1.5 is 508 A^2, which is still *inside* the
  natural range (crystal 436 [366, 513], AFDB 847 [705, 997]). On the metric
  the protocol names as the aggregation determinant, lat=1.5 looks natural.
- But composition-normalised surface hydrophobicity is above natural, and at
  lat=2.0 the patch area (756 A^2) approaches the AFDB mean while clashes
  double. **I would not describe lat=2.0 as a better protein than lat=1.5**,
  only as a higher score on a metric that has stopped pointing at quality.
- This is a reason to prefer the knee, and it is the second independent reason
  (after the pre-registered parsimony rule) that B1 is lat=1.5 and not 2.0.

## 8. FROZEN CONFIGURATION FOR BENCHMARK ARM B1

**Written before a single final number was generated.** The complete
pre-registered sweep is 14 cells on seed 0 (section 7 plus the two joint
cells). Best eligible cell by the objective: (0.1, 2.0), `surf_ratio` 0.744,
95% LB 0.617. Parsimony set: {(0.1, 1.5), (0.1, 2.0)}. Lowest total noise in
that set:

```
ARM B1  ("tuned noise", La-Proteina LD1 + AE1, unconditional)
  checkpoints          checkpoints/LD1_ucond_notri_512.ckpt
                       checkpoints/AE1_ucond_512.ckpt
  nsteps               400
  self_cond            True
  guidance_w           1.0      (guidance OFF; structurally unavailable, section 0)
  ag_ratio             0.0

  model.bb_ca.simulation_step_params.sc_scale_noise           0.1   <- SHIPPED DEFAULT
  model.local_latents.simulation_step_params.sc_scale_noise   1.5   <- THE ONE CHANGE

  everything else at inference_base.yaml defaults:
    sampling_mode              sc           (both branches)
    sc_scale_score             1.0          (both branches)
    t_lim_ode                  0.98         (both branches)
    t_lim_ode_below            0.02         (both branches)
    bb_ca.schedule             log, p=2.0        bb_ca.gt    1/t, p=1.0, clamp null
    local_latents.schedule     power, p=2.0      local_latents.gt  tan, p=1.0, clamp null
    bb_ca.center_every_step    True         local_latents.center_every_step  False
```

**B1 is a one-line change to the shipped config: the latent noise, and only
the latent noise, from 0.1 to 1.5.** The backbone knob stays at its default —
not because it does nothing (section 3.2 shows it does) but because what it
does is decompact the chain, and because it is not needed to reach the
frontier.

Arm **B0** is the shipped default, `(0.1, 0.1)`, and its benchmark numbers come
from the canonical bank `results/correction_samples.npz` per amendment 9a.

Final numbers below are computed on **seeds 0, 1, 2 at n=10 = 30 proteins**,
L=128, matching the canonical bank's protein count exactly. Seeds 1 and 2 had
never been generated at lat=1.5 before this point.

### 8.1 One more thing the joint cells showed: the knobs interact negatively

The two joint cells were pre-registered and they changed the picture, so they
are reported whether or not they flatter the conclusion:

| | lat=1.0 | lat=1.5 | change |
|---|---|---|---|
| bb = 0.1 | 0.496 | **0.687** | **+0.191** |
| bb = 0.25 | 0.563 | 0.550 | **-0.013** |

At the default backbone noise, raising the latent noise from 1.0 to 1.5 buys
+0.191 in `surf_ratio`. With the backbone noise raised to 0.25, the same
latent increase buys nothing. **Backbone noise blunts the latent knob at the
high end** — the two are not additive there, and the earlier "roughly
additive" reading from the coarse grid (section 3.2) holds only at low latent
noise. This is a further reason the best configuration leaves the backbone
knob alone, and it is a genuine interaction rather than a selection artefact,
since both cells were specified in advance.

## 9. FINAL NUMBERS for the frozen configuration — seeds 0, 1, 2, n=10, L=128

Generated after section 8 was written. 30 proteins per arm, matched seeds.
Measured **44.0 s/sample** (43.5 / 44.9 / 43.5 by seed). B0 and the lat=1.0
row are the canonical bank; B1 is the frozen config regenerated at the
canonical footing (same seeds, n, L and nsteps — only the npz differs, because
B1 cannot be written into another agent's bank). `a3_analyze.py` prints a
banner whenever those two files are crossed, and `--stage` prevents an arm's
canonical and exploratory proteins from being silently pooled.

Bonferroni over 2 non-baseline arms: **corrected alpha = 0.025**.

| arm | n | mean largest patch | area A^2 | expSASA | surf_ratio | chi1H | TVD | P(>=6) | CA-CA | caSd | clash | nclash | Rg | RSA | pep | gates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **B0** (0.1, 0.1) | 30 | 1.53 | 168 | 429 | 0.161 | 1.139 | 0.100 | 0.000 | 3.816 | 0.021 | 0.029 | 1.00x | 2.12 | 0.276 | 1.320 / 1.000 | **PASS** |
| (0.1, 1.0) | 30 | 4.33 | 366 | 1356 | 0.487 | 1.297 | 0.074 | 0.200 | 3.824 | 0.024 | 0.033 | 1.03x | 2.11 | 0.279 | 1.325 / 0.999 | **PASS** |
| **B1** (0.1, 1.5) | 30 | **8.67** | **706** | **1847** | **0.579** | **1.337** | **0.069** | 0.667 | 3.829 | 0.030 | 0.041 | 1.05x | **2.09** | 0.280 | 1.329 / 0.997 | **PASS** |

All of V1–V6 pass for B1, and they pass **on every seed separately**, not only
pooled — Rg 2.075 / 2.081 / 2.113, caSd 0.032 / 0.027 / 0.031, clash 0.036 /
0.044 / 0.043, RSA 0.275 / 0.281 / 0.286, peptide bond 1.328–1.330 with
99.4–99.9% in tolerance. Near-clash is 1.05x the default, far inside my 1.25x
designability guard.

B1 vs B0, protein-level bootstrap stratified by seed, 4000 draws, intervals at
the corrected alpha:

| metric | B0 | B1 | difference [97.5% CI] |
|---|---|---|---|
| **mean largest patch** (primary) | 1.53 | 8.67 | **+7.15 [+5.13, +10.17]** |
| largest patch area A^2 | 168 | 706 | +540 [+361, +819] |
| exposed hydrophobic SASA A^2 | 429 | 1847 | +1418 [+1207, +1664] |
| surf_ratio | 0.161 | 0.579 | +0.418 [+0.328, +0.506] |
| patches >= 3 | 0.17 | 2.30 | +2.13 [+1.70, +2.57] |
| chi1 rotamer entropy, bits | 1.139 | 1.337 | +0.198 [+0.149, +0.248] |
| chi1 TVD vs AFDB | 0.100 | 0.069 | -0.031 [-0.051, -0.013] |
| within-well chi1 sd, deg | 59.3 | 63.5 | +4.20 [+1.08, +7.25] |
| composition entropy, bits | 3.266 | 3.893 | +0.627 [+0.516, +0.739] |

Every one of these clears the corrected alpha. Mann-Whitney on the
threshold-free largest patch: p < 1e-4. The k-sweep, which is the honest form
of the patch claim:

| | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 | k=9 | k=10 |
|---|---|---|---|---|---|---|---|---|
| B0 (0.1, 0.1) | 0.167 | 0.067 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| (0.1, 1.0) | 0.767 | 0.600 | 0.433 | 0.200 | 0.200 | 0.133 | 0.067 | 0.000 |
| **B1 (0.1, 1.5)** | **1.000** | **0.967** | **0.833** | **0.667** | **0.500** | **0.467** | **0.333** | **0.267** |

B1 is above the AFDB reference at k=6 (0.667 vs 0.656) and above crystal at
every k up to 6. The effect is significant across the whole range rather than
at one cut.

### 9.1 Where the tuning estimate was wrong, which is the point of freezing

The seed-0 n=8 tuning run and the frozen 30-protein evaluation disagree, in
both directions:

| | tuning (seed 0, n=8) | final (seeds 0/1/2, n=30) |
|---|---|---|
| surf_ratio | 0.687 | **0.579** |
| mean largest patch | 6.38 | **8.67** |
| clash | 0.035 | 0.041 |

`surf_ratio` was **over**-estimated by 0.108 and the patch size
**under**-estimated by 2.3 at n=8. This is not regression to the mean in one
direction; it is just how wide n=8 is. Anyone who had quoted the tuning
numbers as B1's benchmark numbers would have been wrong by more than the
difference between crystal and AFDB. It also means the overshoot worry from
section 7.1 **largely dissolves**: B1's true `surf_ratio` of 0.579 sits just
*below* crystal (0.59) and well below AFDB (0.65), so B1 lands essentially at
the natural level rather than past it. The aggregation caveat still stands on
the area metric — 706 A^2 is above crystal's 436 and inside AFDB's
[705, 997] — so B1 is AFDB-like, not crystal-like, in patch area.

A second caveat on precision: between-seed spread is large. Mean largest patch
by seed is **5.40 / 8.80 / 11.80**. The direction is unambiguous (every seed is
far above B0's 1.53) but the point estimate 8.67 rests on three seeds and
should not be quoted to two decimals. Relatedly, seed 0 at n=10 gives 5.40
where seed 0 at n=8 gave 6.38 for the identical config: **the seed alone does
not pin the sample once n changes**, because the batch draw changes. Matched
comparisons therefore have to match n as well as seed, which is why B1 was
regenerated at n=10 rather than reusing the n=8 tuning run.

## 10. Secondary check at L=200 — the effect holds, and it is bigger there

Seed 0, n=8 per arm, L=200, frozen config unchanged. Measured **83.0
s/sample** for B0 and **112.0 s/sample** for B1 (the latter under a load
average of 28 while five other agents were running, so treat it as an upper
bound rather than a property of the configuration). Labelled exploratory: this
is a generalisation check at n=8, not a benchmark arm.

| arm | L | n | mean largest patch | area A^2 | expSASA | surf_ratio | chi1H | TVD | clash | Rg | RSA | pep | gates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 (0.1, 0.1) | 200 | 8 | 2.12 | 176 | 496 | 0.104 | 1.099 | 0.109 | 0.036 | 2.09 | 0.245 | 1.317 / 0.999 | PASS |
| B1 (0.1, 1.5) | 200 | 8 | **10.75** | **855** | 2678 | **0.651** | 1.339 | 0.062 | 0.056 | 2.07 | 0.249 | 1.331 / 0.996 | PASS |

Differences at L=200: mean largest patch **+8.63 [+4.88, +14.13]**,
`surf_ratio` **+0.547 [+0.416, +0.682]**, chi1 entropy +0.240 [+0.142, +0.340].
All gates pass for both arms.

Two things worth noting:

1. **The gain is larger at L=200 than at L=128** (+0.547 vs +0.418 in
   `surf_ratio`) — but mostly because **B0 is worse at L=200**: its
   `surf_ratio` falls 0.161 -> 0.104 and its mean RSA 0.276 -> 0.245. That
   matches the already-established finding that the deficit worsens with
   length. B1 is roughly length-stable (0.579 -> 0.651), so it closes a wider
   gap rather than performing better in absolute terms.
2. At L=200, B1's `surf_ratio` of 0.651 and patch area of 855 A^2 land almost
   exactly on the AFDB references (0.65 and 847 A^2). Its clash rate is 0.056
   against B0's 0.036 — the largest physical cost seen for the frozen config
   anywhere in this report, still well inside V2's 0.10, but the direction to
   watch if anyone pushes the latent knob further at long lengths.

## 11. The trade-off curve, stated plainly

On the clean axis (backbone at default), measured at L=128:

| eta_z | mean largest patch | area A^2 | surf_ratio | chi1H | TVD | Rg | clash | near-clash |
|---|---|---|---|---|---|---|---|---|
| 0.1 (B0) | 1.53 | 168 | 0.161 | 1.139 | 0.100 | 2.12 | 0.029 | 1.00x |
| 0.5 | 3.12 | 278 | 0.361 | 1.166 | 0.094 | 2.12 | 0.035 | 1.00x |
| 1.0 | 4.33 | 366 | 0.487 | 1.297 | 0.074 | 2.11 | 0.033 | 1.03x |
| **1.5 (B1)** | **8.67** | **706** | **0.579** | **1.337** | **0.069** | **2.09** | **0.041** | **1.05x** |
| 2.0 | 9.38* | 756* | 0.744* | 1.319* | 0.065* | 2.10* | 0.061* | 1.15x* |

(*seed-0 n=8 only; the 0.1 / 1.0 / 1.5 rows are 30 proteins.)

**The shape: diversity rises steeply and monotonically; compactness does not
move at all; the physical cost is flat until eta_z = 1.5 and then starts to
bite.** There is no quality/diversity trade-off visible *on the metrics I can
measure* until eta_z = 2.0, where clashes double. That is a real and slightly
uncomfortable finding — it means **the knee I selected is defined by a rising
clash rate, not by any measured loss of designability**, because designability
is Agent 2's and was not available to me. If designability degrades earlier
than clashes do, the right B1 is lower than 1.5, and the sweep in
`results/a3_noise_sweep.parquet` contains everything needed to re-pick without
regenerating anything.

## 12. Handoff: joining designability onto these exact proteins

`results/a3_samples.npz` stores every protein generated here, keyed
`<arm>|L<len>|s<seed>|<field>` with fields `X` (coords_ang, (n, L, 37, 3)),
`aa` (aatype, (n, L)), `z` (local latents, (n, L, 8)), `ca` (bb_ca in nm) and
`m` (mask). Row `idx` in `results/a3_noise_sweep.parquet` is the index along
the first axis, so a designability column joins on
`(arm, L, seed, idx)` with no re-generation.

The frozen B1 arm is `bb0.1_lat1.5_FINAL` at `L128`, seeds 0/1/2, 10 proteins
each. Agent 2 needs **the model's own sequence**, which is `aa` — not an MPNN
redesign — per the protocol's primary designability definition.

Reproducing B1 from scratch:

```bash
OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 .venv/bin/python scripts/a3_gen.py \
    --spec bb=0.1,lat=1.5 --L 128 --seeds 0,1,2 --n 10 --suffix _FINAL
OMP_NUM_THREADS=3 .venv/bin/python scripts/a3_metrics.py
.venv/bin/python scripts/a3_analyze.py --L 128 --seeds 0,1,2 \
    --bank correction_samples,a3_samples --stage canonical,final \
    --arms bb0.1_lat0.1,bb0.1_lat1,bb0.1_lat1.5_FINAL --final
```

Bit-exactness is not expected: this is an SDE sampler and `NOTES-local.md`
records that a different thread count flips a minority of samples. Everything
here ran at 6 threads.

## 13. Limitations, and what would change the answer

1. **No designability.** The single largest gap. B1 was selected on diversity
   subject to physical-validity gates and a near-clash guard, not on scTM.
   If scTM falls off between eta_z 1.0 and 1.5, B1 should be 1.0 — which is
   already measured on the canonical bank (section 5.1) and needs no new
   compute. This is the one result in this report that could reverse.
2. **Three seeds, and between-seed spread is large** (mean largest patch
   5.40 / 8.80 / 11.80). Direction certain, point estimate soft.
3. **n=8 tuning cells are noisy**, demonstrated rather than asserted: the
   frozen config's tuning estimate missed `surf_ratio` by 0.108 and patch size
   by 2.3 in opposite directions (section 9.1).
4. **The aggregation question is answered only by proxy.** B1's patch area of
   706 A^2 is AFDB-like, and no sequence-based aggregation predictor is
   installed, so "does this raise aggregation risk" remains open — exactly as
   the protocol instructs it be labelled.
5. **L=200 is n=8, seed 0 only.** A generalisation check, not an arm.
6. **The backbone knob was swept only to 1.0** and only jointly at
   {0.25, 0.35, 0.5}. Since it fails V3 at 1.0 and blunts the latent knob at
   0.25, I do not think finer backbone resolution would change B1, but it was
   not exhaustively mapped.

## 14. The coherent version of the result: B1 moves *toward* natural on every distributional metric

Checked rather than assumed, because "higher entropy = better" is not a safe
reading — composition entropy was compared against the natural populations
computed per protein from `results/audit_residues.parquet` and
`results/audit_afdb.parquet`:

| metric | B0 (0.1, 0.1) | **B1 (0.1, 1.5)** | crystal | AFDB | overshoot? |
|---|---|---|---|---|---|
| composition entropy, bits | 3.266 | **3.893** | 3.989 | 4.010 | no — approaches |
| chi1 rotamer entropy, bits | 1.139 | **1.337** | 1.448 | 1.373 | no — approaches |
| chi1 TVD vs AFDB | 0.100 | **0.069** | — | 0 by definition | no — decreases |
| surf_ratio | 0.161 | **0.579** | 0.59 | 0.65 | no — approaches |
| mean largest patch | 1.53 | **8.67** | 5.46 | 9.20 | past crystal, AFDB-like |
| largest patch area A^2 | 168 | **706** | 436 [366, 513] | 847 [705, 997] | past crystal, AFDB-like |

So the honest summary is **not** "noise buys diversity at the cost of
realism". On four of six distributional metrics B1 moves monotonically toward
the natural values and stops short of them; on the two patch-size metrics it
passes the crystal mean and lands in the AFDB range. Composition entropy
3.893 against crystal 3.989 and the theoretical maximum of 4.322 is the
cleanest case: B1 is not flattening the amino-acid distribution toward
uniform, it is moving it to roughly where real proteins sit.

This also retires the loose "overshoot" language in section 7.1, which was
based on the n=8 tuning estimate of `surf_ratio` = 0.687. The 30-protein value
is 0.579, below crystal. **The only genuine overshoot is patch size relative
to crystallographic proteins, and even that is inside the AFDB range** — so
the aggregation caveat is about being AFDB-like rather than about being
unnatural.

---

# OVERNIGHT (2026-12-03): parent backbones

## 15. B1 was redesignated to eta_z = 1.0 — my reversal condition fired

Section 13 limitation 1 said: *"If scTM falls off between eta_z 1.0 and 1.5,
B1 should be 1.0 — which is already measured on the canonical bank and needs
no new compute. This is the one result in this report that could reverse."*

Agent 2 then measured scTM_indexed **0.791 [0.724, 0.851] at eta_z=1.0**
against **0.635 [0.556, 0.718] at eta_z=1.5** — disjoint intervals. The
condition fired as written, so **B1 := eta_z 1.0, backbone 0.1** (amendment
20). The eta_z=1.5 configuration is retired.

Worth being clear about what this does and does not vindicate. The *selection*
was wrong: my pre-registered rule picked 1.5, and 1.5 is not the right answer.
What held up was the *declaration of the condition under which it would be
wrong*, written before the deciding quantity existed and in a domain I could
not measure. The sweep is also why the correction was free: eta_z=1.0 was
already on the canonical bank at n=30, so no regeneration was needed.

## 16. Parent manifest — `results/a3_parents.parquet` (deliverable 1)

60 parents: B0 (eta_z=0.1) and B1 (eta_z=1.0), 30 proteins each over seeds
0/1/2 at L=128, both on the canonical bank `results/correction_samples.npz`.
Columns: `arm, eta_z, eta_bb, seed, index, bank, stage, L, npz_key_X,
npz_key_aa, a2_arm, protein, ca_ca_mean, rg, rg_norm, sha256_16`.

**Verified, not assumed.** Per-protein Rg and CA-CA mean were recomputed from
the npz coordinates and matched against the values Agent 2 stored for the same
(arm, seed, index):

| arm | eta_z | Agent 2's label | matched | max abs dRg | max abs dCA-CA | verdict |
|---|---|---|---|---|---|---|
| B0 | 0.1 | `B0_default` | 30/30 | 8.0e-07 | 5.6e-07 | identical population |
| B1 | 1.0 | `highnoise_global_1.0` | 30/30 | 9.6e-07 | 5.3e-07 | identical population |

Agent 2's measurements on these exact parents: B0 scTM_indexed 0.932 / pLDDT
84.4; B1 scTM_indexed 0.778 / pLDDT 69.6. A `sha256_16` over
coordinates+aatype is published per protein so any agent can prove it holds
the same protein rather than a same-named one.

### 16.1 NAMING HAZARD — do not join on the string "B1"

In `results/a2_designability.parquet`:

| that file's `arm` | what it actually is | scTM |
|---|---|---|
| `B1_tuned_noise` | **the RETIRED B1**, eta_z = **1.5**, from `a3_samples.npz` | 0.635 |
| `highnoise_global_1.0` | **the CURRENT B1**, eta_z = **1.0**, canonical bank | 0.791 |

Anyone selecting `arm == "B1_tuned_noise"` tonight gets the retired
configuration and a 0.16 scTM penalty they did not ask for. The manifest
carries `a2_arm` so the join is explicit. **Index on
`(arm, seed, index)` from `a3_parents.parquet`.**

Loading a parent:

```python
man = pd.read_parquet("results/a3_parents.parquet")
z = np.load("results/correction_samples.npz", allow_pickle=True)
row = man.iloc[0]
X  = z[row.npz_key_X][row.index]    # (L, 37, 3) Angstrom
aa = z[row.npz_key_aa][row.index]   # (L,) aatype -- LD1's OWN sequence
```

## 17. Agent 5's "B1 noise" row is eta_z = 1.0 (deliverable 3) — no recompute needed

Checked three independent ways against `results/a5_b4.parquet`, arm `high`,
refiner `none`:

1. **Per-protein Rg match.** Agent 5's `rg` is the normalised Rg/L^0.38.
   Sorted against my manifest's `rg_norm` for B1: **max abs difference
   1.5e-07 across all 30 proteins.** Against the retired eta_z=1.5 arm the
   discrepancy is **0.067** — three orders of magnitude larger.
2. **surf_ratio.** Agent 5 reports 0.4871; canonical eta_z=1.0 is 0.487,
   retired eta_z=1.5 is 0.579.
3. **Population shape.** 30 proteins over seeds 0/1/2, matching the canonical
   bank rather than my n=8 seed-0 exploratory cells.

Its paired low-noise arm (`b0`, surf_ratio 0.1607) likewise matches canonical
B0's 0.161 at `rg_norm` precision 1.3e-07.

**Conclusion: `surf_ratio_free` 0.652 and the 73.6% gap-closure figure are
the eta_z = 1.0 arm, i.e. the current B1. The frontier's diversity end does
not need recomputing.** Amendment 20 can mark this verified.

## 18. The latent-noise frontier, now complete at n=30 (item 3, done early)

eta_z = 0.5 was generated on the canonical footing (seeds 0/1/2, n=10, L=128,
**34.1 s/sample**) and fills the gap between the default and B1. All four
points are now n=30 with matched seeds, backbone at 0.1:

| eta_z | n | mean largest patch | surf_ratio | area A^2 | chi1H | clash | Rg | gates | scTM_indexed (Agent 2) |
|---|---|---|---|---|---|---|---|---|---|
| 0.1 (B0) | 30 | 1.53 [1.23, 1.87] | 0.161 [0.117, 0.206] | 168 | 1.139 | 0.029 | 2.12 | PASS | **0.933** |
| **0.5** | 30 | **3.07 [2.63, 3.53]** | **0.320 [0.260, 0.380]** | **254** | **1.217** | **0.023** | **2.11** | **PASS** | not yet refolded |
| 1.0 (B1) | 30 | 4.33 [3.57, 5.13] | 0.487 [0.429, 0.543] | 366 | 1.297 | 0.033 | 2.11 | PASS | **0.791** |
| 1.5 (retired) | 30 | 8.67 [6.70, 11.50] | 0.579 [0.511, 0.647] | 706 | 1.337 | 0.041 | 2.09 | PASS | **0.635** |

eta_z=0.5 is well-behaved — it has the **lowest clash rate of any arm
measured** (0.023, below even the default's 0.029) and sits on a smooth
diversity curve. If a conservative parent is ever wanted, 0.5 is it.

**What this says about the new question.** The diversity jump from eta_z 1.0 to
1.5 is the largest on the curve: mean largest patch **doubles**, 4.33 -> 8.67,
and patch area nearly doubles, 366 -> 706 A^2. The steps below it are much
smaller (1.53 -> 3.07 -> 4.33). So if MPNN can absorb 1.5's designability cost
the way it absorbed 1.0's (0.778 -> 0.965), the prize is large and
disproportionately concentrated at exactly the point that was rejected.

## 19. Parent manifest extended — `results/a3_parents.parquet`

Now 120 rows and growing as the overnight arms land, with `stage`
distinguishing every population so no arm's proteins are pooled across stages:

| arm | eta_z | stage | L | n | bank |
|---|---|---|---|---|---|
| `B0` | 0.1 | canonical | 128 | 30 | correction_samples |
| `B1` | 1.0 | canonical | 128 | 30 | correction_samples |
| `eta0.5` | 0.5 | final | 128 | 30 | a3_samples |
| `eta1.5_old` | 1.5 | final | 128 | 30 | a3_samples |
| `B1_scaled` | 1.0 | final_scaled | 128 | 70 (pending) | a3_samples |
| `eta1.5_pilot` | 1.5 | pilot | 128 | 10 (pending) | a3_samples |
| `eta2.0_pilot` | 2.0 | pilot | 128 | 10 (pending) | a3_samples |

Every row carries `bank`, `stage`, `npz_key_X`, `npz_key_aa` and `sha256_16`.
B0/B1 remain verified identical to Agent 2's refolds at float32 precision.

## 20. eta_z = 1.5 at n=30 ALREADY EXISTS — no generation needed for that item

The eta_z=1.5 pilot I generated at 00:45 turned out to be a **bit-exact
duplicate** of an arm already on disk. Same spec, same seed, same n=10, so
**all 10 SHA-256 hashes over coordinates+aatype match exactly**:

```
FINAL  edc106174e4a9a75  6913f92559ebf769  2d4d586960b621c5 ...
PILOT  edc106174e4a9a75  6913f92559ebf769  2d4d586960b621c5 ...
```

So the ~7 minutes of pilot generation was redundant: `bb0.1_lat1.5_FINAL`
(the coordinator's `etaz1.5_a3bank`) has been sitting at **n=30, seeds 0/1/2,
L=128, canonical footing** since my first pass, when it was the frozen B1.
**Agents 4, 5 and 2 can start on all 30 eta_z=1.5 parents immediately** rather
than waiting for me to generate anything. `mpnn_etaz1.5` at n=7 is a subset of
these same proteins.

Two things salvaged from the redundancy:

1. **A bit-exact reproducibility record.** Same spec + same seed + same n at 6
   threads reproduced the population exactly. Combined with the earlier
   finding that seed 0 at n=8 differs from seed 0 at n=10, the rule is now
   demonstrated in both directions: **the triple (spec, seed, n) pins the
   sample; the seed alone does not.**
2. The manifest now carries a **`duplicate_of`** column computed by hashing
   every protein, so the 10 duplicate rows can never be pooled with their
   originals and silently double-count. Unique parents by eta_z:
   **0.1 -> 30, 0.5 -> 30, 1.0 -> 30, 1.5 -> 30.** It also carries `alias`
   for the coordinator's `etaz1.5_a3bank` naming.

The decisive spend therefore moved to **extending eta_z=1.5 to n=100** (seeds
3..9 at n=10, one sequence per backbone downstream so rows stay independent),
which is what the n~95 power analysis needs, and which is now queued ahead of
the eta_z=1.0 scaling. Each seed banks as it completes, so the 08:15 cutoff
cannot lose more than one seed's work.

**Generated in the expectation that it may lose.** Agent 2's measurement has
MPNN mutating 43.7% / 61.3% / 65.7% of residues at eta_z 0.1 / 1.0 / 1.5, so
higher parent noise gives the redesigner more room to erase exactly the
placements the noise created. If Agent 5's identity-free chemistry on
`mpnn_etaz1.5` washes out, eta_z=1.5 is the worse arm despite folding better,
and the simpler 1.0 wins. Scaling it is the right bet, not a prediction.

## 21. The eta_z dose-response: chemistry rises, compactness does not (the sampling claim)

This is the cleanest support for the project's sampling contribution, and it
rests on Agent 5's identity-free metrics over my four matched n=30 arms
(`results/a5_b4.parquet`, `results/a5_eta.parquet`, unrefined parents):

| eta_z | n | `surf_ratio_free` | identity-free largest patch | **Rg/L^0.38** | **backbone exposure frac** |
|---|---|---|---|---|---|
| 0.1 | 30 | 0.3789 [0.333, 0.423] | 3.97 [3.23, 4.77] | **2.122** [2.103, 2.142] | **0.5768** |
| 0.5 | 30 | 0.5421 [0.509, 0.571] | 5.90 [5.03, 6.83] | **2.110** [2.093, 2.126] | **0.5773** |
| 1.0 | 30 | 0.6521 [0.627, 0.677] | 7.67 [6.43, 8.97] | **2.111** [2.092, 2.129] | **0.5768** |
| 1.5 | 30 | 0.6942 [0.665, 0.727] | 9.47 [7.23, 13.03] | **2.090** [2.069, 2.111] | **0.5516** |
| crystal | 30 | 0.6954 [0.648, 0.745] | 11.10 [7.97, 14.70] | 2.337 [2.217, 2.472] | 0.6138 |
| AFDB | 30 | 0.8052 [0.768, 0.841] | 16.20 [13.20, 19.53] | 2.734 [2.542, 2.944] | 0.7174 |

Slopes per unit eta_z over 0.1 -> 1.5:

| quantity | change | slope |
|---|---|---|
| `surf_ratio_free` | 0.3789 -> **0.6942** | **+0.221** |
| identity-free largest patch | 3.97 -> **9.47** | **+3.87** |
| **Rg/L^0.38** | 2.122 -> **2.090** | **-0.021 (flat, if anything tighter)** |
| **backbone exposure fraction** | 0.5768 -> **0.5516** | **-0.017 (flat)** |

**The chemistry nearly doubles while compactness does not move.** `Rg/L^0.38`
goes *down* slightly, 2.122 -> 2.090, and the fraction of positions that are
backbone-exposed — computed from N/CA/C only, so no sequence can change it —
is **flat to slightly lower**, 0.577 -> 0.552. Both references are *less*
compact than every one of our arms (crystal 2.337, AFDB 2.734) and offer
*more* exposed positions (0.614, 0.717).

So the gain is not bought by inflating the protein and not bought by the
backbone offering more places to put hydrophobics. It is **pure placement on
an essentially fixed backbone geometry.** Set against section 3.2 — where the
backbone knob moved Rg with correlation **+0.987** and bought its patches by
decompacting to Rg 2.88 — the two knobs are now cleanly separated by
measurement rather than by argument:

- **eta_x (backbone noise): a compactness knob.** Buys the patch metric by
  expansion, fails V3 at 1.0, blunts the latent knob when combined.
- **eta_z (latent noise): a genuine surface-chemistry knob.** Monotone
  chemistry at flat Rg and flat backbone exposure, all gates passing at every
  dose measured.

And eta_z = 1.5 reaches `surf_ratio_free` **0.6942 against crystal's 0.6954** —
statistically indistinguishable from deposited crystal structures, and the
best raw surface chemistry anywhere in the study. That it is the best *parent*
and still the wrong arm for the *combination* is the subject of section 22.

### 21.1 A naming fix, before it misleads anyone

The canonical bank's key `noise_global_1.0` is **not** a both-knobs arm. It
sets `sc_scale_noise` on `local_latents` only, leaving `bb_ca` at its 0.1
default. **"global" means "at all timesteps"** — as opposed to the windowed
variant in `exp_correction_noise.py` — **not "both knobs".** Its true setting
is **eta_x = 0.1, eta_z = 1.0**. `results/a3_parents.parquet` now carries
`eta_x` and `eta_z` as separate explicit columns plus an `npz_key_note`
recording this, so the key name never has to be interpreted again.

## 22. Can `a3_gen.py` reproduce `noise_global_1.0`? Yes — the parameterisation is identical; only the thread count differs

Asked not to substitute silently, so here is the full comparison. The
canonical bank was written by `scripts/exp_correction_noise.py`; the new
parents come from `scripts/a3_gen.py`.

| | `exp_correction_noise.py` (canonical 30) | `a3_gen.py --spec bb=0.1,lat=1.0` |
|---|---|---|
| config field written | `model.local_latents.simulation_step_params.sc_scale_noise = 1.0` | **same field, same value** |
| `bb_ca` noise | untouched, so `inference_base.yaml`'s 0.1 | explicitly set to 0.1 — a **no-op**, and asserted |
| other knobs | all `inference_base` defaults | all `inference_base` defaults, dumped to `a3_arm_config.json` |
| checkpoints | LD1_ucond_notri_512 + AE1_ucond_512 | same |
| nsteps / L / n per seed | 400 / 128 / 10 | 400 / 128 / 10 |
| seeding | `fs.sample(..., seed=S)` -> `L.seed_everything(S)` | **same call, same mechanism** |
| **OMP/MKL threads** | **8** (`setdefault("OMP_NUM_THREADS", "8")`, line 50) | **6** under the protocol |

**So `bb=0.1,lat=1.0` IS `noise_global_1.0`** — one knob, same field, same
value, same integrator, same step count. The coordinator is right that
`bb0.1_lat1` as it appears in `results/a3_noise_sweep.parquet` is not
substitutable, but for a different reason than a parameterisation mismatch:
that arm label pools my **n=8 exploratory** seed-0 cell with the **canonical
30** (my `a3_metrics.py` maps the canonical `noise_global_1.0` onto the same
arm name), so it is a *label* collision across stages, not a different noise
setting. `stage` separates them and always has.

What does differ is the **realisation**, and I measured it rather than
assuming: the first 8 canonical seed-0 proteins and my n=8 seed-0 proteins
share **0/8** SHA-256 hashes. Two innocent causes, both already documented in
this project:

1. **Batch shape.** `torch.randn` is filled for the whole batch, so n=8 and
   n=10 draw different noise (section 9.1 — seed 0 at n=8 differs from seed 0
   at n=10 for an identical config).
2. **Thread count.** `NOTES-local.md` records that a different thread count
   flips a minority of samples through float reduction order, with 2/8
   diverging to different sequences.

The new banks are therefore generated at **OMP/MKL = 8, matching the canonical
bank's own setting**, with n=10 per seed, continuing the seed series. An
explicit equivalence test (`_EQ8`: seed 0, n=10, 8 threads, compared by hash
against the canonical seed-0 10) runs first, before any bank seed, so the
claim is tested rather than argued.

**Poolability.** Even if the hashes do not reproduce — and with threaded
reduction order they may not, since that is not purely a function of the
thread count — the new samples are **i.i.d. draws from the same generative
distribution**: identical model, identical noise scales, identical
integrator, different seeds. That is exactly what pooling across seeds already
assumes. Float-level nondeterminism changes which draw you get, not what is
being drawn from. The one thing it forecloses is bit-reproducibility, which
was never available here anyway.

One inhomogeneity recorded for honesty: **seed 3 of the eta_z=1.0 bank was
generated at 6 threads** (it was already in flight when I switched to 8);
seeds 4+ and all baseline seeds are at 8. This is the same class of
float-level difference that already separates the new samples from the
original 30, and it does not affect distributional identity.

### 22.1 Throughput and the number I can commit to

Measured per-sample costs tonight at L=128: **34.1 s** (eta_z=0.5, quiet
machine), **41.1 s** (eta_z=1.5 pilot), **43.6–44.9 s** (B1 final, contended).
Needed: 83 + 83 = **166 samples**, plus 10 for the equivalence test.

At 45 s/sample that is **132 minutes**; at a pessimistic 60 s/sample,
**176 minutes**. Starting ~01:10 against a **06:40** deadline leaves
3.3–4.3 hours of margin. **I am committing to the full n=113 per arm**, and
seeds bank individually so any overrun still delivers whole seeds rather than
a truncated one.

### 22.2 THE TEST PASSED EXACTLY — `max|bank - new| = 0.0`

Seed 0, n=10, batch 10, `--spec bb=0.1,lat=1.0`, OMP/MKL=8, against
`correction_samples.npz["noise_global_1.0_X"]`:

```
np.abs(bank - new).max()        = 0.0
per-protein max|d|              = [0.0] * 10
aatype all-identical per protein= [True] * 10
bit-identical (sha256)          = 10/10
```

**`a3_gen.py --spec bb=0.1,lat=1.0` reproduces `noise_global_1.0` bit for
bit.** This is a stronger result than comparing config fields one by one,
because bit-identity is *impossible* unless every one of them already agrees.
It therefore simultaneously rules out a mismatch in all of the fields flagged
as risks — and the realised config dumped from that run confirms them
directly:

| field | realised | matches `inference_base`? |
|---|---|---|
| `nsteps` | 400 | yes |
| `self_cond` | True | yes |
| `guidance_w` / `ag_ratio` | 1.0 / 0.0 | yes (guidance off) |
| `sc_scale_score` (both branches) | 1.0 | yes |
| `t_lim_ode` / `t_lim_ode_below` | 0.98 / 0.02 | yes |
| `gt.clamp_val` (both) | `None` | yes |
| `gt.p` (both) | 1.0 | yes |
| `gt.mode` | `1/t` (bb_ca), `tan` (latents) | yes |
| `schedule` | log p=2 (bb_ca), power p=2 (latents) | yes |
| `sc_scale_noise` | **0.1 bb_ca / 1.0 local_latents** | the one intended change |
| `center_every_step` | True (bb_ca), False (latents) | yes |

**Pooling the new samples with the 30 already refolded is safe.** Larger
batches and later seeds will not be bit-identical to anything — different RNG
stream — but they are draws from a configuration now proven identical.

This also retrospectively explains the 0/8 mismatch in section 22: that
comparison used an **n=8 batch at 6 threads** against an n=10 bank at 8
threads, so *both* nuisance factors were active. With batch size and thread
count matched, the generator is exactly reproducible. The project's rule
should therefore be stated as: **the quadruple (spec, seed, n, thread count)
pins the sample; any one of them differing does not.**

Agent 2 was right to flag `bb0.1_lat1` as not substitutable, and the reason is
confirmed to be a **label collision across stages** (that arm name pools my
n=8 exploratory cell with the canonical 30 inside
`a3_noise_sweep.parquet`), not a parameterisation difference. `stage`
separates them.

### 22.3 Baseline arm, and a second independent poolability check

The same bit-identity test was run for **`baseline`** (eta_z = 0.1, i.e.
`DEFAULTS`), since a verification that covers only the treatment arm is not
much of a verification. **It passes identically:**

```
eta_z=1.0: n=10 matched batch, max|bank-new| = 0, aatype identical -> BIT-EXACT, SAFE TO POOL
eta_z=0.1: n=10 matched batch, max|bank-new| = 0, aatype identical -> BIT-EXACT, SAFE TO POOL
```
 `scripts/a3_parents.py` recomputes both on every run
and prints them, and stamps the measured difference into a
`max_abs_diff_vs_canonical` column, so the number travels with the data.

Bit-identity settles *provenance*. It does not by itself show that the **later
seeds** — which cannot be bit-identical to anything, because they are
different draws — land in the same distribution. So the new parents are also
checked against the canonical 30 on geometry and gates:

| arm | n | CA-CA | sd | Rg/L^0.38 | clash/res | C-N | V1 | V2 | V3 | V6 |
|---|---|---|---|---|---|---|---|---|---|---|
| eta_z=1.0 **new seed 3** | 10 | 3.826 | 0.025 | 2.151 | 0.0000 | 1.327 | 10/10 | 10/10 | 10/10 | 10/10 |
| eta_z=1.0 canonical s0-2 | 30 | 3.824 | 0.024 | 2.111 | 0.0000 | 1.325 | 30/30 | 30/30 | 30/30 | 30/30 |
| eta_z=0.1 **new seed 3** | 10 | 3.817 | 0.017 | 2.172 | 0.0000 | 1.321 | 10/10 | 10/10 | 10/10 | 10/10 |
| eta_z=0.1 canonical s0-2 | 30 | 3.816 | 0.021 | 2.122 | 0.0000 | 1.320 | 30/30 | 30/30 | 30/30 | 30/30 |

**CA-CA agrees to 0.002 A, the peptide bond to 0.002 A, clashes are zero in
both, and all four gates pass on every new protein.** `Rg/L^0.38` sits 0.04
higher in the new seed, which is a single seed of 10 and well inside the
seed-to-seed spread the canonical bank itself shows; it is the one number to
re-check once all seeds are in rather than to read anything into now. **V6 was
measured, not assumed**, as the amendment requires.

So poolability rests on three independent legs: identical configuration (by
field), identical realisation at matched batch and threads (by hash), and
indistinguishable geometry at new seeds (by measurement).

### 22.4 Equal n is enforced in the manifest, not left to the reader

The two headline arms must be compared at **equal n** — an unequal split
reintroduces exactly the count confound this work removed. The queue therefore
generates **interleaved by seed** (eta_z=1.0 seed s, then baseline seed s), so
the arms are equal at every pair boundary and never drift more than one seed
apart, and `a3_parents.py` prints the number to use:

```
MATCHED PAIRED n (use this, = min of the two arms): 40  [eta_z=0.1: 40, eta_z=1.0: 40]
```

When the arms are unequal it also says what to do — truncate the longer arm to
`min(n)`, dropping the highest seeds — so a lopsided comparison cannot happen
by omission.

**Scaled samples cannot contaminate the original banks.** Every new key carries
a `_SCALED` or `_EQ8` suffix and lives in `results/a3_samples.npz`;
`results/correction_samples.npz` is a *different file*, untouched since
Dec 2 21:02, still 20 keys, with **no** scaled or equivalence key present.
Checked against the file itself rather than against the generation log, since
the one failure mode a log cannot reveal is a save path that was never called.
`a3_bankstatus.py` likewise counts `shape[0]` from the npz, never from a log
line.

### 22.5 Measured throughput, per run, from the recorded timings

| run | sec/sample |
|---|---|
| `bb0.1_lat1_SCALED` | 42.55 |
| `bb0.1_lat1_EQ8` | 40.64 |
| `bb0.1_lat0.1_SCALED` | 40.55 |
| `bb0.1_lat0.1_EQ8` | 43.74 |

Mean **41.9 s/sample** at 8 threads with ESMFold resident on slot `a`. The
146 remaining samples are therefore **~102 minutes of generation** plus ~8
minutes of inter-seed lock waiting, landing the full banks near **03:25**
against the 06:40 drop-dead. The coordinator's independent 45 s/sample
estimate was slightly conservative and its 03:30–04:00 window holds.

## 23. Seeds 0-2 sit at the low end of the generator's own Rg distribution

I flagged in section 22.3 that the first new seed came out 0.04 high on
`Rg/L^0.38` and said I would re-check it rather than wave it through. With four
new seeds per arm (n=40 each) it is resolvable, and it is **real**:

| arm | canonical s0-2 (n=30) | new s3-6 (n=40) |
|---|---|---|
| eta_z = 1.0 | 2.111 [2.092, 2.129] | **2.136 [2.112, 2.162]** |
| eta_z = 0.1 | 2.122 [2.103, 2.142] | **2.160 [2.143, 2.178]** |

Within-arm, new minus canonical (4000-draw bootstrap):

| arm | difference | |
|---|---|---|
| eta_z = 1.0 | **+0.0254** [-0.0055, +0.0564] | ns |
| eta_z = 0.1 | **+0.0381** [+0.0119, +0.0639] | **SIG** |

So the canonical 30 are **not a representative draw** on this statistic: in
the baseline arm, seeds 0-2 land significantly more compact than seeds 3-6 of
the *same bit-verified configuration*. This cannot be a parameterisation
difference — section 22.2 proved the generator reproduces both banks exactly —
so it is seed-to-seed variation in the generative distribution, and the
original n=30 happened to sit low.

**It does not touch the claim, and here is the test rather than the
assertion.** The dose-response rests on the *contrast between arms*, not on
either arm's absolute Rg. Computed separately within each stage:

| stage | eta_z=1.0 minus eta_z=0.1 | |
|---|---|---|
| canonical s0-2 | -0.0115 [-0.0379, +0.0165] | ns |
| new s3-6 | -0.0242 [-0.0551, +0.0069] | ns |
| **difference-in-differences** | **-0.0128** [-0.0537, +0.0292] | **ns** |

The arm contrast has the **same sign and the same magnitude in both stages**,
and the difference-in-differences is flat. The higher-noise arm remains
**slightly more compact** than the default in both — which is the direction
that matters, since the whole point of section 21 is that eta_z buys surface
chemistry *without* decompacting.

**The practical consequence, so nobody misreads the scaled numbers.** Pooling
to n=113 will raise both arms' mean `Rg/L^0.38` by roughly **+0.03**, roughly
equally. Anyone comparing a pooled n=113 figure against the previously
circulated n=30 figures (2.111 and 2.122) will see that shift and may read it
as the knob decompacting at scale. **It is a seed artifact of the original 30,
it moves both arms together, and it leaves the between-arm contrast
unchanged.** Quote within-stage contrasts, or pooled contrasts, never a pooled
absolute against an n=30 absolute.

Gates on all 40 new parents per arm: **V1 40/40, V2 40/40, V3 40/40, V6 40/40**
for both arms, with **zero** clashes and C-N at 1.327 / 1.320. Nothing degrades
at the new seeds.

## 24. Per-seed provenance: the seed spread is larger than the effect

Seed-3-only measurement has misled this project once tonight, so here is the
full per-seed table for both headline arms. Every row is n=10, L=128.

| seed | stage | eta_z=1.0 Rg/L^0.38 | eta_z=0.1 Rg/L^0.38 | gates (both arms) |
|---|---|---|---|---|
| 0 | canonical | 2.098 | **2.078** | 10/10 |
| 1 | canonical | **2.094** | 2.160 | 10/10 |
| 2 | canonical | 2.140 | 2.128 | 10/10 |
| 3 | final_scaled | 2.151 | **2.172** | 10/10 |
| 4 | final_scaled | **2.166** | 2.141 | 10/10 |
| 5 | final_scaled | 2.123 | **2.176** | 10/10 |
| 6 | final_scaled | 2.104 | 2.151 | 10/10 |
| 7 | final_scaled | 2.148 | 2.138 | 10/10 |
| 8 | final_scaled | **2.087** | 2.121 | 10/10 |
| **spread** | | range **0.078**, sd **0.029** | range **0.098**, sd **0.030** | |

**The headline number of this section.** The between-arm Rg difference is
**-0.011 to -0.024** (section 23). The deviation of a *single seed* from its
own arm's pooled mean reaches **0.042** (eta_z=1.0) and **0.062**
(eta_z=0.1). So the seed noise is **roughly three to five times the size of
the between-arm effect.** A one-seed comparison of these two arms does not
measure the arms; it measures which seeds were drawn. Ten proteins is not a
small sample for a per-protein bootstrap, but **one seed is a sample of one**
for anything that varies at the seed level.

This is also the proper explanation of section 23. The canonical bank looked
"low" because seeds 0 and 1 are the two lowest draws for eta_z=1.0 (2.098,
2.094) and seed 0 is the lowest of all ten for eta_z=0.1 (2.078). Nothing
changed about the generator — the first three seeds were simply a compact
draw, and with six more seeds the pooled mean moves up and stabilises.

### 24.1 Seed 3 is an expanded draw in BOTH arms

Worth flagging directly to Agents 4 and 5, whose patch-inflation measurement
used **seed 3 alone**: seed 3 is the **most expanded** seed of the ten for
eta_z=0.1 (2.172) and the **second most expanded** for eta_z=1.0 (2.151) —
about **+1 sd** above the seed mean in both arms simultaneously.

That is independently consistent with Agent 2's finding that seed 3 is B1's
unfavourable draw (3/10 usable against 16/30 canonical, pLDDT 62.5 against
73.2): a more expanded backbone is a harder folding target. **So seed 3 is the
single worst seed in the bank to measure anything on, and it is expanded in
both arms, which means a seed-3-only comparison is biased in a direction that
is not obvious** — it is not a wash just because both arms shift.

The remedy costs nothing now that the bank is deep: measure across **all
available seeds**, or if a subset is unavoidable, state which seeds and report
the per-seed values rather than their mean. The manifest carries `seed` on
every protein row for exactly this.

### 24.2 What is uniform, and worth saying

Heterogeneity is confined to Rg. **Every seed of every arm at every stage
passes all gates 10/10**, with **zero** clashes throughout, CA-CA stable to
0.003 A (3.823-3.828 at eta_z=1.0; 3.814-3.817 at eta_z=0.1) and the peptide
bond stable to 0.002 A. The generator's *validity* is not seed-dependent even
though its *compactness* is.

## 25. FROZEN: the final parent banks

Generation stopped of its own accord at **03:32:16** having completed the
queue; nothing was cut short by the cutoff. **These banks are frozen. No
further generation.**

| | eta_z = 0.1 (`baseline`) | eta_z = 1.0 (`noise_global_1.0`) |
|---|---|---|
| eta_x | 0.1 | 0.1 |
| L | 128 | 128 |
| seeds | **0-11** (12 seeds) | **0-11** (12 seeds) |
| n per seed | 10 | 10 |
| **total n** | **120** | **120** |
| **matched paired n** | **120** | **120** |
| canonical (`correction_samples.npz`, seeds 0-2) | 30 | 30 |
| new (`a3_samples.npz`, `_SCALED`, seeds 3-11) | 90 | 90 |
| gates V1/V2/V3/V6 | **120/120 every seed** | **120/120 every seed** |

**Exactly matched at 120 per arm, 10 per seed, 12 seeds, no gaps** — above the
113 target, so no honest-shortfall caveat is needed. Of these, **100 per arm
(seeds 0-9) were refolded**; seeds 10 and 11 are generated, verified and
frozen but unrefolded, and are available if anything needs re-powering without
new generation.

Integrity: **220 keys in `a3_samples.npz`, all readable**; no stranded
temporary files anywhere; `correction_samples.npz` still untouched.

### 25.1 The hardened writer, verified in production

Section 22's `merge_save()` was smoke-tested model-free before use. It then ran
for real on seeds 9-11, and the key count it prints is direct evidence that it
**merged rather than overwrote**:

```
seed  9: 418s total, 41.8s/sample (200 keys in bank)
seed 10: 427s total, 42.7s/sample (205 keys in bank)
seed 10: 416s total, 41.6s/sample (210 keys in bank)
seed 11: 408s total, 40.8s/sample (215 keys in bank)
seed 11: 402s total, 40.2s/sample (220 keys in bank)
```

Monotone **+5 keys per seed** (X, aa, z, ca, m), never a fall, ending at the
220 that are present and readable on disk. An overwriting writer would have
reported 5. No `*.tmp.npz` or `*.json.tmp` was left behind, so every
`os.replace` completed and no temporary file leaked.

Throughput across the whole run held at **40.2-42.7 s/sample**, within the
41.9 s mean projected at 01:37, and the 03:32 finish landed inside the
03:25-03:34 window predicted then.

## 26. The seed-noise result, standing on its own

This is a methodological finding, not a caveat on anyone's number, and it is
the part of tonight's work most likely to generalise beyond this project.

**Final per-seed `Rg/L^0.38`, all 12 seeds, n=10 each, every cell 10/10 on all
gates:**

| seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| eta_z=1.0 | 2.098 | 2.094 | 2.140 | 2.151 | **2.166** | 2.123 | 2.104 | 2.148 | **2.087** | 2.141 | 2.123 | 2.100 |
| eta_z=0.1 | **2.078** | 2.160 | 2.128 | 2.172 | 2.141 | **2.176** | 2.151 | 2.138 | 2.121 | 2.142 | 2.154 | 2.157 |

| | eta_z=1.0 | eta_z=0.1 |
|---|---|---|
| pooled mean | 2.123 | 2.143 |
| per-seed range | **0.078** | **0.098** |
| per-seed sd | **0.026** | **0.026** |
| max deviation of one seed from pooled | **0.043** | **0.065** |

**The finding.** The between-arm difference on this statistic is **0.020**
pooled (2.143 vs 2.123), and within-stage it ran -0.011 to -0.024
(section 23). A **single seed** deviates from its own arm's pooled mean by up
to **0.043** and **0.065**. So:

> **The seed-level noise is two to three times the size of the effect being
> measured, at n=10 per seed.**

A one-seed experiment on these arms does not measure the arms. It measures
which seeds were drawn, and it will do so while reporting a perfectly
respectable per-protein bootstrap CI, because **the bootstrap resamples
proteins and cannot see a component of variance that is constant within the
seed.** That is the trap: the interval looks tight and is honestly computed,
and it is answering a narrower question than the one being asked. Ten proteins
is an adequate sample for a per-protein bootstrap and **one seed is a sample
of size one** for anything varying at seed level.

It also explains section 23 without anything mysterious: the canonical bank
read "low" because seeds 0 and 1 are the two lowest draws at eta_z=1.0 and
seed 0 is the lowest of all twelve at eta_z=0.1. The generator never changed —
section 22.2 proved bit-identity — the first three seeds were simply a compact
draw. **Three seeds was not enough to know that, and twelve was.**

Practical rules this supports, in descending order of how much they would have
saved tonight:

1. **Never report a single-seed number as an arm's value.** Report per-seed
   values, or pool across seeds and say how many.
2. **Stratify the bootstrap by seed** (as `strat_boot` in `a3_analyze.py`
   does) so the resampling respects the design.
3. **Compare arms within stage, or pool both arms equally.** Absolutes are
   stage-dependent; contrasts are not (difference-in-differences -0.0128
   [-0.0537, +0.0292], ns).
4. **Keep `seed` on every row.** `a3_parents.parquet` does, which is the only
   reason the per-seed view above could be reconstructed after the fact.

### 26.1 My seed-3 call: the prediction held, the mechanism did not

I flagged seed 3 as expanded in both arms (eta_z=0.1's most expanded of
twelve, 2.172; eta_z=1.0's second most, 2.151) and predicted it was the worst
seed in the bank to measure on. **The prediction was confirmed** — 3/10 usable
against a 53% arm mean, the lowest of the ten refolded seeds.

**My proposed mechanism was wrong, and the correction matters more than the
prediction.** I reasoned that an expanded backbone is a harder folding target,
so compactness would transmit to the chemistry measurement. Agent 5's
recomputation across all nine seeds **refutes** that:
rho(design Rg, apolar inflation) = **-0.015, p = 0.885**, with no association
at any level of aggregation. The one result pointing my way,
rho(Rg, pLDDT) = **-0.178, p = 0.081**, is not significant: expanded backbones
fold slightly worse, but it does not reach the chemistry.

The real mechanism is **failure rate, not geometry** — inflation tracks the
proportion that fails to fold (48% usable -> +3.575; 88% -> +1.089; 97% ->
-0.355; 100% -> -0.186), and conditioned on folding every arm is n.s. So seed
3 was **aggravating rather than causal**: it was a bad seed to measure on
because it folded badly, and its expansion was a correlate of that, not the
cause of the artifact.

Recording this plainly because the failure mode is my own: I had a correct
prediction and inferred a mechanism from it that the data did not support.
**The right reading of section 26 is the variance claim — one seed is a sample
of one — and not any claim that compactness drives chemistry.** Section 21's
result is the converse and still stands: across the dose-response, chemistry
rose while Rg stayed flat, i.e. the two are *decoupled*, which is consistent
with Agent 5's null and was the point.

## 27. What the scaled banks did to my own headline

Honesty requires my section to carry this, since I own the sampling claim.
At the n=100 per arm the scaled banks made possible, Agent 2 measured usable
design yield:

> **eta_z=0.1 (default): 92/100 = 92.0% [84.8, 96.5]**
> **eta_z=1.0 (the knob): 53/100 = 53.0% [42.8, 63.1]**
> **deficit 39.0 points [+28.0, +50.0], Fisher p = 4.5e-10, and the knob is
> lower in ALL TEN seeds.**

That is decisive, and it goes against the knob. The chemistry gain in
section 21 is real and was measured on identity-free statistics, but at
eta_z = 1.0 it costs **39 points of usable yield** — not the modest
designability cost the earlier n=30 estimates suggested. **The knob is not a
free improvement, and nothing in my sections should be read as claiming it
is.** My pre-registered reversal condition (section 2) was built to catch
exactly this kind of cost; it fired once already at eta_z = 1.5, and the
n=100 measurement shows the same cost is substantial at 1.0.

The "lower in all ten seeds" clause is the part worth keeping: it is only
sayable because the banks carry per-seed provenance, and it rules out the
possibility that the deficit is a draw artifact — which, after section 26, is
exactly the alternative one has to rule out.
