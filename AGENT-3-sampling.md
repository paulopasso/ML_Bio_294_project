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
