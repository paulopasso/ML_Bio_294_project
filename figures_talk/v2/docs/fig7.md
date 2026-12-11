# Figure 7 — where is the model's bottleneck?

Three separate files: a schematic, the intervention, the round trip.

---

## 7a — `fig7a_bottleneck_schematic.png` / `.pdf`

**Script** `figs2/fig7a_bottleneck_schematic.py`.

**Takeaway (one sentence).** If a side-chain improvement made by hand survives
an encode/decode round trip, the autoencoder can represent it, so the chemical
deficit is a sampling limit and not a capacity limit.

**This panel contains NO measured data.** Per the shared brief it is drawn on
the warm tint `#FAF7F2`, has no axes, and is marked "SCHEMATIC". It shows the
two competing explanations (A capacity limit, B sampling limit) and the four
steps of the test: generate → optimise torsions with sequence and backbone
frozen → re-encode and decode both the original and the improved structure →
measure how much of the improvement survives.

**Limitation a reviewer could raise.** The test is a *sufficiency* argument in
one direction only: survival shows the representation is adequate, it does not
show the representation is adequate for every chemistry one might want, and it
says nothing about whether the sampler could be fixed.

---

## 7b — `fig7b_paired_eight.png` / `.pdf` / `.json`

**Script** `figs2/fig7b_paired_eight.py` (simplification of
`figs/fig6_sidechain.py` panel A).

**Takeaway (one sentence).** With the sequence and every backbone atom frozen,
a targeted rotamer search moves surface hydrophobic enrichment from 0.50 to
0.69 on average — up to the crystal value — so the chemistry is physically
reachable from the structures the model already produces.

### Sources, unit, filtering
- `results/cf/cf8_phaseB2.parquet`, arms **P0** (generated baseline, η_z = 1.0
  bank) and **T** (target-directed rotamer search, `SR_TARGET = 0.649`).
- Crystal reference: `results/cf/cf7_cycle.parquet` arm `nat`, **0.690**, on
  the **same 8 proteins**. Note this is an n = 8 reference with extra filters
  (60 ≤ L ≤ 200, complete side chains) and it does **not** agree with the
  n = 90 crystal reference (0.592) used in figure 6a and figure 4. The figure
  labels it "crystal, same 8 proteins" for that reason.
- Experimental unit = protein, **one row per protein**, n = 8.
- Metric: `surf_ratio` (RSA > 0.5). Single metric; no thresholds mixed.
- Statistics: paired i.i.d. bootstrap over the 8 proteins, 20 000 resamples,
  seed 0.

### The 7-of-8 / +0.195-vs-+0.206 audit — resolved

Arm T has **two rows per protein** (search initialisations `init` 0 and 1);
arm P0 has one. The preregistered reduction is
`scripts/cf9_phaseB2_analyse.py: pick()`, which takes one row per protein via
`groupby("prot").obj_score.idxmax()`.

| reduction | Δ | improved |
| --- | --- | --- |
| **`pick()`, preregistered — PLOTTED** | **+0.1950** | **7 of 8** |
| both inits averaged | +0.2061 | 8 of 8 |
| init 0 alone | +0.1950 | 7 of 8 |
| init 1 alone | +0.2171 | 8 of 8 |
| pooled over all rows | +0.2061 | 15 of 16 rows |

- **+0.206 / 8-of-8 came from a silent bug.** `figs/fig6_sidechain.py:66` used
  `pivot_table(index="prot", columns="arm", values="surf_ratio")`, whose
  default `aggfunc="mean"` averaged T's two initialisations.
- **It is not a pooled-rows vs per-protein-means question.** Pooled rows gives
  the *identical* +0.2061, because the design is balanced (2 T rows and 1 P0
  row per protein).
- **The whole +0.0111 gap is protein 4.** Its P0 value is 0.6957, already above
  arm T's own target cap `SR_TARGET = 0.649`, so under init 0 the search
  correctly made no move: Δ exactly 0.0. That is why 7 of 8, not 8 of 8. Init 1
  pushed it to 0.8182, overshooting the cap by +0.1225; averaging manufactures
  an eighth "improvement" out of an overshoot.
- **Caveat on `pick()` itself:** for arm T `obj_score` is saturated at 0.649 in
  all 16 rows, so `idxmax` is a pure tie-break and always returns init 0. The T
  numbers are "init 0", not "best of two". Selection is on the search
  objective, never on the evaluation metric, so this is not selection on the
  outcome — but it should not be described as a best-of-two search.

### Numbers on the figure
+0.195, 95% CI [+0.087, +0.327]; **median +0.133**; 7 of 8 improved; crystal
reference 0.690. Per-protein Δ: 0.1197, 0.1394, 0.5863, 0.1272, 0.0000, 0.3028,
0.2603, 0.0241.

### Controls stated on the figure
Backbone frozen by construction (RMSD **0.000 Å** across all fixed-backbone
arms, asserted in `cf9_phaseB2_analyse.py`); sequence unchanged; only χ
torsions move, by **0.41 Å** side-chain RMSD.

> The 1.23 Å side-chain RMSD in `figs/fig6_sidechain.py` is the mean over both
> inits and is an artefact of init 1 (2.05 Å). The reduced arm moves side
> chains 0.41 Å. The encode/decode round trip is a different and much smaller
> quantity, 0.066 Å (`cf7_cycle.parquet` arm `cycle1`).

### Limitations a reviewer could raise
- **n = 8.** Every interval rests on eight clusters.
- **The mean is pulled hard by one protein:** protein 2 goes 0.170 → 0.756.
  The median gain is +0.133, not +0.195. Both are on the figure.
- **The search optimises the metric being reported.** It is a feasibility
  demonstration ("this is reachable"), not an improvement the model made.
  `SR_TARGET = 0.649` was set to the natural value, so the arm is capped at
  roughly the crystal level by construction — it cannot overshoot and so the
  "lands on crystal" result is partly built in.
- One protein did not move at all, correctly, because it already exceeded the
  target.
- `surf_ratio` here (RSA > 0.5) is not the same exposure definition as figure
  6b's `apolar_pr` (per-atom SASA > 0). They are not comparable in magnitude.

---

## 7c — `fig7c_retention.png` / `.pdf` / `.json`

**Script** `figs2/fig7c_retention.py` (simplification of
`figs/fig6_sidechain.py` panel C).

**Takeaway (one sentence).** About 80% of the hand-made side-chain improvement
survives a round trip through the frozen autoencoder, so the representation is
not the bottleneck.

### Source and formula
`results/cf/cf10_phaseC.parquet` (per protein, n = 8), arms `S0`, `S_T`,
`cyc_S0`, `cyc_S_T`. `results/cf/cf11_phaseCD.json` is read only to
cross-check. Metric `surf_ratio` (RSA > 0.5); single metric.

    R_F = [F(cyc S*) − F(cyc S0)] / [F(S*) − F(S0)]

### Values plotted (all recomputed from the parquet)
| quantity | Δ | 95% CI |
| --- | --- | --- |
| improvement BEFORE round trip, F(S*) − F(S0) | +0.195 | [0.086, 0.326] |
| improvement AFTER round trip, F(cyc S*) − F(cyc S0) | +0.156 | [0.066, 0.262] |
| re-encoding alone, F(cyc S0) − F(S0) (control) | +0.020 | [0.000, 0.055], p = 0.19 |
| **R_F** | **0.798 (≈ 0.80)** | **[0.68, 0.90]** |

Paired bootstrap over the 8 proteins, 20 000 resamples, seed 113 (cf11's seed).

### The 0.799-vs-0.801 audit — resolved
`scripts/cf11_phaseCD.py:72-84` stores each delta as the **bootstrap mean**
rounded to 4 dp and then divides the two rounded values:
`0.1562 / 0.1949 = 0.8014 → "0.801"`. The ratio of the **observed per-protein
means** is `0.155686 / 0.194982 = 0.798468`. So:

- **0.801** is an artefact of rounding two bootstrap means before dividing.
- The correct value is **0.7985**, which is **0.798** at three decimals —
  "0.799" is itself a mis-rounding of 0.7985. The figure shows
  `R_F ≈ 0.80` with `0.798` beneath, which is exact and unambiguous.
- **Mean-of-ratios must not be used** (it gives 0.817): one protein has a zero
  denominator.

### The interval
No interval accompanied the original analysis. The one here is a paired
bootstrap of the **ratio** over the eight proteins: [0.682, 0.901] at seed 113,
which confirms the [0.680, 0.902] quoted elsewhere to within Monte-Carlo error
(seed 0 gives [0.679, 0.901]; seed 1 gives [0.684, 0.899]). Shown on the figure
rounded to [0.68, 0.90], because the third decimal is not stable across seeds.

### Controls and caveats stated on the figure
- **Re-encoding alone is +0.0198 [0.000, 0.0546], p = 0.19**, and per protein
  it is carried by **ONE protein of eight**: 0.0184, 0.1394, 0, 0, 0, 0, 0, 0.
  Six of eight are exactly zero. The control is why the paired,
  cycle-controlled form of R_F is mandatory, not optional.
- **Encoding uses the DETERMINISTIC posterior mean**
  (`cf7_cycle.json: encoder_deterministic = true`,
  Cα alignment max diff 1.19e-07 Å). This does **NOT** establish equivalent
  retention under stochastic posterior sampling.
- **Eight proteins throughout.** Every interval rests on eight clusters.

### Limitations a reviewer could raise
- **n = 8**, and the denominator is itself driven by one large mover.
- **A ratio of two noisy quantities.** Its interval is wide and asymmetric, and
  one protein contributes a zero denominator.
- **Deterministic encoding is the easy case.** The generative path samples the
  latent; retention under a sampled posterior is untested.
- **The control is not zero.** The round trip by itself nudges enrichment up by
  +0.020, carried by one protein. If that one protein were dropped the control
  would be ~0.002, but so would part of the signal — we do not drop it.
- The autoencoder is frozen throughout and identity changes are zero, so this
  measures representational capacity, not end-to-end generation.
