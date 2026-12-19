# T10 — The steerability law: a quantitative predictor, and why it fails

**Inputs** `results/steerability.parquet` (847 rows),
`results/steerability_meta.json`, `results/t10_predictions.json`
(SHA-256 `a85c6c49dba8…`), `results/sweep_new_types.parquet` (6,480 rows).
**Types** LEU (calibration), VAL, MET from Part A's own sweeps — not re-run —
plus four new types SER, ILE, GLN, LYS swept here.
**Order** predictions were written to disk and hashed **before** any of the
four new types was swept. The log records the hash above the measurement.
**Seed** 0. **Checkpoint** `AE1_ucond_512.ckpt`, SHA-256 `898da17022cd…`.

---

## The verdict first

**The law does not work.** Both halves fail, in different ways:

- The **quantitative** predictor — `alpha_break_pred = margin_native /
  |margin_gradient|` — has an out-of-sample r² about the 1:1 line of
  **−181.5** (tangent at the operating dose) and **−185,581** (secant). The
  secant variant's rank correlation with observation is **−0.800**: it orders
  the types almost exactly backwards.
- The **binary** law — *steerable iff `alpha_reach < alpha_break`* — predicts
  "steerable" for **all seven types**. It agrees with observation 7/7, and the
  best constant predictor also agrees 7/7. **The agreement rate is the base
  rate, not evidence.** The script prints this baseline and a warning rather
  than reporting the hit rate alone.

What did work is reported in steps 4 and 5: the *reach* half of the law is
sound, and the dominant-rotamer asymmetry has a clean explanation.

---

## Step 1 — Local quantities, and the transitions chosen

| type | transition | n_src | n_dst | latent scale | `alpha_reach` (half) |
|---|---|---|---|---|---|
| LEU | mt→tp | 2,072 | 993 | 0.564 | 2.29 |
| VAL | m→t | 487 | 1,990 | 0.550 | 1.32 |
| MET | mm→mt | 148 | 198 | 0.520 | 1.43 |
| SER | m→p | 606 | 972 | 0.409 | 1.63 |
| ILE | mm→mt | 320 | 1,223 | 0.509 | 1.23 |
| GLN | mt→tt | 511 | 249 | 0.638 | 1.14 |
| LYS | mt→tt | 873 | 572 | 0.642 | 1.07 |

Margins and slopes were measured on 40 residues per type with three gradient
estimators (tangent at α = 0, tangent at the operating dose, and a secant
fixed from LEU at `ref_alpha` = 4.92, so no test type's own sweep is read).

## Step 2 — Predictions, fixed before measurement

Written to `results/t10_predictions.json` and hashed. Predicted break doses
ranged from **3.85 to ∞** depending on type and estimator; every type was
predicted steerable by every estimator.

## Step 3 — Measurement

Two poolings are reported, because conflating them is how this analysis went
wrong twice during development and both are needed:

**(a) The pre-registered comparison.** The prespecified benchmarks were 0.515 for VAL and 0.948 for MET.
Those are Part A / T6's per-type rates, which pool every transition of the
headline direction family. Reproduced exactly:

| type | joint success (family-pooled) | n | transitions |
|---|---|---|---|
| LEU | 0.983 | 126 | 2 |
| **VAL** | **0.515** | 116 | 4 |
| **MET** | **0.948** | 88 | 4 |

**(b) The matched comparison.** The predicted reach and break are properties
of *one* transition, so they can only be compared against that transition:

| type | observed break | observed reach | joint max | n |
|---|---|---|---|---|
| LEU mt→tp | ∞ | 2.84 | 0.974 | 92 |
| VAL m→t | ∞ | 0.76 | 1.000 | 22 |
| MET mm→mt | 6.70 | 1.50 | 1.000 | 36 |
| SER m→p | 6.78 | 1.55 | 0.917 | 56 |
| ILE mm→mt | ∞ | 0.63 | 1.000 | 58 |
| GLN mt→tt | 6.70 | 1.38 | 0.917 | 56 |
| LYS mt→tt | 7.17 | 1.39 | 0.967 | 55 |

What is **never** done is pooling across direction *families*. LEU's sweep
holds six of them and the ablations mostly fail — `d_soft_100` reaches 0.035 —
so averaging them with the headline method reports the mean of a method and
its own ablations. An earlier version of this script did exactly that and
produced a spurious `reach = ∞` for LEU.

### VAL's 0.515 is a dose mismatch, not a failure to steer

This is the most useful thing the two poolings reveal, and it revises how Part
A's VAL number should be read. Per transition, within the same direction
family:

| VAL transition | n | peak joint success | at dose |
|---|---|---|---|
| m→t | 22 | **1.000** | α = 1.86 |
| p→t | 5 | **1.000** | α = 1.86 |
| t→m | 96 | 0.702 | α = 3.02 |
| t→p | 96 | 0.909 | α = 4.92 |

Every individual transition reaches at least 0.702, and two reach 1.000. The
pooled figure is 0.515 because **the four transitions peak at different
doses** — 1.86, 3.02 and 4.92 — and a pooled rate is forced to pick one dose
for all of them. At α = 4.92 the t→m residues have overshot and the m→t
residues broke long ago.

Part A's 0.515 is reproduced here exactly and is not disputed. What this adds
is what it measures: **not "VAL cannot be steered" but "no single dose steers
all of VAL's transitions at once."** Those are different claims, and only the
second is supported.

---

## Step 4 — Scoring: the law fails

| estimator | n finite | out-of-sample r² about 1:1 | Spearman ρ |
|---|---|---|---|
| tangent at α = 0 | 1 | — | — |
| tangent at operating dose | 4 | **−181.5** | +0.200 |
| secant (LEU-fixed `ref_alpha`) | 4 | **−185,581** | **−0.800** |

Predicted break doses span 3.85 to 172.75; observed ones, where finite, sit in
a narrow band of 6.70 to 7.17. The predictor has enormous variance where the
measurement has almost none, and the secant variant is anti-correlated.

Three of seven types never break at all on the dose grid (LEU, VAL, ILE:
observed break = ∞), which leaves only four finite points to score. **Four
points is too few to characterise a relationship**, and that is a limitation
of the design, not a result.

### The binary law has no discriminative power

| | value |
|---|---|
| types | 7 |
| predicted steerable | 7 |
| observed steerable | 7 |
| law agrees | 7/7 |
| **best constant predictor agrees** | **7/7** |
| law beats constant predictor | **no** |

The law never predicts "not steerable", so it cannot be wrong in the only way
that would be informative. Its 7/7 is arithmetic.

**Why the test had no teeth.** The transition for each type is chosen by
`dominant_pair`, which ranks by the support of the weaker well. Well-supported
transitions are also the easy ones, so the selection rule **systematically
avoids the failures the law exists to predict**. The one documented hard case
— VAL at 0.515 — turns out (above) to be a cross-transition dose mismatch,
which is not a per-transition claim and so is not something this law is even
shaped to predict.

To test this law properly, the test set would have to contain transitions that
genuinely fail at every dose. Nothing here supplies one.

---

## Step 5 — The dominant-rotamer asymmetry, explained

Part A observed that steering *into* a dominant rotamer is easier than out of
it. The first implementation of this test could not detect that at all:
`alpha_reach` is `|mean_dst − mean_src| / scale`, which is **invariant** under
swapping the wells and negating the direction. The reverse reach equals the
forward reach as an algebraic identity, and the ratio of 1.00 it reported for
all seven types was arithmetic dressed as a measurement.

The distance between wells is symmetric, so it cannot be the explanation.
**The width of the destination well is not.** Landing in a broad well
tolerates an imprecise dose; landing in a narrow one does not.

| type | transition | into dominant? | gap / sd(dst) | gap / sd(src) | sd(dst)/sd(src) |
|---|---|---|---|---|---|
| ILE | mm→mt | yes | 3.57 | 6.77 | **1.90** |
| VAL | m→t | yes | 4.20 | 7.89 | **1.88** |
| SER | m→p | yes | 5.22 | 6.26 | 1.20 |
| GLN | mt→tt | no | 5.64 | 4.68 | 0.83 |
| MET | mm→mt | yes | 2.95 | 2.17 | 0.73 |
| LYS | mt→tt | no | 4.54 | 3.26 | 0.72 |
| LEU | mt→tp | no | 7.37 | 4.67 | 0.63 |

- into-dominant transitions (n = 4): median width ratio **1.54**
- into-minor transitions (n = 3): median width ratio **0.72**
- **Spearman(log n_dst/n_src, sd_dst/sd_src) = +0.857** over 7 types

**The more populated a rotamer well is, the broader its latent cloud, and the
easier it is to land in.** That is a mechanical account of Part A's asymmetry
and it survives the obvious objection, because the quantity it rests on is not
symmetric by construction the way reach is.

MET is the exception (into-dominant but ratio 0.73), and its two wells are
nearly equal in population (148 vs 198), so it is barely an into-dominant
transition at all.

---

## What this does and does not establish

**Established.** The reach half of the law is sound: predicted reach
(1.07–2.29) and observed reach (0.63–2.84) are on the same scale across seven
types. Part A's VAL 0.515 and MET 0.948 are reproduced exactly, and VAL's is
shown to be a cross-transition dose mismatch rather than a steering failure —
every individual VAL transition reaches 0.702 or better. The dominant-rotamer
asymmetry is explained by destination-well width, Spearman +0.857.

**Not established — this task's central claim fails.** The quantitative
predictor `margin / |slope|` does not predict the observed break dose: r² is
−181 at best and the secant variant is rank-anti-correlated at −0.800. The
binary law is indistinguishable from a constant "yes". **The
pre-registered out-of-sample test — calibrate on LEU, predict VAL's failure —
is not passed: the law predicts VAL steerable.**

**Limitations that bound even the negative result.** Only four types produce a
finite observed break, so the quantitative scoring rests on four points.
Gradients are measured on 40 residues per type and the margin is strongly
non-linear in α (secant/tangent ratios up to 15.7× were measured during
development), so a local slope is a poor summary of a global threshold — which
is the most likely reason the predictor fails. The transition-selection rule
yields no hard cases, so the binary law is untested rather than refuted.

**What would test it.** A deliberately adversarial set of transitions — low
population in the destination well, narrow destination cloud, large reach —
chosen to contain known failures before the law is applied.
