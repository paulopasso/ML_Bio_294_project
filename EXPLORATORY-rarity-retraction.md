# Section 1 re-audit: the rarity-grading claim does not survive

Branch `latent-knob`. Audits `EXPLORATORY-overidealisation.md`, whose headline
was "LD1 drops the rare tail of the (residue type x burial) distribution,
**graded by training frequency**, Spearman rho = +0.821."

**That claim is retracted.** The statistic is mathematically induced by the
definition of rarity. What survives is a simpler and still consequential
statement.

---

## 1. The statistic was induced by its own construction

rho was computed between `retention = gen_surf / afdb_surf` and `afdb_surf`.
The x-variable sits in the denominator of y. Last round I checked one null --
"if generated surface exposure were constant or noisy, rho would be
*negative*" -- and concluded the positive sign ruled out an artifact. That
checked the wrong null. There are two:

| null model | retention | induced rho |
|---|---|---|
| **M1** constant *absolute* deficit, `gen = afdb - d` | `1 - d/afdb` | **increasing in afdb** |
| M2 constant *relative* rate, `gen = r * afdb` | `r`, flat | ~0 |

M1 has **no rarity dependence whatsoever** and yet produces a strong positive
rho. It is the null I failed to test.

### Synthetic calibration with known suppression levels

| generating process | induced rho |
|---|---|
| **M1, constant absolute shift d = 0.14, no rarity term** | **+0.902 [+0.772, +0.973]** |
| M2, constant relative rate r = 0.45 | -0.006 [-0.505, +0.498] |
| true rarity grading (retention proportional to frequency) | +0.936 [+0.841, +0.983] |
| **OBSERVED** | **+0.821** |

The observed value lies **inside M1's interval**, and below it. The statistic
cannot distinguish rarity-graded suppression from a uniform absolute shift.

### The data say the shift is the better model

- absolute deficit: mean **0.1248**, sd 0.0692
- **rho(absolute deficit, afdb frequency) = -0.238, p = 0.358** -- no trend
- free linear fit `gen = 1.134 * afdb - 0.162`, slope bootstrap CI
  **[1.015, 1.377]**, which **contains M1's predicted 1.0 and excludes M2's
  0.632**
- SSE: M1 **0.0765**, M2 0.1355

### Independent splits (rarity from one AFDB half, denominator from the other)

| trial | rho(retention, rarity) | rho(**absolute deficit**, rarity) |
|---|---|---|
| 0 | +0.743 (p = 0.0006) | -0.039 (p = 0.881) |
| 1 | +0.841 (p < 0.0001) | -0.301 (p = 0.240) |
| 2 | +0.828 (p < 0.0001) | -0.120 (p = 0.646) |

Splitting does not rescue it, because the artifact is structural, not a
shared-denominator sampling effect. The absolute deficit shows **no** rarity
trend on independent data. With n = 17 types this is also underpowered to
detect a weak true grading, so the honest verdict is **unsupported**, not
"proven absent."

---

## 2. What survives, restated correctly

> LD1 reduces **every** residue type's surface-exposure probability by roughly
> a constant **~0.125 in absolute terms**. Because hydrophobic types start
> lowest (AFDB 0.13-0.15), a constant subtraction nearly annihilates them --
> VAL retains **2.8%** of its natural surface exposure -- while common surface
> types lose about a quarter (LYS 0.529 -> 0.397).

The *consequence* (rare configurations are relatively decimated) is unchanged
and is what drives the patch collapse. The *mechanism* ("suppression is graded
by training frequency", i.e. a mode-dropping signature) is **not supported**.
This matters for the paper: the mode-dropping framing was the most novel
claim, and it is the one that fails.

MET remains an unexplained outlier in the other direction (deficit -0.089,
retention 1.29).

---

## 3. The surface deficit itself is robust (independent of all this)

Composition-normalised surface-hydrophobic rate, `P(hyd | RSA > cut)` divided
by the arm's own hydrophobic fraction:

| hydrophobic set | RSA cut | experimental | afdb | generated | exp/gen |
|---|---|---|---|---|---|
| canonical | 0.4 | 0.5846 | 0.6795 | 0.2033 | 2.87x |
| canonical | 0.5 | 0.5900 | 0.6489 | 0.1900 | 3.11x |
| canonical | 0.6 | 0.6123 | 0.6714 | 0.1978 | 3.09x |
| strict (no PRO/CYS/ALA) | 0.4 | 0.4116 | 0.5909 | 0.1354 | 3.04x |
| strict | 0.5 | 0.3441 | 0.5606 | 0.1240 | 2.78x |
| strict | 0.6 | 0.2807 | 0.5751 | 0.1381 | 2.03x |
| Kyte-Doolittle > 1.8 | 0.4 | 0.4766 | 0.6202 | 0.1326 | 3.59x |
| Kyte-Doolittle > 1.8 | 0.5 | 0.4626 | 0.5841 | 0.1237 | 3.74x |
| Kyte-Doolittle > 1.8 | 0.6 | 0.4349 | 0.6135 | 0.1375 | 3.16x |

**2.0-3.7x across every definition and threshold**, and against AFDB
(the correct reference) 0.56-0.68 vs 0.12-0.20 throughout. Note crystal and
AFDB diverge under the strict set at cut 0.6 (0.281 vs 0.575), consistent with
crystal-interface and packing effects on real surfaces; AFDB is the reference
that matters since it is LD1's training distribution.

## 4. Patch detection independently reproduced

Synthetic cases with known answers, **5/5 pass**, including the cutoff edge:

| case | expected | got |
|---|---|---|
| 3 collinear points 5 A apart | [3] | [3] |
| two clusters 40 A apart | [2, 2] | [2, 2] |
| four points > 8 A apart | [1,1,1,1] | [1,1,1,1] |
| chain at **exactly** 8.0 A (inclusive) | [3] | [3] |
| chain at 8.01 A | [1,1,1] | [1,1,1] |

My hand-rolled BFS agrees with an independent `scipy.sparse.csgraph.
connected_components` implementation on **25/25** real generated proteins
(mean largest patch 1.440 both).

---

## 5. Status of the four claims after this audit

| claim | status |
|---|---|
| surface-hydrophobic deficit, composition-normalised, 2-4x | **confirmed**, all definitions |
| surface hydrophobic patch collapse (0.39 vs 2.06 / 3.09) | **confirmed**, independently reimplemented |
| assignment (~89%) not backbone (~7%) | still standing; section 2 tests it harder |
| late-trajectory emergence (t ~ 0.65-0.80) | still standing |
| **suppression graded by training rarity (rho = 0.821)** | **RETRACTED -- mathematically induced** |
