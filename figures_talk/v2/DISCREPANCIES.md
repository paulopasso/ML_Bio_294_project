# Numerical discrepancies: resolution against original code and saved data

Agent B. Every number below was recomputed from the saved parquet/json/npz with
the original scripts open. **No repo prose summary was used as a resolution** —
prose is cited only to attribute a claim. Working copy:
`/private/tmp/claude-501/s/763464698222/scratchpad/atomdep`, branch
`latent-knob` / `research/atomistic-dependency-recovery`. No git write commands
were run.

---

## Corrections to previously generated figures

| figure | what must change |
|---|---|
| **`figures_talk/v2/fig6a_tradeoff.png` / `.pdf` / `.json`** (from `figs2/fig6a_tradeoff.py`) | The η_z = 0.1 point is plotted at **`sr = 0.1547`, n = 46**. That value is a pooled mixture of three heterogeneous sub-arms of `results/a3_noise_sweep.parquet` — the canonical 30-sample L=128 bank (0.1607), an 8-sample exploratory L=128 bank (0.1825) and an **8-sample exploratory L=200 bank (0.1041)**. The filter `~arm.str.contains("PILOT\|FINAL")` does not exclude `stage == "exploratory"`, so a different-length bank is averaged in. Replot at **0.1607 (n = 30, L = 128, `stage == "canonical"`)** or state the pooling explicitly. See item 8. |
| same figure | The natural reference lines are **0.5946 / 0.6457** (`a5_proteins.parquet`, n = 30 each). These are *not* the same numbers as the figure-4 three-bar triple (0.5920 / 0.6496, `a6_reproduce.parquet`, n = 90 each). Pick one table for both figures or label both. |
| **`figs/fig6_sidechain.py`** panel A (v1 side-chain figure; the v2 successor must not inherit this) | Caption hardcodes **"8/8 proteins improved"** and plots a paired Δ of **+0.206**. Both come from `pivot_table(..., aggfunc="mean")`, which averages the **two search initialisations**. The project's own analysis (`cf9_phaseB2_analyse.py`) reports **+0.195 and 7/8**. Change to **+0.195, 7 of 8** (item 1, item 3). |
| same, panel A | The dashed reference labelled `crystal 0.690` is the **n = 8** crystal subset of `cf7_cycle.parquet` (60 ≤ L ≤ 200, complete side chains). It is a different population from the 0.592 / 0.595 crystal references used elsewhere. Label it "8 matched crystals" or drop it. |
| same, panel B | Puts `surf_ratio` (**RSA > 0.5**), `exp_hyd_sasa` (**RSA ≥ 0.25**) and `p_exposed_hyd` (**RSA > 0.5**) as three bars **in one panel**. This mixes exposure thresholds inside a panel. Split, or restrict to the two RSA > 0.5 metrics (item 6). |
| **`figs/fig2_dose_response.py`** right panel ("canonicalised vs raw on GENERATED proteins") | n is **asymmetric and tiny**: canon = 9 cases, raw = **18** cases, from only **2** generated samples, because the script filters `frame` but not `latent`, so the raw arm pools `latent ∈ {ae, ld1}` (duplicate measurements of the same 9 cases). Superseded — do not reuse (item 5). |
| **`figs/fig4_temperature.py`** panel D | `wsurf_ratio` exposure is **not RSA at all**: it is virtual-Cβ **neighbour count ≤ 17** within a 10 Å radius (`a5_b4.py:235`, `a5_survival.py:61`). Panel C of the same figure uses RSA ≥ 0.25. Caption must name the neighbour-count definition for D (item 6). |
| **`figs/fig5_tradeoff.py`** left panel | Identical 0.1547 pooling bug as `fig6a_tradeoff.py` (same filter, `fig5_tradeoff.py:53`). |
| any figure quoting **1.23 Å** side-chain movement | Wrong statistic — see item 2. Use **0.414 Å**. |
| any figure quoting **R_F = 0.801** | Use **0.799**, the point estimate — see item 4. |
| any figure quoting **0.155** as a surface-enrichment value | `0.155` is not a `surf_ratio` anywhere in the saved data. It is (a) the 46-row pooled artifact 0.1547 above, and (b) in the prose, **0.155 Å all-atom motif RMSD** from the LD4 experiment. Never put it on a chemistry axis without the n = 46 caveat (item 8). |

---

## 1. "7/8" vs "8/8" proteins improved during side-chain optimization

**Competing values.** 7 of 8 (`AUDIT-methodology.md:1175,1219`,
`FINDINGS-chemical-feasibility.md:23`, `SUMMARY-what-we-learned.md:47`,
`results/cf/cf9_phaseB2_analysis.json` → `per_protein.T`) versus 8 of 8
(`figs/fig6_sidechain.py:92`).

**Resolution — different populations of the same arm, not an error in either.**
`results/cf/cf8_phaseB2.parquet` has **8 proteins × 2 search initialisations**
for arms `T` and `C0–C3` (16 rows each), and a single row per protein for
`P0`, `P1`, `P2`, `R`.

* `cf9_phaseB2_analyse.py:60-70` (`pick()`) reduces each multi-init arm to **one
  row per protein** by `idxmax` on `obj_score`, then takes per-protein paired
  differences against `P0`. → **7/8 improve** (`>0`), 8/8 non-worsening.
* `fig6_sidechain.py:66-67` uses `pivot_table(index="prot", columns="arm",
  values="surf_ratio")`, whose default `aggfunc` is `mean`, so it **averages the
  two initialisations**. → **8/8 improve**.

The single discordant protein is **protein 4**: it starts at `P0 = 0.695652`,
already above the arm's own target cap `SR_TARGET = 0.649`
(`cf8_phaseB2.py:50`). Init 0 therefore makes **no move at all** (Δ = exactly
0.000000, `rmsd_sc = 0.0`); init 1 moved it to 0.818182 (Δ = +0.1225), i.e.
*overshooting* the natural target. Averaging the two inits manufactures a
"gain" for protein 4 that the arm was designed not to seek.

**A defect in `pick()` worth disclosing.** Its docstring claims selection is on
the search objective, "never on an evaluation metric". For arm `T` the objective
is `min(surf_ratio, 0.649)` and it is **saturated at 0.649 in all 16 rows**, so
`groupby.idxmax` is a pure tie-break and always returns **init 0**. The reported
`T` numbers are therefore "initialisation 0", chosen arbitrarily by row order,
not "best of two". (For `C0–C3` the objective does differ between inits, so
there the selection is real: picked inits are a mix of 0 and 1.)

**Contrast direction also matters.** The question is arm-specific:

| contrast (per-protein, `pick()`) | mean Δ `surf_ratio` | improve (>0) |
|---|---|---|
| **T − P0** | **+0.1950** | **7/8** |
| C0 − P0 | +0.6879 | 8/8 |
| C1 − P0 | +0.6879 | 8/8 |
| C2 − P0 | +0.6679 | 8/8 |
| C3 − P0 | +0.8198 | 8/8 |
| P1 − P0 (latent method) | +0.0621 | 5/8 |
| P2 − P0 (plain repack) | −0.0016 | 1/8 (5/8 ≥ 0) |
| R − P0 (random rotamer) | +0.0362 | 3/8 |

Under both-init means: T 8/8 (+0.2061), C0 8/8 (+0.6085). Under raw rows: 15 of
16 `T` rows improve (the 16th is protein 4 / init 0, Δ = 0).

**Evidence.**
`results/cf/cf8_phaseB2.parquet`; `scripts/cf9_phaseB2_analyse.py:60-70,101,254-261`;
`scripts/cf8_phaseB2.py:16,50,98`; `figs/fig6_sidechain.py:66-67,92`.

```python
t = pd.read_parquet("results/cf/cf8_phaseB2.parquet")
p0 = t[t.arm == "P0"].set_index("prot").sort_index(); base = p0.surf_ratio
def pick(a):
    g = t[t.arm == a]
    if g.obj_score.notna().any():
        g = g.loc[g.groupby("prot").obj_score.idxmax()]
    return g.set_index("prot").sort_index().reindex(base.index)
per = pick("T").surf_ratio - base          # 7/8 > 0, mean +0.194982
piv = t.pivot_table(index="prot", columns="arm", values="surf_ratio")
(piv["T"] - piv["P0"] > 0).sum()           # 8/8, mean +0.206064
t[t.arm == "T"][["prot", "init", "obj_score"]]   # obj_score == 0.649 everywhere
```

**What the talk should say.**
> "**7 of 8 proteins improved.**" One protein already sat above the natural
> target the search aims at, so the search correctly made no change. Do not say
> 8/8; that number only appears if the two search restarts are averaged, which
> credits protein 4 with an overshoot the arm was built to avoid.

---

## 2. Side-chain RMSD 0.414 Å vs 1.23 Å

**Competing values.** 0.414 Å (`AUDIT-methodology.md:1171`,
`AUDIT-methodology-II.md:602,634`, `FINDINGS-chemical-feasibility.md:134`,
`cf9_phaseB2_analysis.json` → `headline[T].rmsd_sc` / `activity.T.rmsd_sc`)
versus 1.23 Å (no repo prose; it is what a naive per-arm mean produces).

**Resolution — a genuine error in the 1.23 value's provenance, not two
different measurements.** It is **not** rotamer-search movement vs
encode/decode round-trip movement. **Both numbers are arm `T` of
`results/cf/cf8_phaseB2.parquet`**, differing only in whether the two search
initialisations are pooled:

| statistic on `rmsd_sc`, arm `T` | value |
|---|---|
| initialisation 0 only (= what `pick()` returns, the reported number) | **0.4140 Å** |
| initialisation 1 only | 2.0509 Å |
| **mean of all 16 rows** (`groupby("arm").rmsd_sc.mean()`) | **1.2325 Å** |

Init 1 starts the rotamer search from a randomised side-chain configuration, so
it travels ~2 Å to reach the same saturated objective; init 0 starts from the
generated conformation and travels 0.41 Å. Because the objective is saturated in
both, `pick()`'s tie-break silently keeps init 0 (see item 1).

**The encode/decode round-trip number is something else entirely, and it is
small.** In `results/cf/cf7_cycle.parquet`:

| arm | `rmsd_sc` (Å) | what it is |
|---|---|---|
| `gen_z0` | 0.0000 | the generated structure, self-reference guard |
| **`cycle1`** | **0.0661** | **one encode→decode round trip of the generated structure** |
| `cycle2` | 0.1128 | two round trips |
| `jt30` | 0.8701 | the latent method (`J^T`, 30 steps) — also moves the backbone, 0.1024 Å |
| `jt30_cycle` | 0.8672 | latent method then a round trip |
| `nat` | 0.0000 | natural crystal, self-reference |
| `nat_cycle` | 0.2597 | natural crystal through one round trip |

So the three distinct quantities are: **rotamer search 0.414 Å**,
**autoencoder round trip 0.066 Å**, **latent method 0.870 Å**. 1.23 Å is none
of them.

**Evidence.** `results/cf/cf8_phaseB2.parquet`; `results/cf/cf7_cycle.parquet`;
`results/cf/cf7_cycle.json` → `noise_floor.cycle_rmsd_sc = 0.0661`;
`scripts/cf9_phaseB2_analyse.py:123,240-249`.

```python
t = pd.read_parquet("results/cf/cf8_phaseB2.parquet")
t[t.arm == "T"].groupby("init").rmsd_sc.mean()   # 0 -> 0.41403, 1 -> 2.05091
t.groupby("arm").rmsd_sc.mean()["T"]             # 1.23247
pd.read_parquet("results/cf/cf7_cycle.parquet").groupby("arm").rmsd_sc.mean()
```

**What the talk should say.**
> "The rotamer search moves side chains **0.41 Å** on average and the backbone
> **exactly 0 Å**." If the compressor's own cost is also wanted:
> "one encode–decode round trip moves side chains **0.07 Å**." Drop 1.23 Å.

---

## 3. Paired enrichment gain +0.195 vs +0.206

**Competing values.** +0.195 (`cf9_phaseB2_analysis.json` →
`headline[T].gain = 0.195`; `B_H1.T_vs_P0_gain.delta = 0.1945`;
`AUDIT-methodology.md:1171`) versus +0.206 (`figs/fig6_sidechain.py`, panel A
paired bootstrap).

**Resolution — same arm, same metric column, same 8 proteins; different
treatment of the two search initialisations. The 0.195 family is correct.**
Both are paired per-protein `T` minus `P0` on `surf_ratio`; neither is a
pooled-rows-vs-per-protein-means difference (the design is balanced, so pooling
rows gives the identical +0.2061).

| quantity | value |
|---|---|
| per-protein, init 0 only (`pick()`) — **the preregistered statistic** | **+0.194982** |
| its 4000-draw paired bootstrap mean, 95% CI | **+0.1945** [+0.0853, +0.3260], p ≈ 0 |
| per-protein, mean over both inits | +0.206064 |
| all 16 `T` rows pooled minus all 8 `P0` rows pooled | +0.206064 (identical) |
| median per-protein gain (init 0) | **+0.1333** |
| mean excluding protein 2 (the 0.170 outlier) | +0.139 |

The gap +0.195 → +0.206 is entirely protein 4's spurious +0.1225 from init 1
(see item 1): 0.1225 / 8 = 0.0153, and 0.194982 + 0.0153 = 0.2103 ≈ the shift
after the other proteins' small init differences. The small 0.195 vs 0.1945 gap
is Monte-Carlo noise in the bootstrap, not a different estimand.

**Evidence.** `scripts/cf9_phaseB2_analyse.py:117-125,154-155`;
`figs/fig6_sidechain.py:66-67,82-83`; `results/cf/cf8_phaseB2.parquet`.

```python
per = pick("T").surf_ratio - base
per.mean(), per.median()        # 0.194982, 0.13332
piv["T"].sub(piv["P0"]).mean()  # 0.206064
```

**What the talk should say.**
> "Paired gain **+0.195** [+0.085, +0.326], n = 8 proteins, backbone frozen."
> If a per-protein typical effect is claimed, also give the **median +0.133** —
> the mean is pulled up by one protein that started far below the others
> (0.170 → 0.756).

---

## 4. Retention statistic 0.799 vs 0.801

**Competing values.** 0.801 (`results/cf/cf11_phaseCD.json` →
`C_H1.S_T.R_F`) versus 0.799 (`AUDIT-methodology-II.md:166`).

**Resolution — neither ratio-of-means vs mean-of-ratios, nor rounding. It is a
bootstrap Monte-Carlo artifact. 0.799 is the point estimate; 0.801 is noise.**

`cf11_phaseCD.py:72-84` computes the numerator and the denominator as **two
separate 4000-draw paired bootstraps** off one shared RNG stream
(`np.random.default_rng(113)`), rounds each mean to 4 dp, and divides those two
rounded bootstrap means. Because the two bootstraps draw **different** resample
indices, their ratio is not the ratio of the observed deltas.

Recomputed directly from `results/cf/cf10_phaseC.parquet` (8 proteins, arms
`S0`, `cyc_S0`, `S_T`, `cyc_S_T`):

| quantity | value |
|---|---|
| denominator, `F(S*_T) − F(S0)`, observed | **0.194982** |
| numerator, `F(cyc S*_T) − F(cyc S0)`, observed | **0.155686** |
| **R_F = ratio of observed means** | **0.798468 → 0.799** |
| R_F stored in cf11 (ratio of the two bootstrap means, 0.1562/0.1949) | 0.801 |
| mean of the 8 per-protein ratios | 0.817 (not used; one protein has a 0 denominator → NaN, three are exactly 1.0) |

Note the denominator **0.194982 is exactly the item-3 `T − P0` gain**, so Phase
C and Phase B2 are internally consistent. The stored numerator/denominator
`0.1562 / 0.1949` are the bootstrap means; dividing the *observed* deltas, or
re-running the bootstrap with a fresh seed, both land at ≈0.80.

**Evidence.** `scripts/cf11_phaseCD.py:24,29-33,36-47,70-88`;
`results/cf/cf11_phaseCD.json`; `results/cf/cf10_phaseC.parquet`.

```python
t = pd.read_parquet("results/cf/cf10_phaseC.parquet"); g = t[t.prot < 2000]
idx = lambda a: g[g.arm == a].set_index("prot").sort_index()
den = idx("S_T").surf_ratio  - idx("S0").surf_ratio
num = idx("cyc_S_T").surf_ratio - idx("cyc_S0").surf_ratio
num.mean() / den.mean()        # 0.798468
(num / den).mean()             # 0.817238  (mean-of-ratios, not used)
```

**What the talk should say.**
> "**80 % of the chemistry gain survives the frozen autoencoder round trip**
> (R_F = 0.80; +0.195 before, +0.156 after, n = 8 proteins)." Quote one decimal;
> the third digit is bootstrap noise. Also disclose the cycle control: the round
> trip *by itself* raises `surf_ratio` by +0.0198 [0.000, +0.0546], p = 0.19,
> which is why the paired cycle-controlled form is used.

---

## 5. The generated-protein canonicalization pilot: sample sizes and success rates

**Every place it is recorded.** Four distinct `(population, n, success rate)`
combinations exist. Only the first is "the generated-protein pilot"; the others
are its successors or the real-protein line.

| # | file | script | population | n | peak success | notes |
|---|---|---|---|---|---|---|
| **A** | `results/knob_chi1.parquet`, `population == "gen"` | `scripts/knob_chi1.py:351` | **generated** (LD1 flow samples), **2 samples** | **9 cases** (canon) / **18 rows** (raw: `latent ∈ {ae, ld1}`, duplicates) | **canon 1.000 (9/9) at dose 6 and 8**; raw 0.333 | The original pilot. Plotted as the right panel of `figs/fig2_dose_response.py:122-135`, which filters `frame` but not `latent` → **asymmetric n (9 vs 18)**. |
| **B** | `results/knob_chi1.parquet`, `population == "real"` | same | natural (AFDB/crystal) | **12 cases** | canon 1.000 (12/12) at dose 6, 0.833 at dose 8; raw peak 0.417 | The paired real-protein pilot in the same run. |
| **C** | `results/knob_frame.parquet` / `knob_frame_partial.parquet`, `knob_frame_contrast.csv`, `knob_frame_arms.csv` | `scripts/knob_frame.py` → `scripts/knob_tables.py:123` | **generated**, **32 samples** | **96 cases** per arm × dose (10,752 decodes = 4 arms × 4 directions × 7 doses) | **canon 0.9583 (92/96) at dose 6**; raw 0.1667; `frameJT` 0.6042 at dose 2 / 0.5938 at dose 3; `frameJp` 0.4375 | Scaled-up generated experiment. Symmetric n across arms. This **supersedes A**. |
| **D** | `results/steering.parquet` (+ `knob_chi1_real.parquet`, `knob_chi1_summary.csv`, n = 1193) | `scripts/part_b.py` / `knob_chi1.py --parquet` | **natural, held-out AFDB**, 80 proteins, 480 residues | **509 cases** (and a 1193-case canon-vs-raw variant) | **canon 0.9273 at dose 6** (S2 with identity 0.9136, S3 clash-free 0.6149); random control 0.0766; `knob_chi1_real` canon 0.9220 at dose 6 vs raw 0.2506 | The Part B headline. **Supersedes B.** |

**Resolution.** The "different sample sizes and success rates" are **different
experimental arms on different populations at different scales**, not a
computational error — but **A is methodologically unusable** and must not appear
in the talk: 9 cases from **2** generated structures, with the raw comparison
arm carrying 18 rows because the same 9 cases are counted twice (once per latent
source). Its 100 % canon success rate is `9/9`.

**Which are superseded.**
* **A is superseded by C** (96 cases, 32 generated samples, symmetric arms,
  with shuffled/random/reversed nulls). Use C for any generated-protein claim.
* **B is superseded by D** (509 held-out AFDB cases, protein-clustered
  bootstrap, train/test split by protein, norm-matched random control, dose-0
  guard).
* **Note for coordination:** Agent A is running a *new* matched
  canonicalised-vs-raw experiment on the **509 held-out AFDB cases**. That will
  supersede the canon-vs-raw contrast in **B** and in `knob_chi1_real.parquet`
  (n = 1193). It does **not** supersede **C**, which is the only
  *generated-protein* canonicalised-vs-raw comparison.

**Evidence.**
`results/knob_chi1.parquet`; `results/knob_frame.parquet`;
`results/knob_frame_contrast.csv`; `results/knob_chi1_summary.csv`;
`results/steering.parquet`; `figs/fig2_dose_response.py:40-46,122-135`;
`scripts/knob_chi1.py:351,367`; `scripts/knob_tables.py:123-128`.

```python
k = pd.read_parquet("results/knob_chi1.parquet"); k = k[k.population == "gen"]
k["S1"] = (k.new_state == k.target).astype(float)
k[(k.frame=="canon") & (k.arm=="direction")].groupby("dose").S1.agg(["mean","size"])
#   dose 6 -> 1.0, size 9 ; sample.nunique() == 2 ; latent == {"ae"}
k[(k.frame=="raw")   & (k.arm=="direction")].groupby("dose").S1.agg(["mean","size"])
#   dose 6 -> 0.333, size 18 ; latent == {"ae","ld1"}
f = pd.read_parquet("results/knob_frame.parquet")
f[(f.arm=="canon") & (f.sarm=="direction")].groupby("dose").hit.agg(["mean","size"])
#   dose 6 -> 0.9583, size 96 ; population == {"gen"}, 32 samples
d = pd.read_parquet("results/steering.parquet")
((d.new_state == d.target) & (d.arm=="direction") & (d.dose==6)).sum()  # 472 / 509
```

**What the talk should say.**
> Generated proteins: "**96 residue-transition cases in 32 generated structures;
> the canonical-frame edit hits the target rotamer 95.8 % of the time against a
> 13.5 % shuffled-label null.**"
> Natural proteins: "**509 cases in 480 residues from 80 held-out AFDB proteins;
> 92.7 % at dose 6 against a 7.7 % norm-matched random control.**"
> Never quote the 9-case / 100 % pilot.

---

## 6. RSA > 0.25 or RSA > 0.5 per chemistry metric

**Resolution — the repo uses *three* exposure definitions, and `surf_ratio`
really does use RSA > 0.5 while the patch/area metrics use RSA ≥ 0.25. Both
numbers in the question are correct, for different metrics.**

### Threshold per metric

| metric | exposure rule | residue set | defined at |
|---|---|---|---|
| **`surf_ratio`** | **RSA > 0.5** | HYD9 | `scripts/a5_b4.py:212,217-219`; duplicated in `scripts/exp_correction_noise.py:114,119`; `scripts/cf8_phaseB2.py:61`; `scripts/a6_reproduce.py:93` |
| `p_exposed_hyd`, `p_exposed_pol` | **RSA > 0.5** | HYD9 / complement | `scripts/a4_placement.py:94-95` |
| `sr_rsa_strict` | RSA > 0.5 | HYD6 | `scripts/a6_reproduce.py:94` |
| `largest_patch`, `n_patches_ge3` | **RSA ≥ 0.25**, single-linkage Cβ–Cβ ≤ 8 Å | HYD9 | `scripts/diag_hydrophobic_patches.py:48,66`; `scripts/a5_b4.py:210-211`; `scripts/exp_correction_noise.py:115` |
| `n_exposed_hyd`, `exposed_hyd_sasa` / `exp_hyd_sasa` | **RSA ≥ 0.25** | HYD9 | `scripts/a5_b4.py:210,220-221`; `scripts/a4_placement.py:96`; `scripts/a5_refine.py:474` |
| `mean_rsa`, `mean_rsa_hyd` | **no threshold** (plain mean RSA) | all / HYD9 | `scripts/a5_b4.py:216`; `scripts/a4_placement.py:97` |
| `buried` (per-residue flag) | **RSA < 0.25** | — | `laprot/features.py:179` |
| **`wsurf_ratio`, `wexp_mass`, `wexp_per_res`, `wpatch_*`, `largest_patch_h6`, `n_exposed_h6`** | **no RSA** — virtual-Cβ **neighbour count ≤ 17** within 10 Å | hydrophobicity *weight* W (Black–Mould, Phe = 1), no set | `scripts/a5_b4.py:71,74,235,244-253`; `nbr_cut` supplied as `CUT = 17` in `scripts/a5_survival.py:61`; `scripts/a7_alphabet.py:71,77` |
| **`surf_ratio_free`, `largest_patch_free`, `n_exposed_hyd_free`** | **no RSA** — neighbour count ≤ 17 | HYD9 | `scripts/a5_b4.py:282-293` |
| `sr_HYD9`, `sr_HYD6`, `sr_HYD7`, `patch_*` | **no RSA** — neighbour count ≤ 17 | HYD9/HYD6/HYD7 | `scripts/a7_alphabet.py:71,77,82-87` |
| `sr_bbrsa` | backbone-only RSA > 0.5 (N,CA,C,O,CB only) | HYD9 | `scripts/a6_reproduce.py:95` |
| `sr_bbrsa_terc` | backbone-only RSA ≥ its own 2/3 quantile | HYD9 | `scripts/a6_reproduce.py:96` |
| `sr_nbr` | neighbour count ≤ its own 1/3 quantile | HYD9 | `scripts/a6_reproduce.py:97` |
| `hpatch_*`, `hpatch_sc_*` | **per-atom SASA floor** (not residue RSA); nonpolar = element C or S | atoms | `scripts/a5_hpatch.py:40-45,68-69` |

HYD9 = {ALA, VAL, LEU, ILE, MET, PHE, TRP, PRO, CYS}
(`a5_b4.py:79`, `a6_lib.py:53`, `cf8_phaseB2.py:49`).
HYD6 = {VAL, LEU, ILE, MET, PHE, TRP}. HYD7 = HYD6 ∪ {TYR}.

### Threshold per table

| table | mix present |
|---|---|
| `results/cf/cf8_phaseB2.parquet` | **mixed**: `surf_ratio` + `p_exposed_hyd` + `p_exposed_pol` at **RSA > 0.5**; `largest_patch` + `n_patches_ge3` + `exp_hyd_sasa` at **RSA ≥ 0.25**; `mean_rsa`, `mean_rsa_hyd` unthresholded. (Written via `cf5_phaseB.metrics` → `exp_correction_noise.measure` + `a4_placement.hyd_rsa`.) |
| `results/cf/cf7_cycle.parquet`, `results/cf/cf10_phaseC.parquet` | same mix as cf8 (same `metrics()` path). |
| `results/a5_proteins.parquet` | **mixed**: `surf_ratio` at RSA > 0.5 (via `exp_correction_noise.measure`); `n_exposed_hyd`, `exposed_hyd_sasa`, `largest_patch_area` at RSA ≥ 0.25 (`a5_refine.py:473-474`); `largest_patch`, `n_patches_ge3` at RSA ≥ 0.25. |
| `results/a5_residues.parquet` | per-residue; `buried` = **RSA < 0.25** (`laprot/features.py:179`). |
| `results/a5_b4.parquet`, `a5_canonical.parquet`, `a5_survival.parquet` | **triple mix**: RSA > 0.5 (`surf_ratio`), RSA ≥ 0.25 (`largest_patch`, `exposed_hyd_sasa`), **neighbour-count ≤ 17** (all `w*` and `*_free` columns), **atom-SASA** (`hpatch_*`). |
| `results/a7_alphabet.parquet`, `a7_panel.parquet` | **no RSA at all** — entirely neighbour-count ≤ 17. |
| `results/a6_reproduce.parquet` | five exposure definitions side by side, by design (it is the sensitivity audit): `sr_rsa` RSA > 0.5, patches RSA ≥ 0.25, plus bbrsa/tercile/neighbour variants. |

### Figures that mix thresholds

* **`figs/fig6_sidechain.py` panel B** — `surf_ratio` (RSA > 0.5),
  `exp_hyd_sasa` (RSA ≥ 0.25) and `p_exposed_hyd` (RSA > 0.5) as three bars in
  **one** panel. Must be split or restricted.
* **`figs/fig4_temperature.py`** — panel C is RSA ≥ 0.25 (correctly captioned),
  panel D is **neighbour-count ≤ 17** but the panel label says only "weighted
  surface enrichment". Different panels, so acceptable, but the D caption must
  name its exposure rule rather than imply RSA.
* `figs/fig5_tradeoff.py`, `figs2/fig6a_tradeoff.py` — single metric
  (`surf_ratio`), consistent at RSA > 0.5. Fine on thresholds.

**What the talk should say.**
> Every slide that shows the **enrichment** number (`surf_ratio`,
> `sr_rsa`) says "**hydrophobic enrichment among residues with RSA > 0.5**".
> Every slide that shows **patch size or exposed apolar area** says
> "**RSA ≥ 0.25, single-linkage Cβ–Cβ ≤ 8 Å**". The area-weighted
> variant (`wsurf_ratio`) is **not** an RSA metric — call it "exposed by
> Cβ-neighbour count ≤ 17". Never put two of these in one panel.

---

## 7. Does the steering clash statistic measure existing, new, or both clashes?

**Resolution — it measures the TOTAL absolute clash count present in the decoded
structure (existing + new), not a delta. The dose-0 baseline is what licenses
reading the increase as "newly introduced".**

### Exactly what is counted (`laprot/steering.py:43-54`)

```python
CLASH_CUTOFF = 2.5   # steering.py:23

def clash_count(coords, atom_mask, i, cutoff=CLASH_CUTOFF) -> int:
    side = [k for k in range(37) if k not in BACKBONE and atom_mask[i, k]]
    if not side: return 0
    others = np.ones(len(coords), dtype=bool)
    others[max(0, i - 1): i + 2] = False          # exclude i-1, i, i+1
    om = atom_mask & others[:, None]
    d = np.linalg.norm(coords[i, side][:, None, :] - coords[om][None, :, :], axis=-1)
    return int((d < cutoff).sum())
```

* **Which atoms:** the *edited residue i*'s **side-chain heavy atoms only**
  (atom37 slots minus `BACKBONE = {N, CA, C, O}`, `steering.py:18`), against
  **all present heavy atoms** — backbone *and* side chain — of the other
  residues.
* **Cutoff:** inter-atomic distance **< 2.5 Å**.
* **Neighbour exclusion:** residues **i − 1, i and i + 1** are excluded
  entirely (`others[max(0, i-1): i+2] = False`), so covalent and
  nearest-neighbour contacts cannot register.
* **Unit:** a **count of atom pairs**, not of residues and not a boolean. One
  badly placed side chain can contribute many pairs (observed max 31).
* It is **one-sided**: only residue i's side chain is probed, so it cannot see
  clashes elsewhere in the structure.

### The dose-0 baseline (`results/steering.parquet`, 509 cases)

Dose 0 is **no edit** — the latent is decoded unmodified — so it measures
clashes already present in the **decoder's own reconstruction** (not in the
natural AFDB input structure). `bb_shift` at dose 0 is exactly 0.0.

| dose | direction: mean pairs | direction: % of cases with ≥1 | random: mean pairs | random: % with ≥1 |
|---|---|---|---|---|
| **0** | **0.0118** | **1.18 %** (6 / 509) | **0.0118** | **1.18 %** |
| 1 | 0.0806 | 5.89 % | 0.0570 | 4.72 % |
| 2 | 0.2220 | 11.59 % | 0.1650 | 9.04 % |
| 3 | 0.5167 | 17.29 % | 0.4106 | 14.15 % |
| 4 | 0.9037 | 25.34 % | 0.5678 | 16.31 % |
| **6** | **1.6287** | **33.99 %** | 0.8821 | 22.40 % |
| 8 | 2.1120 | 37.92 % | 1.3399 | 25.93 % |

Baseline is **0.0118 pairs per case; 6 of 509 cases have one clash each**
(ARG 131 of A0A0G4FQZ6, GLN 68 of A0A0L8MFB2, VAL 54 of A0A0M8WNQ9, SER 30 of
A0A0Q0EJ62, GLU 14 of A0A0Q5ZE53, SER 22 of A0A0Q8J2Y5). The paired
dose-6-minus-dose-0 mean is **+1.6169**, i.e. **99.3 % of the dose-6 count is
newly introduced**. Only 1.18 % of cases carried a pre-existing clash, and
33.79 % of cases show a strict increase.

**Consequence for interpretation.** Because the baseline is ~0, the absolute
statistic and the newly-introduced statistic coincide numerically — but the
*description* must be the absolute one, because that is what the code computes.
Also note the random control is **not clash-free** (0.88 pairs at dose 6): a
third of the clash burden is the cost of moving a side chain at all, not of
moving it in the fitted direction.

**Evidence.** `laprot/steering.py:18,22,23,43-54`;
`results/steering.parquet` (7126 rows = 2 arms × 7 doses × 509 cases);
`figs/fig2_dose_response.py:44-46` (criterion `S3 = S2 & (clashes == 0)`).

```python
d = pd.read_parquet("results/steering.parquet")
b = d[(d.arm == "direction") & (d.dose == 0)]
b.clashes.mean(), (b.clashes > 0).sum(), len(b)     # 0.01179, 6, 509
m = d[d.arm=="direction"].pivot_table(index=["pid","resi","transition"],
                                      columns="dose", values="clashes")
(m[6.0] - m[0.0]).mean(), (m[0.0] > 0).mean()       # 1.6169, 0.01179
```

**What the talk should say.**
> "We count **side-chain heavy-atom pairs closer than 2.5 Å** between the edited
> residue and any residue other than itself and its two sequence neighbours.
> The unedited decode scores **0.012 pairs per case (6 of 509 cases)**, so the
> **1.63 pairs at the operating dose are essentially all introduced by the
> edit** — and a norm-matched random edit of the same size already costs 0.88,
> so about half of it is the price of moving a side chain at all. **66 % of
> cases stay completely clash-free** at the operating dose."
>
> Do **not** say "the edit introduces no clashes", and do **not** describe the
> statistic as a change in clashes — it is an absolute count whose baseline
> happens to be near zero.

---

## 8. Bonus check: the figure-4 three-bar surface-enrichment numbers

**Resolution — the matched triple is `0.1906 / 0.5920 / 0.6496`, all from one
table, one exposure threshold and one residue set.**

| bar | value | n | mean L | population / origin |
|---|---|---|---|---|
| **default La-Proteina (generated)** | **0.1906** | **80** | 162.8 | `results/knob_samples.npz` — stock LD1 (`LD1_ucond_notri_512`, AE1_ucond_512, **400 integration steps, no noise knob**), 16 samples each at L = 64, 100, 150, 200, 300 (`scripts/knob_sample.py:67-80`). GENERATED, not refolded. |
| **crystal** | **0.5920** | **90** | 166.3 | `data/crystal/*.pdb`, deposited experimental structures, 40 ≤ L ≤ 320, no pLDDT filter (`scripts/diag_hydrophobic_patches.py:118-129`). |
| **AFDB** | **0.6496** | **90** | 154.9 | `data/structures/*.pdb`, AlphaFold DB predictions, **pLDDT ≥ 80**, 40 ≤ L ≤ 320 (same lines). |

* **Table:** `results/a6_reproduce.parquet`, column **`sr_rsa`**, grouped by
  `arm` (`generated` / `experimental` / `afdb`).
* **Script:** `scripts/a6_reproduce.py:45-61` (population), `:93` (metric).
* **Hydrophobic definition:** **HYD9** = {ALA, VAL, LEU, ILE, MET, PHE, TRP,
  PRO, CYS} (`scripts/a6_lib.py:53`).
* **RSA threshold:** **RSA > 0.5**, with the Tien et al. 2013 *theoretical*
  maximum-ASA denominator and Biopython Shrake–Rupley SASA
  (`scripts/a6_lib.py:7,175`).
* **Metric:** `surf_ratio = P(hydrophobic | RSA > 0.5) / P(hydrophobic)` —
  composition-normalised, so **1.0 = random placement** and natural proteins sit
  **below** 1.0. The model sits **LOW**, i.e. it **under-exposes** hydrophobics;
  the interventions push exposure **up** toward nature. (Several repo write-ups
  state this backwards.)
* `a6_reproduce.parquet` is Agent 6's **independent re-implementation** (own PDB
  parser, Biopython instead of mdtraj, hand-typed Tien table, scipy connected
  components). It is also the **only saved table that holds all three arms'
  `surf_ratio` on one code path** — the project's own path wrote
  `results/hydrophobic_patches.parquet`, which has patch counts and areas but
  **no `surf_ratio` column**. The project's own prose values (0.190 / 0.590 /
  0.649, `EXPLORATORY-overidealisation.md:173,232`) agree to ±0.0006.

### Which "default" value is which — 0.155 vs 0.182 vs 0.19

| value | n | source table | arm / filter | verdict |
|---|---|---|---|---|
| **0.1906** | **80** | `results/a6_reproduce.parquet`, `sr_rsa` | `arm == "generated"` (`knob_samples.npz`, stock LD1, L = 64–300) | **USE THIS.** Only value measured on the *same* code path, *same* length distribution and *same* threshold as the crystal and AFDB bars. |
| 0.1607 | 30 | `results/a3_noise_sweep.parquet`, `surf_ratio` | `bb_noise == 0.1 & lat_noise == 0.1 & stage == "canonical"` (bank `correction_samples.npz`, L = 128) | Correct for the η_z-sweep figure, where the x-axis arms must all come from this sweep. Also `a5_proteins.parquet` `source == "low", refiner == "none"` = 0.1607. Not interchangeable with 0.1906 (different bank, single length). |
| **0.1825** | **8** | `results/a3_noise_sweep.parquet` | same arm, `stage == "exploratory"`, L = 128 | An **8-sample exploratory pilot** of the same setting. Also `a5_proteins.parquet` `a3_bb0.1_lat0.1_L128 / none` = 0.1825. Underpowered; do not headline. |
| **0.1547** | **46** | computed on the fly by `figs2/fig6a_tradeoff.py` and `figs/fig5_tradeoff.py` | `bb_noise == 0.1 & lat_noise == 0.1 & ~arm.contains("PILOT\|FINAL")` | **ARTIFACT — do not use.** Pools 30 (canonical, L=128, 0.1607) + 8 (exploratory, L=128, 0.1825) + **8 (exploratory, L=200, 0.1041)**. `(30·0.1607 + 8·0.1825 + 8·0.1041)/46 = 0.15468`. The L = 200 bank drags it down; the filter does not exclude `stage == "exploratory"`. **This is the "0.155" in the repo's chemistry axis** (`figures_talk/v2/fig6a_tradeoff.json` → `points[0].sr = 0.1547`). |
| 0.155 (prose) | — | `OVERNIGHT-PROTOCOL.md:4072,4082`, `PREREG-motif.md:48`, `AUDIT-methodology-II.md:528` | — | **Not a surf_ratio at all.** It is **0.155 Å all-atom motif RMSD** from the LD4 motif-scaffolding experiment. Pure unit confusion if placed on a chemistry axis. |
| 0.1533 | 40 | `results/a5_survival.parquet` | `arm == "B0_default"` (design + ESMFold-refold sides pooled) | A *different* population (includes refolded structures). Not the generated default. |
| 0.1852 | 24 | `results/mechanism_interventions.parquet` | `arm == "seeds"` | Freshly re-generated 400-step samples, the G1 comparability gate for the cached bank. Confirms 0.19 rather than replacing it. |

### Other natural references in the repo (do not cross-mix)

| crystal | AFDB | n | table | filter |
|---|---|---|---|---|
| **0.5920** | **0.6496** | 90 / 90 | `a6_reproduce.parquet` (`sr_rsa`) | 40 ≤ L ≤ 320; AFDB pLDDT ≥ 80 |
| 0.5946 | 0.6457 | 30 / 30 | `a5_proteins.parquet` (`refiner == "none"`) | 40 ≤ L ≤ 320, AFDB pLDDT ≥ 80, first 30 qualifying files (`a5_refine.py:506-510,654-656`) |
| 0.6902 | — | 8 | `cf7_cycle.parquet` / `cf10_phaseC.parquet` (`arm == "nat"`) | 60 ≤ L ≤ 200 **and complete side chains** (`cf7_cycle.py:180-192`) — a small, atypically high subset |
| 0.590 | 0.649 | — | hardcoded constants `NAT_EXP`, `NAT_AFDB` | `cf6_phaseB_analyse.py:24`, `cf9_phaseB2_analyse.py:23`; `SR_TARGET = 0.649` is the `T` arm's optimisation cap (`cf8_phaseB2.py:50`) |

**Evidence.**
```python
pd.read_parquet("results/a6_reproduce.parquet").groupby("arm").agg(
    n=("sr_rsa","size"), sr=("sr_rsa","mean"), L=("L","mean")).round(4)
#  afdb          90  0.6496  154.889
#  experimental  90  0.5920  166.267
#  generated     80  0.1906  162.800

s = pd.read_parquet("results/a3_noise_sweep.parquet")
s[(s.bb_noise==0.1) & (s.lat_noise==0.1)].groupby(["stage","L"]).agg(
    n=("surf_ratio","size"), sr=("surf_ratio","mean")).round(4)
#  canonical   128  30  0.1607
#  exploratory 128   8  0.1825
#  exploratory 200   8  0.1041      <- the contaminant
```

**What the talk should say.**
> "Stock La-Proteina places hydrophobics on the surface at **0.19× its own
> composition baseline**; deposited crystals sit at **0.59** and AlphaFold
> predictions at **0.65**, where **1.0 is random placement**. So the model
> **under-exposes** hydrophobics by roughly 3×, and the interventions push
> exposure **up** toward nature.
> n = 80 generated / 90 crystal / 90 AFDB; hydrophobic = {A,V,L,I,M,F,W,P,C};
> exposed = RSA > 0.5; `results/a6_reproduce.parquet`."
>
> Use **0.19**. Use **0.16** only on the η_z-sweep figure, and say there that it
> is the 30-sample L = 128 bank. Never use **0.155**.

---

# Addendum — four further discrepancies found while building the v2 figures

Found by the figure agents, not by the audit pass. Same standard of evidence:
resolved against code and saved data, never against prose.

## 8. The audit documents describe a sampler escape that our code path does not have

**Claim.** `AUDIT-methodology.md:320-322` and `AUDIT-methodology-II.md:212-214`
state that below `t_lim_ode_below = 0.02` the sampler substitutes
`sc_scale_noise_def = 0.3` for η.

**Resolution: wrong for the mode we run.** In
`vendor/la-proteina/proteinfoundation/flow_matching/rdn_flow_matcher.py` that
substitution exists only in the `vf_ss` and `vf_ss_sc_sn` branches. We run
`sampling_mode: "sc"`, which has **no lower escape**. There *is* an upper one:
above `t_lim_ode = 0.98` the sampler leaves the SDE for an ODE step with the
score scaled 1.5, so η acts only on t ≤ 0.98.

**Also found:** in `sc` mode `sc_scale_score` is read (line 309) and never used
in the SDE branch. Our `sc_scale_score: 1.0` setting is a no-op and the drift is
exactly `v + g_t·s`.

**What the talk should say.** The SDE step is
`Δx = (v + g_t·s)dt + sqrt(2·g_t·η·dt)·ε`, nsteps 400, η acting on t ≤ 0.98.
Figure 5 states the escape that applies and omits the one that does not.

## 9. The published steering run's eval slice is [160:300], not [160:220]

**Claim.** Reproduction notes describe the held-out set as
`sorted(data/structures/*.pdb)[160:220]`.

**Resolution.** That slice yields only 30 of the published 80 proteins. The
published run used `--test-proteins 140`, i.e. `paths[160:300]`, as recorded at
`README.md:1706`. With the corrected slice, `scripts/part_b_frames.py` reproduces
the exact 509 (pid, resi, transition) cases, and its canonical arms are
**bit-identical** to the published ones across all 3563 rows per arm.

## 10. R_F rounds to 0.798, not 0.799

Item 4 above resolved the 0.801-vs-0.799 dispute in favour of the recomputed
ratio-of-means, 0.155686 / 0.194982 = **0.798468**. To three decimals that is
**0.798**. Figures show `R_F ≈ 0.80` with 0.798 beneath.

## 11. `apolar_pr` has no RSA threshold at all

**Claim (mine, in briefing).** Figure 6b's axis is an RSA ≥ 0.25 quantity.

**Resolution: false.** `apolar_pr = hpatch_total / L`, and
`scripts/a5_hpatch.py:hpatch_from_atoms` defines exposure as per-**atom**
SASA > `min_atom_sasa`, called with `min_atom_sasa = 0.0`. There is no RSA
threshold anywhere in that path. Figure 6b is labelled "exposed apolar (C+S)
atom area per residue" with a note that exposure is per-atom SASA > 0,
explicitly distinguished from fig6a's RSA > 0.5.

## 12. The η_z 1.5 chemistry point was contaminated and has moved

**Claim.** η_z 1.5 sits at `surf_ratio` 0.6691, above the AFDB reference.

**Resolution.** The inherited filter
`bb_noise == 0.1 and not arm.str.contains("PILOT|FINAL")` pooled canonical with
exploratory stages, mixed L=128 with L=200 at η_z 1.5, and excluded
`bb0.1_lat1.5_FINAL` — which `scripts/a3_parents.py:155` aliases to
`etaz1.5_a3bank`, i.e. the *same 30 structures* whose co-designability is on the
y axis. Restricted to one stage, L=128, seeds 0/1/2, n=30 per point, the point
moves **0.6691 → 0.5792**: from above AFDB to just below crystal. There is no
canonical η_z 1.5 arm at all; `final` is the only matched option.

**What the talk should say.** The knob reaches crystal-like surface chemistry at
20% co-designability. It does not overshoot both natural references.
