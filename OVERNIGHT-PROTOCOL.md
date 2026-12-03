# Overnight protocol — 2026-12-03, deadline 09:00 PST

Coordinator-owned. Supplements `PROTOCOL-benchmark.md` (amendments 1-20), which
remains binding. Written 00:15 PST, **before any selective-repair result
exists.**

## 0. Timetable (hard)

| time | stage |
|---|---|
| 00:15-01:15 | **Stage 1** finish outstanding work, audit, calibrate per-protein gates, literature, launch cheap pilots |
| 01:15-03:30 | **Stage 2** pilot triage at n=10 seed 0; kill losers fast |
| 03:30-06:00 | **Stage 3** FREEZE winners, run n=30 over seeds 0/1/2 with matched baselines |
| 06:00-07:30 | **Stage 4** mechanism + length replication (L=200) |
| 07:30-08:15 | **Stage 5** assembly, figures, audit sign-off |
| **08:15** | **STOP launching anything new.** Checkpoint only. |
| 08:15-09:00 | final report |

No experiment may be launched after 08:15 that cannot finish by 08:50.

## 1. THE FROZEN PRIMARY CRITERION — a "usable design"

**Frozen 00:15 PST 2026-12-03. Not to be altered after any arm's result is
seen.** A generated protein counts as **usable** iff ALL of:

- **U1** scTM >= 0.8, ESMFold on its own sequence, **residue-indexed**
  alignment (`scTM_indexed`, not raw TM-align — amendment 16/19)
- **U2** mean pLDDT >= 70
- **U3** per-protein physical validity: every one of CA-CA mean and sd
  (break-excluded >4.5 A), clash (SG-SG excluded), `clash30` (**floor and
  ceiling**), Rg/L^0.38, C-N (break-excluded 2.0 A) inside the **1st-99th
  percentile of the natural crystal+AFDB population.** Agent 6 calibrates and
  freezes these six numbers **from natural structures only**, tonight, before
  any arm is scored. Specifying the rule now and the numbers from nature keeps
  this non-circular. Amendment 14e forbade per-protein use of the *arm-mean*
  gates; this is a separate, properly calibrated per-protein set.
- **U4** largest **identity-free** patch >= 6 (virtual-CB burial from N/CA/C,
  Agent 5's artifact-immune metric). Full k=3..10 sweep and the continuous mean
  reported alongside, always.
- **U5** SAP_max inside the natural range **[0.143, 1.433]**

**Yield measures** (all must be reported, all denominators counted honestly):
1. usable designs per **100 generation attempts**
2. usable designs per **hour of total compute** (generation + redesign +
   packing + refolding, including failures)
3. usable designs per **expensive refold**
4. **diversity among usable designs**: mean pairwise sequence identity AND mean
   pairwise TM-score. Near-duplicates (seq id > 0.9 AND TM > 0.9) collapse to
   one.

**Every rejected candidate, failed generation, failed redesign and wasted
refold is counted in the denominators.** Report failed arms.

**LABELLING, non-negotiable:** after any sequence redesign, scTM measures
**fixed-backbone designability of a new sequence on LD1's backbone**, NOT
La-Proteina's **all-atom co-designability**. These are different quantities and
must never share a column heading.

## 2. Agent roles tonight

| agent | tonight's remit |
|---|---|
| **1** | literature: constrained/masked ProteinMPNN, selective sequence repair, hybrid co-design, multi-objective candidate selection, QD metrics. Does our method already exist? |
| **2** | ESMFold. Sole owner of slot `a`. Continuously drains the refold queue. Enforces indexing/thresholds. |
| **3** | sampling + **parent backbones**. Finish sweeps; produce the matched parent populations every redesign arm shares. Backbone vs latent. |
| **4** | **selective & constrained redesign** — tonight's primary method (A-E). Mutation budgets, matched random controls, iteration. |
| **5** | physical quality + chemical diversity: FASPR, surface chemistry, H-bonds, salt bridges, SAP, covalent geometry, Rg-adjusted. |
| **6** | adversarial auditor. **First task: calibrate the six U3 per-protein bounds from natural structures, plus the `clash30` floor (owed from amendment 17a).** |
| **7** | **NEW — joint evaluation metric.** May be a contribution in its own right. |

## 3. Compute budget and RAM (tighter than before)

**CORRECTED 00:30 — the machine is fine, and my first reading was wrong.**
`vm_stat` "Pages free" showed 0.2 GB and `vm.swapusage` showed 9 GB used, which
looked like thrashing. It is not: `memory_pressure` reports **74% system-wide
free**, and **pageouts are 481K against 79M pageins**, i.e. essentially nothing
is being evicted. The swap figure is historical and the low free-page count is
just macOS using RAM as cache. **Do not use `vm_stat` free pages or
`vm.swapusage` to decide concurrency on this machine** — use
`memory_pressure | grep "free percentage"`, and treat below ~20% as the stop
condition.

Physical RAM **38.7 GB**. ESMFold measured at **16.5 GB RSS**; LD1 generation
peaks ~6.7 GB. Together 23.2 GB, which is safe. So:
- **Slot `a`: ESMFold only, serial.** Never two ESMFold processes.
- **Slot `b`: ONE other heavy job, LD1 generation included.** ProteinMPNN and
  FASPR are light (<1 GB).
- Analysis, auditing, literature and implementation need **no lock**.

ESMFold throughput: **35.3 s/seq at L=128**, 79.9 s at L=200. Across the window
that is ~600 refolds realistically. Allocation: pilots ~60, final ~200,
mechanism ~120, replication ~80, reserve ~140. **Pilot at n=10 seed 0 to
triage; only frozen winners get n=30 across seeds 0/1/2.**

## 4. Established facts — do NOT re-derive (see PROTOCOL-benchmark.md)

- Frontier so far (canonical bank, L=128, n=30): B4 MPNN best-of-2 scTM
  **0.979** [0.966,0.987] / 100% pLDDT>=70; B0 default **0.933**
  [0.882,0.970] / 93%; eta_z=1.0 **0.791** [0.724,0.851] / 53%; eta_z=1.5
  **0.635** [0.556,0.718] / 20%. Designability falls monotonically in eta_z.
- **B1 := eta_z 1.0**, backbone 0.1 (amendment 20, pre-registered reversal).
- **B0 is Pareto-dominated by B4. B4 is the baseline to beat.** Our target is
  the ~40% of the gap MPNN already closes, not 0%.
- Gap to natural closed (identity-free): patch 29.6% (B4) vs 38.2% (noise);
  `surf_ratio` 40.1% vs 73.6%. **Best anywhere is 38.2%.**
- **Composition is solved by both methods; placement by neither.**
- Patch recovery **survives** co-designability filtering (~95% of the
  `surf_ratio` effect). Real cost is **yield: 86.7% -> 48.3%**.
- SAP: no arm leaves the natural range. Patch recovery != aggregation blow-up.
- Backbone noise is a **compactness** knob (corr with Rg +0.987); it inflates
  the patch metric by expanding and under-delivers even so. Latent noise is the
  real axis, and **eta_z > eta_x is unexplored upstream** — our novelty.
- MPNN identity to LD1: **0.384 on high-noise backbones vs 0.566 on default** —
  MPNN disagrees most where the diversity lives. Live tension hypothesis.

## 5. Failed approaches and WHY — do not repeat without a new reason

- **Gradient guidance on decoded structures**: published (GOLD, NeurIPS 2026
  Spotlight) AND the gradient buys nothing (clash CIs overlap; 5000:1 cost).
  Overhead was only 1.81-1.96x, so **cost was never the objection**.
- **Identity guidance**: decoder sequence head is **saturated** (softmax
  max-prob 1.000000, grad norm 9e-6, objective change exactly 0.0).
- **Placement guidance**: *does* work (+0.062 `surf_ratio`, 30x FASPR) but costs
  **-29.7% H-bonds**, and exposed hydrophobic SASA +14% vs surf_ratio +12.5% —
  the gain and the aggregation cost are the same quantity twice.
- **In-loop CA projection**: destabilises the trajectory (a purely repulsive
  push integrates into net expansion). Post-hoc element-aware is fine.
- **The 15 ms CA operator as a general refiner**: +382% clashes on real
  crystals; -23.5% H-bonds because its 3.4 A threshold exceeds an H-bond.
- **Forcing natural composition**: Goverde et al. — solubility up slightly,
  successful designs down.
- **Targeted windowed latent noise**: 0/10 patches, worse than the global knob.

## 6. Agent 7 — the joint metric (frozen before final arms)

Build and freeze a joint quality-diversity score. Requirements:
- joint at the **individual-protein** level, then aggregated over the population
- penalises diversity bought with invalid geometry, backbone expansion
  (Rg-adjusted) or poor folding
- does **not** reward aggregation-prone chemistry (SAP-aware)
- rewards **population** diversity, not repeated near-duplicates
- calibrated on **natural** structures + negative controls
- robust to reasonable threshold/weight/normalisation changes (report
  sensitivity)
- **non-circular**: must not reuse the objective any proposed method optimises
- **build synthetic counterexamples designed to fool each candidate metric** —
  especially `proj_at_late`, which passes every current gate while being
  partially unfolded with H-bonds -62% and would otherwise rank as the study's
  best diversity result
- compare against published QD metrics (Pareto hypervolume, QD-score, novelty
  search, Protein FID, SHAPES) before claiming novelty

Report the full frontier and all individual metrics alongside, always, so the
composite can never hide a failure.

## 7. Discipline

- Separate exploratory tuning from final evaluation. **Never select a winner on
  the same refolds used to validate it.**
- Pre-register predictions in a commit before running. Agent 3's pre-registered
  reversal and Agent 4's registered failures are the model.
- Protein-level bootstrap; multiple candidates from one backbone are **not**
  independent (amendment 9c: that bug made CIs 1.6-1.8x too narrow).
- Match **n as well as seed** — seed 0 at n=10 != seed 0 at n=8 (amendment 20a).
- Identical seed does NOT guarantee identical samples; match batch shape too.
- Verify ProteinMPNN actually preserved every protected residue, position by
  position. Verify packed coordinates correspond to the redesigned sequence.
- `main` untouched. No pushes. No paid services. Do not kill unrelated
  processes.
