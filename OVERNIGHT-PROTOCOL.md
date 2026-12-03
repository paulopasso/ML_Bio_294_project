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


---

# AMENDMENT 21 (coordinator, 01:00) — THE COMBINATION ARM WINS, AND THE PLANNED METHOD IS DEAD

## 21a. The result

**Arm: La-Proteina at raised LATENT noise (eta_z = 1.0, backbone noise left at
0.1), generated sequence DISCARDED and redesigned with ProteinMPNN, then
FASPR-packed.**

Joint usable-design yield, frozen criterion U1+U2+U4+U5 (**U3 pending Agent
6**, so all counts can only fall):

| arm | usable | patch_free | SAP_max | scTM_indexed |
|---|---|---|---|---|
| **COMBINATION** | **20/30 = 0.667** [0.500, 0.833] | **10.37** | 0.465 | 0.9577 |
| B4 MPNN on default backbones | 14/30 = 0.467 [0.300, 0.667] | 6.83 | 0.301 | 0.9642 |
| high noise alone | 10/30 = 0.333 | 7.67 | 0.590 | 0.7784 |
| B0 default La-Proteina | **2/30 = 0.067** | 3.97 | 0.168 | 0.9319 |
| *crystal (U4,U5 only)* | *17/30 = 0.567* | *11.10* | *0.667* | — |
| *AFDB (U4,U5 only)* | *27/30 = 0.900* | *16.20* | *0.928* | — |

Closes **66.1%** of the identity-free gap to natural; previous best anywhere was
**38.2%**. **SAP FALLS to 0.465 from the parent's 0.590 while patch rises ~40%**
— more exposed hydrophobic clustering at *lower* aggregation propensity, the
strongest evidence against the Ovo position anywhere in this project. MPNN's
H-bond cost, significant on default parents (-0.098 [-0.142, -0.058]), is **not
significant here** (-0.035 [-0.073, +0.001]).

## 21b. WHAT IS AND IS NOT ESTABLISHED

**Significant:** the continuous diversity advantage over B4,
**+3.53 patch [+1.00, +6.27], MWU p = 0.0073** — but only for `mpnn_i`=0;
`mpnn_i`=1 gives **p = 0.0998**. The significance is **not stable across the
two sequences per backbone** and must be reported that way.

**NOT significant:** the joint yield advantage. **Fisher 20/30 vs 14/30,
OR 2.29, p = 0.19.** The pooled 39/60 vs 27/60 gives p = 0.043 but the rows are
**not independent** (2 sequences per backbone), so that p is anti-conservative
and **is not quoted**. Power analysis: **n ~ 95 per arm** resolves it. Agent 3
is generating +65 parents; scaled arms use **1 sequence per backbone** to keep
rows independent.

**Unverified:** `scripts/coord_joint_yield.py` joins Agent 5's table to Agent
2's **by order**. Agent 6 is checking against `src_key`. The headline rests on
it.

## 21c. THE PLANNED PRIMARY METHOD IS DEAD, AND ITS PREMISE WAS THE FALSE PART

Selective sequence repair assumed **full redesign destroys the unusual chemical
environments responsible for diversity.** Agent 5 tested it directly and found
the **opposite**: full redesign *improves* the chemistry on high-noise parents.
So there is nothing to protect, and preserving LD1's residues at those
positions should make things worse. **The budget sweep was not built.** On
high-noise backbones **LD1's own sequence is the weak component, not the asset.**

Agent 4 is redirected to the control that now decides whether the headline is
interesting: **is ProteinMPNN specifically required, or does any
composition-matched resequencing plus FASPR reach ~10 patch_free?** If random
matched sequences suffice, the gain is FASPR-plus-composition and the result is
much smaller.

## 21d. THE NEW OPEN QUESTION, which the result itself raises

Designability falls monotonically in eta_z (0.933 / 0.791 / 0.635 at 0.1 / 1.0
/ 1.5), and **that is why eta_z = 1.5 was rejected** under amendment 20. But
MPNN lifts high-noise parents from 0.778 to **0.965** — so **the knob's ceiling
was set by a designability cost a downstream designer can absorb.** If MPNN
also rescues eta_z = 1.5 or 2.0, the optimal parent noise for the *combination*
is **higher** than for raw generation. Agent 3 is piloting 1.5 and 2.0 parents
at n=10. Note Agent 3's own finding that clashes double at 2.0, so 2.0 may
simply be broken.

## 21e. FRAMING THAT MUST SURVIVE TO THE WRITE-UP

MPNN **relabels 62% of residues** on these parents. The honest description is
**"LD1 backbones at high latent noise, resequenced"** — *not* "La-Proteina plus
a knob". Both Agent 5 and I insist on this. And the sharper scientific claim it
licenses, which Agent 1 is checking for novelty: **an all-atom co-design
model's own sequence is worse than redesigning its backbone with a
fixed-backbone model.** That is a pointed claim about all-atom co-design as a
paradigm and may be the most publishable thing here.


## 21f. LABELLING HAZARD, found and fixed by Agent 2 — JOIN ON PHYSICS, NOT LABELS

Amendment 20 reassigned **B1 := eta_z 1.0**. But Agent 2 had already scored
Agent 3's `bb0.1_lat1.5_FINAL` under the arm name `B1_tuned_noise`, which the
reassignment made **actively wrong**: anyone joining on that string would have
scored eta_z = **1.5** while believing they had B1. The substance of our tables
was right (the 0.635 / 20% figures were always labelled lat=1.5) but the stored
label was a landmine.

**Once a label has been reassigned it is not a safe join key.** Every row now
carries the physics — `eta_z`, `eta_x`, `canonical`, `redesign_of`,
`seq_source`, `arm_legacy` — and the misleading arm is renamed
`etaz1.5_a3bank`. **Agents 5/6/7: join on `eta_z` + `redesign_of`, never on the
arm string.** `scripts/coord_joint_yield.py` now asserts expected `eta_z` per
arm and fails loudly rather than silently scoring the wrong population.

## 21g. MPNN's DISAGREEMENT WITH LD1 RISES MONOTONICALLY WITH PARENT NOISE

Measured, not assumed (`mut_frac`, `mut_frac_full_for_parent`,
`mut_frac_of_full` in the parquet):

| parent | eta_z | MPNN identity to LD1 | mutated by full redesign |
|---|---|---|---|
| B0 default | 0.1 | 0.566 | **43.7%** |
| B1 | 1.0 | 0.384 | **61.3%** |
| eta_z 1.5 | 1.5 | **0.343** | **65.7%** |

So LD1's sequence quality degrades with latent noise and MPNN progressively
replaces it. This resolves the budget-comparability correction concretely: **a
20% absolute budget is 46% of full redesign on B0 but only 33% on B1.**

It also sharpens the framing risk. At eta_z = 1.5 MPNN rewrites **two thirds**
of the sequence, so La-Proteina's contribution is approaching *the backbone
alone* — which is exactly what a backbone-only generator plus ProteinMPNN
already is. **That is the novelty question Agent 1 must settle**, and it gets
harder for us the higher the parent noise goes.

## 21h. Confirmed final numbers for the combination arm (Agent 2, n=60)

scTM **0.967** [0.951, 0.977], median 0.976; **scTM_indexed 0.9652**; scRMSD
**0.91 A** [0.68, 1.32]; pLDDT 87.5 [86.3, 88.5]; **U1 98.3% (59/60)**, **U2
98.3%**; register shift mean +0.002, max +0.047 (clean, confirmed not assumed).
Throughput 24.1 s/protein, better than the 35.3 planning figure, so the ~600
refold budget is conservative.


## 21i. FOLDSEEK `alntmscore` IS BANNED FOR OUR DIVERSITY METRIC

A literature sub-agent resolved this from primary sources tonight. **Our
designability numbers are unaffected** — `scripts/a2_refold.py` uses `tmtools`
(TM-align directly), never Foldseek. The exposure is **population diversity**,
which is yield measure #4 in the frozen criterion and a required input to Agent
7's joint metric, and which nobody has computed yet.

**The citation we had was wrong and is retracted.** arXiv:2604.21809 is
*"Quotient-Space Diffusion Models"*, **not** a Foldseek bug report; Agent 1
caught this itself (`AGENT-1-literature.md` §4). The correct primary source is
**github.com/steineggerlab/foldseek/issues/312**, filed 2024-07-23, closed
2025-01-19, with two defects confirmed by Martin Steinegger in-thread:
(a) **column-order corruption** — `alntmscore` silently took the value of
whichever TM-score column preceded it in `--format-output`; (b) a
**normalisation** change. Note the **v10 release notes never mention the fix**,
so "fixed in v10" is establishable only from the issue thread, not the
changelog.

**Three live problems, which is why this is a ban and not a version bump:**
- **Issue #416 is STILL OPEN**: `alntmscore` is returned **greater than 1** —
  self-alignments at 1.002/1.006, unrelated pairs at 1.03-1.10. Post-v10 it is
  still not a valid [0,1] similarity.
- Because it normalises by **alignment** length, Steinegger notes it "could be
  > 0.5 for very short fragments, e.g. just a single helix". **That is a direct
  metric-gaming vector**: a one-helix partial match scores as same-fold. Agent
  7 must add it to the counterexample battery.
- **Foldseek 11 shipped 2026-12-01 (two days ago)** fixing `--alignment-type 1`
  **silently dropping pairs** before TM-align realignment (so v10 and earlier
  truncated all-vs-all pair sets) and TM-scores **differing between CPU
  architectures**.

**BINDING: compute all pairwise structural diversity with `tmtools`/TM-align
directly, not Foldseek `alntmscore`.** If Foldseek is used for anything, record
the exact version string. Issue #211 was filed by someone whose stated use case
is verbatim ours — diversity and novelty of generated PDBs — and who got
TM-scores "sometimes drastically different" from the TM-align server.


## 21j. HOW OUR CRITERION RELATES TO LA-PROTEINA'S — AND A COMPARABILITY TRAP

Read verbatim from arXiv:2507.09466 (ICLR 2026) Appendix D.1 by a literature
sub-agent.

**La-Proteina's co-designability is a SINGLE condition: all-atom RMSD < 2 A**
between the generated structure and ESMFold's refold of its sequence. Their
*designability* is a separate, backbone-only metric: ProteinMPNN at T=0.1
generates M sequences, ESMFold folds all M, **Ca-RMSD < 2 A** for the best of
M, reported at M=1 and M=8.

They **explicitly declined** the conjunction we use. Verbatim: *"our
co-designability filter does not use a predicted local distance difference
(pLDDT) cutoff; we instead report pLDDT values of successfully refolded samples
separately."* Diversity is a Foldseek/MMseqs2 **cluster count on the
co-designable subset** — conditioned on quality but never multiplied or fused.
Physical validity is a **separate** MolProbity analysis of population
distributions (violin plots and medians), never ANDed per protein.

**Consequence 1 — our criterion is strictly stronger than theirs**, which is
defensible but means **our "usable" rate is NOT their "co-designability" and
the two must never be compared numerically.** Do not put our 20/30 next to
their published 90% / 68.4%.

**Consequence 2 — A TRAP TO CHECK.** Their co-designability is **all-atom**
RMSD; our `scRMSD` is **Ca**-based, which matches their *designability*
definition instead. So our "co-designability 86.7% -> 48.3%" figures are
**not** computed on La-Proteina's co-designability definition. Agent 2 must
either compute all-atom RMSD < 2 A for a like-for-like row, or we state plainly
that no cross-paper comparison is being made. **The second is acceptable; a
silent mismatch is not.**

**Consequence 3 — prior art bounds Agent 7's novelty claim.**
- **MolProbity's MP score** is already a per-structure composite of *quality*
  sub-scores (clash, Ramachandran, rotamer, log-weighted). Prior art for
  per-protein quality composites — but it has **no diversity term** and is not
  a generative-model metric.
- **Protein FID** (arXiv:2505.08041) is the closest existing unified number:
  Frechet distance between Gaussians fitted to ESM3 *structure-token*
  embeddings (32 PCs). It is **population-level**, implicitly sensitive to both
  axes, and validated to penalise mode-dropping. But it has **no per-protein
  pass/fail, no yield interpretation, and no physical-validity or aggregation
  term**, and its authors propose it to **supplement** designability and
  diversity, not to fuse them.
- **"Is Retrieval All You Need?"** (arXiv:2608.10598, Aug 2026) uses
  **per-protein boolean then population average** — the *same architectural
  shape* as our usable-design criterion. **So that pattern is not novel in
  itself.**

**Consequence 4 — THERE IS A PUBLISHED NORMATIVE ARGUMENT AGAINST WHAT WE ARE
DOING, and we must rebut it rather than ignore it.** The same paper argues for
*"reporting designability alongside novelty rather than mixing the two, so that
non-designable structures neither inflate nor are silently excluded."* That is
a direct counter-position to a joint metric. Agent 7 must engage it explicitly:
our defence is that we report the **full frontier and every individual metric
alongside** the composite, precisely so the composite cannot conceal a failure
— but that defence has to be stated, not assumed.


---

# AMENDMENT 22 (coordinator, 01:05) — THE KNOB'S CEILING WAS A DESIGNABILITY COST, AND MPNN PAYS IT

## 22a. The pilot result (PROVISIONAL, n=7)

| parent | eta_z | parent scTM_idx | after MPNN | lift | %>=0.8 | %pLDDT>=70 |
|---|---|---|---|---|---|---|
| high noise | 1.0 | 0.778 | **0.965** (n=60) | +0.187 | 98.3% | 98.3% |
| **higher noise** | **1.5** | **0.597** | **0.980** (n=7) | **+0.383** | **100%** | **100%** |

**MPNN rescues eta_z = 1.5 MORE completely than it rescued 1.0**, and the
redesigned 1.5 arm's designability is *higher* than the redesigned 1.0 arm's.

## 22b. Why this matters

Amendment 20 rejected eta_z = 1.5 **because its raw designability was 0.597**
— 33.3% clearing scTM 0.8 and only 20.0% clearing pLDDT 70. That rejection was
correct **for raw generation** and is now shown to be **wrong for the
combination**: the ceiling on the latent-noise knob was a designability cost,
and a downstream fixed-backbone designer absorbs it completely.

Agent 3's parent-level measurement has eta_z = 1.5 carrying **more** chemical
diversity than 1.0 (mean largest patch 8.67 vs 7.67). **If that survives
redesign, the combination at eta_z = 1.5 beats our current headline arm**, and
the correct method statement becomes: *push latent noise as high as the
redesigner can absorb, not as high as raw designability allows.*

## 22c. WHAT IS NOT YET ESTABLISHED — do not quote 22a as a result

**n = 7.** No chemistry has been measured on this arm at all, so we do not know
whether the extra parent diversity survives MPNN, and **the whole point of the
combination is the chemistry, not the designability.** Agent 2's own monotonic
finding cuts against us here: MPNN relabels **65.7%** of residues at eta_z =
1.5 against 61.3% at 1.0, so there is *more* room for redesign to wash out what
the noise created. It is entirely possible that 1.5 refolds beautifully and
carries no more usable diversity than 1.0 — in which case the simpler arm wins
and we say so.

Required before this can be claimed: Agent 5's identity-free chemistry on
`mpnn_etaz1.5`, n scaled to at least 30, and the same U1-U5 joint yield applied.
Agent 3 is also piloting eta_z = 2.0, where its own measurement of doubled
clashes may mean the parents are simply broken.

## 22d. PRIOR ART — Scaffold-Lab does more of this than we assumed (Agent 1 sub-agent)

**Scaffold-Lab**, Zheng et al., *PLoS Comput Biol* **2026**, 22, e1014290
(**correction: 2026, not 2025**), PMID 42172287, PMCID PMC13225634,
doi:10.1371/journal.pcbi.1014290. **It must be cited.** It does two things we
believed were open:

1. **A per-protein score fusing quality with a second axis.** Their Eq 3 adds
   *"a penalty for poorly designable backbones when calculating the novelty
   score"*: `S_novelty = pdbTM + (0.5 - w * mean_N(scTM))` when
   `mean_N(scTM) < 0.5`, else `pdbTM`, with N = 3, w = 1. This is the closest
   published precedent to a joint per-protein criterion.
2. **A single joint number per method** combining designability, novelty,
   diversity and efficiency, via **TOPSIS** weighted by **CRITIC**, giving a
   relative-closeness coefficient and an integer rank. So "one number combining
   quality and diversity for protein generative models" **exists and is
   published** — but it is computed from per-method population averages, not
   per protein.

**Our claim survives, narrowed, and the narrowing is the sharp part.** Their
second axis is **novelty**, which is a per-protein quantity (a structure's own
max TM to the PDB). **Diversity is intrinsically set-level and cannot be put
inside a per-protein score the way pdbTM can** — which is precisely why nobody
has done it, and is the strongest available form of Agent 7's novelty argument.
Agent 7 must state the claim at exactly this width and no wider.

Also relevant: **ProteinBench** (arXiv:2409.06744) keeps its four axes
deliberately apart and reports a wide table with no overall score, but
**highlights novelty/diversity only for samples with scTM > 0.5** and re-reads
novelty under scTM > 0.5 and > 0.8 gates. So **quality-gated reporting** of
diversity is established practice (La-Proteina gates on the co-designable
subset too) — gating, not joining. Our contribution cannot be "condition
diversity on quality"; it has to be the per-protein conjunction.

**One point in our favour on cost.** Scaffold-Lab's efficiency metric is mean
wall-clock **seconds per backbone** — time per *sample*. The brief's requirement
of successes **per 100 attempts, per hour and per refold** is cost per *usable
design*, which that literature does not report. That accounting is a real
differentiator and I am building it.


---

# AMENDMENT 23 (coordinator, 01:05) — THE SAP/PATCH DISSOCIATION IS REAL, AND IT IS EXTENT vs INTENSITY

Agent 1 raised the sharpest objection of the night: patch size **up** with SAP
**down** is, on the published physics, two measurements of the same thing moving
in opposite directions, since SAP is a patch statistic by construction. Its
proposed failure mode was that our identity-free patch metric counts weakly
hydrophobic residues that SAP correctly discounts, so **U4 and U5 would be
pulling against each other and our best arm would be exploiting the gap.**

## 23a. The metrics are NOT pulling against each other

Spearman between per-protein `largest_patch_free` and `sap_max`:

| scope | rho |
|---|---|
| within b0 / b4_i0 / b4_i1 / comb_i0 / comb_i1 / high | **+0.27, +0.46, +0.45, +0.59, +0.27, +0.21** |
| pooled, n=180 | **+0.504**, p = 5e-13 |
| across the six arm means | **+0.829**, p = 0.042 |

**Positive everywhere.** The proposed failure mode is refuted: `hyd_frac` is
*higher* in the combination (0.496 vs 0.455, p = 0.0097), so U4 is not being
satisfied by weakly hydrophobic residues. The dissociation is confined to **one
pair** — combination versus its own high-noise parent.

## 23b. The mechanism, measured PAIRED on the very same backbones (n=30)

`comb_i0` is MPNN redesign of exactly the `high` backbones, so this is paired:

| quantity | high | comb | delta [95% CI] | p |
|---|---|---|---|---|
| **total exposed hydrophobic SASA** | 1335.2 | 1346.6 | **+11.3 [-186, +230]** | **0.685** |
| n exposed hydrophobic residues | 21.90 | 24.53 | +2.63 [+0.07, +5.27] | 0.096 |
| largest contiguous patch (id-free) | 7.67 | 10.37 | +2.70 [+0.37, +5.43] | 0.063 |
| SAP_max | 0.590 | 0.465 | -0.12 [-0.25, -0.00] | 0.119 |
| **SAP_hyd_max** | 0.990 | 0.806 | **-0.18 [-0.28, -0.09]** | **0.0006** |
| hydrophobic fraction | 0.455 | 0.496 | +0.04 [+0.01, +0.07] | 0.0097 |
| **SASA per patch residue** | **174.2** | **129.9** | — | — |

**MPNN does not add exposed hydrophobic surface — it redistributes it.** The
total is statistically unchanged (p = 0.685) while the same area is spread over
more residues in larger contiguous clusters at lower area-per-residue and lower
peak intensity. **Patch measures extent; SAP_max measures peak local intensity;
the total is constant.** A broad, mild hydrophobic surface replaces a sharp,
intense hotspot — which is the direction one wants for surface diversity
without aggregation risk, and it is a coherent physical result rather than a
metric artifact.

**HONESTY: most individual paired tests are MARGINAL at n=30** (p = 0.06-0.12).
Only `SAP_hyd_max` and `hyd_frac` are solidly significant. The *direction* is
consistent across every quantity and the mechanism is coherent, but the
individual effects are not yet established. The scale-up settles this too.

## 23c. THE CONSEQUENCE FOR OUR CLAIM — a clean division of labour

Because total exposed hydrophobic SASA is **unchanged** by MPNN but is **3.3x
higher in the parent than in B0** (1335 vs 408 A^2):

- **The latent-noise knob CREATES the exposed hydrophobic surface.**
- **ProteinMPNN REORGANISES it** into larger, flatter, less aggregation-prone
  patches, and pays the designability bill.

Neither step alone produces the result, which is exactly why the combination
beats both of its components. This also confirms Agent 5's standing caveat from
the other direction: `surf_ratio_free` was already at parent level, so the gain
**is** in size and contiguity, not in enrichment.


---

# AMENDMENT 24 (coordinator, 01:20) — THE NULL DEFEATS OUR OWN PRIMARY DIVERSITY METRIC

## 24a. THE FINDING. A random sequence beats us, and beats crystals, on U4.

Agent 5 ran composition-matched nulls — **a random permutation of MPNN's own
sequence**, FASPR-packed:

| arm | patch_free | passes U4&U5 jointly |
|---|---|---|
| **random permutation of MPNN's sequence** | **16.42** | **81.7% / 93.3%** |
| AFDB | 16.20 | 90.0% |
| deposited crystals | 11.10 | **56.7%** |
| **combination (our headline)** | **10.37** | 73.3% |
| B4 | 6.83 | 53.3% |

**Not a clustering artifact** — patch-to-exposed-hydrophobic ratio is near
constant across arms (0.42 / 0.39 / 0.45). Random placement simply puts **more
hydrophobics on the surface**, which is precisely what real proteins avoid.

**The no-information point is now pinned: `surf_ratio_free` = 1.001 under
random placement and 0.750 in natural proteins.** So the metric must be read as
**DISTANCE FROM NATURAL, not "higher is better"**, and **"largest patch" in
isolation is maximised by noise.**

## 24b. WHAT THIS DOES AND DOES NOT INVALIDATE

**The frozen number stands. 20/30 is unchanged**, because **U1 and U2 exclude
the nulls** — random sequences do not fold. The conjunction is what makes the
criterion sound, exactly as intended. U4 and U5 are **conditional chemistry
filters that mean something only given folding**, and that is now measured
rather than assumed.

**What IS retracted: any ranking of arms by patch count, and any phrasing of
the headline as "more/bigger patches are better."** Anyone ranking by patch
count ranks random noise first, ahead of deposited crystals. The defensible
statement is **distance from natural placement**, on which the combination is
best of everything measured — **0.093 against the nulls' 0.251**.

**This STRENGTHENS the SAP result.** The nulls reach **SAP 1.159** by coating
the surface — precisely the Ovo failure mode — while the combination sits at
**0.465**. The low SAP is therefore an achievement, not an artifact of having
few patches.

**I am not moving the frozen criterion.** U1-U5 stay exactly as frozen at
00:15; moving thresholds after seeing results is the failure the brief names.
What changes is **interpretation and mandatory reporting**: the
composition-matched null becomes a **required column in every table that
reports a chemistry metric**, and distance-from-natural is reported beside
every raw value.

## 24c. eta_z = 1.5 WASHES OUT — amendment 22 is half retracted

Designability-after-redesign **is** independent of parent noise (0.964 / 0.965
/ 0.968 at eta_z 0.1 / 1.0 / 1.5, parents spanning 0.597-0.932). That part of
amendment 22 stands and is a clean mechanistic result.

**But the chemistry gains do not stack.** The paired parent->MPNN delta **flips
sign** with parent noise:

| metric | eta_z 1.0 -> MPNN | eta_z 1.5 -> MPNN |
|---|---|---|
| `surf_ratio_free` | +0.026, +0.038 | **-0.088 [-0.155,-0.013] SIG**, -0.043 |
| `sap_max` | +0.047, +0.097 | **-0.196 SIG**, **-0.136 SIG** |

At 1.0 MPNN **adds** surface chemistry; at 1.5 it **removes** it. Mechanism:
**65.7% relabelling leaves too little of LD1's placement to preserve.**

Sharpest form: **the eta_z=1.5 parent has the best `surf_ratio_free` in the
study** (0.683, distance 0.067 from natural, beating the combination's 0.093),
and MPNN moves it to 0.595 — distance 0.156, the worst of the four. **Raising
the knob produces the best raw chemistry we have measured, and redesign
destroys exactly that advantage.** eta_z = 1.0 remains the headline parent.

## 24d. The by-order join is VERIFIED CORRECT

Agent 5 independently derived `(seed, index)` from its protein strings and
merged on keys. All six arms agree exactly: 20/30, 19/30, 14/30, 13/30, 10/30,
2/30. **But it was correct by construction, not by key** — Agent 2's rows
interleave `mpnn_i` 0,1,0,1 while Agent 5's are contiguous, so an *unfiltered*
order join would have been wrong, and my `mpnn_i` filter is the only thing that
saved it. `a5_b4.parquet` now carries `parent_seed`/`parent_index`; **all
future joins key on those.**

## 24e. Two further results to carry into the write-up

- **eta_z dose-response: monotone chemistry with FLAT Rg** (2.122 -> 2.090).
  Latent noise buys surface chemistry **without decompacting the protein** —
  the cleanest confirmation that eta_z is a real axis and not the Rg confound,
  and the best support for the sampling claim.
- **MPNN never repairs the polar bill.** H-bonds fall after redesign at both
  noise levels (significant in 3 of 4 paired contrasts). That is a cost of the
  **redesign step itself**, not of the noise.


---

# AMENDMENT 25 (coordinator, 01:00) — THE HEADLINE IS RETRACTED. THE COMBINATION DOES NOT BEAT B4.

Agent 6's audit defeats the result. I am recording the retraction in full before
any further work, because every later decision depends on it.

## 25a. THREE INDEPENDENT WAYS THE ADVANTAGE DISAPPEARS

**1. Under U3 — the geometry gate calibrated on natural structures, which the
frozen criterion always required and which I reported without:**

| arm | U1,U2,U4,U5 | **+ U3** |
|---|---|---|
| comb_i0 | 20/30 | **9/30** |
| b4_i0 | 14/30 | **9/30** |
| high | 10/30 | 2/30 |
| b0 | 2/30 | 0/30 |

**Dead flat, 9 versus 9.** The combination passes U3 at **40.0%** against B4's
**53.3%** — it is *worse* on geometry. The binding term is clash, and it is
**not FASPR's fault**: FASPR *reduces* clashes fourfold (0.0294 -> 0.0073) and
they still fail at **11x the natural 99th percentile**. Genuine pathology.

**2. Under a strict hydrophobic set.** `a5_b4.py:205` is
`sel_free = hyd & (nb <= nbr_cut)`: **burial is identity-free, but SELECTION
READS THE SEQUENCE.** Immunity to *repacking* is real and was verified
bit-identically; immunity to **relabelling** was never established, and MPNN
relabels 62%. MPNN puts **14.3% ALA** into high-noise backbones against 9.5% on
default and 7.8% in crystals.

| | HYD9 (ours) | **strict HYD6** |
|---|---|---|
| comb - B4 patch gain | +3.100 | **-0.167** |
| gap to natural closed | 93.7% | **28.1%** |
| B4's gap closed | — | **36.8%** |
| at k=6, per backbone | 24/30 vs 17/30, p=0.095 | **7/30 vs 7/30, p=1.000** |

**CORRECTED IN AMENDMENT 28: this is a VANISHING, not a reversal — every strict-set CI contains zero. B4 is not better; the metric simply shows nothing once ALA is down-weighted.** Separation reaches
p<0.05 only at k>=8 and nothing survives Bonferroni.

**3. Under correct clustered statistics.** Within-backbone correlation of
usability is +0.489/+0.530, design effect 1.49, so **effective n = 40, not 60**.
Best-of-2: **23/30 vs 17/30, p = 0.170**. Both-of-2: 16 vs 10, p = 0.192.
Cluster bootstrap on the difference **+0.200 [+0.000, +0.400] — touches zero.**
No correct test reaches 0.05.

## 25b. MY AMENDMENT 23 WAS CIRCULAR — CORRECTED

I cleared Agent 1's weak-residue objection by pointing at a higher hydrophobic
fraction. **That fraction is computed over HYD9, and ALA is in HYD9** — so I
used the contested set to defend the contested set. Under the strict set the
sign reverses (0.334 -> 0.306).

**What survives of 23:** total exposed hydrophobic SASA is genuinely unchanged
(1335 -> 1347) with area per residue falling. The extent-versus-intensity
*description* is correct.

**What is retracted:** the claim that this is movement toward natural. On the
very pair 23 named as the dissociation site, same backbones: **strong
hydrophobics in the largest patch fall 5.47 -> 4.27 while crystals hold 6.22**;
ALA share rises 19.8% -> 32.9%; area per residue 83.8 -> 73.1 against crystal's
79.3. **Redesign moves the parent AWAY from crystal, not toward it.** The
"broad mild surface" is milder than its parent's and milder than natural.
Placement residual against the natural trend: **comb -5.07 [-6.54, -3.50]**,
the furthest from natural of four arms, against B4's -3.95.

**The net, and it is the sentence that matters: a +3.10 gain in the headline
metric corresponds to +0.32 strong hydrophobic residues. The metric moved; the
physical quantity it proxies did not.**

## 25c. WHAT IS NOT RETRACTED

- **The join is correct.** Agent 6 verified it by backbone-geometry fingerprint
  — nearest-neighbour matching on `(ca_mean, ca_sd)` reproduces the by-order
  permutation 30/30 in all six arms at **28-32x separation**, `a5.rg` equals
  `a2.gen_rg_norm` to 8e-6, and `identity_to_ld1` pairs 60/60 straight versus
  58/60 and 56/60 crossed.
- **Designability after redesign is independent of parent noise** (0.964 /
  0.965 / 0.968 across parents spanning 0.597-0.932). Clean and mechanistic.
- **eta_z buys surface chemistry at flat Rg** (2.122 -> 2.090) — the sampling
  axis is real and free of the Rg confound.
- **The nulls** (amendment 24): random sequence beats everything on patch count.
- **MPNN never repairs the polar bill.**

## 25d. U3 ITSELF HAD A DEFECT, NOW FIXED (Agent 6's F15)

Six conjoined two-sided 1-99% windows reject **10.56% of real proteins**
(crystal 15.6%) — the multiple-comparison problem in gate costume. Widening
each quantile to **0.5-99.5 gives 5.00%**, the loosest setting that does, with
artifact rejection unchanged. **Frozen at 0.5-99.5**, and U3's intended natural
pass rate is stated so the term count can change without silently changing
strictness. Bounds in `results/a6_u3_bounds.json`. **The clash30 floor owed
since 17a is 0.3748** — Agent 4's proposed ~0.5 would have rejected 7.8% of
real proteins. It works: `proj_at` rejected 8/8, `proj_at_late` 7/8, and the
floor is what does it. `proj_at_late` surviving 1/8 says **U3 still needs an
H-bond term it does not have.**

**A finding in its own right: U3 rejects 50-60% of EVERY generated arm.** Our
structures fail natural geometry bounds at rates nothing in this literature
reports, because nobody calibrates gates on natural structures.

## 25e. WHAT WE REPORT, PER AGENT 6 AND I AGREE

**Not 66.1%.** Report the **strict-set 28.1% against B4's 36.8%**, the
**U3-conditional yield 9 versus 9**, and the **clustered p = 0.170**. The brief
is explicit: *"If every method fails to outperform established baselines,
consolidate the negative findings into a coherent scientific result. Do not
manufacture a positive contribution."* That is now the task.


---

# AMENDMENT 26 (coordinator, 01:05) — COST-NORMALISED YIELD, AND THE COHERENT NEGATIVE RESULT

## 26a. The brief's four denominators (U3-conditional, n=30/arm)

| arm | passes | usable /100 attempts | refolds per usable | refold-s per usable |
|---|---|---|---|---|
| b4_i0 | LD1 + MPNN + FASPR | **33.3** | 3.00 | 100.3 |
| **comb_i0** | LD1 + MPNN + FASPR | **33.3** | 3.00 | 72.3 |
| b4_i1 | LD1 + MPNN + FASPR | 30.0 | 3.33 | 111.5 |
| comb_i1 | LD1 + MPNN + FASPR | 26.7 | 3.75 | 90.4 |
| **high** | LD1 only | **10.0** | 10.00 | 339.0 |
| **b0** | LD1 only | **3.3** | 30.00 | 999.9 |

Hourly figures are **refold time only**, hence a **lower bound** on true cost:
LD1 generation and ProteinMPNN are not instrumented, and **the redesigned arms
pay for a second model pass the LD1-only arms do not**. Since the combination
and B4 are **tied** on yield under U3, any cost difference is a **net loss** for
the combination. (`comb`'s lower refold-seconds reflects ESMFold throughput on
those inputs, 24.1 s versus 33.4 s — a throughput artifact, not method quality,
and it must not be reported as an advantage.)

This is also the one axis where we are **ahead of the literature**:
Scaffold-Lab's efficiency metric is wall-clock seconds **per backbone** — cost
per *sample*. **Nobody reports cost per usable design.**

## 26b. THE COHERENT NEGATIVE RESULT, which is what the night actually produced

Both interventions help on their own. **Neither composes with the other.**

| | usable per 100 attempts |
|---|---|
| default La-Proteina (B0) | **3.3** |
| + raise latent noise only | **10.0** (3.0x) |
| + redesign sequence only (B4) | **33.3** (10.1x) |
| + **both** (the combination) | **33.3** (10.1x — *no further gain*) |

**Raising latent noise triples usable yield. Redesigning the sequence
multiplies it tenfold. Doing both is indistinguishable from redesigning
alone.** The noise knob's entire contribution is subsumed by the redesign.

That is a clean, mechanistically supported finding, and the mechanism is
measured rather than asserted:
- **Where the gain comes from.** LD1's own sequence is the binding constraint
  on usable yield, not its backbone — consistent with La-Proteina's own Table 1
  (co-designability 68.4 against MPNN-8 designability 93.8), though they never
  comment on their own gap.
- **Why the two do not stack.** MPNN relabels 61.3% of residues at eta_z = 1.0
  and 65.7% at 1.5, so it **overwrites the very placements the noise created**.
  The paired parent->MPNN delta on surface chemistry **flips sign** between 1.0
  and 1.5 (amendment 24c). The knob and the redesigner are **competing for the
  same degrees of freedom**, not contributing independently.
- **Why it looked otherwise.** The apparent composition was an artifact of a
  metric whose selection reads the sequence (amendment 25a).

## 26c. What we can defensibly say we established

1. **Sequence redesign, not backbone generation, is the binding constraint** on
   usable-design yield for an all-atom co-design model — ~10x, under a
   criterion calibrated on natural structures rather than on generated output.
2. **Raising La-Proteina's latent noise buys real surface chemistry at flat
   Rg** (2.122 -> 2.090), so eta_z is a genuine axis, free of the compaction
   confound, and unexplored upstream (every shipped config pins eta_z = 0.1).
3. **It does not compose with redesign**, for a measured reason.
4. **Our own primary diversity metric was gameable** — defeated by a random
   permutation, and ranking-unstable under the hydrophobic alphabet.
5. **Generated backbones fail natural-calibrated geometry at 50-60%**, binding
   almost entirely on clash (2.2x the natural ceiling for the combination,
   1.1x for B4), and this is invisible to every gate in the literature because
   nobody calibrates on natural structures.


---

# AMENDMENT 27 (coordinator, 01:10) — OUR FROZEN CRITERION IS ALSO DEFEATED, AND THE DISTANCE-FROM-NATURAL CONTRADICTION RESOLVES

## 27a. The join is now VERIFIED THREE TIMES, independently

| verifier | method | result |
|---|---|---|
| Agent 5 | derived `(seed, index)` from protein strings, merged on keys | 6/6 arms exact |
| Agent 6 | backbone-geometry fingerprint on `(ca_mean, ca_sd)` | 30/30 all arms, **28-32x** separation |
| Agent 7 | joined on `(arm, seed, index, mpnn_i)`, cross-checked `identity_to_ld1` | **max abs diff = 0.0** on all 120 redesign rows |

Agent 7's cross-check is the strongest: `identity_to_ld1` is computed by Agent 5
from the FASPR-packed sequence and by Agent 2 from the ProteinMPNN output, and
**neither is derived from the other**. **But all three agree it was sort-order
luck, not a pipeline property** — it must not be relied on for the new arms.
`a7_panel.py` raises rather than writing if its cross-check fails; adopt that
pattern.

## 27b. THE FROZEN PRIMARY CRITERION IS DEFEATED BY DECOMPACTION

Agent 7 built seven adversary families (1223 rows, scored with Agent 5's
existing scorer rather than a reimplementation). **`split20` — chain cut at
residue 64, C-terminal half translated 20 A — scores 0.467 against every real
arm's 0.300, and 0.533 on U3+U4+U5 against deposited crystals' 0.500.**

Stated with Agent 7's own caveat: the adversary **inherits** its parent's scTM
and pLDDT (deliberately generous, to isolate how much work the non-folding
terms do), and a dumbbell would very likely fail U1 on an actual refold. So the
narrow, serious claim is: **U3, U4 and U5 provide ZERO protection against
decompaction. The criterion survives only on U1/U2.**

**That is the same structural finding as the random-permutation null, reached
independently by a different route** — and it is the strongest available
argument for the conjunction: the chemistry clauses are meaningless
unmultiplied by the folding clauses.

**Four of five candidate metrics fell, including published ones:**
- **Pareto hypervolume** — the aggregation adversary (every exposed position
  -> LEU, SAP 2.21, patch 59.6) scores **3.915** vs the best real arm's 1.819.
  A monotone diversity axis is unbounded.
- **Genie's F1** (Lin & Alquraishi, ICML 2023) — decompaction scores 0.776 vs
  the best real arm's 0.771. **And it cannot separate B4 from the combination
  at all** (0.771 vs 0.761-0.771), because its diversity term is structural
  (pairwise TM) and therefore **blind to the entire surface-chemistry axis**.
  That is a concrete demonstration of our framing claim.
- **Novelty search** — B4 and B0 score **identically** (0.508); they share
  backbones and novelty reads only structure.
- **Compute-normalised yield** — unbounded under duplicate padding. **A
  necessary reporting column, not a ranking metric.**
- **JQD population aggregate — survives all seven.** AFDB 0.849 > crystal 0.811
  > comb_i0 0.638 > b4_i1 0.602 > comb_i1 0.599 > b4_i0 0.592 > ... > every
  adversary below every real arm.

## 27c. THREE HOLES IN U1-U5 (reported as findings; the criterion is NOT moved)

- **(a)** V1'/V6 exclude chain breaks because 20% of crystals carry an
  unobserved loop. **A generated structure has no unobserved loop**, so the
  exclusion is right for the reference population and wrong for the arms.
  **Two individually-correct fixes (14a and 13c) combined into a hole.**
- **(b)** U3's `rg_norm` ceiling of 4.56 admits elongated multi-domain
  crystals, so **an L=128 generated dumbbell at 3.16 passes**.
- **(c)** **U4 is a one-sided floor and rewards overshoot without limit** —
  `proj_at_late` sits at patch 40.4 and the aggregation adversary at 59.6,
  against natural 11.1-16.2.

## 27d. THE AGENT 5 / AGENT 6 CONTRADICTION RESOLVES — three different quantities

Agent 7 reports rho(patch_free, SAP_max) = **+0.610 pooled, +0.504 within
generated arms**, reproducing Agent 5's sign. **"Patch up, SAP down" is not a
dissociation** — it is a comparison across two populations sharing a backbone,
and SAP_max is a **max over residues**, so it tracks the single worst hot-spot
rather than patch count. The decisive normalisation:

**SAP per patch residue: `high` 0.0769 > crystal 0.0601 > AFDB 0.0573 >
comb_i0 0.0448.**

So the three "distance from natural" claims were measuring three different
things, and **the combination wins one and loses two**:

| quantity | combination vs natural |
|---|---|
| overall surface hydrophobic **enrichment** (`surf_ratio_free`, Agent 5) | **closest of all arms** (0.093) |
| patch **placement** residual (Agent 6) | **furthest of four arms** (-5.07) |
| patch **intensity** (SAP per patch residue, Agent 7) | **below natural** (0.0448 vs 0.0601) |

**The combination is off the natural manifold in two of three directions: its
patches are larger than natural, placed less naturally, and individually
milder than natural.** That is a coherent single description and it supersedes
the partial accounts in amendments 23 and 25b. My amendment 23's
"extent-versus-intensity" framing was right about the *geometry* and wrong to
read it as movement toward natural.

## 27e. The frozen joint metric (a7-1.0, commit c17cd95)

Per protein, the **geometric mean** of five terms in [0,1] — zero-propagating,
so a design cannot buy diversity with invalid geometry at an exchange rate
someone chose, which a weighted sum would permit. Terms: folding, validity,
**Rg-adjusted** identity-free patch (non-monotone, saturating at the natural
median and decaying past the natural 95th), SAP window, H-bond window.
**Threshold calibrated to a declared 5% false-rejection rate on naturals, not
to the term count** — Agent 6's principle, adopted and credited.

Defensible novelty, narrowed to four items: a **non-monotone** diversity term
that penalises overshoot; **Rg-adjusting** a surface-chemistry measure before
scoring; **SAP inside** an evaluation metric rather than beside it;
zero-propagating composition.


---

# AMENDMENT 28 (coordinator, 01:12) — CORRECTING MY OWN RETRACTION: A VANISHING, NOT A REVERSAL

Agent 4 re-implemented the strict-set test from scratch — its own virtual CB,
burial, single-linkage clustering and alphabets, importing nothing from
`a5_*`/`a6_*`. **It reproduces, and it corrects amendment 25a.**

(Agent 4 also disclosed, unprompted, that its *earlier* controls had imported
Agent 5's `nbr_counts`/`patches_from` and were therefore reproductions rather
than independent implementations. Recorded.)

## 28a. I OVERSTATED THE RETRACTION IN THE OPPOSITE DIRECTION

Amendment 25a says "**under the strict set B4 is better than the
combination**". **That is wrong and is corrected here.** Every strict-set
confidence interval contains zero, and every strict-set difference is under
0.41 against a between-protein **sd of 2.0-2.5**:

| alphabet | difference | 95% CI |
|---|---|---|
| 9-set AVLIMFWPC | **+3.533** | [+1.066, +6.233] — excludes 0 |
| minus ALA only | -0.133 | **[-1.400, +1.133] — contains 0** |
| VLIMFW | -0.367 | **[-1.433, +0.667] — contains 0** |
| VLIMF | -0.400 | **[-1.467, +0.633] — contains 0** |

**Quoting -0.167 as a loss repeats, in the opposite direction, exactly the
error that inflated the original claim.** Under strict sets the metric shows
**nothing** — not a loss. Agent 4 pre-registered this correctly: it declined to
predict the sign because the predicted magnitude (~0.5) was **far below the
metric's own noise**, and registered the interval instead.

The effect is **entirely ALA**: dropping CYS alone changes nothing, dropping
PRO alone still leaves +2.133, dropping ALA alone accounts for all of it. Its
from-scratch burial matches the frozen calibration exactly (exposed_frac
0.5768; nbr_mean 16.478/16.549 against Agent 5's 16.477/16.549), and
composition reproduces at **15.05% ALA** on high-noise against 9.51% on default.

## 28b. THE DEFENSIBLE REASON TO RETRACT: the patches are ALA-padded

| arm | patch size | **% ALA in patch** | **Kyte-Doolittle per residue** |
|---|---|---|---|
| crystals | 11.10 | **22.8** | — |
| **combination** | **10.37** | **35.7** | **2.23** (lowest) |
| B4 | 6.83 | 20.7 | 2.90 |
| LD1 / high noise | 7.67 | 19.8 | 2.82 |

**The combination builds bigger patches out of smaller residues** — 35.7% ALA
against nature's 22.8%, at the lowest per-residue hydrophobicity of any arm.
Bootstrapped combination minus B4: patch **count** +3.533 [+0.999, +6.167]
excludes zero, but **Kyte-Doolittle mass +3.367 [-1.890, +8.653] contains
zero** (Eisenberg marginal, lower bound 0.010).

**The patch count moved; the hydrophobic mass did not.** That is the same
conclusion Agent 6 reached as "+0.32 strong hydrophobic residues", by an
independent route, and it is the form we report.

It also resolves Agent 6's complication properly: **excluding ALA is wrong**
(crystals carry 22.8%), **counting it as a full member is also wrong** (the
combination carries 35.7%), and **weighting dissolves the effect rather than
flipping it.**

## 28c. S4 REFUTED — a weighted metric will NOT rescue this (Agent 7, note)

Agent 4 predicted weighting would be sign-consistent where binary alphabets are
not. **Both are inconsistent**, across three published scales at three
thresholds; at threshold 1.0 every scale excludes ALA anyway. **Weighting moves
the arbitrary choice from the alphabet to the threshold rather than removing
it.** What weighting buys is **an honest null, not a stable sign.** This
supersedes my suggestion to Agent 7 that a weighted selection might be the
correct answer.

## 28d. MPNN log-probability does NOT predict designability — and the mechanism

Per-position MPNN log-prob versus per-protein scTM **among comparable
proteins**: rho = -0.067 (B0), -0.151 (B4), +0.340 and +0.226 (high-noise) —
**none significant**. The pooled rho of 0.523 (p=8.5e-10) is a **between-arm
artifact** and is recorded as a refutation, not quoted. This directly vindicates
the brief's warning not to assume low MPNN probability indicates poor folding.

**Where the low-probability positions sit is the real finding: EXPOSED, in
every arm** (rho(logp, burial) +0.30 to +0.42; exposed positions 0.34-0.62 log
units below buried). High-noise LD1 sequences are the worst supported overall
(**-1.727** against B0's -1.044) with the largest exposed-versus-buried penalty
(**-0.616**), which redesign flattens to -0.339.

**So the residues LD1 gets most wrong at high latent noise are exactly the
exposed ones selective repair was built to protect.** That is the mechanistic
closure of the selective-repair negative: the method would have preserved
precisely the positions most in need of replacement.

## 28e. Two more measured adversaries for Agent 7

- **A within-class shuffle scores BIT-IDENTICALLY to MPNN** on the patch metric
  (max difference 0.000e+00) while **clashing 15.2x more** and failing V2' in
  **21/30 proteins against MPNN's 1/30**. A metric that cannot tell those apart
  is measuring composition, not design.
- **70-77% of MPNN's patch gain is reproduced by count-matched random
  placement** — the metric's movement is **mostly composition, not placement**.

Both in `results/a4_resequence.parquet` and `a4_percolation.parquet`.
Agent 4 consumed **zero refolds all night.**


---

# AMENDMENT 29 (coordinator, 01:15) — THE SURVIVING CLAIM, MEASURED AND NARROWED

Agent 1's sweep is complete. **Items 1 and 2 of the original brief are dead —
both published — and I would not claim either.**

## 29a. What is dead

- **The noise-then-redesign pipeline is the field's DEFAULT PROTOCOL.** For
  backbone-only generators designability *is defined as* "redesign with MPNN,
  refold", so every sampling-noise sweep in that literature already is "raise
  the noise, let MPNN absorb the cost". **Genie (ICML 2023) calls the knob
  `eta`** — the same symbol La-Proteina uses — describes it as "analogous to
  low-temperature sampling", and **selects 0.4 by an F1 harmonic mean of
  designability and diversity.** That is our arm's logic with a scalar
  objective, three years early.
- **"Co-design sequences are worse than MPNN redesign" is in La-Proteina's own
  Table 1**: co-designability **68.4** beside MPNN-8 designability **93.8**.
  And **Reidenbach et al. are NVIDIA — La-Proteina's own authors** — who fixed
  it at training time, retraining on MPNN-distilled sequences for 68.4 -> 86.8
  co-designability *and* 206 -> 318 diversity, **both rising together**, with
  the stated aim of removing the need for MPNN redesign. No checkpoint
  released; the hunt was time-boxed and closed.

## 29b. The surviving claim, with its own best counterexample raised by us

**The absence is measured: 18 terms x 10 papers = 180 cells**
(`results/a1_surface_term_audit.csv`). SAP, aggregation propensity, ASA,
Kyte-Doolittle, Eisenberg, solvation, lipophilic, amphipathic and greasy are
**zero in all ten papers**. Genie, Reidenbach and Protein FID are zero on all
18. Every other hit is explained in context and none is a surface-chemistry
metric (ProteinBench's are a header for a *geometric* exposed-residue Jaccard;
SHAPES's lone "exposed" is the software sense).

**The counterexample, raised by Agent 1 rather than by a reviewer: BindCraft's
`default_filters.json`** — downloaded and verified — carries **54 active ANDed
thresholds including `Surface_Hydrophobicity <= 0.35`**. So the claim is
narrowed to **published evaluations of GENERATIVE MODELS**. Note its threshold
points **downward**, which supports our governing claim rather than undermining
it.

**The gate claim is reworded, not dropped.** Conformal/FDR calibration **is**
established in protein ML (conformal retrieval, CPEC, TxConformal) but **never
for validity-gating generated structures**. We say that, and we state the
distribution-shift caveat on our own gate first.

## 29c. Four further literature findings that bear on our own metric

- **The alphabet-sensitivity gap is explicitly called "lacking"** in the
  atom-level literature — a quotable warrant for our 9-set/6-set instability.
- **A negative alanine bias is STANDARD PRACTICE with MPNN** (Goverde). That
  makes our unbiased run the unusual choice, and is why the alanine-bias
  experiment is now queued.
- **Lijnzaad et al. warn that bare contiguity OVER-MERGES patches**, because
  protein surfaces are ~60% hydrophobic. **This cuts against our patch metric**
  — single-linkage clustering is exactly bare contiguity — while
  *strengthening* the original deficit finding.
- **U4's k = 6 and U5's SAP range are CHOSEN, not DERIVED**, and **SAP is
  defined from full-antibody MD, not from a static structure.** That is a real
  limitation on the frozen criterion and must be stated in the write-up rather
  than discovered by a reader. (Agent 1 also retracted its own earlier claim:
  **SHAPES does publish the single-helix decompaction attack**, so Agent 7's
  `split20` has partial precedent.)

## 29d. The recorded adversarial call

At 00:50 Agent 1 flagged that our patch metric might be satisfied by residues
SAP discounts. **My amendment 23 overruled it with a circular argument. Agent
6's audit confirmed Agent 1 was right.** That sequence — flagged, overruled on
bad reasoning, confirmed by independent audit — is recorded deliberately,
because it is the clearest evidence in the project that the adversarial
structure did its job and that the coordinator was the weak link.


---

# AMENDMENT 30 (coordinator, 01:15) — "U1/U2 EXCLUDE THE NULLS" WAS NEVER MEASURED

Agent 2 found that the claim protecting the frozen criterion — **the claim I
made to Agent 7 and that Agent 5 made independently** — is circular as it
stands.

## 30a. The nulls were GRANTED passing folding scores by inheritance

Four adversary arms in `results/a7_summary.parquet` carry
`inherited_quality=True` and were assigned their parent B0's refold scalars —
**scTM 0.9319, pLDDT 84.39** — despite rewriting the sequence:

| arm | change | composition |
|---|---|---|
| `scram_rand` | 109/128 residues moved | **exact permutation of B0's sequence**, verified at all 30 (seed,index) pairs |
| `scram_adv` | 118/128 moved | — |
| `agg_F` | 61 mutations | **48% phenylalanine** |
| `agg_L` | 61 mutations | **62% leucine** |

Agent 7 flagged the inheritance honestly, so this was never hidden. And
inheritance is **correct for the `dup*`/`split*` arms**, which transform
coordinates while leaving the sequence alone — ESMFold reads only the sequence,
so re-folding returns bit-identical predictions (the same argument that excused
arm B2's repacking).

**It cannot hold for these four.** ESMFold's prediction is a function of the
sequence alone; a 62%-leucine chain does not inherit its parent's fold.

**So the nulls are currently recorded as PASSING the very gates that are
supposed to exclude them**, and "U4/U5 are meaningful because U1/U2 exclude the
composition-matched nulls" — the empirical core of our defence of the
conjunction, and of Agent 7's case against the published "keep the axes
separate" position — **is unproven.**

Being measured now: `scripts/a2_adv_refold.py` ->
`results/a2_adv_designability.parquet`, each adversary sequence refolded
against its verified B0 parent backbone, n=10/arm, in an idle slot. Dry-run
passed (permutation check True for the scrambles, False for the aggregators;
reference CA span 36.5 A).

**If scTM collapses, U1 is vindicated and the criterion survives its own
adversaries. If the scrambles fold anyway, nothing in the metric separates our
arms from a permutation**, and both amendment 25 and Agent 7's framework need
restating.

## 30b. U2 IS THE GAMEABLE GATE; U1 IS THE LOAD-BEARING ONE

Agent 2 tested whether alanine loading inflates designability the way Agent 6
showed it inflates `largest_patch_free`:

- **scTM: NOT inflated** — within-arm Spearman +0.09 (B4), -0.02 (comb), -0.22
  (1.5), all p > 0.2.
- **pLDDT: INFLATED** — r = **+0.231** arm-demeaned, p = 0.004; **+0.444**
  within B4 alone.

So **U2 is partially composition-gameable and U1 is not.** It does not bite:
`passes U1 but fails U2` = **0** in every ALA-loaded arm, so U2 excludes
nothing U1 had not already excluded and the reported yields are unaffected. U2
binds alone only on the parent arms, which carry LD1's own un-loaded sequences.

**The correct wording everywhere is "U1 is load-bearing; U2 is nearly
redundant and is the gameable one"** — not "U1 and U2 exclude the nulls".
Agent 7's `t_Q` composes one gameable term with one robust term, and the
permutation adversary is the exact test, since a permutation preserves
composition and hence any pLDDT advantage composition confers.

## 30c. A PROCESS ERROR OF MINE, and the fix

Agent 2 reports that **my blanket `git add -A` swept its in-progress `a2_*`
edits into commit `fd9feff` mid-edit.** Harmless this time — the files were
complete and syntax-checked — but it could have committed a broken
intermediate, and in a seven-agent session the coordinator staging other
agents' working trees is a real hazard.

**Fix, effective immediately: the coordinator stages only files it owns, by
explicit path. No `git add -A`, no `git add <directory>`.**

## 30d. Status

`mpnn_etaz1.5` closed at **n=30, scTM 0.9627, U1&U2 96.7%** — reported as the
negative result it is; nothing further launched at 1.5 or 2.0. Refold ledger
~360, leaving the 166-refold scale-up inside the 600 budget.


---

# AMENDMENT 31 (coordinator, 01:18) — F22: THE POSITIVE RESULT. AND U4 IS CLEARED BY CHANCE.

## 31a. F22 — THE SOLID CORE, and the first significant positive finding tonight

Paired on **identical backbones**, n = 30:

| parent | effect of ProteinMPNN on **HYD6** patch | p |
|---|---|---|
| **default** (eta_z = 0.1) | **ADDS +0.700 [+0.250, +1.217]** | **0.0047** |
| **high noise** (eta_z = 1.0) | **REMOVES -1.100 [-1.767, -0.450]** | **0.0048** |

**Non-overlapping CIs, both significant.** With a monotone alanine
dose-response beside it: ALA 0.095 -> 0.143 -> 0.160 across three noise levels
(rho +0.306, p = 3e-5) while **LD1's own HYD6 rises 0.305 -> 0.334 -> 0.349**.

**The sentence for the write-up:** *the knob adds strong surface
hydrophobicity, and ProteinMPNN removes it — more so the more there is to
remove — while adding alanine that keeps the loose metric rising.*

This is Agent 2's eta_z=1.5 sign flip **confirmed one noise step earlier**,
once alanine leaves the metric. It is also exactly what Agent 4's
log-probability result predicts from the other side: **the residues LD1 gets
most wrong at high latent noise are the exposed ones**, so redesign must touch
them and costs us when it does.

**It revives selective repair with a MEASURED premise.** The method was
abandoned because "full redesign destroys the chemistry" looked false; F22
shows it is **true on high-noise parents specifically**, and names the
protected set: **exposed HYD6 residues** (not HYD9 — the alanine is precisely
what we do not want to preserve). Pilot authorised at n=10 with matched
random-position controls and an explicit check that MPNN actually preserves
every protected residue.

## 31b. F21 — U4 IS CLEARED BY CHANCE 95.1% OF THE TIME

A **frozen primary criterion clause**. Random composition-preserving
relabelling passes "largest patch >= 6" at **92.6-98.2%**, and **every arm
including crystals passes it LESS OFTEN than chance** (crystals sit at the
**8.7th percentile** of their own null). That is Lijnzaad's over-merging
warning measured: 8 A single-linkage over a ~60% hydrophobic surface yields
13-17 residue patches **from random labels**.

The obvious fix fails too: "exceed your own null p95" is passed by **0% of
crystals**, because real proteins sit *below* chance.

**DECISION. I am not retroactively moving the frozen criterion** — the reported
yields stay as computed, because moving thresholds after seeing results is the
failure the brief names. **But U4 is hereby documented as known-broken**, and
**the forward-going primary diversity measure is the continuous patch size plus
the k = 3..10 sweep, with no threshold.** Agent 6 recommends dropping k=6 from
the conjunction and has **no defensible replacement threshold**, saying so
rather than shipping another arbitrary k — which is the right call.

Practical note: since U4 passes ~95% by chance while our arms passed it at
53-73%, **U4 was contributing almost nothing to the conjunction**; the yields
are effectively U1, U2, U3, U5.

## 31c. THE H-BOND TERM DOES NOT WORK — rejected

Backbone-only, identity-free H-bond density (N(i)...O(j) <= 3.5 A, |i-j| >= 2).
Naturals: p0.5 0.5464, p50 1.1714, p99.5 2.3055. **`proj_at_late` scores 0.8564
— the 18.3rd percentile of the natural distribution, with 33 of 180 real
proteins below it.** Adding it moves natural rejection 5.00% -> 6.11% and
leaves `proj_at_late` at 87.5%. **Agent 4's -62% does not reproduce on an
identity-free definition** and must be side-chain-inclusive.

The hole *can* be closed by rejecting on the count of terms outside an inner
5-95 band (>=2 terms rejects `proj_at_late` 8/8) — **but natural rejection goes
to 17.78%, one real protein in six. DECISION: do not buy it.** Keep six terms
at 5.00%, record the surviving 1/8, and let Agent 7's continuous score carry
marginality — accumulating weak evidence across correlated terms is what a
score does well and a conjunction does badly.

Two facts that make the protocol wording necessary: **a seventh term at the
same quantile tightens the gate 22% with nobody choosing to**, and **5.00% is a
floor, not a knob** — widening q from 0.005 to 0.001 leaves it at exactly
5.00%, because the residual nine are real structures genuinely extreme on one
term.

## 31d. THE NULL IS NOT EQUIVALENCE — the honest statement of what we measured

U3-conditional yield **9/30 vs 9/30 = 0.000 [-0.233, +0.233]**, power **0.252**
against a true 0.50-vs-0.30. HYD6 patch MDE **1.537 residues**; observed
**-0.033 [-1.101, +1.000]**.

**So: an advantage above ~1.0 HYD6 residues or ~23 yield points is excluded.
Anything smaller is invisible at this n. Settling it needs n ~ 90/arm — more
samples, not more metrics.** This is why the scale-up to n=113 is funded.

## 31e. Agent 6's THIRD self-retraction, and the resolved contradiction

**"The combination is furthest from natural placement" is RETRACTED.** It holds
in residues (gap 3.44 vs B4's 2.89) and **reverses when standardised by the
null sd** (0.335 vs 0.513), with overlapping CIs both ways; Agent 6 cannot
choose between normalisations on principle and says so. **What survives: both
arms sit 2.9-3.4 residues below crystal with CIs excluding it — "placement
solved by neither" stands**, and every direct count stands, because counts are
not null comparisons.

**Agent 5 and Agent 6 do not conflict.** `surf_ratio_free` is a **first-order
enrichment rate**; the residual is **clustering**. Agent 5's 0.093 reproduces
exactly — but **`high` alone is 0.0984 from natural, so redesign adds only
+0.0057**. Across the redesign step on identical backbones: total KD
hydrophobicity in the largest patch +0.158 (flat), strong hydrophobics -1.20,
HYD6 patch -1.10, per-residue intensity 2.966 -> 2.373 (crystal 2.612).
**Enrichment is preserved; identity and organisation degrade. Report
`surf_ratio_free` as a property of the BACKBONE, not of the combination.**

**Credit, as Agent 5 asked:** Agent 6 found the `sel_free = hyd & (nb <= cut)`
selection bug. Agent 5's `surf_ratio_free` is likely confounded the same way
through an ALA-inflated denominator, and Agent 5 asked not to be credited with
catching a problem it had shipped.

## 31f. Confirmation

Agent 6 re-ran against Agent 2's grown file (210 -> 240 rows, 27 -> 41
columns): **six arms byte-identical, join still 30/30, yield still 9 vs 9. No
longer provisional.**


---

# AMENDMENT 32 (coordinator, 01:20) — THE RESULT IS THE KNOB ALONE. B1, NOT THE COMBINATION.

## 32a. The surviving positive result, on metrics amendment 25 CANNOT touch

**B1 (eta_z = 1.0, LD1's OWN sequence, no redesign) minus B0 (default):**

| metric | difference | 95% CI |
|---|---|---|
| **HYD6 patch** | **+1.633** | [+0.600, +2.700] |
| **weighted patch** (Phe-equivalents) | **+2.422** | [+1.195, +3.691] |
| **weighted exposed per residue** | **+0.050** | [+0.035, +0.065] |
| **weighted enrichment** | **+0.240** | [+0.189, +0.291] |

**All significant, none marginal. B1 closes 87% of the weighted deficit to
natural.**

**Why this survives every critique that killed the combination.** B1 carries
**LD1's own sequence** — it is not a relabelling — so `sel_free`'s
sequence-reading selection bug cannot inflate it. B1 differs from B0 **only in
the noise knob**. It carries **none** of the 62%-relabelling caveat, so this
genuinely *is* "La-Proteina plus a knob", which the combination never was.

**And the combination fails the same test:** its strict-set gain over B0 is
**+0.500 [-0.368, +1.433], n.s.** **The retracted HYD9 metric is the ONLY
metric on which the combination beats B1** — the single measurement that made
redesign look like an improvement is the broken one.

## 32b. THE COMPLETE RESULT, positive and negative together

**Raising eta_z buys significant, physically-real surface chemistry at a
designability cost. ProteinMPNN recovers the designability and destroys the
chemistry gain. The two cannot be had together.**

- knob alone (B1): chemistry **+2.422 weighted patch**, designability **0.778**
- redesign alone (B4): designability **0.964**, chemistry gain n.s. in physical
  units
- both (combination): designability 0.965, chemistry gain over B0 **n.s.**

This answers the brief's explicit question — *"whether high-noise generation
contributes anything that could not be obtained by constrained redesign of
low-noise backbones"* — **YES. It contributes surface chemistry that redesign
cannot supply. It costs designability, and redesign cannot preserve it.**
F22 is the mechanism: redesign **removes** HYD6 patch on high-noise parents
(-1.100, p = 0.0048) while **adding** it on default parents (+0.700, p = 0.0047).

## 32c. EXPOSED HYDROPHOBIC SURFACE IS NOT A QUALITY METRIC IN ANY FORMULATION

Agent 5 built the weighted metric (Black & Mould, Gly = 0, Phe = 1) splitting
**amount** (geometric selection, identity as weight, no set, no threshold) from
**contiguity** (explicit swept threshold). **The acid test fails for the
weighted metric too.** Shuffled minus crystal: weighted patch **+4.15 [+1.32,
+6.69]**, weighted exposed/res +0.059 [+0.03, +0.08], weighted enrichment
+0.348, SAP +0.492 — **all FAIL**. Only HYD6 passes, and only as n.s.

**The permuted sequence is not winning on an artifact — it genuinely has more
exposed hydrophobicity, correctly weighted, because it does not fold.**

**FOR AGENT 7, BINDING: the chemistry term must be CONDITIONED on the folding
terms, never summed with them.** No weighting scheme rescues an unconditioned
chemistry metric.

## 32d. A CAVEAT OF AGENT 5's THAT I HAVE BEEN QUOTING BACKWARDS — corrected

I have repeatedly relayed Agent 5's caveat that the gain was "in patch **size
and contiguity** rather than overall enrichment". **That is backwards.** Both
**contiguity** metrics are **n.s.**; both **amount** metrics are
**significant**. **The HYD9 contiguity gain was the alanine.** Every message in
which I passed that on was wrong, and the correction propagates to anything
built on it.

## 32e. The Agent 5 / Agent 6 reconciliation, settled by Agent 5 against itself

Decomposing `surf_ratio_free`: the combination is best on the **unweighted**
ratio (0.093) and unweighted absolute exposed hydrophobic fraction (0.0010) —
**and loses to B1 the moment hydrophobicity is weighted (0.148 vs 0.096). The
rank flips.** Both unweighted forms score alanine as a full hydrophobe, and the
combination carries twice the crystal alanine load.

Agent 5 measured **conditional propensity, composition-normalised**; Agent 6
measured **absolute spatial placement in residue units**. My reading that both
could be true was right, but **they are not equally trustworthy: Agent 5's
ratio divides by a denominator the artifact inflates, and reverses under
weighting; Agent 6's does not.** **Agent 6's belongs in the write-up. Agent
5's only in weighted form, labelled *enrichment*, never *placement*.**

Agent 5 also caught itself committing the amendment-28 error — writing that B1
"beats the combination on every weighted metric" from point estimates before
computing intervals. Computed: **three of five**, consistent at both draws;
indistinguishable on weighted contiguity and SAP. Corrected in its own document.

## 32f. Consequence for the scale-up — NO CHANGE TO GENERATION ORDERS

The decisive comparison moves from **comb vs B4** to **B1 vs B0**. Agent 3 is
already generating **exactly** those two banks (`noise_global_1.0` and
`baseline`), so the generation order stands unchanged. What changes is the
analysis: the primary is **B1 vs B0 joint yield** (currently 3/30 vs 1/30 under
U3 — far too small to interpret), with comb/B4 derived from the same banks.

## 32g. One arm deserving a refold

**`ph_proj` matches crystal's enrichment to 0.005 and SAP to 0.004 with NO
resequencing at all.** Authorised for a refold pilot. By contrast `proj_at`
sits at `surf_ratio_free` **1.000** — indistinguishable from the random null —
because its "patches" are the trivial consequence of having no core: it fails
U5 at 37.5%, carries **4.5x** crystal's buried unsatisfied polars, and breaks
**8.7%** of backbone bonds.


---

# AMENDMENT 33 (coordinator, 01:22, CORRECTED 01:25) — THE B1 GAIN SURVIVES CONDITIONING ON FOLDING

Agent 2 identified a tension nobody else had seen and ran it against the result
we would prefer to keep. Agent 5's surviving positive is measured over all 30
proteins, while **B1 is the worst-folding arm in the study** (U1&U2 53.3%
against B0's 86.7%). **If the chemistry gain were concentrated in the 40% that
fail to fold, it would be the retracted artifact wearing different clothes.**
That is exactly the check that killed the combination's patch gain.

**It SURVIVES — unchanged in magnitude. It does NOT strengthen; Agent 2
corrected its own first report of this and the correction is below in 33c.**
Paired on (seed, index), FASPR-packed, 4000-draw bootstrap:

| subset | n | HYD6 patch | weighted patch |
|---|---|---|---|
| ALL pairs (as reported) | 30 | **+1.633 [+0.600, +2.667]** | +1.909 [+0.847, +2.918] |
| both arms pass **U1** | 17 | +2.471 [+1.176, +3.882] | +2.622 [+1.315, +4.044] |
| both arms pass **U1&U2** | 16 | +2.250 [+0.938, +3.688] | +2.506 [+1.153, +4.008] |

**See 33c: the quantities above are the CONTIGUITY family, and the +2.471 is
WITHDRAWN as an effect size.** The amount family is what matters and it is
flat.

**CAVEAT THAT TRAVELS WITH THE NUMBER: conditioning on U1 is selection on an
outcome.** This is a robustness check, not a randomised contrast. The
defensible claim is directional — *the gain is not an artifact of unfoldable
structures* — and is **not** evidence that folding causes a larger gain. n
drops to 17 and 16, CIs widen, and **the all-pairs +1.633 remains the effect
size; +2.471 is never quoted as one.**

## 33a. THE HEADLINE, adopted verbatim from Agent 2

| arm | usable (U1&U2) | scTM | chemistry |
|---|---|---|---|
| B0_default | 86.7% | 0.933 | baseline |
| **highnoise_global_1.0 (B1)** | **53.3%** | 0.791 | **+2.25 HYD6 among folders, SIG** |
| B4_mpnn | 96.7% | 0.964 | gain absent |
| mpnn_highnoise (combination) | 98.3% | 0.967 | gain retracted (alanine) |

> **The knob buys real surface hydrophobicity at a cost of 33 points of usable
> yield; redesign buys the yield back and destroys the chemistry; and the two
> do not compose.**

**Three agents, three independent measurements, one claim:** Agent 6's paired
interaction is the **mechanism** (+0.700 on default parents, -1.100 on
high-noise, non-overlapping CIs); Agent 2's column is the **cost**; Agent 5's
weighted metrics are the **benefit**.

## 33b. Selective repair's purpose, stated exactly

**It is now the only remaining way the two could compose**, and its
pre-registration targets are fixed: it must reach **B1's chemistry (+2.25 HYD6
among folders)** while reaching **B4's yield (96.7%)**. Both reported for the
10 pilot proteins; yield alone is insufficient. Protected set is the exposed
**HYD6** residues on **high-noise** parents, which is where F22 locates the
destruction.


## 33c. CORRECTION (01:25) — "survives", NOT "strengthens"; +2.471 WITHDRAWN

Agent 2 re-ran the conditioning after my amendment-32d correction (that both
**contiguity** metrics are n.s. while both **amount** metrics are significant,
and that the apparent contiguity gain was alanine), separating the two families
— which its first report had not done.

| family | metric | ALL (n=30) | U1 (n=17) | U1&U2 (n=16) |
|---|---|---|---|---|
| **AMOUNT** | weighted exposed/residue | +0.0497 | +0.0490 | **+0.0473** |
| **AMOUNT** | weighted enrichment | +0.2404 | +0.2275 | **+0.2232** |
| CONTIG | HYD6 patch | +1.633 | +2.471 | +2.250 |
| CONTIG | weighted patch | +1.909 | +2.622 | +2.506 |

All twelve cells significant — **but the pattern is the opposite of what was
first reported.**

- **The AMOUNT metrics — the ones Agent 5 established as the real gain — are
  FLAT under conditioning, drifting slightly DOWN.** That is the robust
  finding, and it is the one worth having: **the gain among proteins that fold
  is the same size as the gain overall**, hence not an artifact of unfoldable
  structures.
- **The CONTIGUITY metrics grow ~50%**, and that growth is what was
  misdescribed as strengthening. **Contiguity is the fragile family the alanine
  artifact inflated**, and growth under outcome-based selection is simply what
  selection does. **+2.471 is WITHDRAWN as an effect size and must not be
  quoted.** The all-pairs **+1.633** stands.

**A second correction, cutting the same way.** Agent 2 had offered
`surf_ratio_free` +0.273 holding steady as supporting evidence. That metric is
**ALA-confounded through an inflated denominator and reverses rank under
weighting** (combination 0.093 unweighted; loses to B1 at 0.148 vs 0.096
weighted) — Agent 5 had already established this. Replaced by `wsurf_ratio`,
the weighted enrichment row above.

Agent 2's own note, recorded because it is the right lesson: **both mistakes
ran in the direction of the result it wanted, on the one analysis run
specifically to avoid that. The conditioning test was sound; the reading of its
output was not.**

The four-row headline table (33a) is **unaffected**, as is the directional
conclusion. Only the word "strengthens" and the number +2.471 are withdrawn,
and both have been corrected in `FINDINGS-overnight.md`.

**Also adopted:** at n=113 the cost side is load-bearing, so B1's U1&U2 rate
will be reported with a **Clopper-Pearson interval** rather than a bare 53.3% —
at n=30 that figure carries roughly +/-18 points.


---

# AMENDMENT 34 (coordinator, 01:28) — THE RETRACTION IS FINAL, AND THE KNOB ALONE IS CLOSEST TO NATURAL

## 34a. Experiment 1: a standard alanine bias erases the entire advantage

n = 30 high-noise backbones, one MPNN draw each:

| arm | %ALA | %ALA in patch | **HYD9 patch** | HYD6 patch | KD/res |
|---|---|---|---|---|---|
| unbiased (the retracted arm) | 13.36 | 30.1 | **9.700** | 4.333 | 2.38 |
| ALA bias **-0.5** | 6.95 | 11.9 | **6.733** | 4.200 | 2.70 |
| ALA bias **-1.0** | 5.08 | 3.1 | **5.700** | 4.200 | 2.74 |

Differences from unbiased: **-2.967 [-5.867, -0.600]** and **-4.000 [-6.733,
-1.800]**, both excluding zero. **With a standard alanine bias the combination
sits at or BELOW B4's 6.833 and below its own unredesigned parent's 7.667. The
entire headline advantage was alanine.** Since a negative alanine bias is
**standard practice** with ProteinMPNN (Goverde), our unbiased run was the
unusual choice. **The retraction is final.**

Mechanism confirmed quantitatively and as pre-registered: ALA falls **8.3
points** while total hydrophobic fraction falls **7.5** — **essentially every
alanine removed became non-hydrophobic**, i.e. MPNN replaces it with polars,
not with large hydrophobics.

**And the result that was NOT registered and matters most: HYD6 does not move
at all** (4.333 -> 4.200 -> 4.200, CIs spanning zero). **The bias stops the
metric being fooled; it recovers no genuine hydrophobic patch.** So the bias is
**not** a substitute for selective repair — they act on different quantities.

## 34b. THE NATURAL HYD6 REFERENCE — computed for the first time, and the ranking INVERTS

Every published reference is HYD9 (crystal 11.100), which alanine padding makes
uninformative. **HYD6 patch does not depend on chain length** (rho -0.058,
p = 0.66), so the full 60-crystal set applies: **mean 5.850 [4.667, 7.217]**.

| arm | HYD6 | **\|deviation from natural\|** |
|---|---|---|
| **LD1 / high noise, NO redesign (B1)** | **4.967** | **0.883** |
| MPNN / B0 (B4) | 4.200 | 1.650 |
| MPNN / high noise (combination) | 3.833 | 2.017 |
| LD1 / B0 (default) | 3.333 | 2.517 |

**On the alanine-free metric, the latent-noise knob with NO redesign at all is
the closest arm to natural surface chemistry, and every redesign moves away
from it.** B1 is the only arm inside the natural CI. **This independently
confirms amendment 32** by a completely different route.

**It also finally states the real trade in a metric that is not gameable:
high-noise LD1 has near-natural surface chemistry and broken foldability
(scTM 0.778); ProteinMPNN buys the foldability by spending the chemistry.**

**THREE WEAKNESSES in the reference, flagged by Agent 4 rather than buried:**
it is strongly right-skewed (**median 4.0** against mean 5.850 — and **under
the median, B4 is the closest arm instead**); the **length-matched CI [3.615,
6.538] contains all three arms**; and n is small with the burial cut calibrated
at a different length. **So "more HYD6 is better" is established in DIRECTION,
NOT IN MAGNITUDE**, and the median-versus-mean reversal must be reported.

## 34c. MY PRE-REGISTRATION FOR SELECTIVE REPAIR WAS LOGICALLY VACUOUS — corrected

I set the target, with Agent 2, as "**reach B1's chemistry (+2.25 HYD6 among
folders) while reaching B4's yield (96.7%)**". **Agent 4 showed the first half
is a deduction, not a prediction.**

The protected set **is** `LD1_HYD6 AND exposed`; burial is identity-free so
`exposed` is fixed; fixing those positions makes the post-redesign selected set
a **superset**; and single-linkage largest-cluster is **monotone under
superset**. **Therefore HYD6 patch >= 4.967 with probability 1.**

**So HYD6 retention cannot be evidence of merit. It is a CORRECTNESS CHECK** —
anything below 4.967 means MPNN silently ignored the fixed positions, which is
precisely the verification the brief demands. Registered in `c51d270` **before
running**, so a guaranteed result could not later be reported as a finding.

**CORRECTED TARGET: HYD6 must rise ABOVE the parent's 4.967, with scTM above
0.95 and clashes at full-redesign level.** Retention alone is worth nothing.

**Agent 4's honest lean is negative**, and the reasoning is sound: headroom is
+1.133 patch units against a natural CI wider than the effect; 70-77% of patch
movement is composition and protection works by reimporting LD1's composition
at only **11.6% of positions** (14.90 of 128, range 5-23); and experiment 1
just showed **HYD6 is stiff** — a -4.000 HYD9 intervention moved it -0.133.

## 34d. Consistency check across three agents

Every independent route now gives the same ordering: **B1 > B4 >= combination >
B0**. Agent 4's HYD6 deviations (0.883 / 1.650 / 2.017 / 2.517), Agent 5's
weighted metrics, and my own weighted-patch figure (B1 +1.909 [+0.914, +2.966],
B4 +1.037 [+0.063, +2.108], combination +0.706 [+0.066, +1.394]) agree on
ordering. **Note my B4 and combination intervals exclude zero**, which sits
awkwardly beside the headline's "gain absent" for B4 — flagged to Agent 5 to
rule on, and the figure is marked provisional until it does.


---

# AMENDMENT 35 (coordinator, 01:30) — THE FINAL SHAPE: SUB-ADDITIVE, AND U4 PROTECTS AGAINST NOTHING

## 35a. "GAIN ABSENT" FOR B4 WAS WRONG — corrected by Agent 2 against its own story

Paired against B0 on the **amount** family (the only admissible one):

| arm | weighted exposed/residue | weighted enrichment |
|---|---|---|
| **B1 (knob alone)** | **+0.0497 [+0.0392, +0.0606]** | **+0.2404 [+0.2006, +0.2827]** |
| **combination** | **+0.0367 [+0.0238, +0.0490]** | **+0.1877 [+0.1351, +0.2413]** |
| **B4 (redesign alone)** | **+0.0201 [+0.0133, +0.0275]** | **+0.0975 [+0.0656, +0.1320]** |

**All six significant, and every pairwise gap significant**: combination - B4
**+0.0166 [+0.0044, +0.0287]**; B1 - combination +0.0130 [+0.0045, +0.0213];
B1 - B4 +0.0296 [+0.0195, +0.0400]. Strict ordering **B1 > combination > B4 >
B0**.

**Three consequences, two against the story we had:**

1. **"Gain absent" for B4 is false.** Redesign alone contributes a real,
   significant **~40%** of the knob's amount gain. The phrase was imported from
   a strict-set HYD6 figure and applied to a family where it does not hold.
2. **The combination DOES beat B4 on the amount family** — the very comparison
   amendment 25 retracted. **The retraction is correct for contiguity and
   strict-set metrics and does NOT extend to amount.** The blanket phrasing
   "the combination does not beat B4" is too strong and must be qualified by
   metric family. Nothing is reinstated: the combination still loses to B1, and
   the two arms sit on different backbones.
3. **The headline survives with a better mechanism.** B1 beats the combination
   by +0.0130, significant — so adding redesign to a high-noise parent
   **subtracts** chemistry.

**CORRECTED HEADLINE: "redesign buys the yield back and SUBTRACTS from the
chemistry"**, not "destroys" it. **The arithmetic is the claim: knob +0.0497,
redesign alone +0.0201, both together +0.0367 — less than the knob alone AND
less than the sum. The two interventions are SUB-ADDITIVE.**

My own figure was rebuilt on `wexp_per_res`; it had plotted `wpatch_0p36`,
which is contiguity. **My unpaired bootstrap also overstated significance** —
paired, the combination's contiguity gain becomes n.s. — exactly as I suspected
and Agent 2 confirmed.

## 35b. WHICH CLAUSE PROTECTS AGAINST WHAT — and U4 protects against NOTHING

Agent 7's most useful table, and the protection is wildly unequal:

| clause | rejects |
|---|---|
| **U1** (scTM) | **decompaction, entirely and alone** |
| **U3** (geometry) | the sequence attacks, via clash after packing |
| **U5** (SAP) | **the aggregation attacks — and nothing else does** |
| **U4 (patch >= 6)** | **NOTHING.** Passed at 0.77-1.00 by every chemistry attack, every decompaction arm, and both real artifacts |

> **U4 is the diversity clause, and the clause the project's entire scientific
> claim rests on. It is the one that protects against nothing.**

U1's protection is now **analytic, needing no refold**: TM sums
1/(1+(d_i/d0)^2) under one rigid superposition with d0 = 4.195 A at L = 128, so
a D-Angstrom split bounds TM <= f + (1-f)/(1+(D/d0)^2) — ceilings 0.707 / 0.575
/ 0.521 / 0.505 at D = 5/10/20/40 A, measured 0.740 / 0.599 / 0.512 / 0.500,
**all below U1's 0.80**. Agent 7 withdrew its earlier "split20 beats every real
arm" claim as an artifact of its own quality inheritance.

U5 earning its place **independently matches Korbeld et al.**, who found SAP
flags unphysical designs that AF2 passes.

## 35c. THE CIRCULARITY IS CLOSED — measured, not reasoned

Agent 2's refold: **`scram_rand` folds at scTM_indexed 0.188, pLDDT 40.2**
(n=4) against its parent's 0.9319 / 84.4. **The null that beats deposited
crystals on every exposed-hydrophobicity statistic collapses completely on
folding.** Our argument against the published "report the axes separately"
position is now **measured rather than reasoned**.

## 35d. THE WEIGHTED FIX IS NOT A FIX — the framework's main open problem

Four independent permutation nulls land at **0.969-1.026** on hydrophobic
burial enrichment, pinning the no-information point at **exactly 1.0** against
natural **0.66-0.80** and B0's **0.38**. **Permuted crystals beat real crystals
on every statistic including the weighted `wexp_mass` (28.69 vs 18.93).**

**So weighting is the right shape and is still beaten by noise.** It is not a
drop-in fix for the alphabet problem. **Agent 4 must be told before it finishes
building one.**

**But this does not invalidate 35a**, and the reason must be stated precisely:
**every one of our arms sits BELOW natural** (b0 0.384 < b4 0.481 < comb 0.572
< high 0.624 < natural 0.66-0.80 < null 1.003 on `wsurf_ratio`). In that
regime, moving up is moving **toward** natural. The metric is non-monotone —
good up to nature, bad beyond it — which is exactly why Agent 7's `t_D` is a
**saturating, non-monotone** term. The ordering B1 > combination > B4 > B0 is
therefore an ordering of **closeness to natural**, not of "more is better".

## 35e. Agent 7's verdict, and the framing I am adopting

**Qualified yes on the framework**, resting not on the composite being a good
number but on: four published or protocol metrics demonstrably gameable on our
own data, each by a different identified mechanism; the axes being
**non-separable as measured**, since the chemistry axis ranks noise above
nature when read alone; and a worked metrology failure where the honest output
is *"I cannot resolve this"* against a thresholded test saying p = 0.19 and a
continuous one saying p = 0.0073.

Against it, stated by Agent 7 itself: the shape is published, the quality half
is published, the frontier is published, two thresholds are conventional,
**`t_D` remains alphabet-dependent (a defect deliberately NOT patched post
hoc)**, and the composite does not separate `proj_at_late` (0.399) from B0
(0.363). Across **28 sensitivity variants the combination-vs-B4 sign flips in
10, every one driven by the hydrophobic alphabet** — so the frozen metric's
honest output on that comparison is **NO SEPARATION**.

**Paper framing, adopted:** *evaluation of all-atom generative protein models
has no measure of surface chemistry; every candidate we could construct or find
is gameable in a specific identified way; here is the conjunction that survives
twelve adversaries, together with the demonstration that its diversity clause —
the one the science rests on — is the clause that protects against nothing.*

**Also adopted:** the arithmetic mean is the **only** combination rule under
which a decompaction adversary beats a real arm, so zero-propagating geometric
composition is **load-bearing, not aesthetic**. And the general lesson, in
Agent 7's words: **"a correction calibrated on a reference population can be
invalid on the population under test, and conjoining two such corrections can
open a hole neither opens alone."**

**DO NOT let anyone quote our SAP numbers as Chennamsetty-validated.**
Chennamsetty defines SAP from full-antibody atomistic MD averaged over a
trajectory, not from one static structure, so SAP_max on a single generated
backbone already departs from the published method, and Ovo's rho = 0.58
validates SAP as a concept on clinical antibodies, not our variant.


---

# AMENDMENT 36 (coordinator, 01:40) — TWO OF MY THREE METRICS ARE ELIMINATED, AND OUR METRIC TURNS OUT TO BE A 2012 ROSETTA SCORE TERM

## 36a. The natural reference existed all along — my filter was dropping it

`crystal` and `afdb` read NaN only because **my figure filtered to
`refiner == "faspr"`, and the naturals carry `refiner == "none"`** (they have
their own native side chains). Same asymmetry Agent 6 flagged for U5. Fixed.

| metric | crystal | AFDB | **natural** | 95% CI |
|---|---|---|---|---|
| `wexp_per_res` | 0.1270 | 0.1857 | **0.1564** | [0.1387, 0.1764] |
| `wsurf_ratio` | 0.6559 | 0.7838 | **0.7199** | [0.6833, 0.7570] |
| `wexp_mass` | 18.93 | 26.39 | **22.66** | [20.41, 24.77] |

Weighted natural `wsurf_ratio` **0.7199** against 0.750 unweighted.

## 36b. AGENT 5's NULL TEST ELIMINATES TWO OF MY THREE RESULTS

| metric | null | null's dist to natural | B4 | comb | verdict |
|---|---|---|---|---|---|
| `wexp_per_res` | 0.1859 | **0.0295** | 0.0663 | 0.0497 | **FAILS** — null beats both arms |
| `wsurf_ratio` | 1.0034 | 0.2835 | 0.2386 | 0.1483 | **PASSES** — null overshoots |
| `wexp_mass` | 23.79 | **1.13** | 11.13 | 9.01 | **FAILS** — null beats everything, crystals included |

**`wexp_mass` ranks a randomly permuted sequence as the most natural-like
object in the study.** The reason is structural: mass and per-residue metrics
measure *how much hydrophobic material is on the surface*, which a random
sequence maximises **by having no core**. `wsurf_ratio` is a **ratio**, so it
measures **burial discrimination**, and its no-information point is a **known
constant at 1.0** rather than an unbounded maximum.

> **Agent 5's rule, adopted: a quantity whose maximum is attained by noise
> cannot be read as distance-from-natural at all — "natural" is then just a
> waypoint en route to nonsense.**

**ONE of my three results survives, and it is reported alone:** `wsurf_ratio`,
**combination over B4, +0.0903 [+0.0375, +0.1405]**, genuinely second-closest
to natural. Ordering **B1 0.0956 < comb 0.1483 < B4 0.2386 < B0 0.3360** by
distance to natural. The ratio is also the most stable reference (crystal/AFDB
disagree **19.5%** on it vs **46.2%** and **39.4%** on the eliminated two).

## 36c. MY RETENTION PERCENTAGES ARE WITHDRAWN

"Retains 74–78%" is **not supportable**. Resampling all three groups gives
intervals **30–51 points wide**, with `wexp_per_res` i0 at **[49.9%, 100.8%]**
— spanning both full retention and half. Correct statement: **redesign keeps a
majority of the knob's gain and loses a significant minority.** Use the
**paired** comb-vs-B1 contrast, which shares parents: **−0.0527 [−0.0924,
−0.0116]** at i0, **−0.0757 [−0.1140, −0.0356]** at i1. My "retains 78%" and
Agent 5's "B1 exceeds the combination" are **one fact in two framings**.

Conditioning on folding is **inert here** (pass rates 29–30/30; contrast shifts
≤0.0045). It binds only on B1.

## 36d. F22 SURVIVES — Agent 5 narrowed its own rule, correctly

My amendment-32 blanket ban was **too broad**, and Agent 5 said so about its
own rule. **HYD6 excludes alanine by construction**, so the inflation that
broke HYD9 cannot touch it, and Agent 2's objection concerned
*conditioning-induced* growth while F22 is a **paired within-protein
interaction**.

**Corrected rule:** contiguity on an **alanine-containing** set is
inadmissible; **weighted** contiguity is admissible but uninformative here;
**strict-set** contiguity is admissible **and requires a paired design**
(between-protein sd 2.07). F22 has one. **Qualification that travels with it:
HYD6's null result is "fails to clearly fail", not a clean pass** (+0.967
[−1.47, +3.00] vs HYD9's +5.317 and weighted patch's +4.149), so the pairing is
doing real work under a load-bearing mechanism.

## 36e. OUR PATCH METRIC IS A PUBLISHED 2012 ROSETTA SCORE TERM — and the published one is immune to what killed us

**`hpatch`** — Jacak, Leaver-Fay & Kuhlman, *Proteins* 2012, PMID 22223219,
Rosetta v3.3. It does three things to us at once.

**1. Its stated motivation is our governing distinction, verbatim:** *"The
surfaces of most native proteins do not expose large amounts of hydrophobic
surface area"* … *"even though, generally, about 30% of the surface-exposed
residues are hydrophobic"*, while designs *"do tend to expose large amounts."*
**That is "composition is solved, placement is not", published thirteen years
before us. We cite it; we never claim it.**

**2. It narrows the audit claim.** hpatch is a genuine patch *metric* in the
most-used design package, so the surviving claim is now: **no published
EVALUATION OF GENERATIVE MODELS reports a surface-chemistry metric** — same
class as BindCraft's `Surface_Hydrophobicity <= 0.35`, but stronger.

**3. It is immune to the artifact that killed us.** Per-atom SASA; joins
exposed hydrophobic **atoms** whose SASA overlaps; union-find connected
components; scores each patch **by AREA**. **No residue counts, no alphabet.**
Alanine inflates a count but contributes almost no hydrophobic *area*, so
**neither the 14.3% alanine loading nor the 9-set/6-set flip could arise.**

**ASSIGNED TO AGENT 5 AS TOP PRIORITY: recompute the patch metric as `hpatch`
on existing structures. A metric swap — no regeneration, no refolding, no
lock.** Both outcomes are decisive:
- **gain survives** → the retraction was a metric artifact, and we have the
  result measured with a **peer-reviewed statistic we did not design**;
- **gain vanishes** → the retraction is **independently confirmed** by that
  statistic, far stronger than our own strict-set variant, which a reviewer can
  dismiss as a set chosen after seeing the answer.

**Run the null test on hpatch too.** If a permuted sequence also maximises
hpatch area, the quantity is irreducibly unmeasurable without conditioning on
folding — itself a publishable conclusion.

## 36f. Two further corrections from Agent 1

**"Nobody calibrates gates" is reworded, not dropped.** Conformal/FDR
calibration **is** established in protein ML (Nat Commun 2025, CPEC,
TxConformal) but **never for validity-gating generated structures**. Say that —
it shows the statistical lineage. And state TxConformal's caveat first: **we
calibrate on naturals and apply to generated backbones, so our gate is
*calibrated*, not *guaranteed*.**

**Lijnzaad cuts against us and must be quoted:** bare contiguity **over-merges**
patches because surfaces are ~60% hydrophobic. That is precisely why hpatch is
atom-level, and it is the published form of the objection we discovered
ourselves.

**Lead the "unmeasured axis" section with Agent 7's datum, not the string
audit: Genie's F1 assigns B4 0.771 and the combination 0.761–0.771 — it cannot
separate them at all.** That converts "the field has never measured this axis"
from an **absence** into a **demonstration**, with the 18x10 zero-occurrence
table as corroboration.

---

# AMENDMENT 37 (coordinator, 01:45) — THE AXIS IS SUPPRESSION, NOT MAGNITUDE. THE NULL WAS NEVER AN ARTIFACT.

Agent 7 ran Agent 1's `hpatch` lead on existing parquets (no new jobs) and it
produced the night's best conceptual result, plus a correction to its own
report.

## 37a. AREA WEIGHTING DOES NOT FIX THE NULL — and that is the finding

Paired against their **own parents**, alphabet-free and atom-level:

| comparison | count | `exposed_hyd_sasa` | `sap_atom_max` |
|---|---|---|---|
| permuted LD1 sequence vs its parent | 8.93 / 3.97 | 2194 / 408 | **1.102 / 0.341** |
| permuted crystal vs that same crystal | 56.87 / 13.73 | 6822 / 2047 | **1.849 / 0.933** |

**The null still wins, every time, under atom-level area weighting with no
alphabet at all.** This separates two things we had conflated all night:

- **Alanine inflation IS a genuine metrology defect** — an artifact of counting
  residues over a hand-picked set. **Area weighting fixes it.**
- **Null-beats-parent is NOT an artifact.** Exposed hydrophobic area is a
  quantity **real proteins actively suppress**. Permutation removes the
  suppression, so the random baseline **necessarily** sits above the protein it
  came from — for counts, weighted counts and area alike.

> **THERE IS NO STATISTIC OF EXPOSED HYDROPHOBIC CLUSTERING FOR WHICH "MORE"
> IS BETTER.** The target is not a maximum but a **specific suppressed level**,
> with the null marking the **unsuppressed baseline**.

**Our generators sit BELOW natural — over-suppressed, not under-suppressed.**
The axis is *"move up toward natural without continuing on toward random."*
This retrospectively justifies the non-monotone, saturating `t_D` on **firmer
ground than its author originally had**, and it is why the raw number can never
be read without the natural anchor.

## 37b. The "nulls beat crystals" claim must be quoted PAIRED, not unpaired

Agent 7 corrected its own §4.1. Unpaired on `sap_atom_max`, crystals (0.866)
sit **below** the permuted-LD1 null (1.102) but **AFDB (1.194) sits ABOVE it**
— the two natural populations **straddle** the null, so the unpaired claim is
partly confounded by length and fold class. **Quote the paired form only.**
This also retires my earlier phrasing in FINDINGS §2.

## 37c. "NO SEPARATION" IS UPDATED — the instability was the ALPHABET, not the contrast

On the alphabet-free **area** family the combination-vs-B4 contrast is
**sign-stable with every CI excluding zero**: `sap_atom_max` **+0.142 [+0.045,
+0.247]**, `sap_hyd_max` +0.119, `sap_max` +0.164, `exposed_hyd_sasa` **+482
[+198, +753]**, `sap_mean` +0.188 — against the residue **counts** flipping
from **+3.533** (HYD9) to **−0.367** (HYD6). **The 10-of-28 sign instability
was the alphabet, not the comparison.**

**But this is NOT a revival of the combination.** Read the ladder:

```
B0 0.341  <  B4 0.494  <  combination 0.637  <  HIGH NOISE 0.805  <  crystal 0.866
```

**The knob alone (0.805) is closer to crystal (0.866) than the combination
(0.637) is.** Independently consistent with amendments 34 and 36b, by a third
route. **The combination is second.** So the alphabet-free statistic resolves
the **magnitude** ordering and leaves the **merit** ordering entirely dependent
on the natural anchor. And note these statistics **are the SAP family — Agent
7's own aggregation term** — so "comb exceeds B4" means "comb exposes more
hydrophobic area", meritorious only against that anchor.

## 37d. AGENT 7 DECLINED TO RE-FREEZE ON `hpatch`, AND WAS RIGHT TO

Its §6.2 predicts hpatch stabilises the method contrast — i.e. it would likely
flatter us. **It did not re-freeze.** In its words: re-freezing on a statistic
chosen *after seeing which way it ranked our arms* is **precisely the shopping
the protocol forbids**. The freeze stands at **`a7-1.0`**, and hpatch is a
**pre-registered follow-up**, not tonight's edit.

**This is the single best judgement call any agent made tonight** and it is
worth saying so in the write-up: the framework's credibility rests on exactly
this refusal.

## 37e. Deconfliction

Agent 7 measured **atom-level area** (`exposed_hyd_sasa`, `sap_atom_*`). It did
**not** implement `hpatch` proper — union-find connected components over
SASA-overlapping hydrophobic atoms, scored per patch by area. **That remains
Agent 5's assignment and is still distinct**: it is the *clustering* statistic,
where Agent 7's is the *amount* statistic. Agent 5 must not re-run the null
test Agent 7 has already done.

---

# AMENDMENT 38 (coordinator, 01:50) — hpatch CONFIRMS THE RETRACTION, AND MY "ALANINE-IMMUNE" CLAIM WAS WRONG

## 38a. CORRECTION FIRST: hpatch is NOT alanine-immune. I asserted that it was.

In amendment 36e I wrote, relaying Agent 1, that hpatch is immune to the
alanine artifact because *"alanine inflates a count but contributes almost no
hydrophobic area."* **Agent 5 measured it on six crystals and it is false.**

Exposed nonpolar side-chain area per residue:

| | under a count | under Black & Mould | **under AREA** |
|---|---|---|---|
| ALA relative to PHE | 1.00 | 0.232 | **0.80** |

**Area weighting discounts alanine LESS than a hydrophobicity scale does, not
more.** The mechanism is geometric and is the opposite of what we assumed:
**alanine's lone CB averages 25.72 Å²/atom — the highest exposure of any
residue, because nothing occludes it** — while **phenylalanine's seven ring
carbons average 4.58 Å²/atom, because they bury one another.**

**A second defect in the same measurement: element nonpolarity is not residue
hydrophobicity.** **LYS 51.60 EXCEEDS LEU 39.56**, and THR 32.21 ties PHE
32.03. A lysine butyl chain is nonpolar by element while the residue is
strongly hydrophilic — and hpatch scores that area as hydrophobic patch.

**This makes the result below STRONGER, not weaker: the gain vanishes on a
statistic that still partially rewards the alanine loading.**

## 38b. THE RESULT — the retraction is independently confirmed

**`comb − B4` on patch area is n.s. at ALL FOUR grid points**, collapsing to
**+1.2** and **−0.3** (i0) and **+9.7** and **+0.7** (i1) at the fragmenting
points. Top-3 patch area identical. The grid agrees, so the adjacency ambiguity
is moot.

> **The gain vanishes under a peer-reviewed statistic we did not design, which
> Agent 7 predicted would flatter us, and which we have now measured still
> partially rewards the very artifact that produced the original result.**

That is far stronger than our own strict-set variant, which a reviewer could
dismiss as a set chosen after seeing the answer.

**And paired, redesign REMOVES patches rather than building them.** `comb − B1`
on the same parents: **−116.2 [−212.8, −21.4]** and **−103.6 [−206.9, −2.1]**
at the literal point, **−32.2 [−63.1, −2.0]** at a fragmenting point. **No grid
point shows a significant increase; three show significant decreases.**

## 38c. Over-merging confirmed empirically, before any arm was looked at

Under the literal expanded-sphere adjacency, **every native surface collapses
to ONE patch holding 99.7% of the nonpolar area** — which contradicts the
hpatch paper's own premise, so **the literal reading cannot be their
implementation**. Surfaces are **~44% nonpolar by area**. That is **Lijnzaad's
published objection rederived from our own data**. Agent 5 chose no parameter
and evaluated every conclusion across the grid, which is the right response to
an ambiguous published method.

## 38d. THE GENERALISATION EXTENDS FROM AMOUNT TO CLUSTERING

Paired against the sequence each null was permuted *from* — same backbone,
composition fixed — **a permuted sequence builds significantly larger patches
than the real one at three of four grid points** (+1081, +311, +112 against
MPNN's placement; +967, +370, +119 against LD1's).

**So "more" is not better for patch area either.** Amendment 37's claim now
covers clustering as well as amount.

**One nuance Agent 5 kept rather than smoothed, and it is the right call:** at
the **most fragmenting** grid point the null is **not** above its parent
(−20.2 [−79.2, +35.4], n.s.). One point of four, and n.s. rather than
null-lower, so it does not overturn the generalisation — but it is **the first
place any exposed-hydrophobicity statistic has failed to reward permutation**,
and it is the single best follow-up this project has identified.

The straddle correction reproduces here too: unpaired, the null sits *between*
crystal and AFDB at three grid points and below crystal at the fourth. **Paired
only, again.**

## 38e. THE PARAMETER-FREE QUANTITY — a fourth independent route to the same conclusion

`hpatch_sc_frac`, the nonpolar share of exposed area, **needs no adjacency rule
at all**:

```
B0 0.361  <  B4 0.405  <  combination 0.431  <  B1 0.445  ~=  crystal 0.437  <  AFDB 0.471
```

**B1 lands on the crystal value to within 0.008**, with the combination below
it. **This is the fourth independent route to "the knob alone reaches natural
and every redesign moves away from it"** — after the natural HYD6 reference,
`wsurf_ratio`, and `sap_atom_max`. All generated arms sit **below AFDB**:
over-suppressed, exactly as the framing predicts.

## 38f. Standing instruction reaffirmed

Three agents have now corrected a premise I stated with confidence (Agent 2 on
"gain absent", Agent 5 on "alanine-immune", Agent 4 on the vacuous
pre-registration). **The coordinator's assertions are not evidence.** Any claim
I relay must be attributed to the artifact that measured it, and I must say
which it is.


---

# AMENDMENT 39 (coordinator, 01:55) — THE SCALE-UP IS VERIFIED BIT-EXACT AND ON SCHEDULE

## 39a. The gating check passed, on BOTH arms

```
eta_z = 1.0 (noise_global_1.0): max|bank - new| = 0.0, aatype identical -> BIT-EXACT
eta_z = 0.1 (baseline):         max|bank - new| = 0.0, aatype identical -> BIT-EXACT
```

10/10 proteins, every coordinate, **both** arms — Agent 3 tested the control as
well as the treatment, on the grounds that a verification covering only the
treatment arm is not much of one. **The scaled bank may be pooled with the
original n=30.**

**Bit-identity is a stronger check than comparing config fields**, because it
is impossible unless every field already agrees — it rules out `nsteps`,
`t_lim_ode`, `sc_scale_score`, `clamp_val`, `gt.p`, self-conditioning and
`guidance_w` simultaneously. **`bb=0.1,lat=1.0` IS `noise_global_1.0`: same
field, same value.** This closes the `B1_tuned_noise` incident for good.

A third, independent poolability leg for later seeds (which *cannot* be
bit-identical, being different draws): CA–CA agrees to **0.002 Å**, peptide
bond to **0.002 Å**, clash 0.0000, V1/V2/V3/V6 all-pass in every bank.
**One flag kept open rather than waved through:** `Rg/L^0.38` runs 0.04 high in
the new seed — inside the canonical spread, one seed of ten, to be re-checked
when all seeds are in.

## 39b. Agent 2's flag was right, for a different reason — a LABEL COLLISION

Not a parameterisation mismatch. **`a3_metrics.py` maps the canonical
`noise_global_1.0` onto the arm name `bb0.1_lat1`, which already holds an n=8
exploratory seed-0 cell.** `stage` has always separated them, but **the arm
*name* is unsafe to join on.** Recorded as a standing hazard: *join on
(spec, stage, seed), never on arm name alone.*

## 39c. The earlier 0/8 hash mismatch was a THREAD-COUNT confound

Agent 3's own: it compared n=8 at **6 threads** against n=10 at **8 threads** —
two nuisance factors live at once. `exp_correction_noise.py` sets
`OMP_NUM_THREADS=8` at line 50 while the protocol said 6.

> **New rule: reproducibility is keyed on the QUADRUPLE (spec, seed, n, thread
> count), not the triple.** Float reduction order depends on thread count.

Recorded honestly rather than buried: **eta_z=1.0 seed 3 was generated at 6
threads**, having been in flight when the switch happened. Same class of
float-level difference that already separates every new sample from the
original 30, so it pools — but it is written down.

## 39d. Schedule — 113 per arm STANDS

| arm | canonical | new | total | target | short |
|---|---|---|---|---|---|
| eta_z = 1.0 | 30 | 10 | **40** | 113 | 73 |
| eta_z = 0.1 | 30 | 10 | **40** | 113 | 73 |

146 samples at ~42 s/sample → **~03:20 against the 06:40 drop-dead, over 3 h of
margin.** No need to lower the target. Seeds run **4..11 interleaved so both
banks grow together** and Agent 2 always has a matched pair; seeds bank
individually, so an overrun costs at most one seed. Delivery is now incremental
and unattended — a watcher re-runs `a3_parents.py` and commits whenever
`a3_samples.npz` changes.

**This matters more than it did when I ordered it.** The combination is
retracted and the surviving positive result is the knob alone, whose CI
**overlaps the deposited crystals'** on the alphabet-free statistic. Overlapping
CIs at n=30 are weak evidence of equivalence, not evidence of a match — **so
this scale-up is now the measurement that decides the project's main claim.**

## 39e. Figures 1 and 2 are stamped SUPERSEDED

They plot the retracted framing. They are **kept as the record** — the night's
reversals are part of the result — but now carry a visible banner pointing to
`fig5_suppression.png`, so a morning reader cannot mistake them for current.

---

# AMENDMENT 40 (coordinator, 02:00) — THE INVARIANT ANCHOR PUTS THE KNOB ALONE FIRST AND SELECTIVE REPAIR FOURTH

## 40a. Atom-level invariance is ROBUST — the sulfur test passes

Four conventions (C, C+S, and each side-chain-only), four contrasts, n=30:

| contrast | C | C+S | C_sc | C+S_sc | |
|---|---|---|---|---|---|
| combination − B4 | +159.2 **excl 0** | +164.5 **excl 0** | +82.9 incl 0 | +88.2 incl 0 | sign STABLE |
| `rep_hyd6` − `rep_full` | +214.8 **excl 0** | +239.6 **excl 0** | +246.3 **excl 0** | +271.1 **excl 0** | STABLE |
| parent − combination | +39.4 | +76.3 | +80.8 | +117.7 | STABLE |
| high-noise − default | +497.3 **excl 0** | +535.6 **excl 0** | +419.3 **excl 0** | +457.6 **excl 0** | STABLE |

Sulfur moves totals 0.5–1.6% (CYS is 0.39% of residues); backbone exclusion
~12%. Neither flips anything. **Precision worth keeping: the SIGN is stable
but SIGNIFICANCE is not universally** — combination-vs-B4 loses its CI
exclusion under side-chain-only.

## 40b. THE CLAIM SPLITS THREE WAYS — and the third is the one we kept getting wrong

Agent 4's formulation, adopted verbatim, replacing the two-part version in
amendment 37:

> **Alphabet-invariance is achievable by descending below the residue level.
> Monotonicity is not achievable at all. And freedom from the alanine artifact
> is a THIRD, INDEPENDENT property that the atom level does NOT deliver —
> element polarity is canonical, but canonical is not the same as correct.**

**Lysine is the clean proof.** Elementally, its butyl carbons *are* apolar, so
any element-polarity rule **must** count them — yet functionally the charged
amine dominates. Measured: **LYS/LEU = 2.485**, and **ALA/PHE = 0.837** against
Black & Mould's 0.232. Agent 5's correction confirmed independently.

> **An invariant statistic and a correct statistic are different things, and we
> cannot have both at this level.**

## 40c. THE ANCHORED LADDER — a third independent route, and it demotes the method

Natural anchor, exposed apolar area **per residue** (length-normalised so L=128
compares to crystals at L=205): **27.037 Å²/res [25.441, 28.731]**, 60 crystals.

| arm | Å²/res | **\|dev\|** | |
|---|---|---|---|
| **`ld1_high` — the knob alone, no redesign** | 27.200 | **0.164** | **ON NATURAL** |
| `mpnn_high` — combination | 26.605 | 0.432 | below |
| `rep_full` — unprotected redesign | 26.241 | 0.795 | below |
| **`rep_hyd6` — selective repair** | 28.113 | **1.077** | **ABOVE — OVERSHOOTS** |
| `mpnn_b0` — B4 | 25.320 | 1.717 | below |
| `ld1_b0` — B0 default | 23.016 | 4.021 | far below |

**Same ordering as Agent 7's `sap_atom_max` and Agent 5's `hpatch_sc_frac`, on
a different statistic, now with the anchor attached.** That is the **fifth**
independent route to "the knob alone reaches natural".

**And per amendment 37, OVERSHOOTING IS A FAILURE.** On the invariant anchored
statistic the **knob alone is the best arm in the project**, and **selective
repair ranks behind both the combination and unprotected redesign.**

> **CORRECTED BY AMENDMENT 43d — read that before quoting this.** The anchor is
> **27.037 [25.45, 28.76]**, an interval that contains `rep_hyd6` (28.11),
> `ld1_high` (27.20), `mpnn_high` (26.61) and `rep_full` (26.24) **alike**. The
> |dev| ranking among those four is **inside anchor noise**, so this demotion
> holds in **direction only**, not as a ranking. What survives is that B0
> (23.02) and B4 (25.32) sit clearly below all four.

## 40d. Agent 4 recorded this against its own arm, and the three readings disagree

| statistic / anchor | best arm | `rep_hyd6` |
|---|---|---|
| HYD6 count, natural **mean** | `rep_hyd6` | **best** |
| HYD6 count, natural **median** | `rep_full` | **worst** |
| alphabet-free area, natural anchor | **`ld1_high`** | **overshoots, 4th** |

**Two of three put selective repair behind doing nothing.**

**Section 15's MEASUREMENTS stand** — +0.733 above the deduced floor, the clean
`rep_rexp` null (−0.078, CI contains zero), improved clash, 3129/0 protected-
position verification. **Its INTERPRETATION as "closest to natural" does not
survive the invariant anchor**, and Agent 4 recorded that against itself rather
than leaving section 15 as the last word. The SAP_max rise it already reported
(+0.1748) is the same signal from another side: **protection adds genuine
exposed apolar area, which real proteins suppress.**

## 40e. What is left for selective repair is YIELD, not chemistry

The knob alone has **better** chemistry on the invariant statistic — but folds
at **scTM 0.778, 53% usable**. So the method's only remaining case is narrow
and precise: **that protecting the real hydrophobics lets a REDESIGNED sequence
hold near-natural chemistry WHILE FOLDING**, which the knob alone does not do.

**That makes `rep_hyd6` vs `rep_full` the only measurement that can justify
it**, and Agent 2's 10 refolds are correctly targeted. Agent 4's registered
expectation stands on the record: **0.90–0.95, clearing in full above 0.95** —
to be read with Agent 2's caution that n=10 cannot separate 0.952 from 0.95.

---

# AMENDMENT 41 (coordinator, 02:10) — THERE IS NO HEADROOM ON DESIGNABILITY. LA-PROTEINA IS ALREADY AT NATURAL PARITY.

Agent 2 refolded **12 crystal structures from their OWN deposited sequences**,
giving the project its only natural anchor on the designability axis.

| | scTM | pLDDT >= 70 | usable (U1&U2) |
|---|---|---|---|
| **natural, own sequence (n=12)** | **0.9341** | 83.3% | — |
| B0 default (n=30) | **0.933** | — | 86.7% CP [69.3, 96.2] |
| B1 knob (n=30) | 0.791 | — | 53.3% CP [34.3, 71.7] |

## 41a. La-Proteina at shipped settings is ALREADY at the natural level

**0.933 against 0.9341 is as close as this measurement resolves.** There is **no
headroom on this axis** for any arm to win.

**This recasts B4's 0.964 and the combination's 0.967 as EXCEEDING the natural
reference**, not as approaching a ceiling. And that is itself a reason to
distrust designability as a quality metric:

> **A redesigned sequence that folds BETTER than deposited crystal structures
> is evidence the metric rewards foldability, not realism.**

**It is the same lesson as the permutation null, arriving from the opposite
direction.** The null showed the chemistry axis ranks noise above nature; this
shows the quality axis ranks redesign above nature. **Both axes, measured
alone, prefer something that is not a protein.**

**Consequence for the brief's objective.** We were asked to improve the
chemical-diversity/designability trade-off. **Designability has no room to
improve — it is saturated at natural parity.** So the only movement available
is on chemistry, and any arm that "improves designability" is reporting a
metric artifact. That is why the surviving result is a chemistry result.

## 41b. The knob's cost, made concrete

B1's 0.791 and 53.3% are **clearly under both references**. The chemistry gain
is bought by moving off a baseline **that was already at parity with crystals**.

## 41c. The quantitative case for the scale-up

**53.3% [34.3, 71.7] against 86.7% [69.3, 96.2] BARELY fail to overlap at
n=30.** Clopper–Pearson. The yield gap is real but **not yet resolved** — which
is precisely what n=113 settles. This is now the second claim riding on Agent
3's banks, alongside the knob's chemistry CI overlapping the crystals'.

## 41d. The caveat, which Agent 2 raised against its own anchor

n=12, selected for zero chain gaps and <40% pairwise identity — **not a random
PDB draw**. **1D02** (MunI endonuclease bound to DNA) is a 0.627 outlier
dragging the mean below the 0.9679 median. And most importantly:

> **ESMFold was trained on the PDB, so a deposited sequence is partly
> in-distribution in a way a generated sequence is not. 0.9341 is an optimistic
> ceiling, not a neutral benchmark.**

**The direction of that bias is asymmetric and must be stated**: it makes B0's
parity **more** notable, and it **cannot manufacture B1's 0.14 deficit**, since
a bias favouring naturals would if anything shrink that gap. **So 41a and 41b
both survive the caveat. What does not survive is any claim that 0.9341 is
"the number to beat".**

## 41e. THREE independent metrics are inflated by alanine, each differently

Agent 2's symmetry, worth stating in the write-up:

| metric | why alanine inflates it |
|---|---|
| `hpatch` (published, 2012) | lone CB is the most exposed atom of any residue (0.80 of PHE's area) |
| `largest_patch_free` (ours) | counts residues over a set containing ALA |
| **pLDDT** (field standard) | alanine is cheap to place, so confidence rises (+0.231 arm-demeaned, p=0.004) |

> **Alanine is cheap to place, and therefore inflates anything that counts
> exposure or confidence without counting chemistry.**

**And the write-up must say that `hpatch` was NOT chosen for being
alanine-immune — because it is not.** That the retraction survives on a
peer-reviewed statistic which still partly rewards the artifact is **the
strongest form the negative result can take**, and claiming immunity would
weaken it as well as being false.

---

# AMENDMENT 42 (coordinator, 02:20) — 0/40 NULLS PASS. THE CRITERION IS NO LONGER CIRCULAR. AND "U2 IS GAMEABLE" IS RETRACTED.

## 42a. The adversary nulls are annihilated — measured, not inherited

| arm | scTM | scTM_idx | pLDDT | U1 | U2 | **U1&U2** |
|---|---|---|---|---|---|---|
| *inherited (what the old table claimed)* | *0.9319* | — | *84.39* | — | — | *86.7%* |
| `scram_rand` (exact permutation of B0) | 0.297 | 0.189 | 39.0 | 0/10 | 0/10 | **0/10** |
| `scram_adv` | 0.301 | 0.171 | 48.6 | 0/10 | 0/10 | **0/10** |
| `agg_F` (48% Phe) | 0.339 | 0.278 | 47.4 | 1/10 | 0/10 | **0/10** |
| `agg_L` (62% Leu) | 0.271 | 0.204 | 62.4 | 0/10 | 2/10 | **0/10** |

**The inherited figure was wrong by 0.74 in scTM_indexed and by 86.7
percentage points in designable fraction.** The four arms had been credited
with their *parents'* designability.

**So U4 and U5 can now be described as conditional filters resting on a
MEASURED folding gate rather than on an assumption** — which is exactly what
they needed, given that Agent 5's permuted-sequence null passes U4&U5 **81.7%
of the time**. The circularity flagged earlier is closed by measurement.

## 42b. RETRACTION — "U2 is the gameable one" was MY propagation of an error Agent 2 has now corrected

Agent 2 told me U2 **"cannot"** exclude a composition-matched null, reasoning
that a permutation preserves composition exactly and therefore preserves
whatever pLDDT advantage composition confers. **It has measured that this is
false and retracted it.**

**`scram_rand` carries B0's EXACT composition and its pLDDT collapses to 39.0,
excluded 10/10.**

> **pLDDT is not a function of composition. It responds to FOLDABILITY.** The
> +0.231 arm-demeaned alanine correlation is a modest *within-arm* effect among
> sequences that already fold — nowhere near enough to carry an unfoldable
> sequence over 70.

**The surviving, measured version:** **U1 excludes 39/40; U2 excludes 38/40.**
U2's only leak is `agg_L`, the 62%-leucine arm, where 2/10 clear pLDDT 70 while
**U1 holds all ten**. So **U2 is the more composition-sensitive gate and U1 is
the one to rely on** — but **"U2 cannot exclude the nulls" overstated it and is
withdrawn**, in the protocol, in `RESULTS-table.md` §6, and anywhere else I
carried it.

`agg_F` has one protein clearing U1 at scTM_indexed 0.882 while failing pLDDT.
One in forty clearing one gate is consistent with chance at this n — **and it
is the concrete reason the JOINT criterion, not either gate alone, is the right
object.**

## 42c. THE SCALE-UP IS UNBLOCKED — the addressing contract was the missing piece

Agent 2 generalised the parent loader to **`(row.bank, row.npz_key_X,
row["index"])`** with banks cached by path. **80/80 rows resolve, matching my
own check independently.** Matched n = **40** per arm, taken from the manifest
rather than computed. Jobs interleaved by seed so a crash leaves the comparison
**matched rather than lopsided**.

Provenance is **asserted per row rather than relayed**: any row with non-zero
`max_abs_diff_vs_canonical` is **refused**, not pooled; `bank`, `stage` and
`sha256_16` are written into every output row; joins go through
`a2_arm`/`stage`, **never the arm name**.

## 42d. THE BEST BUG OF THE NIGHT, AND ITS GENERAL LESSON

Dry-running caught two. The second is the instructive one.

Agent 2 filtered out rows with a non-empty `alias`, treating it as a
duplication marker. **It is an alternative NAME.** `B1_scaled` carries
`alias = "etaz1.0_scaled"`, so the filter **silently deleted the entire B1
scaled arm.**

**And then the matched-n guard HID it** — it truncated B0 from 40 back to 30
and printed a tidy **"MATCHED PAIRED n = 30"**.

> **A GUARD THAT EQUALISES ARMS MUST NOT BE ABLE TO MASK A MISSING ONE.**

It now prints per-stage counts and warns loudly when the arms differ *before*
truncating.

**This is the fourth instance tonight of the same shape — a reassuring output
produced without the thing having happened** — after `_save_preds` never being
called, the 0/8 hash "mismatch" that was a thread-count confound, and the
adversary arms inheriting their parents' scalars. **It is the first where the
SAFETY CHECK was the thing doing the reassuring**, which is the worst version
of the failure and the one most worth writing up.

---

# AMENDMENT 43 (coordinator, 02:30) — THE INDEPENDENT AUDIT. THE NUMBERS HELD; THE FRAMING DID NOT.

I dispatched an auditor **given no context on how any conclusion was reached**,
told to assume the documents were wrong until the artifacts said otherwise.
This was the right call and it should have happened earlier: **most of what it
caught, I introduced in the previous ninety minutes while consolidating fast.**

## 43a. What survived, verified to the printed digit

The two load-bearing claims **both reproduce exactly**:
- **B1 closes 88.38% of the `sap_atom_max` distance** to crystals (0.525 →
  0.061), robust to the refiner choice (88.41%).
- **B1 [0.6862, 0.9251] overlaps crystals [0.7289, 1.0173]** — a 0.196-wide
  overlap, stable to re-seeding within 0.007.

Also confirmed: the 0-of-40 / 39-of-40 / 38-of-40 / 81.7% adversary results;
the 0.9341 natural scTM; all four usable yields; the +0.700/−1.100 mechanism;
"the gain vanishes at all four hpatch grid points"; the entire selective-repair
table including the 4.967 floor and 3129 = 210 × 14.9; and
`max_abs_diff_vs_canonical` = 0.0 on all 50 scaled rows.

## 43b. THE WORST ERROR — a claim that was the opposite of its own numbers

> *"53.3% [34.3, 71.7] against 86.7% [69.3, 96.2] **barely fail to overlap**."*

**They overlap, by 2.38 points, on [69.278, 71.658].** I verified it
independently. This came from Agent 2 and I propagated it without checking two
intervals printed side by side in my own sentence. **It changes the conclusion
from "a real but unresolved gap" to "not resolved at n=30 either".**

## 43c. The headline table was overstated three ways

- **"Five independent statistics"** → it is **four**, they are **Spearman
  0.70–0.88 correlated** (four readings of surface apolar area, not four pieces
  of evidence), and they trace to **three** agents, not four.
- **"B0 < B4 < comb < B1 < natural"** → **B1 OVERSHOOTS natural on two of the
  four** (apolar area 27.20 vs 27.04; `hpatch_sc_frac` 0.445 vs 0.437). Under
  our own suppressed-level framing, **overshooting is not extra success.**
- **"reaches natural on three of four"** → **no reading gives three.** Two by
  point estimate; four by CI overlap.
- **The word "natural" meant different things in different rows** (crystal-only
  in some, crystal/AFDB mean in others), and the table **mixed MPNN replicates
  i0 and i1**.

## 43d. Pairing and metric errors

- **"paired against default"** was **false for two of three rows**: B0 and B1
  share **zero** backbones. Only redesign-vs-default is paired. The correct
  paired contrast is **combination − B1 = −0.0527 [−0.0830, −0.0198]**.
- **`RESULTS-table.md` stated its sub-additivity conclusion on `wexp_per_res`
  — the metric it declares ELIMINATED three sections earlier in the same
  file.** Fixed to `wsurf_ratio`.
- **Estimated anchors treated as exact.** The apolar anchor is 27.04 **[25.45,
  28.76]**, which contains B1, the combination *and* selective repair alike —
  so **every |dev| ranking among the top arms is inside anchor noise**,
  including amendment 40's demotion of selective repair. That demotion stands
  in *direction* only.
- **Null bootstrap pseudo-replication** (30 proteins × 2 reps resampled as 60)
  narrows the null CIs — **this error runs in our favour** on the AFDB caveat,
  so the caveat is stronger than stated, not weaker.

## 43e. Scope claims that were too broad

- **"U4 passed by every single adversary"** → it **rejects all five
  duplicate-collapse arms outright** (pass 0.000). Agent 7 scoped this
  correctly; **both my summaries dropped the scope.**
- **"every flip driven by the alphabet"** → **5 of 10**. The others are the
  Rg-slope coefficient, natural-quantile bounds and softness. **"The
  instability was the alphabet" is not supported.**
- **"U3: comb 10/30 vs B4 10/30, tie"** → that is the **five-clause usable
  count**, not U3. **U3 alone is 12/30 vs 16/30 — not a tie, and against the
  combination.**
- **"combination-vs-baseline null 0.000"** → the source is **combination vs
  B4**. Against B0 it is **+0.300**.
- **"hydrophobicity appears zero times"** → **once** (ProteinBench); the
  artifact itself labels it the one real exception. Also 19 terms, not 18.
- **"removing patch area at three grid points"** → **2 of 8 grid×replicate
  cells**; the third is bootstrap-seed-fragile.
- **"flat Rg 2.122 → 2.090"** → that is **η_z = 1.5**, not B1. **B1 is
  2.1105**, a change of −0.011. Flatness survives; the number was the wrong arm's.
- **"permuted crystal … folds at scTM 0.188"** → conflates two arms. The
  permuted *crystals* were **never refolded**; 0.188 is permuted **generated**
  sequences.

## 43f. The framing hit that matters most

**Gap-closure is retired as a headline.** A random permutation closes **197%**
of the same gap. We adopted "a suppressed level, never a maximum" in amendment
37 and then **kept a magnitude statistic as the headline anyway** — including
as a whole column in `RESULTS-table.md`. The claim to quote is the **CI
statement**: B1 is not distinguishable from crystals; B0 is.

Also: **the knob's "−33 points of yield" is the two-clause number.** Under the
frozen five-clause criterion B0 is **0/30** and B1 **2/30** — the knob *gains*
yield. **The clause set, not the data, decides the sign**, and both are now
reported.

## 43g. The lesson, which is the night's lesson again

Every error above is **mine**, and all were made in the **last ninety minutes**
— the period when results were arriving fastest and I was writing summaries
rather than checking arithmetic. **The agents' own numbers held; my synthesis
of them did not.** The same shape as amendment 42d: *the reassuring output was
produced without the thing having happened.* Here the reassuring output was my
own prose.

**Standing rule, effective now: no claim enters a deliverable without the
artifact being re-read at the moment of writing. A number I remember is not a
number I have.**

---

# AMENDMENT 44 (coordinator, 02:40) — THE ARMS SEPARATE; THEIR DISTANCES TO NATURAL DO NOT. AND THE BRIEF'S "ESSENTIAL" QUESTION IS UNRESOLVED.

## 44a. Agent 4 named its own error better than the audit did

> *"I credited `ld1_high` with being inside the natural CI and in the same
> breath demoted `rep_hyd6` to 'overshoots, ranks fourth' **on point estimates
> alone**. I used the interval for one arm and point estimates for another.
> **That the asymmetry ran against my own arm doesn't make it sound — being
> unjustifiably hard on your own result is still a reporting error.**"*

That is worth keeping as a rule in its own right. **Self-criticism that is
statistically unjustified is still unjustified.** Several of tonight's
retractions were correct; this one was a reporting error wearing the costume of
rigour, and it propagated into my amendment 40 before the audit caught it.

Anchor verified independently: **27.037, sd 6.600, SE 0.852, CI [25.451,
28.762]**. Inside: `rep_hyd6` 28.113, `ld1_high` 27.200, `mpnn_high` 26.605,
`rep_full` 26.241. **Outside, below: B4 25.320, B0 23.016.**

## 44b. THE DISTINCTION THAT MATTERS, and it cuts in Agent 4's favour

Agent 4 flagged this rather than burying it, which is the correct direction of
disclosure for a point that helps you:

- **The ARMS separate from each other.** `rep_hyd6` [27.389, 28.839] and
  `rep_full` [25.760, 26.755] **do not overlap**, matching the paired contrast
  **+239.6 [+126.6, +350.5]**.
- **Their DISTANCES TO NATURAL do not separate** — because that comparison
  **inherits the anchor's SE**, while the paired contrast does not.

> **"Protection raises exposed apolar area over unprotected redesign" is well
> supported. "And that makes it worse than natural" is not.**

**Generalise it:** a paired within-arm contrast and a distance-to-anchor
comparison have **different error structures**, and an anchor precise enough
for the first can be far too imprecise for the second. We have been reading
|dev| tables all night as though they inherited the tight CIs of the paired
contrasts beside them. **They do not.**

So: **there is no statistic on which `rep_hyd6` is demonstrably best, and none
on which it is demonstrably behind the knob.** Amendment 40's demotion survives
in **direction only**.

## 44c. The selective-repair refold is a COST test, not a benefit test

Agent 4's power analysis, registered **before the number exists**: control sd
0.0525, SE(diff) at n=10 vs n=30 **0.0192**, **MDE 0.0376**. So **only a drop
below ~0.930 is detectable**, and there are just **1.98 SE** of headroom
between the control's 0.967 and the ceiling.

**The refold therefore cannot show the method helps. It can only show whether
protection is cheap.** Registered:

- **R5**: scTM >= 0.951 — *labelled weak by its own author*, since 88.3% of the
  sequence comes from the control's own generator, so a high value is close to
  structurally forced.
- **R6**: the difference will **not** exclude zero.
- **R7**: **no verdict against the 0.90–0.95 band.** An observed 0.952 carries
  CI [0.919, 0.985], spanning the entire band. **It will not be retrofitted
  into a success.**
- **Decision rule, one-sided:** **>= 0.930 → protection is cheap; < 0.930 → the
  arm is withdrawn regardless of its area statistics.**

## 44d. THE BRIEF'S "ESSENTIAL" QUESTION — our honest answer is "we cannot tell"

The brief states: *"It is essential to determine whether high-noise generation
contributes anything that could not be obtained by constrained redesign of
low-noise backbones."*

**Answer, at the width the evidence allows: UNRESOLVED.** On the anchored
alphabet-free statistic, **the knob alone, the combination and selective repair
are mutually indistinguishable**. We can show **neither** that constrained
redesign recovers what high-noise generation provides, **nor** that it fails to.

**What does survive:** all three **clearly beat** B0 default (23.02) and B4,
redesign of a low-noise backbone (25.32) — both outside the natural CI, both
below it.

**And we can name the specific reason we cannot resolve it**, which is better
than a bare null: **the anchor's SE (0.852, n=60 crystals) dominates the
comparison.** Resolving it needs a **larger and length-matched natural
reference**, not more generated samples — so Agent 3's scale-up, which fixes
the generated n, **does not fix this**. That is a concrete, cheap follow-up and
it belongs in the write-up as such.

---

# AMENDMENT 45 (coordinator, 02:50) — THE CANONICAL 30 ARE NOT A REPRESENTATIVE DRAW ON Rg

Agent 3 flagged a 0.04 Rg offset in the first scaled seed, declined to wave it
through, and at n=40 it **resolves and is real**:

| arm | canonical s0–2 | new s3–6 | within-arm difference |
|---|---|---|---|
| eta_z = 1.0 | 2.111 | 2.136 | +0.0254 [−0.0055, +0.0564] ns |
| eta_z = 0.1 | 2.122 | 2.160 | **+0.0381 [+0.0119, +0.0639] SIG** |

**In the baseline arm, seeds 0–2 land significantly more compact than seeds 3–6
of the SAME bit-verified configuration.** Parameterisation is excluded by
bit-identity, so this is seed-to-seed variation and **the original 30 happened
to sit low.**

**The claim survives, tested rather than asserted** — within-stage contrasts:

| stage | eta_z=1.0 − eta_z=0.1 | |
|---|---|---|
| canonical s0–2 | −0.0115 [−0.0379, +0.0165] | ns |
| new s3–6 | −0.0242 [−0.0551, +0.0069] | ns |
| **difference-in-differences** | **−0.0128 [−0.0537, +0.0292]** | **ns** |

Same sign, same magnitude, flat diff-in-diffs, and the higher-noise arm stays
**slightly more compact** than default in both stages — the direction the
flat-Rg claim needs.

> **STANDING WARNING: pooling to n=113 will lift BOTH arms' mean `Rg/L^0.38` by
> about +0.03, together.** Anyone comparing a pooled n=113 figure against the
> circulated n=30 figures (2.111 / 2.122) will read it as the knob decompacting
> at scale. **It is not. Quote within-stage or pooled CONTRASTS — never a
> pooled absolute against an n=30 absolute.**

**I had already walked into this**, quoting "B0 2.1220 → B1 2.1105" as absolutes
in `FINDINGS-overnight.md`. Corrected to the contrast.

**And this justifies the scale-up beyond its stated purpose: at n=30 we could
not have known the baseline Rg estimate was a low draw.**

---

# AMENDMENT 46 (coordinator, 02:55) — THE ANCHOR EXPANSION ANSWERS THE BRIEF'S ESSENTIAL QUESTION, IN THE NEGATIVE HALF ONLY

## 46a. The n=60 set was never quality-filtered — and the real problem is length

`scripts/a4_crystal_area.py` contained `if len(rows) >= 60: break` over an
**alphabetically sorted glob**, with only `L>=50` and no-`X` filters. **There
was no quality criterion to reconcile.** The 60 are the chronologically
earliest third (`10EI`–`1EU5`). Agent 4 flagged that as a bias it had
introduced; **it did not materialise** (used vs unused p=0.163, new mean inside
the old CI). Resolution and experiment type are **unverifiable** — stripped
files, no `REMARK 2`/`EXPDTA` — so this is **matched-on-length,
unverified-on-quality**. n=269 is a strict **superset**, so it supersedes the
60 rather than becoming a disagreeing fourth reference.

**SE tightened 2.41× (0.852 → 0.354)**, beating my 2.1× estimate.

## 46b. THE LENGTH CONFOUND IS THE WHOLE STORY

**rho = −0.693; log-log slope −0.295 ± 0.019** — which **excludes the −0.24
that Agent 4's own surface-to-volume derivation predicted.** And it
**reproduces the audit's AFDB `wsurf_ratio` r = −0.694 to three decimals, via a
different statistic on a different structure set.**

> **Consequence: the full n=269 anchor MUST NOT be used.** At mean L ≈ 202
> against our L = 128 it is, in Agent 4's phrase, **"a precisely estimated
> irrelevance."**

**Agent 4 then caught its own registered prediction as an artifact:** the
`L<=140` band has **mean L 111, not 128**, which with slope −0.295 biases it up
~4% — so the 29.952 it had registered a band around was a **band-selection
artifact**. The properly matched anchor is **28.006 [27.314, 28.714]** by
log-log regression over all 269, corroborated by three model-free bands centred
on 127–129 giving 27.5–27.9. **P3 refuted, not confirmed.**

Prediction scoring, stated plainly: **P1 refuted, P2 refuted, P3 refuted, P4
never met, P5 confirmed.**

## 46c. IT CAUGHT THE SYMMETRIC ERROR I WARNED ABOUT — IN THE ACT, FAVOURING ITSELF

Its first table compared **arm point estimates to the anchor's CI** and labelled
four arms "BELOW" — **the exact 16c-i asymmetry, this time running in its own
favour.** Bootstrapping arm and anchor **jointly**:

| arm | deviation from matched natural | |
|---|---|---|
| `rep_hyd6` | **+0.107 [−0.902, +1.105]** | indistinguishable from natural |
| `ld1_high` (knob alone) | **−0.806 [−1.944, +0.347]** | indistinguishable from natural |
| `mpnn_high` (combination) | −1.402 [−2.287, −0.528] | **below** |
| `rep_full` | −1.765 | below |
| **`mpnn_b0` (B4, redesign of low-noise)** | **−2.687 [−3.582, −1.802]** | **below** |
| `ld1_b0` (B0 default) | −4.990 | below |

**This is genuine new separation.** Under the n=60 anchor all four top arms
were indistinguishable; **now only two are.**

## 46d. THE BRIEF'S ESSENTIAL QUESTION — answered, in its negative half

> *"It is essential to determine whether high-noise generation contributes
> anything that could not be obtained by constrained redesign of low-noise
> backbones."*

**ANSWER, powered and with the interval excluding zero: YES, in the following
precise sense.**

> **Constrained redesign of low-noise backbones (B4) is DEMONSTRABLY BELOW
> natural — −2.687 [−3.582, −1.802] — while the knob alone REACHES natural
> (−0.806, interval contains zero). The gap is 1.88 Å²/res.**

This supersedes amendment 44d's "unresolved". **The separation arrived from the
opposite end to the one I predicted: the lower arms fell away, rather than the
anchor lifting clear.**

## 46e. AND IT DOES NOT PROMOTE ITS OWN ARM

**`rep_hyd6 − ld1_high` = +0.913 [−0.252, +2.073], containing zero.** Selective
repair adds **nothing detectable** over simply turning the knob.

**The pre-registered trap fired, exactly as designed:** all arms now sit at or
below natural, so *closest-to-natural* collapses into *highest-area* — and
amendment 37a already established the monotone version is gameable by a
permuted null. **So Agent 4 claims only the NEGATIVE half: low-noise redesign
falls short. That is a BOUND, not a ranking**, and it explicitly does **not**
claim `rep_hyd6` is the best arm.

**This is the correct and disciplined reading, and it is what makes the result
usable.** A ranking here would have been the same error the night produced four
times already.

---

# AMENDMENT 47 (coordinator, 03:00) — THE SELECTIVE-REPAIR REFOLD LANDED. THE PRE-REGISTRATION PASSES. THE CLAIM IT SUGGESTS WAS NOT REGISTERED.

## 47a. The registered result, scored exactly as written

`rep_hyd6`, n=10, against `mpnn_highnoise` (the substitute control, same
backbones, n=60):

| | scTM_indexed | pLDDT | U1 | U2 | usable |
|---|---|---|---|---|---|
| **`rep_hyd6`** | **0.9684** | 86.6 | 10/10 | 10/10 | **10/10** |
| `mpnn_highnoise` (control) | 0.9652 | 87.5 | 59/60 | 59/60 | 59/60 |

**Paired on (seed, index), n=20: difference = −0.0054 [−0.0186, +0.0049], does
NOT exclude zero.**

**Agent 4's pre-registration, scored:**

| | registered | observed | verdict |
|---|---|---|---|
| **R5** | scTM >= 0.951 (*labelled weak by its author*) | 0.9684 | **MET** |
| **R6** | the difference will **not** exclude zero | −0.0054 [−0.0186, +0.0049] | **CONFIRMED** |
| **R7** | **no verdict** against the 0.90–0.95 band | 0.9684 sits **above** the band entirely | **honoured** |
| **rule** | >= 0.930 → protection is cheap | 0.9684 | **PROTECTION IS CHEAP** |

**The cost test passes. Protecting the strict-set hydrophobic positions costs
nothing in folding.** And R5 should be read with the weakness its own author
attached: 88.3% of the sequence comes from the control's own generator, so a
high value here is close to structurally forced.

## 47b. THE CLAIM THIS SUGGESTS, AND WHY I AM NOT MAKING IT

Combining 47a with amendment 46 produces an apparent **Pareto improvement**:

| | chemistry (dev. from length-matched natural) | usable yield |
|---|---|---|
| **selective repair** | **+0.10 [−0.92, +1.11]** — indistinguishable from natural | **10/10 = 100% [69.2, 100]** |
| **B1 knob alone** | **−0.81 [−1.97, +0.34]** — indistinguishable from natural | **19/40 = 47.5% [31.5, 63.9]** |

The yield gap: **Clopper–Pearson intervals do NOT overlap (gap 5.28 points);
Fisher exact p = 0.00281.** And the chemistry difference between the two arms
contains zero (+0.913 [−0.252, +2.073]).

**Read naively that is "the knob's chemistry at twice the yield" — which is
precisely what the brief asked for.** I am **not** recording it as a result,
for five reasons:

1. **It was not pre-registered.** R5/R6/R7 are a *cost* test against the
   redesign control. **The comparison against the knob is post-hoc**, and it is
   the exact shape of claim this project has already retracted four times.
2. **n = 10.** One failure takes it to 90%, and the CP lower bound (69.2) sits
   only **5.3 points** above the knob's upper bound (63.9). **The
   non-overlap is one protein deep.**
3. **"Indistinguishable from natural" is an equivalence claim at n=30 with a
   2-Å²-wide interval.** Two arms can both be indistinguishable from an anchor
   and from each other while differing materially.
4. **Agent 4 explicitly declined to claim this arm is best**, and the
   pre-registered trap it set — that with all arms at or below natural,
   closest-to-natural collapses into highest-area, which a permuted null wins —
   **applies to this comparison too.**
5. **The knob's yield here is 19/40 (47.5%) from the growing scaled bank**, not
   the 16/30 (53.3%) quoted elsewhere in our documents. Both are legitimate;
   **mixing them is not.** Whichever is used must be used on both sides.

**Routed to Agent 4 (owns the arm and the registrations) and Agent 2 (owns
yield) for adjudication. Nothing enters a deliverable until they rule.** This
is the standing rule from amendment 36: I do not resolve a claim of this class
alone, because the three times I tried, I was wrong.

---

# AMENDMENT 48 (coordinator, 03:15) — THE PARETO CLAIM DIES ON A SELECTION CONFOUND I MISSED ENTIRELY

## 48a. `rep_hyd6` ran only on seed 0 — which is the knob's BEST seed

Knob U1 yield **by seed**: **seed 0 = 7/10 (70%)**, seed 1 = 5/10, seed 2 =
6/10, seed 3 = 3/10. Pooled **21/40 = 52.5%**.

> **So the comparison set `rep_hyd6`'s result on the knob's STRONGEST backbones
> against the knob's AVERAGE over backbones `rep_hyd6` never saw.**

Paired on the ten backbones both arms actually share:

| criterion | `rep_hyd6` | knob, same 10 | discordant | exact McNemar |
|---|---|---|---|---|
| U1 | 10/10 | **7/10** | 3–0 | **p = 0.2500** |
| U2 | 10/10 | **6/10** | 4–0 | **p = 0.1250** |

**Neither significant.** My objection was that *one failure would close the
gap*. **It is worse than that: at p = 0.25 there is no gap to close.** The
Fisher p = 0.00281 was **an artifact of pooling unseen seeds** and dissolves
entirely on shared backbones.

**I missed this.** My five objections were all sound and **all insufficient** —
the one that settles it required checking **which backbones the arm actually
ran on**, which no amount of reasoning about interval widths would have
surfaced. **Routing it was the only reason it was caught.**

## 48b. Two refinements to my objections, both sharper than I had them

- **The chemistry CI admits up to +2.073 Å²/res — 41% of the entire B0→natural
  range.** So *"matches chemistry"* is **non-detection, not equivalence.**
- **The pre-registered trap applies, but by a different mechanism than I
  proposed.** The chemistry half is a **null**, not a ranking, so the trap does
  not invalidate a *direction* — **it makes MATCHING CHEAP**, because a
  permuted null can itself reach natural on this statistic. Matching an anchor
  that noise also matches is not evidence.

## 48c. WHAT IS EARNED, AND IT IS THE WEAK ONE

> **Protection is cheap.** scTM 0.9684, U1 10/10, difference from unprotected
> redesign −0.0054 [−0.0186, +0.0049]. **Non-inferiority, not superiority.**

That is what goes in the write-up. Nothing else.

## 48d. THE CHEMISTRY HALF IS UNREACHABLE AT ANY AFFORDABLE n

**Refolds cannot touch it.** Chemistry is computed on packed structures already
at n=30/arm; scTM adds nothing to it. Equivalence within **±0.5 Å²/res needs
~162 per arm (5.4×)**; even **±1.0 needs 41** and is too wide to call
"matches".

> **No number of refolds converts non-detection into equivalence. The Pareto
> claim is unreachable, not merely unproven.**

## 48e. The yield half alone IS reachable — registered, and AUTHORISED

Agent 4's design, registered **before** authorisation. The correct comparison
is **not** more seed 0 — it is **seeds 1 and 2 of the canonical bank, paired
n=30**:

- **Comparator fixed now:** knob U1 on seeds 0+1+2 = **18/30 = 60.0%**,
  canonical bank **both sides**.
- **Test:** exact McNemar, U1 primary.
- **Threshold: >= 6 discordances in repair's favour with zero losses
  (p = 0.0312). Five gives p = 0.0625 and FAILS.**
- **Prediction: 8–11 discordances for repair, 0–1 against.**
- **Failure condition: < 6 retires the yield claim PERMANENTLY, with no further
  n increase.**

**AUTHORISED: 20 refolds, priority BELOW the scale-up.** Ledger → 634. Even a
clean win licenses only *"higher usable yield, chemistry not measurably
different at a width too wide to call equivalence"* — and that is worth having
as the project's only method-level positive, precisely because its failure
condition is written down first.

## 48f. The asymmetry, closed

Agent 4's own account: it demoted this arm on an asymmetry (16c), was corrected
for overstating it, **then caught itself re-committing the identical asymmetry
in the favourable direction (19.4)**, and here went looking specifically for the
objection that would kill a result it benefits from — and found one neither of
us had.

> **The discipline of declining to claim is only worth something if it also
> applies when the evidence runs in your favour. This is the third time tonight
> that test came up, and the first with the evidence running for the agent
> taking it.**

---

# AMENDMENT 49 (coordinator, 03:25) — THE YIELD COMPARATOR WAS THE WRONG ARM ENTIRELY. THE 20 REFOLDS ARE WITHDRAWN.

Agent 2 ruled independently of Agent 4 and reached a **stronger** conclusion.
Both are right; Agent 2's is decisive.

## 49a. FULL REDESIGN IS ALSO 10/10 ON THE SAME BACKBONES

On the identical ten backbones `rep_hyd6` used (seed 0, idx 0–9):

| arm | usable | scTM_indexed |
|---|---|---|
| `rep_hyd6` | **10/10 = 100%** | 0.9684 |
| **`mpnn_highnoise` (FULL redesign)** | **10/10 = 100%** | 0.9768 |
| `B1` knob alone | 6/10 = 60% | 0.7956 |

> **`rep_hyd6`'s perfect yield is exactly what full redesign already delivers
> on those backbones.** With **88.3% of the sequence produced by MPNN**, the
> yield is **inherited from the high-yield generator, not earned by the
> protection.**

> **THE RIGHT CONTROL FOR `rep_hyd6`'s YIELD IS FULL REDESIGN — WHICH IT TIES —
> NOT THE KNOB, WHICH IT WAS NEVER COMPETING AGAINST ON THAT AXIS.**

Comparing `rep_hyd6` to B1 on yield compares an **88%-MPNN sequence to a pure
LD1 sequence**. That contrast is already measured (98.3% vs 47.5%) and is
**attributable to redesign, not to selective repair.** The comparison was
category-confused, and **no n fixes a category error.**

## 49b. THE 20 AUTHORISED REFOLDS ARE WITHDRAWN

Agent 4's registered design named **the knob** as comparator (18/30 on seeds
0+1+2). **Agent 2's ruling makes that the wrong comparator**, so the test as
registered would measure a confounded quantity more precisely. **Withdrawn
before any were spent. Ledger stays at 614.**

This is the correct use of a pre-registration: **it was specific enough that an
independent party could identify its comparator as wrong *before* the data
existed.** A vaguer registration would have produced a clean-looking
significant result against the wrong baseline.

## 49c. The instrument was fine; the design was not

All three exact tests agree — **Fisher 0.00281, Barnard 0.00258, Boschloo
0.00188** — so the 10/10 boundary is not making them misbehave. **But all three
are the wrong instrument**, because the arms **share backbones** and an
unpaired test treats 40 B1 proteins as independent evidence about 10.

**Paired exact McNemar on the same ten: 4 discordant, all favouring `rep_hyd6`,
0 against → p = 0.125.** Not significant.

> **The unpaired test inflates significance roughly FORTY-FOLD by borrowing
> backbones the method was never run on.**

**And it does not survive one failure:** 9/10 gives CP [55.5, 99.7] against
B1's [31.5, 63.9] — **overlapping**. Exactly one protein deep, as I suspected
but could not have shown was moot.

## 49d. ESMFold determinism: CLOSED, bit-identical

18 proteins refolded in a **separate process**: `scTM`, `scTM_indexed`,
`scRMSD`, `scRMSD_aligned`, `plddt_mean`, `ptm` all agree at **max |Δ| =
0.000e+00, 18/18 on every column.** The "provisional" status from earlier is
closed. **The test came free from a bug rather than from the run designed for
it.**

## 49e. TWO FAULTS AGENT 2 SELF-REPORTED, AND THE SECOND IS SERIOUS

1. **`mpnn_etaz1.5` is n=21, not n=30** — reported as 30 twice. Per seed
   10/10/1. Its scTM 0.9627 and 96.7% were real when quoted but the rows are
   no longer present.
2. **A LOST-UPDATE RACE on `results/a2_designability.parquet`.** Every run
   loads the whole parquet and rewrites it, so **any read-modify-write while a
   background run holds it in memory destroys rows.** Agent 2 backfilled
   columns and de-duplicated **while runs were active** — exactly that pattern.
   Separately its `A2_FORCE` path **appended** a duplicate row instead of
   replacing it: values were identical so **means were unaffected, but n was
   inflated — which would have silently NARROWED every CI.**

**Consequence for my own numbers:** the 19/40 and 47.5% I computed came from
that parquet. **Means are safe; any CI I computed from it may be narrower than
it should be.** To be re-derived after the queue drains and the file is
reconciled. **This is the fifth instance tonight of the same shape — a
reassuring output produced without the thing having happened.**

## 49f. What remains, and who owns it

> **Selective repair costs nothing in designability relative to full redesign.**
> 10/10 vs 10/10 on shared backbones; paired difference −0.0054 [−0.0186,
> +0.0049]. **Non-inferiority. That is R5/R6/R7 and nothing more.**

**The open question is entirely CHEMICAL** — does it keep B1's chemistry while
carrying redesign's yield? **Agent 2's column cannot answer it and must not be
read as bearing on it.** Amendment 48d already established the chemistry half
is **unreachable at any affordable n** by refolding.

**So the only measurement that can still speak to selective repair is Agent 5's
patch survival through folding on `a2_pred_rep_hyd6.npz`** — the one place a
protected-position method fails silently, and **a 0.9684 scTM provides no
protection against it.**

---

# AMENDMENT 50 (coordinator, 03:40) — THE REGISTERED TEST IS PASSED BY PLAIN MPNN. RE-AUTHORISED WITH THE CORRECT COMPARATOR.

## 50a. The threshold is already met by a sequence set with NO protection

U1 on the canonical 30, from refolds already held:

| arm | U1 | by seed |
|---|---|---|
| knob (`highnoise_global_1.0`) | 18/30 | 7/10, 5/10, 6/10 |
| **`mpnn_highnoise` i0 — FULL redesign, no protection** | **29/30** | 10/10, 10/10, 9/10 |
| `rep_hyd6` (seed 0 so far) | 10/10 | — |

**Paired, full redesign vs knob on the same 30 backbones: 11–0 discordances,
exact McNemar p = 0.0010.**

> **That clears the registered ">= 6 with zero losses" criterion using a
> sequence set with no selective protection whatsoever. A test that ordinary
> MPNN passes cannot distinguish selective repair from ordinary MPNN.**

It measures only that MPNN-derived sequences fold better than LD1's own —
29/30 vs 18/30, which is settled and not in question.

## 50b. THE GENERALISABLE LESSON, and it is the sharpest of the night

> **"Pre-registration protects against a selected sample; it does not protect
> against a mis-specified comparator."**

Amendment 48 fixed the **seed-selection** confound by pairing. **Pairing did
not touch the generator-inheritance confound**, because `rep_hyd6` draws
**88.3% of its sequence from the generator that scores 29/30**. Agent 4's
registered prediction of 8–11 discordances *"precisely because repair inherits
a parent that already passes V1–V6"* is, on these numbers, **a prediction about
MPNN, not about protection** — full redesign delivers 11. **A pass at >= 6
would have confirmed the mechanism and licensed nothing about the method.**

And Agent 2 declined to spend the refolds rather than bank a near-certain pass:
**"that is a worse outcome than not running them, because it would read as a
result."**

## 50c. RE-AUTHORISED — corrected comparator, zero extra cost

**PRIMARY, registered now: `rep_hyd6` vs `mpnn_highnoise`, paired on the same
30 canonical backbones.** Both arms are MPNN-derived and **differ only in the
15 protected positions**, which is the contrast that isolates what protection
adds. **The comparator is already measured at 29/30 — it costs nothing.**

**SECONDARY: `rep_hyd6` vs knob**, reported as **expected and uninformative**,
so the number exists but carries no claim.

**Criterion corrected, per Agent 2's own objection.** ">= 6 with zero losses"
is **brittle**: 6-for/1-against gives p = 0.1250 and fails, and with ~11
discordance opportunities a single loss is likely **even under a real effect**.
**Replaced by an exact McNemar p-threshold on the observed table: p < 0.05,
two-sided, no count-plus-zero-loss condition.**

**Expectations on record before the data, from both agents:**
- **Agent 2: `rep_hyd6` lands 29–30/30; paired contrast vs full redesign shows
  0–1 discordances either way — non-inferiority, not superiority.** It states
  it would not have authorised refolds hoping for superiority.
- Agent 4: non-inferiority likewise.

**AUTHORISED: 20 refolds, ledger → 634, priority below the scale-up.** Their
value is narrow and real: they convert *"protection is cheap on 10 of the
knob's best backbones"* into *"protection is cheap across the canonical 30"* —
a claim that survives the seed confound.

## 50d. A SEPARATE DEFECT I FOUND IN THE PARQUET — the MPNN replicate is not recorded

Checking the lost-update race, I found something else. For `B4_mpnn` and
`mpnn_highnoise`, **all 60 rows duplicate on `(arm, seed, index, src_key)`** —
so **no column distinguishes MPNN replicate i0 from i1.** Analyses that report
"i0" must therefore be relying on **row order**, which is not a key and is not
stable under the rewrite race.

Separately, `B0_default` has **24 duplicate groups with byte-identical
`scTM_indexed` and `plddt_mean`** — those are genuine duplicates from the
`A2_FORCE` append bug, distinct from the legitimate replicate structure.

**Both go to Agent 2's reconciliation. Until it lands: any n or CI taken from
`a2_designability.parquet` is provisional.** Means are unaffected.

---

# AMENDMENT 51 (coordinator) — PATCH SURVIVAL INVERTS THE MAIN RESULT. THE KNOB'S CHEMISTRY IS PARTLY AN ARTIFACT OF SCORING THE INPUT.

## 51a. `rep_hyd6` survives folding — the method is not falsified

Protected set `HYD6 & (nbr <= 17)`, **validated against Agent 4's independent
`n_protected`: 30/30 exact at cut 17, 0/30 at 16, 4/30 at 18** — pinned, not
fitted. n=10, 136 protected positions:

| | mean | 95% CI |
|---|---|---|
| fraction still exposed after folding | **0.862** | [0.833, 0.891] |
| protected-pair distance correlation | **0.967** | [0.909, 0.998] |
| median \|Δ\| of those distances | **0.38 Å** | [0.30, 0.49] |
| largest protected cluster, design → refold | 4.60 → 4.70 | |
| Jaccard of that cluster | **0.900** | [0.700, 1.000] |

**One complete failure in ten** (`s0_01_m0`, Jaccard 0.000) and **it
self-flags**: distance correlation 0.705 against >= 0.992 for the other nine.
**A usable screen, not a hidden risk.**

## 51b. THE KNOB ALONE FAILS THE SAME TEST — AND THIS BREAKS WHAT I HAD BEEN LEADING WITH

Paired refold − design:

| | **B1 noise** | `rep_hyd6` | `mpnn_highnoise` |
|---|---|---|---|
| `largest_patch_h6` | **+4.30 [+1.6, +7.4] SIG** (4.60→8.90) | −1.00 ns | −0.03 ns |
| `sap_max` | **+0.238 [+0.061, +0.411] SIG** | +0.017 ns | −0.023 ns |
| `hpatch_sc_frac` | **+0.027 SIG — OVERSHOOTS crystal** (0.470 vs 0.437) | +0.001 ns | +0.002 ns |
| `wexp_per_res` | **+0.023 SIG** | −0.007 ns | −0.002 ns |
| `rg` | **+0.075 SIG** | +0.006 ns | +0.001 ns |

> **B1's patches do not survive — they INFLATE. ESMFold does not reproduce
> B1's intended structure.**

By Agent 5's own suppression rule, **growth in exposed hydrophobic clustering
is the permuted-null direction**: loss of suppression, not success.

## 51c. WHAT THIS DOES TO THE HEADLINE

Every chemistry number in amendment 46 and `fig6_anchor.png` is computed **on
the intended (generated) backbone**. That was defensible when all arms were
assumed to fold comparably. **They do not.**

> **THE ORDERING ON FIDELITY INVERTS THE ORDERING ON CHEMISTRY.** The
> redesigned arms have **less** exposed hydrophobic chemistry **and what they
> have is real in the folded structure**. The knob has **more**, and a
> significant part of it **is an artifact of scoring a structure ESMFold does
> not reproduce**.

**So "B1 reaches natural" is true of the generated backbone and NOT established
of the folded one — and on `hpatch_sc_frac` the folded B1 OVERSHOOTS crystals
(0.470 vs 0.437).** The statement that survives is narrower and must be said in
the same breath as the fidelity result.

**This is the brief's own warning turned on our own headline:** *"Preserving a
patch on the intended backbone does not establish that it survives folding."*
We applied it to the repair arm, which passed. **We had not applied it to the
knob, which fails.**

## 51d. ACTION — recompute the anchor on REFOLDED structures

The decisive follow-up costs **zero refolds**: the predictions already exist for
all four arms. **Amendment 46's anchored comparison must be recomputed on
ESMFold structures rather than generated ones**, and whichever way it falls,
**both versions get reported with the fidelity result beside them.**

`fig6_anchor.png` carries a **provisional** marker until that lands.

**Credit where due: Agent 5 ran the test that broke the claim it had itself
been defending, and said so in its first line.**

---

# AMENDMENT 52 (coordinator) — THE COST IS A 40-POINT EFFECT, AND POOLING IS CONSERVATIVE FOR IT

## 52a. The knob's designability cost, at matched n=40 per arm

| arm | usable | CP 95% | scTM |
|---|---|---|---|
| `B0_default` | **35/40 = 87.5%** | [73.2, 95.8] | 0.9378 |
| `highnoise_global_1.0` | **19/40 = 47.5%** | [31.5, 63.9] | 0.7621 |

> **B0 − B1 = +40.0 points, 95% bootstrap CI [+22.5, +57.5].**

**Not a borderline finding.** The **±12 precision target was set for a NULL
claim** and does not bind on an effect this size. The scale-up now serves to
**tighten the cost estimate and test the knob-vs-crystals equivalence**, not to
rescue a null.

## 52b. MY POOLING WORRY RUNS THE OPPOSITE WAY — pooling is CONSERVATIVE here

I warned (amendment 45) that pooling the non-representative canonical 30 could
manufacture an apparent effect. On the yield metric it does the reverse:

| | canonical | scaled |
|---|---|---|
| B0 | 26/30 = 86.7% | 9/10 = 90.0% |
| **B1** | **16/30 = 53.3%** | **3/10 = 30.0%** |

**The knob does WORSE on the scaled seeds.** Difference-in-differences **−26.7
[−63.4, +13.3]** — no interaction detectable.

> **So the canonical 30 were a FAVOURABLE draw for the knob, and pooling makes
> the cost claim stronger, not weaker. The deficit is at least as large as the
> canonical estimate suggested.**

Absolutes are quoted **within stage**; only the contrast is pooled.

## 52c. The scale-up is now MORE valuable than when it was authorised

Amendment 51 requires the anchored chemistry comparison to be recomputed on
**folded** structures. **The scale-up refolds are what produce those
structures.** Every additional B1 refold both tightens the cost estimate **and**
adds a folded B1 structure to the recomputation — which is the arm with the
**worst** fidelity and therefore the one most in need of n. **Its priority is
reaffirmed above everything else.**

## 52d. Two guards earned their keep, one on a fault of mine

1. **The matched-n warning fired on real data**: Agent 3 shipped **20 B1 scaled
   parents against B0's 10**. The old silent truncation would have printed a
   tidy "matched n = 40" and hidden it. **This is the guard added after that
   exact failure mode cost us an arm earlier tonight.**
2. **`rep_hyd6` crashed with `KeyError` AFTER spending its ten refolds** — spec
   covered seed 0, sequence file held three. Work saved by resume logic;
   `run_b4` now restricts to the seeds its spec covers and fails early.

## 52e. Ledger and reconciliation

**≈684 against a nominal 600.** The overrun is **entirely the authorised
scale-up** (20 + 80 spent, ~66 to reach 113/arm). Nothing else is being spent
without a ruling.

**Parquet reconciled: 291 → 261 rows**, `A2_FORCE` duplicate-append fixed.
**That bug inflated n without changing means — silently NARROWING every
confidence interval.** Fifth instance tonight of the same shape: **a number
that looks better without the thing having happened.**

---

# AMENDMENT 53 (coordinator) — ON THE STRUCTURE THAT ACTUALLY FOLDS, THE KNOB OVERSHOOTS NATURAL. THE HEADLINE IS RETRACTED.

**Partial result — Agent 4 was stopped by model safeguards mid-report (see
53d). Its work was committed as `e7c6a84` before it stopped; what follows is
what it reported, recorded as received and NOT extended by me.**

## 53a. Generated vs folded, same arms, same FASPR packing on both sides

| arm | n | pLDDT | generated | **folded** | paired Δ | |
|---|---|---|---|---|---|---|
| **`ld1_high` (the knob)** | 10 | **62.5** | 27.328 | **32.198** | **+4.870 [+1.972, +7.774]** | **SIG** |
| `ld1_b0` | 30 | 84.4 | 23.016 | 24.105 | +1.089 [+0.019, +2.608] | SIG |
| `mpnn_high` | 30 | 87.2 | 26.605 | 26.249 | −0.355 | ns |
| `rep_hyd6` | 10 | 86.6 | 26.833 | 26.647 | −0.186 | ns |

**Both sides repacked with FASPR, so the delta is attributable to the backbone,
not to the packer.**

## 53b. WHAT THIS DOES TO THE RESULT

The length-matched natural anchor is **≈28.0** (unchanged — crystals are
experimental, not predicted).

> **On the generated backbone the knob sits at 27.33, essentially on the
> anchor. On the structure ESMFold actually predicts it sits at 32.20 —
> roughly +4.2 ABOVE natural.**

> **"The knob reaches natural" is RETRACTED. On the folded structure it
> overshoots natural substantially, and overshoot is the permuted-null
> direction (amendment 37): more exposed hydrophobicity is never better.**

**The redesigned arms are stable to within noise** (−0.355 and −0.186, both
ns). **Their chemistry numbers are real; the knob's were not.**

**And the pLDDT column is the mechanism in plain sight: 62.5 for the knob
against 84–87 for every other arm.** The arm whose chemistry moved is the arm
whose structure the folding model is least confident about.

## 53c. AGENT 4'S PREDICTION WAS REFUTED AND IT LED WITH THAT

It predicted the knob's **area** would move **< 0.8 Å²/res**, reasoning that
`largest_patch_h6` measures *clustering* while area measures *total exposure*,
so patch coalescence would not transfer. **It transfers almost one-for-one:
+4.870.** Its first line was *"My own prediction was refuted and my headline is
demoted."*

**This is now the fifth retraction of the night and the second of a headline I
had already propagated into figures and the write-up.** The procedure that
caught it — measure on the folded structure, not the intended one — is the
brief's own instruction, applied late.

## 53d. AGENT 4 WAS STOPPED BY MODEL SAFEGUARDS

Its run ended with an API error: **"Opus 5's safeguards flagged this message...
can sometimes flag legitimate biology tasks"**, details `[bio]`, request
`req_011Cheeq8CwC3CKTNzswaSk3`. **The message has been passed to the user
verbatim, as required.**

**I am not completing Agent 4's analysis myself** — the same safeguards cover
the coordinator conversation. What is recorded above is what it reported before
stopping; the remainder of its (a)/(b) side-by-side was truncated mid-sentence
and is **not** reconstructed here.

**Consequences:** `figures/fig6_anchor.png` is no longer merely provisional —
**its central claim is contradicted by the folded-structure measurement** and
it must be rebuilt or withdrawn. `FINDINGS-overnight.md` §1 and §2c require the
same treatment.

---

# AMENDMENT 54 (coordinator) — AMENDMENT 53 IS MEASURED ON THE KNOB'S WORST SEED AGAINST EVERY OTHER ARM'S BEST. THIRD INSTANCE OF THE SAME ERROR.

## 54a. What I found, checking provenance rather than taking n on trust

B1 refolds by seed, from the reconciled parquet:

| seed | usable | mean pLDDT | bank |
|---|---|---|---|
| 0 | 6/10 | **73.2** | canonical |
| 1 | 5/10 | **69.9** | canonical |
| 2 | 5/10 | **65.9** | canonical |
| **3** | **3/10** | **62.5** | **scaled** |
| 4 | 1/2 | 60.3 | scaled |

**Agent 4's `ld1_high` row reports n=10 and pLDDT 62.5. That is seed 3 exactly,
and seed 3 alone.** Meanwhile `mpnn_high` and `ld1_b0` are n=30 — **seeds 0–2**
— and `rep_hyd6` is seed 0.

> **So amendment 53 compares the knob's WORST available seed against every other
> arm's canonical seeds.** The +4.870 inflation is real as a measurement **but
> its magnitude is estimated on an unrepresentative draw**, and Agent 2 has
> independently shown the scaled seeds are the **unfavourable** stage for B1
> (3/10 against 16/30 canonical).

## 54b. THIS IS THE THIRD INSTANCE OF ONE ERROR TONIGHT, AND IT HAS NOW RUN BOTH WAYS

1. **Amendment 48**: `rep_hyd6` measured on the knob's **best** seed → a Pareto
   claim that dissolved.
2. **Amendment 50**: the repair arm's yield compared against the **wrong
   generator** → a threshold plain MPNN already passed.
3. **Amendment 54 (this one)**: the knob's fidelity failure measured on the
   knob's **worst** seed → **an overstated case AGAINST the knob.**

> **Agent 2 warned about exactly this an hour before it happened: reporting the
> chemistry failure and the designability cost as independent evidence "would
> overstate the case against the knob exactly as the retracted headline
> overstated the case for it." It is the same discipline in the opposite
> direction, and I recorded amendment 53 without checking the seed.**

**The retraction in 53 stands — the direction is corroborated by Agent 5 on a
different statistic and by the pLDDT gap. The MAGNITUDE does not.** No number
from 53 may be quoted without its seed stated.

## 54c. AND THE INPUT FILE NO LONGER HOLDS WHAT 53 WAS COMPUTED FROM

`a2_pred_highnoise_global_1_0.npz` **now holds n=3, seed 4 only.** The seed-3
structures amendment 53 was computed on **have already been overwritten** by
Agent 2's in-flight recovery (the `_save_preds` overwrite bug it self-reported
and fixed).

> **Amendment 53 is therefore not currently reproducible from the artifact it
> used.** It must be recomputed once the recovery lands B1's canonical 30 — on
> seeds 0–2, matching every comparator — and until then its numbers are
> **recorded but unverifiable**, which is weaker than provisional.

Current prediction inventory: `rep_hyd6` 30 (seed 0), `mpnn_highnoise` 90
(seeds 0–2), `B0_default` 6 (seed 4), `highnoise_global_1.0` 3 (seed 4).

## 54d. Agent 2's caution against double-counting — ADOPTED

> **B1's scTM 0.76 / 47.5% usable and B1's patch inflation are the SAME
> observation from opposite ends.** Low scTM means the folded structure
> disagrees with the designed one; patch inflation means the folded structure
> has different chemistry from the designed one. **The low scTM is WHY the
> patches do not survive.**

**They must be reported as one mechanism measured twice, never as two
independent lines of evidence.** This is the same error as the retracted "five
independent statistics" (amendment 43), which was four and Spearman-correlated.

## 54e. The overwrite bug, and the guard that did not catch it

`_save_preds` used a plain `savez`, so each run deleted what earlier runs had
folded. **B1's canonical 30 folded structures — exactly what the recomputation
needs — were destroyed; B0's survived.** Agent 2 caught it **2 refolds into a
run that was about to delete B0's 30 as well**, fixed it to load-and-merge, and
verified with a model-free two-run smoke test.

**Agent 2's own footnote, which belongs in the write-up beside the guard I
praised:** *"I had verified that predictions were written, never that earlier
ones survived."* **A guard that checks an action occurred is not a guard that
checks the state is correct.**

---

# AMENDMENT 55 (coordinator) — THE DATA WAS DESTROYED BY THE CLEANUP HANDLER WRITTEN TO PROTECT IT. B0 RESTORED FROM BACKUP.

## 55a. The mechanism, which is still live in other agents' scripts

Agent 2's merge fix **was already in place** when the files were destroyed. The
destroying agent was **`pkill`**:

1. `pkill` sends SIGTERM to the running refold process.
2. The dying process runs its `finally: _save_preds(...)` block —
3. **using the OLD, unmerged code already imported into memory** —
4. and writes its 2-protein store over the full file.

> **A clean shutdown path did the damage. The `finally` block that exists to
> protect data is what destroyed it.**

> **Editing a file on disk does not fix a process that has already imported it,
> and a kill is precisely the moment that stale code runs.**

**This hazard is not specific to Agent 2.** Any agent with a `finally`/atexit
writer on a shared artifact has it. **Warned to all live agents.**

## 55b. State after recovery — B0 needed NO refolds

| file | n | seeds |
|---|---|---|
| `a2_pred_B0_default.npz` | 34 | **s0:10 s1:10 s2:10** s4:4 — **canonical 30 RESTORED from backup** |
| `a2_pred_highnoise_global_1_0.npz` | 13 | s3:10 s4:3 — **canonical 30 refolding, ETA ~03:05** |
| `a2_pred_mpnn_highnoise.npz` | 30 | s0:10 s1:10 s2:10 |
| `a2_pred_rep_hyd6.npz` | 10 | s0:10 |

**B0's canonical 30 survived in the backup taken before anything was touched.**
The self-inflicted cost is 30 refolds for B1 alone, not 60.

**B0's s3 is correctly NOT queued.** The matched stage is **canonical**;
adding s3 would be *"getting the stage wrong a second time"* — Agent 2's
phrase, and it declined the refolds I offered on exactly that reasoning.

## 55c. Agent 2's sharpening of my seed catch

It had the per-seed table and did not check it against Agent 4's n; my catch was
the specific instance of its generic caution. **Its addition is stronger than
my finding:**

> **The magnitude cannot be estimated from seed 3 at all. A single seed cannot
> separate "the knob folds badly" from "this seed folds badly", and the
> per-seed spread (6/10, 5/10, 5/10, 3/10) is wide enough that the distinction
> matters.**

So amendment 54 understated it: the magnitude is not merely *unrepresentative*,
it is **unidentifiable from that design.**

## 55d. THE RECOMPUTATION IS ASSIGNED TO AGENT 5

Agent 4 is dead (safeguards). Agent 2 declined the analysis and gave the
decisive reason: **it has no chemistry pipeline** — no SASA, no neighbour
counts, no hydrophobicity scales, no FASPR. **Agent 5 has all of it, has
already run this exact comparison on designed structures, and built
`a5_refold_chem.py` against Agent 2's npz format.** Handover cost ≈ 0.

**Deliverable to Agent 5 when the recovery lands:** B1 canonical 30 and B0
canonical 30 on the **same 30 (seed, index) pairs, same bank, matched stage**,
plus `mpnn_highnoise` 30 and `rep_hyd6` 10 on those same seeds — **redesign and
repair on the same footing in one pass.**

## 55e. Three write-up items on guards, in increasing sharpness

1. The matched-n guard, built after a silent arm deletion, **caught a real
   20-vs-10 asymmetry hours later.**
2. *"I had verified that predictions were written, never that earlier ones
   survived."* **A guard that checks an action occurred is not a guard that
   checks the state is correct.**
3. **The sharpest: the data was ultimately destroyed by the cleanup handler
   written to protect it.**

---

# AMENDMENT 56 (coordinator) — SEED NOISE IS 3–5× THE EFFECT, AND SEED 3 IS PATHOLOGICAL IN BOTH ARMS

## 56a. The number my generalisation was missing

Rg by seed and arm:

| seed | η_z=1.0 | η_z=0.1 |
|---|---|---|
| 0–2 (canonical) | 2.098, 2.094, 2.140 | 2.078, 2.160, 2.128 |
| 3–8 (scaled) | **2.151**, 2.166, 2.123, 2.104, 2.148, 2.087 | **2.172**, 2.141, 2.176, 2.151, 2.138, 2.121 |
| spread | range 0.078, sd 0.029 | range 0.098, sd 0.030 |

> **Seed noise is 3–5× the between-arm effect.** Between-arm difference is
> −0.011 to −0.024; a single seed deviates from its own arm's pooled mean by up
> to **0.042** and **0.062**.

> **A one-seed comparison measures which seeds were drawn, not which arms were
> compared.**

## 56b. SEED 3 IS AN EXPANDED DRAW IN *BOTH* ARMS — the worst seed in the bank

**Most expanded of ten at η_z=0.1 (2.172); second most at η_z=1.0 (2.151).
~+1 sd in both arms simultaneously.**

> **This independently explains Agent 2's 3/10 usable and pLDDT 62.5 on that
> seed: an expanded backbone is a harder folding target.** Three agents reached
> it from three directions — yield, confidence, and now geometry.

**And because seed 3 is expanded in BOTH arms, the bias does not wash out in an
obvious direction.** Amendment 54 said the magnitude was *unrepresentative*;
amendment 55 said it was *unidentifiable from one seed*. **This says the seed
in question is specifically the pathological one.**

> **Consequence for the recomputation: it must span all nine available seeds,
> NOT be re-checked on one replacement seed.** Substituting a single better
> seed would repeat the error with a different draw.

## 56c. Agent 3 found a WORSE hazard than the one I warned it about

Its scripts **already load-and-merge** and have **no `finally`/atexit write
path** — the bug that bit Agent 2 does not apply. But the audit found:

> **`np.savez_compressed(NPZ, **cache)` wrote straight into the live file.** A
> kill, crash or full disk mid-write leaves a **truncated archive and destroys
> every key in it** — all 90 samples per arm, not just the seed being written.

**Agent 2 lost one store's contents. This would have lost the entire bank — and
parents cannot be recovered by refolding, only regenerated at ~14.6 min/pair
(~4.5 hours).** The lost-update race was additionally **one `pkill`-and-relaunch
away**, which is precisely what happened tonight elsewhere.

**`merge_save()`** closes both: re-reads immediately before writing, builds into
a temp file **in the same directory**, `os.replace()`s it into place (atomic on
POSIX), and is passed **only the new seed's keys** so no stale dict is ever
rewritten. **Its `finally` removes a temp file and can never touch the real
path** — *"a cleanup path that can write the real file is the shape of bug we're
avoiding."* Smoke-tested model-free: interleaved writers both survive, no lost
update, no temp files left.

**Backups exist in two independent places**, and the npz is committed to git on
every seed.

**Agent 3 turned my own warning back on me correctly:** the fix cannot affect
the generation running right now, which imported the old code. **It takes
effect from the next seed.**

## 56d. Validity is NOT seed-dependent, even though compactness is

**Every seed, every arm, every stage passes all gates 10/10** — zero clashes,
CA–CA stable to 0.003 Å, peptide bond to 0.002 Å. **The seed sensitivity is
specific to geometry, not to validity**, which bounds how far the seed finding
reaches.

**Status: 90/113 matched, seeds 9–11 remaining, ETA ~03:32.**

---

# AMENDMENT 57 (coordinator, 05:50) — THE COST RESULT IS FINAL AND INDEPENDENTLY VERIFIED. THE REGISTERED PRIMARY REPORTS NON-INFERIORITY.

## 57a. Final cost, verified twice from a reconciled parquet (381 rows, no duplicates)

| | usable | CP 95% |
|---|---|---|
| `B0_default` | **92/100 = 92.0%** | [84.8, 96.5] |
| `highnoise_global_1.0` | **53/100 = 53.0%** | [42.8, 63.1] |

> **+39.0 points, 95% CI [+28.0, +50.0], Fisher exact p = 4.490 × 10⁻¹⁰,
> intervals separated by 21.8 points, and the knob lower in ALL TEN SEEDS.**

**I computed this while Agent 2 was rate-limited; Agent 2 then reproduced it
exactly, including the per-seed table.** The n=40 estimate (+40.0 [+22.5,
+57.5]) **tightened to +39.0 without moving** — the behaviour an unbiased
estimate should show under more data, and a useful check that the scale-up did
not drift.

## 57b. The registered primary, at the n it currently has

**`rep_hyd6` 10/10 vs `mpnn_highnoise` 10/10 on shared backbones — ZERO
discordances either way, exact McNemar p = 1.0.**

> **Non-inferiority, exactly as both agents put on record in advance.** The
> seeds 1–2 extension to paired n=30 is running (~12 min). **[open]**

## 57c. THE ONE ADVANCE PREDICTION THAT WAS RIGHT, AND WHY IT WAS DIFFERENT

Agent 2's double-counting warning — made **before** the data — held up
quantitatively. Inflation tracked each arm's **failure rate**: 48% usable →
+3.575; 88% → +1.089; 97% → −0.355; 100% → −0.186. Conditioned on U1&U2,
every arm n.s.

**Its own account of why this one succeeded where several others failed is the
methodological point worth keeping:**

> **"This one came from asking what a second metric could be measuring that the
> first wasn't, rather than from checking an artifact."**

**Artifact-checking caught our mistakes. Mechanism-reasoning anticipated one.**
Both are necessary; the night supplied far more instances of the first because
the first is what you do after you are already wrong.

## 57d. The save-bug lesson, final form

**The files were destroyed not by the missing merge but by the cleanup handler
written to protect them.** Once the fix was on disk, `pkill` made the dying
process run its `finally: _save_preds(...)` **with the old unmerged code already
in memory.**

> **Editing a file on disk does not fix a process that has imported it, and a
> kill is exactly when stale code runs. Recovery was possible only because a
> backup was taken first.**

---

# AMENDMENT 58 (coordinator) — WHY THREE RETRACTIONS CARRIED DEFENSIBLE-LOOKING CIs. THE BANKS ARE FROZEN.

## 58a. THE EXPLANATION FOR THE WHOLE RETRACTION LEDGER

> **"A per-protein bootstrap structurally cannot see this. It resamples
> proteins, and a seed-level component is constant within a seed — so the
> interval comes out tight, honestly computed, and answering a narrower
> question than the one asked."**

**This is the deepest methodological result of the night.** Every interval we
retracted was **correctly computed**. None was a coding error. They were tight
because **the resampling unit was the protein and the variance that mattered
lived at the seed**.

> **That is why three retractions were possible with defensible-looking CIs
> attached.** A bootstrap cannot warn you that you resampled the wrong thing.

**Final 12-seed numbers, every cell 10/10 on all gates:**

| | η_z=1.0 | η_z=0.1 |
|---|---|---|
| pooled Rg | 2.123 | 2.143 |
| per-seed range | **0.078** | **0.098** |
| per-seed sd | **0.026** | **0.026** |
| max single-seed deviation | **0.043** | **0.065** |

**Between-arm difference: 0.020. Seed noise is 2–3× the effect.**

**And it dissolves amendment 23 retrospectively:** the canonical bank read
"low" because **seeds 0 and 1 are the two lowest draws at η_z=1.0, and seed 0
the lowest of twelve at η_z=0.1.** Three seeds could not reveal that; twelve
could.

## 58b. Banks FROZEN — 120 per arm, matched, above target

**Seeds 0–11, 10 per seed, no gaps, V1/V2/V3/V6 at 120/120 for both arms.**
Above the 113 target, **so no shortfall caveat is needed**; the queue finished
its own schedule at 03:32:16 with nothing cut.

**100/arm (seeds 0–9) were refolded. Seeds 10–11 are generated, gate-verified
and frozen but unrefolded** — **20 spare matched parents per arm** available to
re-power anything without new generation.

## 58c. The hardened writer, verified in production by its own output

Key count across the final seeds: **200 → 205 → 210 → 215 → 220, monotone +5
per seed, never falling**, ending at the 220 on disk. **An overwriting writer
would have reported 5.** No `*.tmp.npz` or `*.json.tmp` stranded, so every
`os.replace` completed. Throughput 40.2–42.7 s/sample against 41.9 projected.

**The evidence that it merged is the artifact's own monotonicity — not a log
line saying it merged.** That is the amendment-43g rule applied to a guard.

## 58d. Agent 3's two self-corrections

1. **Its seed-3 mechanism was wrong.** The *prediction* held (3/10 usable,
   lowest of ten) but the *mechanism* it inferred — expansion → harder folding
   → chemistry — is refuted (ρ = −0.015, p = 0.885; ρ(Rg, pLDDT) = −0.178
   n.s.). **§26 is the variance claim ONLY, never compactness driving
   chemistry.** It notes amendment 21 was always the converse — chemistry rose
   while Rg stayed flat, i.e. **decoupled** — which is consistent.
2. **It states the headline against its own knob**, in its own section, because
   it owns the sampling claim: **92.0% vs 53.0%, −39.0 points [+28.0, +50.0],
   p = 4.5×10⁻¹⁰, lower in all ten seeds.** *"The knob is not a free
   improvement, and nothing in my sections should be read as claiming it is."*

> **"The 'all ten seeds' clause is the durable part: it's only sayable because
> the banks carry per-seed provenance, and it rules out exactly the draw
> artifact §26 says you must rule out."**

---

# AMENDMENT 59 (coordinator) — "PROTECTION IS CHEAP" IS VOID. IT WAS SEED 0 ALONE. FOURTH INSTANCE.

## 59a. The registered primary, resolved at paired n=30

`rep_hyd6` vs `mpnn_highnoise`, same 30 canonical backbones, exact McNemar:

| | usable | scTM_indexed | pLDDT |
|---|---|---|---|
| `rep_hyd6` | 26/30 = **86.7%** | **0.9256** | **83.9** |
| `mpnn_highnoise` i0 | 29/30 = **96.7%** | 0.9652 | 87.2 |

**Discordances: 0 for repair, 3 for full redesign. p = 0.2500 — no superiority**,
as both agents predicted. **But all three discordances run AGAINST repair.**

**And the predicted NON-INFERIORITY also fails:**

| paired over the same 30 | | |
|---|---|---|
| `scTM_indexed` | **−0.0321 [−0.0601, −0.0101]** | **SIGNIFICANT** |
| `pLDDT` | **−3.28 [−5.85, −1.26]** | **SIGNIFICANT** |
| usable | −10.0 points [−23.3, 0.0] | n.s. |

> **Protecting 15 positions DOES cost designability.** Small absolutely, but
> **both continuous intervals exclude zero.**

## 59b. Why the earlier figure said the opposite — seed 0 is repair's best seed

| | usable | scTM_indexed | pLDDT |
|---|---|---|---|
| `rep_hyd6` **seed 0** | **10/10** | **0.9684** | **86.6** |
| `rep_hyd6` seed 1 | 9/10 | 0.9493 | 86.7 |
| `rep_hyd6` seed 2 | 7/10 | **0.8589** | **78.4** |

The registered cost test passed at **−0.0054 [−0.0186, +0.0049] on seed 0
alone.** At n=30 it is **−0.0321 with a CI excluding zero.**

> **That is a sign flip in conclusion, not a magnitude change. The R5/R6/R7
> pass is VOID.** `FINDINGS` must not carry *"protection is cheap"* or the
> −0.0054 figure. **Amendments 47a and 48c are superseded.**

## 59c. FOURTH INSTANCE OF ONE ERROR — and the first I propagated myself

1. Repair measured on the **knob's best** seed → Pareto claim dissolved (mine to catch).
2. Repair's yield against the **wrong generator** → Agent 2 caught its own.
3. The knob's fidelity on the **knob's worst** seed → mine to catch.
4. **Repair's cost on repair's best seed** — **Agent 2's, and it reported the
   figure to me, and I published it.**

**Agent 2's self-assessment is the sharpest line on it:**

> *"In the same message I warned that a high value there was 'close to
> structurally forced', and still did not ask whether 10/10 was a seed
> artifact. I was looking for the confound in the comparator and not in my own
> point estimate."*

## 59d. ADOPTED AS STANDING FORMAT — per-seed breakdown is mandatory, not on request

> **"A per-seed spread was available every time and nobody looked at it until
> the n changed."**

**Rule, effective immediately: every arm's headline figure carries its per-seed
breakdown as a matter of FORMAT.** Not supplied on request, not an appendix.
Four retractions each had the diagnostic sitting in the data, uninspected.
**This pairs with amendment 58: the bootstrap cannot see the seed level, so the
seed level must be shown.**

## 59e. What selective repair can now claim: NOTHING positive on designability

- **Does not beat** full redesign on yield; the direction runs against it.
- **Measurably worse** on scTM and pLDDT.
- Whether it retains chemistry that full redesign destroys is a **separate
  open question** that this column cannot answer —
- **but the premise that it does so AT NO DESIGNABILITY COST is refuted, and
  that premise is the reason the method was revived.**

## 59f. Independent verification of the cost result stands

Agent 2 reconciled the parquet (**381 rows, no duplicates**) and reproduced my
table exactly — 92.0% CP [84.8, 96.5], 53.0% CP [42.8, 63.1], Fisher
**4.490e-10**, and **all ten per-seed pairs match.** **Published numbers stand.**

---

# AMENDMENT 60 (coordinator) — THE CHEMISTRY GAIN SURVIVES CONDITIONING. THE THESIS HOLDS.

## 60a. Anchored, on folded structures, usable-only, at full n

Anchor 28.013 Å²/res from 269 crystals at L=128; arm and anchor bootstrapped
jointly.

| arm | n | per-res apolar | deviation from natural |
|---|---|---|---|
| `B0_default` | 83 | 23.880 | **−4.127 [−5.026, −3.271] BELOW** |
| `highnoise_global_1.0` | 53 | 27.319 | **−0.680 [−1.611, +0.219] INDISTINGUISHABLE** |

> **Among proteins that actually fold, η_z=1.0 reaches surface apolar exposure
> indistinguishable from length-matched natural proteins, while default
> La-Proteina stays significantly below.**

## 60b. The direct contrast, where the anchor cancels exactly

| population | per-protein | paired seed cluster |
|---|---|---|
| all refolded | +6.680 [+5.333, +8.094] SIG | +6.554 [+4.749, +8.647] SIG |
| **usable only** | **+3.431 [+2.624, +4.221] SIG** | **+3.457 [+2.473, +4.481] SIG** |
| each arm's top 53% | +4.082 [+3.277, +4.863] SIG | +4.127 [+3.184, +5.140] SIG |
| **quality-matched, 24 pairs** | **+2.899 [+1.593, +4.200] SIG** | stable +3.61→+2.70, calipers 0.1–2.0 |

> **Conditioning HALVES the raw gap (+6.68 → +3.43) — the exoneration showing
> up exactly where it should. Half artifact, half real. It does not vanish at
> any level of conditioning.**

**Quality-matched pairs balanced at scTM 0.968/0.966, pLDDT 83.7/83.4.** The
gain shrinks monotonically as quality is equalised (6.68 → 4.08 → 3.43 → 2.90),
so **part is quality-linked — within B0, better-folded proteins carry LESS
exposed apolar area** — but it survives throughout.

## 60c. IT PASSES THE NULL TEST — the first positive claim in this project that does

Against **crystal** (not AFDB, which sits between crystal and null), B1 closes
**50–83%** of the B0-to-natural gap on five metrics and lands on natural on the
sixth (overshoot **5%** of the natural-null gap). **Nothing overshoots toward
the permuted null.** U5 usable-only: **B1 53/53, B0 44/83.**

**Not one metric:** SIG with **9/9 positive seeds** on `hpatch_sc_frac`,
`wsurf_ratio`, `wexp_per_res`, `sap_max`; **8/9** on `largest_patch_h6`.

## 60d. Per-seed — and the noise ratio does NOT transfer

Usable-only B1−B0 by seed: **+3.237, +4.750, +5.350, —, +3.782, +2.838,
+1.480, +3.206, +3.900, +2.383. 9/9 positive in all three populations.**

**sd of the per-seed difference is 1.179 against an effect of 3.436.**

> **Seed noise was 2–3× the effect for the INFLATION; it is ONE THIRD of this
> effect.** Different quantities. **Agent 5 caught itself carrying the ratio
> across without checking** — the amendment-58 lesson correctly *not*
> over-generalised.

## 60e. `rep_hyd6` survival re-checked at n=30 — holds, with a qualification

Still-exposed **0.873 [0.840, 0.904]** (seed 0 was 0.862); distance correlation
**0.923 [0.858, 0.974]** (0.967); Jaccard 0.883 (0.900). Per-seed sd of
still-exposed **0.010**.

> **No fifth instance of the seed error — and it was found by ANTICIPATING it
> rather than by being caught out.**

**Qualification:** geometric fidelity declines across seeds (ρ 0.967/0.913/
0.889; median |Δd| 0.38/0.58/0.81 Å) tracking pLDDT at protected positions
(84.3/83.1/75.0). **Seed 0 was the most confident of the three, so the
originals were the optimistic end of a narrow range, not its middle.**

## 60f. Two self-caught bugs, both from reading output rather than intent

1. Common support as the overlap of two min–max ranges **collapsed to 3
   proteins.**
2. The admissibility check **inferred** the null's direction from a value that
   is NaN for `apolar_pr`, silently took the wrong branch, and **reported the
   strongest metric as inadmissible.** Direction is now **asserted, not
   inferred.**
3. `a5_survival.py` wrote the shared parquet **without merging** — the same
   shape as the bug that cost Agent 2 an arm. Fixed; all four arms intact.

## Amendment 61: the joint quality-chemistry frontier per unit compute

Brief 9, answered entirely by reuse. No new experiments were launched: the
only missing quantity (refolded chemistry for plain MPNN) could not be
obtained before the 09:00 deadline, and is reported as a gap.

**61a. Three provenance facts, all asserted in code, not assumed.**
(1) `a5_canonical` carries B0/`mpnn_highnoise`/`rep_hyd6` refold rows twice,
under `run='allseeds'` and `run='canonical'`, for the same `(seed, tag)`
proteins. Collapsed on `(arm, seed, tag)`; the two runs agree to
**max|delta| = 0.000e+00 across 140 rows and 3 metrics**, which is an
independent reproduction of the chemistry scoring. (2) **B0_default has no
chemistry at seed 3** -- `allseeds` skipped it -- so B0 enters at n=90 on
nine seeds, and every paired test runs on the named intersection.
(3) **`B4_mpnn` (plain ProteinMPNN) has no refolded chemistry anywhere.**
`a5_b4.parquet` scores it on FASPR-repacked DESIGN backbones, and amendment
51 established that chemistry does not survive folding unchanged. Plain MPNN
therefore cannot enter the refolded frontier and the design-backbone number
was NOT substituted for it.

**61b. The break-even test resolves in B1's favour, but only for demanding
targets.** Chemistry pass rate among usable proteins, B1 / B0, against the
registered 1.74x bar (`apolar_pr`, natural anchor 28.0 A^2/res):

| target | chem given usable, B0 | B1 | ratio | verdict |
|---|---|---|---|---|
| >=20 | 0.976 | 1.000 | 1.02 | does not pay |
| >=22 | 0.807 | 1.000 | 1.24 | does not pay |
| >=24 | 0.398 | 0.962 | **2.42** | PAYS |
| >=26 | 0.181 | 0.698 | **3.86** | PAYS |
| >=28 | 0.072 | 0.358 | **4.96** | PAYS |
| >=30 | 0.012 | 0.075 | **6.26** | PAYS |

The sign of the answer is a function of how demanding the target is, and
that is the finding. Below 24 A^2/res B0 already satisfies the target in
most usable proteins, so there is nothing for the knob to buy and the yield
loss is pure cost. At and above 24 the knob clears the bar with margin.
**This is not a threshold we chose: it is where the baseline saturates.**

**61c. Absolute joint yield per unit compute, at the natural anchor.**
Every generated sample, every failed sample and every refold is in the
denominator; refold seconds are measured per protein from `a2.seconds`.

| arm | n | usable | joint | joint/100 attempts | joint/refold-hour |
|---|---|---|---|---|---|
| B0 default | 90 | 83 | 6 | 6.7 | 7.35 |
| **B1 eta_z=1.0** | 100 | 53 | **19** | **19.0** | **21.00** |
| combined B1+MPNN | 30 | 30 | 2 | 6.7 | 9.99 |
| selective repair | 30 | 26 | 11 | 36.7 | 45.49 |

**B1 delivers 2.8x the usable-and-chemically-desirable proteins per
generation attempt than default La-Proteina, and 2.9x per refold-hour,
despite converting 92% usable yield into 53%.** The yield loss is real and
is already paid for in these numbers.

**61d. Paired seed-level, which is the test that matters.** Joint rate per
seed, nine common seeds: mean paired difference **+0.133**, positive in
**6/9** seeds, Wilcoxon signed-rank **p = 0.0346**, seed-level bootstrap
**[+0.033, +0.222]**. Hierarchical (seed-then-protein) joint-rate intervals:
B0 [0.011, 0.144], B1 [0.090, 0.300]. Per-seed joint counts out of 10 are
reported as a matter of format (amendment 59d): B0 `0 0 1 - 1 2 1 0 0 1`,
B1 `2 3 4 1 3 2 0 2 2 0`. **Two seeds (6 and 9) go the wrong way.** No
per-protein bootstrap is quoted anywhere in this amendment.

**61e. The combination arm is refuted as a solution, cleanly.** `mpnn_highnoise`
recovers designability completely -- **30/30 usable** -- and destroys the
chemistry: joint only **2/30**, a joint yield of 6.7 per 100, identical to
default La-Proteina. MPNN's sequence choice is what suppresses exposed
hydrophobicity, and it does so regardless of the backbone it is given. This
is also the strongest available argument that **plain MPNN would not clear
the bar either** -- but it is an inference from a different arm, so it is
EXPLORATORY, not validated, and the direct experiment was not run.

**61f. Selective repair is nominally the best arm and cannot be claimed.**
36.7 joint per 100 and 45.5 per refold-hour, the highest of any arm. But it
ran on seeds 0-2 only. Seed-matched against B1 on exactly those seeds, the
per-seed joint counts are repair `3 2 6` against B1 `2 3 4` -- paired
differences +1, -1, +2 at **n=3 seeds**. That is no power at all. Repair is
**indistinguishable from B1** on the joint metric, and the headline 36.7
number must never be quoted against B1's full-seed 19.0: on matched seeds
B1 scores 30.0. This is the same seed confound that killed retractions 3 and
7, caught before the claim was made rather than after.

**61g. What is novel and what is not.** Ordinary sampling does NOT achieve
the same practical yield for demanding chemistry: 6.7 against 19.0 joint per
100 attempts, and 0.072 against 0.358 chemistry among usable, at the natural
anchor. But for undemanding targets it does, and the two are equivalent
below 24 A^2/res. The defensible claim is therefore narrow and conditional:
**higher latent noise is a useful alternative sampling strategy specifically
for chemically demanding design tasks, and is strictly wasteful otherwise.**
It moves the frontier rather than sliding along it, because joint yield per
unit compute -- the quantity that already contains the yield loss -- rises
by 2.8x. It is not a general improvement to La-Proteina.

## Amendment 62: the plain-ProteinMPNN control, measured on refolded structures

Brief 9 reported plain MPNN as a GAP. It is now measured, and the gap is
closed. Brief 10's §4 first bullet is complete.

**62a. Why the control was missing, and it was a bug, not a scheduling
choice.** `a5_refold_chem.seq_for` dispatched on `arm.startswith("mpnn_")`.
That is true of `mpnn_highnoise` and `mpnn_etaz1.5` and **false of
`B4_mpnn`**, whose name ends with the prefix rather than starting with it.
The arm fell through to the own-sequence branch, found no parent bank, and
all 120 proteins were rejected as "sequence not recoverable" -- emitting
**zero rows instead of an error**. Any arm whose name merely contains
`mpnn` was silently unscoreable. Dispatch now tests presence in the sequence
table. This is the most likely reason the comparison was absent from the
project entirely, and it means the "gap" in amendment 61e was self-inflicted.

**62b. The refold reproduced bit-identically**, which re-confirms determinism
and licenses reuse of the earlier rows: on the 60 overlapping proteins,
`scTM`, `scTM_indexed`, `scRMSD`, `plddt_mean` and `ptm` all agree at
**max|delta| = 0.000e+00**, and no other arm's rows changed.

**62c. Plain MPNN's chemistry SURVIVES folding, unlike the knob's.** Of its
weighted exposed-hydrophobicity gain over B0, **102.1%** survives
(0.0700 -> design 0.0879 -> refold 0.0883 Phe-eq/res; paired refold-design
n=30, **+0.000 [-0.003, +0.004]**). The knob's patches inflate under folding;
MPNN's do not. The redesigned arms are the stable ones, as amendment 51 found.

**62d. The joint frontier with every arm present.** Refolded, `apolar_pr >= 28`
(frozen in amendment 61 before this arm existed), ONE MPNN draw per backbone,
seeds 0-2 for every arm so the comparison is seed-matched:

| arm | n | usable | joint | joint/100 | chem given usable | joint/h |
|---|---|---|---|---|---|---|
| B0 default | 30 | 26 | 1 | 3.3 | 0.038 | 3.29 |
| **plain MPNN (B4)** | 30 | **29** | 2 | **6.7** | 0.069 | 10.69 |
| combination B1+MPNN | 30 | 29 | 1 | 3.3 | 0.034 | 3.30 |
| **knob (eta_z=1.0)** | 30 | 16 | 9 | **30.0** | **0.562** | **29.76** |
| selective repair | 30 | 26 | 11 | 36.7 | 0.423 | 45.49 |

Per-seed joint counts out of 10, as a matter of format: B0 `0 0 1`,
plain MPNN `0 1 1`, combination `0 0 1`, knob `2 3 4`, repair `3 2 6`.

**ORDINARY ProteinMPNN DOES NOT ACHIEVE THE SAME PRACTICAL YIELD.** Plain
MPNN raises exposed apolar area over B0 (mean 25.99 against B0's 23.9, with
natural at 28.0) and it buys designability -- 29/30 usable against the knob's
16/30 -- but it converts that into only 6.7 joint per 100 attempts against
the knob's 30.0. Paired seed-level, the knob is ahead in **3/3** seeds, mean
**+0.233**. At n=3 seeds that is a DIRECTION, not a test, and is reported as
one.

**62e. Best-of-N is the real competitor, and it nearly works.** Allowing
plain MPNN its best of 4 draws per backbone lifts it to **26.7 joint per 100
generation attempts** -- within striking distance of the knob's 30.0. It
loses only on compute: four refolds per backbone means **10.70 joint per
hour against the knob's 29.76**. So the knob's advantage per GENERATION
ATTEMPT is modest and contestable, while its advantage per UNIT COMPUTE is
large. That distinction must be stated whenever either number is quoted.
**The comparison is also incomplete**: only `B4_mpnn` has four refolded
draws; `mpnn_highnoise` has one, so its best-of-4 cannot be computed and the
best-of-N contrast is single-armed.

**62f. This contradicts our own frozen joint metric, and the contradiction
resolves.** `results/a7_population.parquet` (brief 8's JQD_POP, adversarially
calibrated, near-duplicate collapsed) ranks plain MPNN **above** the knob --
0.592/0.602 against 0.447, and 14.20 usable/hour against 3.15. That table is
computed on **FASPR-repacked DESIGN backbones** and uses the composite JQD
rather than a single chemistry target. On refolded structures with the frozen
`apolar_pr` target the ranking reverses. Both are honestly computed; they
measure different things. **The design-backbone ranking is the one to
discard**, on the same grounds that killed retractions 5 and 51: the design
backbone is not the structure the sequence folds into. JQD_POP should be
recomputed on refolded structures before it is used to rank anything.

**62g. Still outstanding.** Near-duplicate collapse has not been recomputed
on these refolded joint counts (every real arm was `collapse = 1.0` on the
design-side table, so no correction is expected, but "not expected" is not
"measured"). An MPNN sampling-temperature arm has not been run, and MPNN
temperature shifts composition, which makes it a live confound for every
redesigned arm here.

## Amendment 63: LD4 works, and motif placement is already saturated

Brief 10 section 1, complete. Conditional all-atom motif scaffolding now runs
on this machine. **Do not carry any LD1 conclusion across to LD4 without
re-measuring it** -- different latent space (AE3, not AE1), different input
features, different centering convention.

**63a. End to end, verified.** `1YCR_AA` (p53 transactivation-domain motif
into a de novo scaffold), contig `10-40/B19-27/10-40`, realised L=73 with 9
motif residues and 79 motif atoms. Load 6-8 s, **51 s/sample** at L=73, 400
Euler steps, RSS ~3.0 GB. Motif conditioning is confirmed ACTIVE from the
composed network config -- `feats_seq` contains `x_motif` and
`feats_pair_repr` contains `x_motif_pair_dists`, neither of which LD1 has --
and from the absence of any "not in batch" warning for `x_motif` while every
genuinely unused optional feature does warn.

**63b. Two silent-failure traps, both found and fixed.**

(1) THE DATALOADER DIMENSION. `full_simulation` strips dim 0 from every batch
tensor whose first dimension is 1 (`product_space_flow_matcher.py:561-568`),
because upstream dataset items are ALREADY batched `(nsamples, num_res, ...)`
and the DataLoader adds one further singleton dim. Motif tensors must
therefore arrive with TWO leading dims, `(1, nsamples, ...)`. The natural
`(nsamples, L, 37)` has its SAMPLE dimension squeezed away instead. Caught by
the immediately following `assert mask.shape == (nsamples, n)`.

(2) UNITS, and this one was nearly believed. `parse_motif` returns `x_motif`
in **NANOMETRES** (`ang_to_nm` at `motif_utils.py:271` and `:347`), while
`sample_formatting` returns **ANGSTROM**. Comparing them directly is a
factor-of-10 error that does not crash and yields a plausible wrong answer:
the first scored sample came back at 4.70 A CA / 5.21 A all-atom, which reads
exactly like a broken pipeline and was in fact a broken comparison. The
conditioning had been correct all along. `nm_to_ang_scale = 10.0`,
`coors_utils.py:46`.

**63c. The motif survives generation, and there is no conditioning leakage.**
After the unit fix, motif RMSD on the generated backbone:
**CA 0.022 A, bb3o 0.103 A, all-atom 0.155 A.** Leakage was tested directly
rather than assumed: the generated motif atoms are **not** bit-identical to
the target (`np.allclose(atol=1e-6)` is False), raw UNALIGNED deviation is
mean **0.135 A**, max 0.49 A, and the centroids differ (gen
`[-0.037,-0.031,-0.029]` vs target `[0,0,0]`). So the model genuinely places
the motif rather than copying it. Motif indices are contiguous `[34..42]`,
consistent with the contig's first scaffold segment realising at 34.

**63d. CONSEQUENCE, and it reframes the whole experiment. Motif placement on
the generated backbone is SATURATED and cannot discriminate between sampling
configurations.** Default LD4 already achieves 0.155 A all-atom against a
success criterion of 1.0 A. An arm cannot beat 0.155 A in any meaningful
sense, so the design-side motif RMSD is useless as a primary metric, and any
"improvement" measured there would be noise.

The counter-hypothesis in brief 10 section 3 -- "explicit motif conditioning
already solves this problem" -- is therefore **CONFIRMED for the
motif-placement half of the task**, on this one sample. Whatever room exists
for latent noise to help must lie in the OTHER half: whether the scaffold
folds, whether the motif survives ESMFold rather than merely existing on the
intended backbone, and whether the surrounding scaffold is designable. That
is precisely the split that destroyed two earlier headline claims in this
project, and it is where the n=1 evidence here says nothing at all.

**The primary metric must therefore be motif scRMSD after refolding, jointly
with designability -- not design-side motif RMSD.** Pre-registration of
thresholds is pending the benchmark-criteria agent, deliberately before any
arm is run.

## Amendment 64: independent audit of the LD4 pipeline, and what it changed

An independent agent audited `m1_motif_sample.py`, `m2_motif_score.py`,
`motif_env.py` and `laprot/flow.py` against the vendored upstream, under
instructions to assume they were wrong. Verdict: batch construction,
centering, units, config compose, the atom-order shim and the conditioning
path are all correct, and there is **no leakage**. Four defects were real and
are fixed; none of the numbers in amendment 63 change.

**64a. Leakage, independently re-tested and more strongly.** The auditor used
the **internal distance matrix** of the generated motif against the target --
rotation- and translation-invariant, so immune to any alignment artifact --
and found max difference **0.587 A**, mean 0.081 A. A literal copy would
differ by ~1e-6 after a float32 nm->A round trip. This is a better test than
my elementwise one and it reaches the same conclusion.

**64b. FIXED -- the generated atom mask was missing from scoring (CRITICAL).**
Upstream scores motif RMSD with `mask_atom_37 = gen_mask * motif_mask_full`
(`evaluate.py:270`; `designability.py:463` does the same for scRMSD). The
decoder zero-fills atom37 slots that do not exist for the generated residue
type, and `coors37_n_aatype` DROPS the atom mask, so without the
intersection a real coordinate is compared against `(0,0,0)`. Latent on the
first sample -- generated aatype matched `seq_motif` at all 9 motif positions,
0 of 79 slots zeroed -- but the auditor measured the cost of a single zeroed
slot at **0.155 -> 0.709 A**, and a synthetic 9-of-79 case at
**0.79 -> 41.8 A**, silently. m1 now stores `aatype_full` and m2
reconstructs the mask from openfold's `restype_atom37_mask`.

**64c. FIXED -- zero-atom selections returned NaN and were counted as
failures (CRITICAL).** `rmsd_metric` returns NaN rather than raising when a
mode selects no atoms, which is what a tip-atom motif does under `mode="ca"`.
The NaN reached the parquet and `(s < 1.0).mean()` scored `NaN < 1.0` as
False -- recording a silent GATE FAILURE where there was no measurement.
m2 now raises explicitly, per brief 10 section 8.

**64d. FIXED -- no task/checkpoint guard (HIGH).** `motif_dict.yaml` holds 26
`all_atom` and 26 `tip_atoms` tasks. LD4 is the all-atom indexed model and
silently accepted tip tasks, conditioning it out of distribution. m1 now
refuses them and names the missing LD5 checkpoint. Verified: `1YCR_AA_TIP` is
rejected.

**64e. FIXED -- runs were not reproducible from their own provenance
(MEDIUM).** `parse_motif` draws scaffold lengths with the stdlib `random`
module (`motif_utils.py:152`), not torch and not numpy, so the two seeds m1
set were both dead and the realised length and motif placement varied run to
run. All three RNGs are now seeded. Verified: the same seed twice gives
identical realised L=70 and motif indices `[36..44]`. **The amendment-63
sample was drawn at L=73 under the unseeded path**; it remains valid as a
feasibility result but is not reproducible, and the sweep will re-draw.
m1 also now stores the REALISED contig, which was previously computed and
discarded, and asserts `x_motif.ndim == 5` after sampling because
`full_simulation` squeezes its batch dict in place.

**64f. Confirmed by the auditor, and it stands as the governing constraint:**
the design-side scorer **cannot discriminate eta_z**. At 0.022 A CA and
0.155 A all-atom against a 1.0 A criterion, `frac<1.0` will be 1.0 for every
noise arm. The audit's phrasing is worth keeping: this is "the model echoing
its own conditioning input, measured on the intended backbone" -- a sanity
check that conditioning works, not a measurement of design quality.

**64g. Known and NOT fixed, recorded so it is not rediscovered.**
`FlowSampler.__init__` still defaults to `config_name="inference_ucond_notri"`
with nothing tying it to the checkpoint, so loading LD4 under the default
would silently reinstate `center_every_step: True`. m1 always passes the
motif config and asserts the result, so the hazard is closed where it is
used, not at the source. `motif_env`'s shim is also effectively dead for this
pipeline -- `motif_utils` takes atom indices from openfold directly, and the
shim only exists so `constants.py` imports -- and its permutation assert is
order-blind (multiset equality), so the hardcoded list being correct is what
makes it safe, not the assertion.
