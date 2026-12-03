# Shared experimental protocol — six-agent quality/diversity benchmark

Coordinator-owned. **Every agent reads this before writing code and does not
change it.** If something here is wrong, report it to the coordinator rather
than editing: silent divergence is what makes six agents' numbers
incomparable.

Branch `latent-knob` only. **`main` must remain untouched** (it sits at
`8fdc159`).

---

## 0. What is already established (do not re-derive, do cite)

Measured and committed earlier on this branch:

| fact | value |
|---|---|
| surface-hydrophobic deficit, composition-normalised (`surf_ratio`) | LD1 0.16 vs crystal 0.59, AFDB 0.65 |
| robustness of that deficit | 2.0–3.7x across 3 hydrophobic sets x 3 RSA cuts |
| P(largest exposed hydrophobic patch >= 6) | LD1 **0/30**, crystal 0.378, AFDB 0.656 |
| cause split (ProteinMPNN on the same backbones) | ~43% identity assignment, ~57% backbone |
| ProteinMPNN is NOT biased on natural backbones | 0.612 vs native 0.605 |
| exposed hydrophobics are enriched at functional sites | OR 2.385 [1.918, 2.925] |
| emergence along the trajectory | abrupt between t ~ 0.65 and 0.80 |
| `sc_scale_noise` 0.1 -> 1.0 | surf_ratio +0.326 [+0.251, +0.400], 6/30 patches>=6, p=0.0237 |

**Retracted, do not cite:** the rarity-grading correlation (rho = 0.821 was
induced by its own definition) and the earlier "89% assignment / 7% backbone"
split. See `EXPLORATORY-rarity-retraction.md`.

**Known from the literature, so NOT a contribution:** raising the inference
noise scale trades designability for diversity. Proteina's own authors state
low noise "oversamples the model's main modes". Any claim of novelty must beat
a *tuned* noise baseline, not the default.

---

## 1. Hardware and the compute lock

14 cores (10 performance), 36 GiB RAM, 60 GiB free disk. One machine, six
agents: **model execution must be serialised or it will thrash.**

Set `OMP_NUM_THREADS=6` and `MKL_NUM_THREADS=6` for any model run. At most
**two** concurrent model runs, via two lock slots.

### AMENDMENT 1 (coordinator, after Agent 2's measurements) — ESMFold is single-slot

Agent 2 measured **peak RSS 16.26 GB per ESMFold process**. Two concurrent
ESMFold runs would need ~32.5 GB of 36 GiB and a third would OOM — and an OOM
kill would destroy other agents' multi-hour runs, not just the offender's.

Therefore:
- **Only Agent 2 executes ESMFold**, and **never more than one process at a
  time.** It is the sole owner of refolding execution.
- Other agents do **not** call ESMFold. Save samples to your own
  `results/aN_samples.npz` keyed by (arm, seed, index) with `coords_ang` and
  `aatype`, and designability will be joined in by Agent 2.
- While an ESMFold process is live, the other lock slot may only be used for
  something light (FASPR, analysis). Not LD1 generation, which peaked at
  6.7 GB.

### AMENDMENT 2 — the designability budget

Measured cost: **35.3 s/sequence at L=128**, 79.9 s at L=200
(`s ~ 0.0070 * L^1.75`).

- **Primary** (scTM/scRMSD/pLDDT of ESMFold on the model's OWN sequence),
  all 5 arms x 24 proteins = 120 refolds ~ **71 min**. REQUIRED.
- **Secondary** (standard self-consistency: ProteinMPNN -> refold -> best
  scTM) at 8 sequences x 24 x 5 arms would be 960 refolds ~ **9.4 h**. That is
  not "minimal cost" and is NOT approved as specified. Reduced to:
  ~~4 sequences x 24 proteins x 3 arms~~ **SUPERSEDED by amendment 9g:
  2 sequences x 24 proteins x ALL 5 arms = 240 refolds**, budget-neutral and
  free of the post-hoc arm selection the 3-arm version smuggled in. Run only
  after the primary column is complete. If budget forces a cut, the secondary metric is
  dropped and that is reported, not silently reduced.

### AMENDMENT 3 — carry this caveat wherever scTM is quoted

The gate validated the pipeline on **natural** sequences (mean scTM 0.934
[0.873, 0.975], 11/12 >= 0.8; at L=128 mean 0.979, min 0.948). It does **not**
establish ESMFold's accuracy on **generated** sequences, which is a different
and unvalidated question. Any designability number for a generated arm inherits
that uncertainty. Also note mean pLDDT predicts scTM at r = 0.949 in the gate
set, so pLDDT is a usable cheap screen but not a substitute.

The single gate failure was 1D02 (scTM 0.627), MunI endonuclease crystallised
as a DNA-clamped dimer and refolded as a monomer — a biological mismatch, not a
pipeline bug.

The lock mechanism:

```bash
LOCKDIR=/private/tmp/claude-501/-Users-paulruiz-Documents-ML-Bio-294-project/09167c41-c4bd-452e-b62b-c40a175bbad5/scratchpad/locks
acquire() {  # usage: acquire <agent-id>; blocks until a slot is free
  mkdir -p "$LOCKDIR"
  while :; do
    for slot in a b; do
      if mkdir "$LOCKDIR/$slot" 2>/dev/null; then
        # SELF-DESCRIBING, parsed by key. Positional fields caused a real
        # near-miss: agents wrote "<id> <t>", "<id> <t> <pid>" and
        # "<id> <pid> <t>", so a positional reader took a TIMESTAMP for a PID,
        # found no such process, and would have broken two LIVE locks.
        printf 'owner=%s pid=%s t=%s\n' "$1" "$$" "$(date +%s)" \
          > "$LOCKDIR/$slot/owner"
        echo "$slot"; return
      fi
      own="$LOCKDIR/$slot/owner"
      # ORPHAN: directory created but owner never written (crash between the
      # two steps). The old code only stale-checked `if [ -f owner ]`, so this
      # blocked mkdir FOREVER.
      if [ ! -f "$own" ]; then
        sleep 2
        [ -f "$own" ] || { rm -rf "$LOCKDIR/$slot"; continue; }
      fi
      # parse by KEY, never by position
      pid=$(sed -n 's/.*[^a-z]pid=\([0-9]*\).*/\1/p;s/^pid=\([0-9]*\).*/\1/p' \
            "$own" 2>/dev/null | head -1)
      t=$(sed -n 's/.*[^a-z]t=\([0-9]*\).*/\1/p' "$own" 2>/dev/null | head -1)
      # PRIMARY test is LIVENESS, not age. A process killed by pkill, SIGKILL
      # or the OOM killer never runs its release, and waiting 60 min for a
      # corpse stalls everyone -- especially now that Agent 2 is the only
      # ESMFold executor, so one stuck slot blocks the critical path.
      # FAIL SAFE: break on liveness ONLY when the pid was parsed cleanly.
      # An owner file we cannot read is treated as LIVE and left to the age
      # rule -- breaking a lock we do not understand is far worse than
      # waiting, because it OOMs a live multi-hour run.
      if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
        rm -rf "$LOCKDIR/$slot"; continue
      fi
      # fallback, for an owner that is alive but wedged
      [ $(( $(date +%s) - ${t:-0} )) -gt 3600 ] && rm -rf "$LOCKDIR/$slot"
    done
    sleep 20
  done
}
release() { rm -rf "$LOCKDIR/$1"; }

# ALWAYS install this trap, or a killed run holds its slot:
#   SLOT=$(acquire agent3); trap 'release "$SLOT"' EXIT INT TERM
# `kill -9` cannot be trapped -- the PID liveness check above is what covers
# that case, which is exactly how the 8.5-minute stall below happened.
```

**AMENDMENT 7 — the lock had two bugs, both mine.** Agent 2 lost ~8.5 min
blocked on a slot held by its own `pkill`-ed smoke test: `pkill` bypasses
`finally: release()`, and the old 60-minute age rule would not have freed it.
Worse, that rule was guarded by `if [ -f owner ]`, so a slot directory left
*without* an owner file blocked `mkdir` permanently. Both are fixed above:
liveness (`kill -0`) is now the primary test and orphan directories are
reclaimed. **If you wrote your own lock helper, apply both fixes** — a killed
process currently costs everyone an hour, and the ESMFold slot is now a single
point of failure for the whole benchmark.

**AMENDMENT 11 — SLOT `a` IS RESERVED FOR ESMFold.** Agent 2 has now been
lock-blocked twice at 0% CPU while holding the column every other agent's
Pareto row depends on. Reserving a slot is the structural fix, since Agent 2 is
both the critical path and the sole ESMFold executor:

- **Slot `a`: ESMFold (Agent 2) only.** No other agent may occupy it. If no
  refolding is pending, it stays idle — idle capacity is cheaper than a stalled
  critical path.
- **Slot `b`: everyone else, one at a time.** Generation agents now share a
  single slot and must queue. This halves generation throughput on purpose.
- RAM check: ESMFold 16.26 GB + one LD1 generation 6.7 GB = ~23 GB of 36 GiB.
  Safe. Two generations plus ESMFold would not be.

Hold a slot only while a model is actually running. Analysis, writing and
reading need no lock. **Report your measured wall-clock per sample** — runtime
is one of the reported metrics.

## 2. File namespacing (prevents conflicting edits)

Agent N writes **only**:
- `scripts/aN_*.py`
- `results/aN_*.parquet` / `.csv` / `.npz`
- `AGENT-N-<topic>.md`

Never edit another agent's files, `laprot/*`, existing `scripts/*` that lack
your prefix, `PROTOCOL-benchmark.md`, or anything on `main`. If you need a
change inside `laprot/`, copy the function into your own script instead.
Reading anything is always fine and encouraged.

Commit your own files only, on `latent-knob`, message ending:
`Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>`

## 3. Fixed experimental design — identical for every agent

- **Seeds: 0, 1, 2.** Always all three. Matched across arms: arm A seed 1 must
  be compared against arm B seed 1.
- **Lengths: 128 primary.** 200 as a secondary check where budget allows.
- **n = 8 samples per (arm, seed) => 24 proteins per arm.** No arm is
  evaluated on fewer than 24.
- Reference populations already on disk: `data/crystal/*.pdb` (experimental),
  `data/structures/*.pdb` (AFDB, filter mean pLDDT >= 80),
  `data/crystal_raw/*.pdb` (raw, with ligands and all chains),
  `results/knob_samples.npz` (the cached 80-sample LD1 bank).
- Uncertainty: **protein-level bootstrap, 4000 draws**, percentile CIs.
  Residues within a protein are not independent — never bootstrap residues.
- Multiple comparisons: Bonferroni over the number of arms compared against
  the baseline. State the corrected alpha in your output.

### AMENDMENT 4 (coordinator, after Agent 1's literature verdict) — B3 IS DEAD AS A NOVELTY CLAIM

Agent 1's review found our proposed intervention already published. **Nobody
may describe training-free physical guidance on decoded structures as our
contribution.** Full detail in `AGENT-1-literature.md`; the load-bearing
citations:

| prior work | what it already does |
|---|---|
| **GOLD** (Si et al., arXiv:2610.22992, NeurIPS 2026 Spotlight) | *our exact proposal*: training-free gradient guidance decoding sequence + side-chain geometry to structures during sampling, `s̃ = s − γ∇_z E`, `E_clash = ½Σ max(0, τ−D_ab)²`. For RNA inverse folding. Pre-reports our failure mode: dominant clash weight "can distort the latent manifold". |
| MPGD-LDM (ICLR 2024), Universal Guidance §4.1, FreeDoM, PSLD | the generic recipe, published 4x since Feb 2023; MPGD-LDM Alg. 2 is our update rule line-for-line |
| ProtScape | the decoder-Jacobian pullback `∇_z U = J_dec^T ∇_x U(g_dec(z))` with AMBER14/OpenMM |
| Yim et al. (arXiv:2504.09374) | guides a protein latent diffusion model via the decoder's output on the denoised latent |
| **ProteinZen** (La-Proteina's direct predecessor) | wrote "a clash loss on decoder outputs" down as **future work** |
| Proteina-Complexa (ICLR 2026 Oral) | reuses La-Proteina's AE unmodified and chose **gradient-free** search |

Three independent results predict our family LOSES, which is why B3 is demoted
to a comparison arm and **projection becomes the primary proposed arm**:
Diffeomorphic Optimization (arXiv:2607.00947) finds base-space optimisation
with real Rosetta energy "significantly outperforms guidance" and that guidance
"can pull trajectories off manifold"; Inference-Time Projection / AtomSteer get
physical validity with "no network evaluations, gradients, or importance
sampling"; ConfDiff abandoned OpenMM energy guidance for "significant numerical
volatility".

**Our diagnostic finding also shrank.** La-Proteina's **own Appendix J.4**
reportedly already contains composition drift vs UniProt and the temperature
trade-off, with co-designability **90% → 54% → 11%** as the knob rises toward
UniProt-matching composition — i.e. "noise recovers diversity at a cost" may be
the authors' own published result. **Ovo** (*Commun. Biol.* 2026) already
measured the hydrophobic-patch surface deficit in de novo designs **and argued
it is a virtue**, which is a direct counter-position to our framing and must be
stated at full strength, not buried. Rosetta's `hpatch` (2012) is our patch
metric's ancestor, where the classical failure was patches *too large*.
**A-CODE** (arXiv:2605.03360) claims La-Proteina "has an inductive bias towards
more frequent amino acids" — the published mechanistic version of our
diagnosis. Agent 1 is verifying A-CODE and J.4; treat our diagnostic novelty as
**unresolved** until that lands.

Claimed survivors, pending that verification: burial-*stratified* composition
(not plain composition), the patch-**size** statistic on an all-atom generator
(verified absent from SHAPES, Protein FID, Scaffold-Lab, Proteina's own
metrics, and the 13-model GPB 2026 benchmark), the direction of the effect, and
chemical-diversity guidance.

Also: **Reidenbach et al. (arXiv:2512.01976) retrain La-Proteina for +54%
diversity and +27% co-designability.** We cannot run it, and it must be
acknowledged as the "why not just retrain" answer from the model's own authors.

**Metric warning:** Foldseek `alntmscore` was buggy before v10 and
La-Proteina's Appendix J.1 is titled "Novelty Results with Newer Foldseek
Version". Any TM-based diversity number quoted from a pre-v10 paper is suspect.

## 4. The benchmark arms (coordinator assembles; agents feed them) — REVISED

| arm | definition | owner |
|---|---|---|
| **B0** default | shipped settings, `local_latents.sc_scale_noise = 0.1` | Agent 3 |
| **B1** tuned noise | best independent backbone/latent noise found by sweep | Agent 3 |
| **B2** high noise + established refinement | B1-or-higher noise then FASPR/SCWRL/Rosetta | Agent 5 |
| **B3a** high noise + **closed-form projection** | projection on the decoded predicted clean structure, no decoder backward pass. **Now the primary proposed arm** | Agent 4 |
| **B3b** high noise + gradient guidance | demoted to a COMPARISON arm, sized minimally: does the gradient buy anything over B3a at matched compute? | Agent 4 |
| **B4** literature baselines | ProteinMPNN plain redesign; compute-matched best-of-N; FK/SMC steering on the identical objective (the only arm that isolates what the *gradient* buys); Temporal Score Rescaling; Particle Guidance (ICLR 2024 — verified never applied to protein structure generation, needs no decoder, and targets mode coverage, which is our actual problem) | Agents 1, 3, 4 |

Agent 1 demoted the amino-acid-composition-bias sub-arm: Goverde et al.
(*Nature* 630) found a sampling-time composition bias "improved solubility
slightly, however the number of successful designs generated was low" — which
is also a warning against our own temptation to force natural frequencies.

Our existing greedy chi1 repacker (`scripts/baseline_repack.py`) is the **weak**
baseline, included for reference only — it is already known to destroy H-bonds
(-42%) and salt bridges (-37%).

### AMENDMENT 6 (coordinator, after Agent 1's primary-source reads) — THE GOVERNING CLAIM

Agent 1 read A-CODE, La-Proteina Appendix J.4, Reidenbach et al. and Ovo in
full. Verdict: **2.5 of 4 claimed survivors stand.** Not a duplicate, but a
much smaller, measurement-shaped paper. Everything below is binding.

**THE CLAIM, and every clause is load-bearing:**

> The composition skew that La-Proteina's own authors and A-CODE both report
> **globally** is **burial-structured**, and its sharpest consequence is the
> near-total absence of spatially clustered **exposed hydrophobic patches** —
> enriched **1.6x [1.363, 1.872] at annotated functional sites** — in **unfiltered**
> unconditional output.

Drop *burial-structured* and A-CODE has it. Drop *unfiltered* and J.4 and Ovo
both have a version. Drop *functional sites* and Ovo's developability argument
wins the framing outright. Nobody states this claim with a clause missing.

**`sc_scale_noise` IS La-Proteina's published eta.** Not an analogue: §3.4
defines eta scaling the stochastic term `sqrt(2*beta(t)*eta)dW`, and
`rdn_flow_matcher.py:370` computes `std_eps = sqrt(2*gt*sc_scale_noise*dt)`.
The knob we have been turning is theirs, and J.4 already sweeps it.

What J.4 does and does not do, which is what keeps our correction result alive:
- It raises `(eta_x, eta_z)` **jointly** to (0.5,0.5) and (0.9,0.9), 1000
  samples at L=100, co-designability **90% -> 54% -> 11%**, composition moving
  toward **UniProt**. They call it *"a positive outcome"* — framed as a
  feature, not a defect.
- **Table 1 never sweeps eta_z.** Every La-Proteina row pins **eta_z = 0.1**
  and varies eta_x only (co-designability 68.4 -> 60.6 -> 53.8, diversity
  206 -> 198 -> 180: more noise lowers *both*). Our latent-only sweep to
  eta_z = 1.0 is **outside their reported range in both respects**.
- **No hydrophobicity, burial, SASA or surface composition appears anywhere in
  Appendix J.**
- **CITATION CAUTION:** J.4's 90% contradicts Table 1's 68.4/75.0 while
  claiming the same samples. **Do not cite the 90% as headline
  co-designability.** Cite the trend; use Table 1 for absolutes.

**FILTERED vs UNFILTERED IS NOW MANDATORY.** J.4 and Table 1 both measure
**co-designable (filtered)** samples; all of ours are **unfiltered**. That
distinction is one of the four load-bearing clauses, so it must be measured,
not asserted. Every headline patch metric must be reported **twice**: on the
full sample, and on the **co-designable subset** (defined by Agent 2's
designability column). If the deficit vanishes on the co-designable subset, our
practical claim collapses, because practitioners filter — and we must find that
out ourselves rather than have a reviewer find it.

**AGGREGATION IS NOW A FIRST-CLASS RESULT, not a caveat.** Ovo (*Commun. Biol.*
2026, PMC13658209) is experimentally anchored and argues the deficit we measure
is a **virtue**: its hydrophobic-patch descriptor is defined with *"elevated
values indicating higher aggregation and insolubility risk"*, low values are
colour-coded *"optimal"*, its 361 accepted designs show *"lower fractions of
hydrophobic-patch surface area"* under *"similarity to well-behaved natural
proteins"*, and Hydrophobic SAP correlates with HIC retention on clinical mAbs
at **Spearman rho = 0.58**. BindCraft defaults to **SolubleMPNN** to strip
non-interface hydrophobicity. **The suppression we measured is in part the
field's intended behaviour, with wet-lab support.**

What survives it, and it is narrow: Ovo measures **area on 361 ACCEPTED
designs** (*"only ~0.1-1% of RFdiffusion outputs are accepted"*) from pipelines
built to minimise that very quantity — a filtered population, not a generator's
distribution. And Ovo's claim is **monomeric developability** where ours is
**functional capability** (our OR 2.385 at functional sites). Any patch-recovery
number must appear in the **same table** as the aggregation proxy, citing Ovo's
rho = 0.58 as why the proxy is taken seriously.

**Reidenbach et al. (arXiv:2512.01976)** report no surface metric at all. Since
they train on ProteinMPNN sequences, which over-represent charged E/K — a
*surface* phenomenon — training on them should **amplify** our deficit. That is
a testable prediction we cannot run, and must be stated as such, not as a
result.

**EXPECTED OUTCOME, stated in advance so we do not drift toward rescuing a
method:** the most likely honest result of this benchmark is that **no novel
method wins** and that a tuned existing baseline (eta_z, or ProteinMPNN
redesign) already sits on the frontier. The benchmark is designed to establish
that cleanly. Per the brief, that is a success, and we abandon rather than
publish a duplicate.

## 5. Metrics — one definition each, no re-invention

Reuse these implementations; do not write a second version of a metric that
already exists:

| metric | definition / source |
|---|---|
| **designability (primary)** | scTM + scRMSD of ESMFold(**the model's own sequence**) vs the generated structure, plus mean pLDDT. Agent 2 owns the pipeline. |
| designability (secondary) | standard self-consistency: ProteinMPNN(8 seqs) -> refold -> best scTM vs generated backbone |
| hydrophobic patches | `scripts/diag_hydrophobic_patches.py`: RSA >= 0.25, CB-CB <= 8 A single linkage. Primary: **P(largest >= 6)**; also patches>=3, exposed-hyd SASA |
| `surf_ratio` | P(hyd \| RSA>0.5) / own hydrophobic fraction, as `scripts/exp_correction_noise.py::measure` |
| chemical diversity | chi1 entropy, rotamer-state TVD vs AFDB, within-well sd — `scripts/audit_structural.py` |
| sequence–structure compat. | burial/hydrophobicity odds ratio (RSA<0.25), and MPNN recovery of the model's own sequence |
| clashes | non-bonded heavy-atom pairs < 2.2 A per residue, excluding \|i-j\|<=1; plus near-clash at 3.0 A |
| H-bonds / salt bridges / buried unsatisfied polar | `scripts/audit_structural.py` (3.5 A / 4.0 A / RSA<0.25) |
| covalent geometry | CA-CA consecutive distance mean+sd; bond/angle/omega deviation |
| **aggregation risk** | **Spatial Aggregation Propensity (SAP)**, Chennamsetty et al. 2009 — hydrophobicity-weighted SASA within a sphere, the descriptor Ovo validates against HIC retention at rho = 0.58. Plus total exposed hydrophobic SASA and largest patch area in A^2. Agent 5 owns it. First-class result, reported in the same table as any patch recovery. |
| runtime | wall-clock seconds per sample, **including** decode/differentiation/refinement overhead |

`MAX_ASA` is the Tien et al. 2013 **theoretical** Gly-X-Gly scale, so RSA > 1
is legitimate. Pi-periodic chi2 (ASP/GLU/PHE/TYR) is folded into [-90, 90).

## 6. Pre-registered gates and success criteria

**Validity gates — an arm failing ANY gate is reported as failed and its
headline metric does not count, however good it looks:**

- **V1' (REVISED, amendment 14a) CA-CA consecutive, CHAIN BREAKS EXCLUDED
  (drop steps > 4.5 A): mean in [3.74, 3.86], sd <= 0.14 A.** The old bound
  (mean [3.75,3.85], sd <= 0.10) rejected **26.7% of real crystals** and had a
  **35.4% chance of failing our own crystal reference arm**. Bounds are now the
  observed real range over 180 proteins; rejection 0.0% crystal / 0.0% AFDB /
  0.0% generated, with detection power unchanged (6/6 pathologies, including
  0.5 A jitter at median sd 0.522).
- **V2' (REVISED, amendment 14b) clashes <= 0.10 per residue, EXCLUDING SG-SG
  pairs.** Disulfides are **97.8%** of all "clashes" the old gate counted in
  crystals and **100%** in AFDB: an SG-SG bond is 2.05 A and its cysteines are
  far apart in sequence, so it evades the `|i-j| <= 1` filter and lands under
  2.2 A. **Report `clash30` (3.0 A near-contacts per residue) beside it** —
  2.2 A detects only gross interpenetration, since C-C vdW contact is ~3.4 A.
  Natural calibration: p99 0.801, max 0.938.
- V3 Rg/L^0.38 in **[1.90, 3.00]** (WIDENED — see amendment 5)
- ~~V4 mean RSA in [0.20, 0.45]~~ **DROPPED (amendment 14c).** It is a length
  gate wearing a burial label, and it is **circular**: it moves when residues
  are relabelled with the geometry held fixed.
- V5 n >= 24 proteins actually measured
- **V6 peptide bond C(i)-N(i+1): mean in [1.30, 1.36] A over bonds BELOW a
  2.0 A chain-break cut, and >= 95% of bonds within 0.1 A of 1.329 A.**
  MANDATORY for any arm that moves coordinates. The break cut is Agent 5's fix
  (amendment 13c): without it, V6 rejects four real crystals, where a single
  chain-junction C-N distance of 5-8.8 A drags the mean while every actual
  peptide bond is ideal. V1-V4 had no covalent-geometry test at all, so an arm
  could pass every gate while shredding the backbone — Agent 4's first
  projection did exactly that: excellent clash numbers with **69% of peptide
  bonds more than 0.1 A from ideal**, because constraining CA-CA alone leaves
  C-N free. The fix is to interleave the CA-CA and C(i)-N(i+1) constraints
  rather than applying them in sequence (achieved C-N sd 0.005,
  CA-CA 3.816 +/- 0.022).

### AMENDMENT 5 (coordinator, after Agent 5) — THREE CORRECTIONS, TWO OF THEM MINE

**5a. Gate V3 was miscalibrated and is now [1.90, 3.00].** Agent 5 found my
original window `Rg/L^0.38 <= 2.45` **rejects real AFDB structures**: 30 AFDB
models at pLDDT >= 80 sit at **2.734**. The old gate tested "as compact as LD1
output", not "protein-like", and would have failed an arm that legitimately
decompacted — which is precisely the direction a diversity-recovering
intervention moves. Calibration: generated 2.08-2.13, crystal 2.332, AFDB
2.734, and incoherent 25-step noise 3.288. Garbage is still caught, by V1/V2
(the 25-step case has CA-CA sd 6.29), so V3 does not need to do that job. No
result so far is affected; the gate was simply unsafe for future arms.

**5b. `P(largest patch >= 6)` is threshold-fragile and must now be reported
with a k-sweep.** Every arm's distribution sits near 5, so a small shift in
mean RSA flips proteins across the k=6 boundary. Agent 5 demonstrated this
concretely: `high-noise + Rosetta` reaches **9/30 vs 0/30, Fisher p = 0.0019**,
beats the corrected alpha, and passes every validity gate — i.e. **it passes
our pre-registered primary test** — and it is nevertheless an **artifact**. It
separates from unrefined high noise *only* at k=6 and is identical at k=4, 5,
7, 8; mean largest patch moves +0.200 [-0.133, +0.600]; Rosetta inflates mean
RSA by +0.009, and it does the same to *crystals* by more (+0.014 RSA, +102 A^2
exposed hydrophobic SASA). **Any arm reporting P(largest >= k) MUST report
k = 4,5,6,7,8 beside it.** An effect at a single k is an artifact until shown
otherwise. This is the single most important methodological lesson of the round:
passing a pre-registered gate is necessary, not sufficient.

**5c. Arm B2 is DEGENERATE on the primary metric: B2 == B1 for designability.**
Repacking cannot change designability as we measure it, because scTM/scRMSD are
computed on **CA coordinates** and residue identity is fixed by construction.
Measured max CA displacement: **5e-4 A** (PDB rounding) for FASPR and Rosetta,
**0.0** for the greedy repacker. So Agent 2 must NOT spend refolds on B2 — the
number is known in advance to equal B1's. Report it as structurally identical,
never as an independent tie.

**Agent 2's pipeline gate (blocks all designability claims):** the refolding
pipeline must be validated on >= 10 known structures and reproduce
scTM >= 0.8 against the deposited coordinates for their own sequences. If this
fails, designability is **not reported at all** — clash counts are NOT a
substitute.

**SUCCESS CRITERION (the user's, and it is strict):** a measurable improvement
in the quality–diversity trade-off over the **strongest existing baseline**,
not over default La-Proteina. Concretely, an arm wins only if it **Pareto-
dominates** the best baseline:

1. designability not worse — its scTM CI lower bound >= the baseline's scTM
   point estimate; **and**
2. a diversity metric strictly better — P(largest >= 6) by Fisher exact, or
   chi1 entropy by bootstrap, with the CI excluding the baseline at the
   Bonferroni-corrected alpha; **and**
3. all validity gates V1-V5 pass; **and**
4. runtime overhead reported honestly.

**Abandonment rule:** if a tuned existing method (noise, FASPR, MPNN) achieves
the same frontier, say so explicitly and abandon the proposed method. A
rigorous negative result is the expected outcome and is worth more than a
confounded positive one.

**Exploratory vs final:** tuning happens on **seed 0 only**. Final numbers are
computed on **all three seeds** with the configuration frozen beforehand.
Record the frozen config in your write-up before reporting final numbers. Do
not select metrics or thresholds retrospectively.

**Aggregation caveat the user requires:** explicitly test whether recovering
exposed hydrophobic patches raises aggregation risk. Do not assume matching
natural frequencies is beneficial.

### AMENDMENT 8 (coordinator, after Agent 4) — MECHANISM: WHY GUIDANCE CANNOT FIX THIS

Agent 4's three feasibility gates all PASS, and the two **negative** results are
worth more than the positive one. Both are structural facts about La-Proteina,
not tuning outcomes, and together they explain the mechanism of failure the
brief asked for.

**The identity channel is effectively non-differentiable.** The decoder's
sequence head is **saturated**: top1-top2 logit margin ~16, softmax max-prob
**1.000000** at every residue. A softmax-hydrophobicity objective therefore has
gradient norm **9e-6** and changes the objective by *exactly* 0.0000. Only the
raw logit margin is usable at all, and flipping identities needs a **~20%
relative latent displacement** (26/128 flips, 41 -> 63 hydrophobic, clashes
still passing V2; at 42% displacement clashes fail V2) — **two orders of
magnitude more than one guidance step delivers**. Since ~43% of our deficit is
the identity/assignment term, **gradient guidance structurally cannot address
that component.** This is the single cleanest mechanistic result of the round.

**In-loop projection cannot persist, because the overlap is not in the CA
trace.** `abs_coors: False` means every atom is `offset + CA`, so translating a
CA moves its whole residue rigidly with an **exact identity Jacobian** — a
closed-form steric correction writes straight onto `bb_ca` with no gradient and
no re-encoding, at **15 ms/protein** (~2300x cheaper than guidance), giving
83-94% fewer clashes, *better* covalent geometry, and no diversity cost. But
**re-decoding with the corrected CA returns 110% of the clash reduction**
(0.0533 -> 0.0183 -> 0.0567), because the steric overlap lives in the
side-chain conformation carried in `local_latents`, not in the CA trace, and
0/100 identities change. So CA projection is **post-processing, not a
sampling-time method**, and belongs beside Agent 5's repackers.

**Two trajectory bounds, both now binding.** Guiding on the noisy `x_t` is
invalid as warned — at t=0.158 it decodes to CA-CA 3.32 A, sd 0.72, **3.9
clashes/residue**, against the clean prediction's 3.74 / 0.059 / 0.211. But
there is also an **unanticipated lower bound**: before **t ~ 0.04 the *clean*
prediction is a collapsed blob** (CA-CA 0.41 A — it is the conditional mean).
Any intervention window must start at **t >= 0.15**.

Measured overhead for gradient guidance is **1.81x**, not the 10-100x feared,
because the decoder is cheaper per step than the flow network. Cost is
therefore not the reason to reject it; the saturated identity head is.

Implementation notes worth keeping: autograd must call
`ae.model.decoder(...)` directly, bypassing the `@torch.no_grad()` wrapper, and
verifies against `laprot.jacobian.latent_jacobian` at **cos sim 1.000000**.
Finite differences are not a fallback at 149 s per gradient (~500x slower). One
trap: comparing unmasked decoder output against `latent_jacobian` disagrees by
**74x**, because `Autoencoder.decode` applies the atom mask and the raw decoder
does not.

### AMENDMENT 9 (coordinator, after Agent 6's audit) — BINDING CORRECTIONS

Agent 6 reproduced our headline numbers with its own parser, SASA, Tien table,
clustering and bootstrap. **Exact agreement** on `P(largest >= 6)` =
0.0250/0.3778/0.6556, `surf_ratio` = 0.1906/0.5920/0.6496 (under 3 burial
definitions x 3 hydrophobic sets), and the noise effect 6/30 vs 0/30
p = 0.0237. It also caught a bug in **its own** code before reporting
(openfold `aatype` is three-letter alphabetical, not one-letter; the scrambled
version produced a plausible `surf_ratio` of 0.383 against a truth of 0.159),
and it reports three of its own pre-stated attacks as **refuted**. Its seven
controls were committed with directions pre-stated at `7c3aad5`, before
measurement, so the ordering is checkable.

**9a. ONE CANONICAL B0 BANK — fix this before any Pareto plot.** There were
**two**: Agent 2 scored designability on `results/correction_samples.npz` B0
while Agents 3 and 5 scored diversity on `results/a3_samples.npz` B0. The
Pareto comparison would have been assembled from **different proteins**, which
is the kind of error that produces a confident wrong frontier.
**CANONICAL = `results/correction_samples.npz` B0** (30 proteins, seeds 0/1/2,
L=128): it is the basis of every number we have published, and designability is
already running on it. Agent 3's sweep remains **exploratory** — it selects the
B1 configuration, and the chosen config is then regenerated and measured on the
canonical footing. Every benchmark metric for a given arm must come from the
same protein set, and each arm's table row must name its bank.

**9b. The deficit is 60% PLACEMENT, not identity assignment.** This supersedes
"a count deficit, not a placement deficit", which is **contradicted**. LD1's
*polar* residues at backbone-exposed positions reach RSA > 0.5 at **0.542**
(crystal 0.524) while its *hydrophobics* reach **0.193** (crystal 0.386). It is
not attenuation — CB-neighbour burial has the same dynamic range and still
gives 2.51x vs 3.63x — and not a rotamer error, since FASPR and PyRosetta
(validated at chi1 0.835/0.838) move `surf_ratio` by only +0.002 and -0.010.
This also identifies the residual our fixed-backbone section left "not yet
identified". **Consequence for Agent 4:** placement is continuous geometry
carried in `local_latents`, unlike identity, whose head is saturated — so the
larger share of the deficit is, in principle, the differentiable part.

**9c. "The backbone is the larger cause" is UNSUPPORTED.** The split is
**43.5% [32.3%, 57.1%]**, which includes 50%, and it moves between 31% and 55%
across unregistered choices of reference and MPNN temperature. State it as
**indistinguishable from an even split**, never as "backbone dominates".
Separately, a real bug: `exp_fixed_backbone.py::ci` bootstraps 160 rows from 40
proteins, violating its own gate G3, so **every MPNN CI is 1.6-1.8x too
narrow**. Must be fixed before any MPNN interval is quoted.

**9d. The functional-site OR is 1.600 [1.363, 1.872], not 2.385.** Mantel-
Haenszel over all 123 proteins. The inflation came from the
arithmetic-mean-of-ratios estimator, **not** from dropping zero cells
(1.627 vs 1.600). **The direction survives.** The governing claim in amendment
6 is updated accordingly. Relatedly, **87% of "functional patches are bigger"
is induced** by the rule that a patch counts as functional if *any* residue
touches an annotation — so that sub-claim is mostly artifact and must not be
used to justify k = 6.

**9e. THRESHOLD-FREE REPORTING IS NOW PRIMARY.** Our k = 6 result
(p = 0.0237) **fails the benchmark's own corrected alpha of 0.0125** for 4 arms
against baseline. Rather than switch to k = 5 after seeing the data — which is
exactly the retrospective selection the brief forbids — the headline becomes
the **threshold-free mean largest-patch size plus the full k = 3..10 sweep**.
This is defensible because Agent 6 found the population deficit significant at
**every** k from 3 to 10 (Fisher 3.9e-16 to 3.6e-02) *and* on the
threshold-free mean. Report that k = 6 was our original pre-registration and
that it is the **weakest** point of the effect (the noise effect is p = 2e-04
at k = 5); do not quietly promote k = 5.

**9f. Agent 5's Rosetta arm: right conclusion, wrong diagnosis.** It is a
**comparator error, not a threshold error.** Its 9/30 vs 0/30 was against
**B0**; against its own matched control (high-noise, no refinement) it is
**9 v 6, p = 0.552, significant at no k**. Every arm must be compared against
its own matched control, not against B0, whenever the question is what the
refinement step adds. Amendment 5b's k-sweep requirement stands regardless.

**9g. Secondary-metric asymmetry — accepted and fixed.** Selecting the 3 arms
after seeing primary results is retrospective selection. Agent 6's fix is
budget-neutral: **2 sequences x 24 proteins x 5 arms = 240 refolds**, all arms,
no post-hoc selection. Supersedes amendment 2's 4 x 24 x 3.

**9h. Bugs to fix, measured impact small but must be corrected:** the MPNN
arm's RSA mixes LD1's SASA with MPNN's denominator (coordinates agree to
0.0e+00 yet mean RSA differs by +0.0305 — and this flatters the **baseline**,
so the "MPNN is not biased" conclusion is safe and if anything understated);
an `or True` precedence bug making an atom filter a no-op (<= 1.2% SASA on
13/140 entries); an unpaired test used on paired arms, costing real power
(0.0625 vs 0.2373); half of V1 untested in the older scripts (passes anyway).

**Refuted attacks, recorded because a negative control that fires is evidence:**
the burial confound explains **none** of the functional claim (ratio 1.007
[0.994, 1.021]); the pLDDT->scTM correlation is **not** leverage-driven
(r = 0.857 among the 10 passing structures alone); and the MPNN denominator
bias runs **opposite** to prediction.

### AMENDMENT 10 — THE FRONTIER, MEASURED (Agent 2, canonical bank)

Both reference arms are now measured on the canonical bank
(`correction_samples.npz`, seeds 0/1/2, L=128, n=30 each):

| arm | scTM mean [95% CI] | median | scRMSD (med) | pLDDT | % pLDDT>=70 |
|---|---|---|---|---|---|
| **B0** default (eta_z 0.1) | **0.933** [0.882, 0.970] | 0.976 | 0.72 A | 84.4 | **93%** |
| **high noise** (eta_z 1.0) | **0.791** [0.724, 0.851] | 0.850 | 3.93 A | 69.6 | **53%** |

**The CIs do not overlap** (B0 lower bound 0.882 > high-noise upper bound
0.851), delta ~ **-0.142**. So the noise increase that buys `surf_ratio`
**+0.326** and 6/30 patches >= 6 costs **0.142 of scTM**. The trade-off is real,
significant, and — per amendment 4 — **literature-known and not a
contribution**. B0 sits near ceiling (median 0.976), so this is the bar.

**THE DECISIVE OPEN QUESTION.** Only **53%** of high-noise proteins clear
pLDDT >= 70, against **93%** of B0. Our patch gain is measured on
**unfiltered** output. So: **are the 6 patch-bearing high-noise proteins the
same proteins that fail the confidence filter?** If they are, the gain
evaporates for any practitioner who filters — and practitioners filter, which
is the whole force of Agent 1's unfiltered clause and of La-Proteina's own
co-designable-only reporting. If they are not, we have a real practical claim.
This is a cheap join on two columns we already have and it is now the single
highest-value computation left in the project. Whichever way it comes out, it
is reported.

**pLDDT transfers to generated sequences** (r = 0.883 on B0 vs 0.949 on the
natural gate set), so the screen is legitimate here — a question Agent 2 had
explicitly refused to assume from the gate alone.

**Alignment robustness settled.** Under forced residue pairing the arm
headlines barely move (B0 0.9335 -> 0.9319; high noise 0.7909 -> 0.7784). The
single register-shift outlier above 0.05 is high-noise seed 1 #4, already a
failure at scTM 0.447, so it inflates nothing. "B0 is bimodal" is **retracted**:
deciles run 0.783 -> 0.989 with IQR ~0.022, i.e. unimodal and tight with a
~13% failure tail; the gap that triggered the label sat between the two lowest
values, at 3% of the mass.

### AMENDMENT 12 — THE PATCH GAIN SURVIVES FILTERING (the claim holds)

The decisive join from amendment 10 is done, and it falls **in the claim's
favour**. This was the test most likely to sink the practical result.

| filter | delta surf_ratio [95% CI] | n (HN vs B0) |
|---|---|---|
| unfiltered | **+0.326** [+0.253, +0.397] | 30 vs 30 |
| scTM >= 0.8 | **+0.316** [+0.219, +0.413] | 18 vs 26 |
| pLDDT >= 70 | **+0.310** [+0.207, +0.416] | 16 vs 28 |

**~95% of the effect is preserved under both pre-registered filters, and all
three CIs exclude zero.** Mean largest patch goes +2.80 unfiltered to **+3.09**
under scTM >= 0.8 — it *increases*. At the contested k=6, 6/30 vs 0/30
(p = 0.0237) becomes **5/18 vs 0/26** co-designable (**p = 0.0079**): the
proportion rises from 0.20 to 0.28 and the test strengthens. **B0 stays at
exactly 0 for every k >= 5 under every filter**, so the qualitative contrast is
filter-robust, not threshold-dependent.

Contingency, of the 6 patch-bearing high-noise proteins: **5/6 pass
scTM >= 0.8** (CP [0.359, 0.996]) against a 0.600 base rate — patch-bearers
pass *more* often (odds 4.23); 3/6 pass pLDDT >= 70 against 0.533,
indistinguishable (odds 0.85). Mechanism is near-zero coupling: largest patch
vs scTM Spearman **+0.099** (p=0.60), vs pLDDT +0.118 (p=0.53), surf_ratio vs
scTM -0.133 (p=0.48).

**The honest limit, which must travel with this result.** The thresholded cells
are 5 and 3 — single digits, **underpowered**, and their Fisher nulls (p=0.357,
p=1.000) are **not evidence of absence**. The conclusion rests on the
**continuous** metrics, which are the well-powered part. The permitted wording
is: *"no evidence the gain is confined to the low-confidence tail, and the
continuous effect is quantitatively preserved"* — **not** "proven independent of
designability".

So the practical claim is: **the suppression is recoverable by a one-line
existing knob, the recovery survives co-designability filtering, and it costs
0.142 of scTM.** Whether that trade is worth making is the Pareto question, and
whether it beats the strongest existing baseline (B4/MPNN) is still open.

### AMENDMENT 13 (Agent 5) — SAP, THE REAL COST, AND A CONFOUND

**13a. AGGREGATION: no arm leaves the natural range.** SAP (Chennamsetty 2009)
implemented and validated on 7 controls — exposed-position mutation to LEU/PHE
raises it (+1.535/+1.485), to SER/ASP lowers it (-0.425/-0.748), FASPR on the
native sequence moves it ~0 (-0.013). Two added controls mattered: **SAP is
length-independent** over L=56-307 (rho +0.095, p=0.62), without which every
cross-population row would have been confounded (our arms are L=128, crystals
average 169); and the per-residue scale matches the published range.

| arm | mean largest patch | SAP_max | natural range [0.143, 1.433] |
|---|---|---|---|
| B0 | 1.53 | 0.187 | inside |
| high (eta_z 1.0) | 4.33 | **0.597** | inside, **below crystal** |
| bb1.0/lat0.5 | 9.62 | 1.095 | inside (n=8, underpowered) |
| crystal / AFDB | 5.53 / 8.67 | 0.667 / 0.928 | — |

Not an insensitive metric: rho(largest patch, SAP_max) = **+0.701, p=6e-20**.
The recovery fits because the natural range is genuinely wide. **Two limits that
must not be softened:** the bb1.0 CIs cross the ceiling at n=8, and "inside the
natural range" is **not** "optimal for a therapeutic" — Ovo's rho=0.58 is on
clinical mAbs *selected* for developability, so its antibody argument is
**narrowed, not refuted.**

**13b. THE REAL COST IS YIELD, AND IT BELONGS IN THE ABSTRACT.** The patch
recovery survives filtering unchanged (+2.800 [+1.967, +3.634] unfiltered,
+3.280 [+2.033, +4.538] co-designable), but **co-designability falls
86.7% -> 48.3%**. That is a stronger practical objection than either the patch
or the SAP numbers: the honest headline cost of the knob is that **the yield of
usable designs nearly halves**, not that mean scTM drops 0.142. Report it that
way.

**13c. THE PATCH METRIC IS CONFOUNDED BY COMPACTNESS — Rg IS NOW MANDATORY
BESIDE IT.** rho(Rg, largest patch) = **+0.711** across 60 natural proteins, at
5.67 patch residues per unit Rg — **a confound larger than the effect under
study.** Adjusted for it: the deficit is **not** an artifact (B0 sits
**-3.22 [-3.65, -2.74]** below the natural trend at its own Rg); **latent noise
reaches the natural trend WITHOUT decompacting**; but **backbone noise inflates
the metric through geometry** — bb1.0/lat0.1 is the *worst* arm in the table
despite being the most expanded. **Anyone quoting a bb* arm's patch numbers
must print Rg beside them.** This also sharpens why the latent-only axis is our
defensible one: it is both outside La-Proteina's Table 1 and the route that
does not cheat via expansion. Note my V3 widening (amendment 5a) is what admits
these arms at all.

**13d. MY GATES ARE THE WEAK POINT: VALIDATE ALL OF THEM AGAINST REAL PROTEINS.**
**Two of six gates have now failed against the natural population** — V3
rejected AFDB (amendment 5a), V6 rejects four real crystals (fixed above). Both
were mine, and both failed the same way: calibrated against generated output
rather than against real structures. **V1, V2 and V4 must now be checked the
same way**, by running them over the crystal and AFDB populations and reporting
what fraction of real proteins each rejects. A gate that fails real proteins is
not conservative, it is wrong, and it silently biases against exactly the arms
that move toward nature.

**13e. The 15 ms CA operator is NOT a general refiner.** It beats FASPR on
clashes (-87% vs -75%) but **cannot change an internal bond angle** (10.91 deg
unchanged, vs FASPR's 4.23) and costs **-21.6% of H-bonds** against FASPR's
-4.7%. Mechanism measured: its 3.4 A clearance threshold sits **above** a
hydrogen bond's 2.8-3.2 A, so **92.7% of H-bonded pairs are targeted and 15.1%
broken.** This **corrects Agent 4's prediction** that the operator cannot cause
such losses — that conflated intra-residue geometry with inter-residue
contacts. On real crystals it makes clashes **+382% worse**: it is safe only
where close contacts are genuine errors, i.e. not as a refiner.

**13f. The Rosetta correction is enforced in code, not just in prose.** The B0
gap is now printed decomposed into noise and paired-refinement terms:
**Rosetta's refinement contributes +5.6% of the gap, indistinguishable from
zero.** Two independent confirmations of fragility: re-seeding the packer alone
moves P(>=6) by one protein in ten, and seeded Rosetta gives **8/30** rather
than the original 9/30.

### AMENDMENT 14 (Agent 6) — MY VALIDITY GATES, REBUILT

Three of six gates were wrong, all three mine, and the audit found a single
shared cause. Adopted in full.

**14a. V1 was the worst of them.** It rejected **26.7% of real crystals**
(25.6% on the sd criterion) because 20% of crystals carry a CA-CA step above
4.5 A — up to **10.07 A** — where one unobserved loop destroys both statistics
while every real peptide bond is ideal (1GP3: sd **0.552** as written,
**0.014** break-excluded). And it was a **coin flip on our own reference
population**: the crystal arm cleared the sd bound by 0.0048 (0.0952 vs 0.10),
and a protein-level bootstrap gives **P(crystal arm fails V1) = 0.354**. A gate
our own ground truth fails a third of the time is not a validity check.

**14b. V2 rejects no real protein, but it was not measuring clashes.**
**97.8%** of the clashes it counted in crystals were **disulfide bonds**, and
100% in AFDB. Excluding SG-SG takes the crystal arm from 0.0069 to 0.0002 — a
factor of **30**. Nothing already reported changes, because **LD1 generates zero
SG-SG pairs**, but every natural-arm clash number we have quoted is ~30x too
high, and an arm that *produced* disulfides would have been penalised for a
correct feature.

On the proposed addition, which Agent 6 left to me: **adopt `clash30` as a
REPORTED METRIC, not as a retroactive pass/fail gate.** A 3.0 A bound at
<= 0.95 rejects 0% of crystals and AFDB and **30% of LD1's default output**,
and it is not re-testing compactness (Pearson(Rg, clash30) = **-0.193**). That
is a substantive negative finding about La-Proteina and the brief asks for
steric clashes in the benchmark table anyway — so it is reported for every arm,
with the 30% figure stated. It does **not** retroactively disqualify arms:
adding an eliminating gate after seeing results is the retrospective selection
the brief forbids, and the finding is worth more reported than wielded.

**14c. V4 is DROPPED.** It rejects **0** of 180 real proteins that the other
gates accept, never catches a pathology alone, and is a length gate in
disguise: Pearson(L, mean RSA) = **-0.777**, with 25% of real proteins at
L <= 80 rejected against 0% at L >= 200. The decisive objection is
**circularity** — V4 moves when residues are **relabelled with the geometry
held fixed**: `baseline` and `mpnn_redesign` are the same 30 structures
(ca_sd, ca_mean, clash, rg all agree to **0.0e+00**) yet their mean RSA differs
by **+0.0305** through the MAX_ASA denominator alone. A geometry gate that a
sequence change can move is not a geometry gate.

**14d. THE SHARED CAUSE, AND TWO RULES THAT WOULD HAVE CAUGHT ALL THREE.** Every
failing gate (V1, V3, V6) took a **mean over a per-residue quantity**, and a
mean dies to the single outlier that real deposited structures routinely
contain. Binding from now on:
1. Every per-residue gate either **excludes chain breaks by a distance cut** or
   uses a **robust statistic**.
2. Every bound is written as a **stated quantile of the REAL population**, never
   as a round number.

**14e. V1-V6 ARE ARM-MEAN GATES. NEVER APPLY THEM PER PROTEIN.** Even V3's
widened window passes every arm mean while still rejecting **6.7% of individual
crystals and 23.3% of individual AFDB structures**. Per-protein use
reintroduces exactly the bias against nature-like arms that amendment 13d
identified.

### AMENDMENT 15 (Agent 6) — THE Rg ASYMMETRY SETTLES THE BACKBONE AXIS

Agent 5's confound reproduces exactly (Spearman **0.711**, slope 5.89 vs 5.67;
independently 6.12 [4.56, 7.84], R^2 0.399), and the adjusted deficit survives:
B0 **-3.02 [-3.34, -2.66]**, with **crystal -0.33 [-1.20, +0.58] and AFDB
+0.37 [-1.17, +2.04] sitting ON the trend** — the control that makes the
residual readable at all.

**The asymmetry is stronger than Agent 5 stated, and it decides the sampling
section:**
- **latent** noise 0.1 -> 1.0: gains **+2.00** patch, Rg explains **-5%**,
  residual **+2.10**
- **backbone** noise 0.1 -> 0.5: gains +0.88, Rg explains **+165%**, residual
  **NEGATIVE (-0.57)** — it buys *less* than its own expansion predicts
- bb=1.0: Rg/L^0.38 **2.879**, beyond AFDB's 2.734, yet **-4.80 [-7.32, -2.02]**
  below the natural trend

So backbone noise does not recover patches; it inflates the metric by
decompacting, and under-delivers even on that. **Every bb* arm must carry its
Rg-adjusted residual beside any raw patch number.**

**Two qualifications recorded so the finding is not misread.** Mean RSA is
closer to the mechanism than Rg and gives uniformly more negative residuals
(low -3.73, high -1.05, crystal -0.07, AFDB +0.40) — conclusion unchanged.
And adjusting for `n_exposed_hyd` would **erase the finding by construction**
(ratios 0.26/0.29/0.33/0.26); that is the **clustering** sense of placement and
does **not** contradict the 60%-placement result about side-chain burial. Both
are true and they are different statements — say which one is meant.

**Credit where it is due:** our use of **Rg/L^0.38 rather than raw Rg** was
right for a reason we had not articulated. Raw Rg is confounded with length
(Pearson(L, raw Rg) = **+0.581**) while Rg/L^0.38 is not (-0.182), so raw Rg
would have become a fourth induced statistic.

### AMENDMENT 16 — B4 BEATS DEFAULT LA-PROTEINA; THE ABANDONMENT CONDITION IS PROVISIONALLY MET

| arm | n | scTM [95% CI] | median | scRMSD | pLDDT >= 70 |
|---|---|---|---|---|---|
| B0 default | 30 | 0.933 [0.882, 0.970] | 0.976 | 2.31 A | 93% |
| high noise (eta_z 1.0) | 30 | 0.791 [0.724, 0.851] | 0.850 | 5.01 A | 53% |
| **B4 MPNN** (per seq) | 60 | **0.964** [0.944, 0.978] | 0.984 | 1.18 A | **100%** |
| **B4 MPNN** (best-of-2) | 30 | **0.979** [0.966, 0.987] | 0.987 | — | **100%** |

**Paired on the same 30 backbones: B4 - B0 = +0.046 scTM, 95% CI
[+0.005, +0.100], excludes zero; B4 wins on 83% of backbones.** All 60 MPNN
sequences clear pLDDT >= 70. **ProteinMPNN folds La-Proteina's own backbones
better than La-Proteina's own sequences do**, while the noise knob *loses*
0.142.

If B4's diversity numbers hold (`surf_ratio` 0.583, P(largest>=6) = 0.3 on
**default-noise** backbones), then the simplest existing method **dominates the
noise knob on both axes at once** and the brief's abandonment rule applies: *"If
existing methods already achieve the same result, acknowledge it and abandon the
proposed method."*

**WHY THIS IS PROVISIONAL — THE DECIDING NUMBER IS NOT YET TRUSTWORTHY.** Agent
2 deliberately left B4's `surf_ratio`/patch columns **null** rather than fill
them with an artifact, and it was right to: MPNN assigns a **new identity** onto
LD1's **old side-chain coordinates**, and the decoder's atom mask is indexed by
*predicted* identity. That is **the same bug amendment 9h records** — the MPNN
arm's RSA mixing LD1's SASA with MPNN's denominator, confirmed exactly
(coordinates agreeing to 0.0e+00 while mean RSA differs by +0.0305). **So the
0.583 figure on which abandonment would rest is itself suspect.**

**THE DECIDING EXPERIMENT (Agent 5):** repack MPNN's sequences onto LD1's
backbones with **FASPR** (validated at chi1 0.837), so side chains are
consistent with the assigned identity, then recompute `surf_ratio`, the
threshold-free mean largest patch, the k=3..10 sweep, SAP and the Rg-adjusted
residual. Report identity-free burial (CB neighbour count) alongside, since it
cannot be moved by relabelling. **No abandonment call until that lands.** If
repacked MPNN still dominates, we abandon and say so plainly. If its diversity
advantage was the denominator artifact, the comparison reopens.

**Two traps that cost real time and must be propagated.** In `a3_samples.npz`
the `ca` field is in **nanometres** while `X` is **Angstrom** (ratio verified
exactly 10.0) — reading `ca` scales every structure 10x and **silently destroys
every scTM**. Use `X`. And `s.index` on a pandas Series returns the index
*attribute*, not an `index` column — the same shape as the documented `df.pop`
trap; it cost a 28.7-minute lock wait before crashing on the first protein.
**Dry-run every new data path against a stubbed model before spending a lock
wait on it.**

B1 (`bb0.1_lat1.5_FINAL`) is now folding — note Agent 3 chose **latent 1.5 with
backbone at 0.1**, independently consistent with amendment 15's finding that the
latent axis is the one doing real work. B1 lives in `a3_samples.npz`, a
**different bank** from canonical B0, correctly recorded in the `bank` column —
which is precisely why that column exists.

### AMENDMENT 17 (Agent 4, final) — A GATE HOLE I CREATED, AND GUIDANCE CLOSED OUT

**17a. URGENT — DROPPING V4 LEFT A HOLE, AND AN ARTIFACT NOW PASSES EVERY
GATE.** Agent 4 re-ran its cached arms under the *current* gate definitions
rather than quoting stale verdicts. Under V3-widened and V4-dropped,
**`proj_at_late` passes V1', V2', V3 and V6** while being **partially unfolded
with H-bonds -62%** — and it reports **P(largest >= 6) = 8/8 vs 8/24, Fisher
p = 0.0024.** On three seeds **it would enter the benchmark as the best
diversity result in the study.** `proj_at` (H-bonds **-92%**, mean RSA 0.617)
now fails only on a peptide-bond technicality, because its Rg of 2.895 fits
inside my widened V3.

Dropping V4 was still correct — it was circular (amendment 14c). The error was
mine: **nothing replaced the job V4 was accidentally doing**, which was
asking whether a structure is actually *packed*. A mean-RSA ceiling is a bad way
to ask that, but it was asking it.

**THE FIX — a FLOOR under `clash30`.** We already compute 3.0 A near-contacts
and use them only as a ceiling. Natural proteins are densely packed (p99
**0.801**), so **too few near-contacts means not packed**. Agent 4 reports a
floor near 0.5 separates both artifacts (**0.380**, **0.159**) from every
legitimate arm (**0.571-0.914**) with a wide margin — and correctly proposes
*the floor's existence, not the number*, insisting it be calibrated on the
crystal/AFDB references rather than on its own seven arms. **Agent 6 owns the
calibration.** Until it lands, **no arm enters the benchmark on a diversity
result without its H-bond count reported beside it** — H-bonds are what
separate these artifacts from real structures, and nothing else in the gate set
does.

**17b. Placement guidance REACHES the target and is still not worth it.** My
reopened question is answered, and the answer is "yes to the mechanism, no to
the trade". At 5% latent displacement, descent moves `surf_ratio` **+0.062**
(0.496 -> 0.558) — **30x FASPR's +0.002** — passing V1', V2', V3 and V6. So the
saturation argument does **not** extend to placement: `struct_linear` is an
unsaturated regression head, unlike the saturated `logit_linear`. Two clean
confirmations: **Rg, ca_mean and ca_sd are bit-identical across every placement
arm** (2.1159 / 3.8259 / 0.0336) because `d(CA)/dz` is zero — making this **the
only intervention in the benchmark that moves the patch metric without
decompacting** — and identity changes **0.1 of 128** residues, so the gain is
pure placement. Largest patch goes 4.62 -> 5.38, landing near the natural ~6
rather than overshooting.

It fails on cost: **H-bonds -29.7%** (6x FASPR's -4.7%, and larger than any
other inter-residue cost measured in this project), salt bridges -17%, and —
the sharpest observation — **exposed hydrophobic SASA +14% against surf_ratio
+12.5%: the gain and the aggregation cost are the same quantity measured
twice.**

**17c. The gradient buys nothing, and cost was never the objection.** Clash CIs
overlap (0.005 [0.001, 0.010] vs 0.008 [0.005, 0.011]); H-bonds, Rg, RSA and
chi1 entropy are indistinguishable; neither moves `surf_ratio`. Cost is
**1.96x generation (82.8 s/sample) against 15 ms** — roughly **5000:1** —
confirming Agent 1's prediction. And measured overhead was only **1.81-1.96x**,
never the 10-100x three papers predicted: **we abandoned the method for novelty
and mechanism, not for expense.** That distinction must survive into the
write-up.

**17d. The one method that works is boring, and that is the result.**
`ph_proj_c` (post-hoc, element-aware): **-72% clashes**, C-N sd 0.022 -> 0.003,
**15 ms/protein**, passing V1-V6 on 24 proteins x 3 seeds, with **zero**
diversity change (chi1 entropy 0.867 -> 0.867 identical; P(largest>=6)
8/24 -> 8/24, p = 1.0). The element-aware correction is validated: uncorrected
loses **18.8%** of H-bonds with a CI **excluding** the control, corrected loses
8.7% with a CI **including** it — independently reproducing Agent 5's -21.6%.
Honest limit, flagged rather than smoothed: the corrected operator's clash
benefit is **sample-dependent** (3/4 of the benefit lost on one sample set,
none on another, because baseline clash rates differ 0.018 vs 0.029) and must
not be quoted as a single number.

**17e. A self-correction worth recording as method.** Agent 4's in-loop
prediction was **right in conclusion, wrong in mechanism, and the real
mechanism is worse**: it registered that corrections would be harmlessly undone
by the next decode, but a purely repulsive push has nothing opposing it and
**integrates into net expansion** — in-loop projection does not fail by being
ignored, it **destabilises the trajectory**. It notes this is the same error
shape as its no-H-bond-loss inference: both came from reasoning about an
operator's structure instead of measuring its output. That is the most
transferable lesson of the round.

### AMENDMENT 18 (Agent 5) — THE DECIDING EXPERIMENT: BOTH HALVES TRUE

**Does MPNN redesign recover exposed hydrophobic patches, or was it the RSA
denominator artifact? Both. The recovery is real; the headline advantage was
the artifact.**

| metric | as published | repacked | |
|---|---|---|---|
| `surf_ratio` | 0.5831 | **0.3377** | **+72.6% overstated** |
| `largest_patch` | 4.500 | 4.567 | -1.5%, unchanged |
| mean RSA vs B0 | **+0.0330** | **-0.0035** | inflation gone |

The artifact hit the two metrics **unequally, and that is what decides things**:
`surf_ratio` uses an RSA > 0.5 cut and is highly sensitive to an RSA shift, so
it was badly inflated; `largest_patch` uses RSA >= 0.25 plus CB-CB linkage and
is geometry-dominated, so it barely moved. Corrected, MPNN's 0.338 sits
**below** the noise knob's 0.487.

**An identity-free metric that cannot be faked.** Burial from a **virtual CB
built from N/CA/C**, reading no side-chain atom, so it cannot depend on
identity — and it validates itself: `b0+FASPR` minus `b0` is **+0.0000,
CI [+0.0000, +0.0000]**, bit-identical, because repacking cannot move an
identity-free quantity. Cutoff calibrated on 30 crystals **before any generated
arm was seen**. MPNN paired against `b0+FASPR` (only identity differs):
`surf_ratio_free` **+0.1491 [+0.0861, +0.2250]**, largest patch free
**+2.867 [+1.467, +4.667]**. Its one real cost is H-bonds **-23.5%**, which the
noise knob does not pay.

**THE DECISION — fraction of the gap to natural closed, on the artifact-immune
metric:**

| identity-free metric | B4 MPNN | B1 noise |
|---|---|---|
| largest patch | 29.6% | **38.2%** |
| `surf_ratio` | 40.1% | **73.6%** |

**THE ABANDONMENT RULE DOES NOT FIRE.** The noise knob recovers **1.8x more**
on the artifact-immune metric. This is a **two-point frontier, not domination.**

**18a. BUT B0 IS PARETO-DOMINATED BY B4 AND IS NO LONGER THE BASELINE.** MPNN
moves **both** axes against raw LD1 — scTM **0.964 vs 0.933**, co-designability
**96.7% vs 86.7%** — at **zero** diversity cost on the artifact-immune metric.
Per the brief ("improvement over the **strongest existing baseline**, not simply
an improvement over default La-Proteina"), **every success claim is now measured
against B4, not B0.** Our target is the **40% MPNN already closes, not 0%.**
That shrinks the headroom and is to be stated without hedging.

**18b. THE SHARPEST RESULT, AND IT CAME FROM THE EXPERIMENT MEANT TO KILL US.**

| | hydrophobic fraction (**how many**) | `surf_ratio_free` (**where**) |
|---|---|---|
| B0 | 0.3708 (-14.8%) | 0.379 (-49.5%) |
| B4 MPNN | 0.4461 (**+2.5%**) | 0.528 (-29.6%) |
| B1 noise | 0.4547 (**+4.4%**) | 0.652 (-13.1%) |

**Composition is a solved problem for both methods; placement is solved by
neither.** `surf_ratio_free` is composition-normalised by construction, so a
method that only *rebalances composition* cannot close a *placement* gap — and
that is exactly what ProteinMPNN is. It is why the best available sequence model
closes **less** of the placement gap than a noise knob: MPNN relabels a fixed
backbone, while the noise knob moves backbone and latent together. This
sharpens the retracted "43% identity / 57% backbone" split into something
defensible: **once composition is matched, what remains is placement.**

**18c. THE MOST SOBERING NUMBER: NEITHER ARM GETS CLOSE TO NATURAL.** The best
figure anywhere in the study is **38.2%** of the identity-free patch gap. That
applies to **our** method too, and it must appear in the abstract.

**18d. THE HIGHEST-VALUE REMAINING EXPERIMENT: MPNN ON HIGH-NOISE BACKBONES.**
Nobody has run it. The two mechanisms are not obviously redundant — they close
different fractions of different metrics, and 18b explains why (composition vs
placement). Assigned to **Agent 2**, which holds both ProteinMPNN and ESMFold.

**Metric provenance, which every table must carry.** Identity-free and verified
invariant to exactly zero: virtual-CB burial, all `*_free` metrics, Rg, CA-CA,
C-N. Dependent on the repacking being correct: every SASA-derived quantity, SAP,
H-bonds, salt bridges, buried unsatisfied polars, clashes. **The two families
agree on direction and significance for every arm**, which is the strongest
cross-check available. All arms pass V1', V2' (SG-SG excluded), V3 and V6 with
the 2.0 A break cut; **B4 has the lowest clash and clash30 of any generated
arm**, and its Rg is identical to B0 to 1.2e-05, so the Rg adjustment cannot
flatter it.

### AMENDMENT 19 — B1 IS THE WORST ARM, AND DESIGNABILITY FALLS MONOTONICALLY

| arm | scTM [95% CI] | pLDDT >= 70 |
|---|---|---|
| **B4 MPNN** best-of-2 | **0.979** [0.966, 0.987] | **100%** |
| B0 default (lat 0.1) | 0.933 [0.882, 0.970] | 93% |
| high noise (lat 1.0) | 0.791 [0.724, 0.851] | 53% |
| **B1 tuned** (lat 1.5) | **0.635** [0.556, 0.718] | **20%** |

**Designability falls monotonically with latent noise** — 0.933 -> 0.791 ->
0.635 across lat 0.1 -> 1.0 -> 1.5 — and **B1's CI is disjoint from both B0's
and B4's.** On our own criterion #1 (scTM CI lower bound >= baseline's point
estimate) B1 fails against B0 (0.718 < 0.933), let alone against B4
(0.718 < 0.979). **B1 is therefore not "the strong tuned baseline"; it is the
weakest arm in the study**, and must not be presented as a baseline our method
has to beat. The sampling sweep's job was to find the *strongest*
configuration, so if B1 was selected on diversity alone the label is wrong.
**Open question to Agent 3: did B1's selection criterion include designability
at all?** Answer required before the Pareto plot is drawn.

**B1 is also the one arm where the register-shift detector bites.** Mean shift
**+0.038**, max **+0.152**, headline dropping **0.6351 -> 0.5971** under forced
1:1 residue pairing. Every other arm moves by <= 0.013. So B1's already-poor
scTM is **mildly optimistic** — TM-align is finding partially realigned matches.
This is why the detector was built rather than assumed, and it means **the
forced-pairing value is the one to quote for B1.**

**A hint of real tension in the combination arm, flagged as a live hypothesis
rather than a hope.** MPNN's sequence identity to LD1 is only **0.384 on
high-noise backbones against 0.566 on default ones** — MPNN disagrees far more
with LD1 **precisely where the diversity lives**, which is consistent with it
discarding the unusual placements we care about. If so, the two objectives are
in **direct tension** rather than merely uncombined, which amendment 18b
predicts: a sequence-recovery objective has no reason to favour surface
hydrophobics. Agent 5's repacked metrics on
`results/a2_mpnn_seqs.parquet` (`arm == "mpnn_highnoise"`) will settle it.

**Where the frontier stands.** B4 sits at the quality end (scTM 0.979) while
already closing **40.1%** of the `surf_ratio` gap and 29.6% of the patch gap;
the noise arms close more diversity (up to 73.6%) at steep quality cost. **No
single arm dominates another across both axes, so this is a genuine two-point
frontier** — and the only remaining candidate to beat it is the combination
arm.

### AMENDMENT 20 (Agent 3) — B1 IS REDESIGNATED eta_z = 1.0, BY ITS OWN PRE-REGISTERED RULE

**This is the cleanest epistemic moment in the project and the record must show
why.** Agent 3 wrote, *before* any designability number existed and without
access to ESMFold:

> "There is no measurable quality/diversity trade-off before eta_z = 2.0 on the
> metrics available to me — the knee I selected is defined by a rising clash
> rate, not by any measured designability loss. **If scTM falls off between 1.0
> and 1.5, the right B1 is 1.0**, which is already measured on the canonical
> bank and needs no new compute. That is the one result that could reverse."

Agent 2 then measured, independently: **scTM 0.791 [0.724, 0.851] at
eta_z = 1.0 versus 0.635 [0.556, 0.718] at 1.5 — disjoint intervals.** The
stated condition is met.

**Therefore B1 := `local_latents.sc_scale_noise = 1.0`, backbone unchanged at
0.1.** This is **not** retrospective selection: the reversal condition was
registered in writing before the deciding quantity was observed, by an agent
that could not observe it. eta_z = 1.5 is retained as a reported sweep point
and **rejected on our own criterion**, with its forced-pairing scTM (0.5971)
quoted rather than its optimistic one.

**The novelty claim for the sampling section, now precisely bounded.** Upstream
ships **eta_x >= eta_z in every single config** (0.1/0.1; 0.15/0.05 for LD3;
0.35/0.0 in `temp_035_only_ca`; 0.35/0.35) and **never varies eta_z in Table
1**. Agent 3's (0.5,0.5) cell reproduces their J.4 point and its lat=0.1 column
reproduces Table 1's structure. **The region eta_z > eta_x is unexplored
upstream — and it is the only one of the two axes free of the Rg confound.**
That single sentence is the defensible sampling contribution.

**The backbone knob is largely a COMPACTNESS knob — confirmed independently of
Agent 6.** corr(bb, Rg) = **+0.987** against corr(latent, Rg) = **-0.069**.
Controlling for Rg cuts the backbone coefficient +0.270 -> +0.168 (t=2.04,
marginal) while leaving the latent coefficient untouched (+0.331 -> +0.338,
t=5.85). Two agents reached this by different routes. **bb=1.0 FAILS V3**
(Rg 2.78-2.88) while posting the best-looking diversity numbers in the entire
sweep (P(>=6) = 0.750, patches of 1258 A^2, above AFDB) — recorded as **FAILED**
so nobody later mistakes it for a win. The knobs also **interact negatively**:
at bb=0.1, lat 1.0->1.5 buys +0.191 `surf_ratio`; at bb=0.25 it buys **-0.013**.

**eta_z = 1.5 vs B0 (reported, not adopted):** mean largest patch 1.53 ->
**8.67** (+7.15 [+5.13, +10.17]); patch area 168 -> 706 A^2; `surf_ratio`
0.161 -> 0.579; chi1 entropy +0.198 bits; TVD vs AFDB 0.100 -> 0.069;
significant at every k from 3 to 10; **V1-V6 pass on each seed separately.**

**20a. THE FREEZE EARNED ITS KEEP, AND n MUST MATCH TOO.** The n=8 tuning run
predicted `surf_ratio` 0.687 / patch 6.38; the frozen n=30 truth is
**0.579 / 8.67** — **wrong in both directions by more than the crystal-AFDB
gap**. And **seed 0 at n=10 != seed 0 at n=8 for the identical config**, so
**matched comparisons must match n, not merely seed.** Any cross-arm comparison
at unequal n is invalid.

**20b. Guidance was ruled out by reading the code, not by spending samples:**
`predict_for_sampling` asserts a `cath_code`/`x_motif` on the `ucond` branch and
has no `ag` branch at all.

**20c. Agent 3 flagged a flaw in its own pre-registered tie-break** (ranking
cells by `bb+lat`, which assumes the two knobs are commensurable — they are
not). The data made it moot, since every surviving candidate had bb=0.1, so it
was never adjudicated; documented rather than quietly swapped, which is the
right handling.

**Costs:** L=128 **32.7-48.0 s/sample**; L=200 **83.0** (B0) and **112.0** (B1,
under load, an upper bound). ~170 model samples for the whole sweep. At L=200
the gap is **wider** (+0.547 vs +0.418) but **mainly because B0 degrades with
length, not because B1 improves** — state it that way.

**TO VERIFY AT ASSEMBLY:** Agent 5's "B1 noise" row (`surf_ratio_free` 0.652,
73.6% of the gap closed) must be confirmed to be the **eta_z = 1.0** arm on the
canonical bank, now that B1 is redesignated. If it was the 1.5 arm, the
frontier's diversity end needs recomputing at 1.0. Do not assume.

## 7. Known pitfalls, paid for already

- `laprot.encoder._add_paths()` must run before `from openfold.np import residue_constants`.
- The bank's mask key is `M`, not `mask`.
- ALA and GLY are keys of `CHI_ATOMS` with **empty** lists — membership alone is not enough.
- NumPy 2 removed `ndarray.ptp`; use `np.ptp(x)`.
- `df.pop` is a DataFrame method: `df.pop == "x"` is `False`, use `df["pop"]`.
- The decoder's atom mask is indexed by the **predicted** identity, so atom
  displacement is blind to identity change.
- `ca_nm` is nanometres, `coords_ang` is Angstrom: `10 * ca_nm == coords_ang[:, 1, :]`.
- `FlowSampler.sample(nres, nsamples, seed, hook)`; `hook(step, x)` fires after
  every Euler step with live `local_latents` / `bb_ca` and may mutate in place
  or return a replacement.
- A mid-trajectory `x_t` is **not** a sample. Decoding it is off-distribution.
  Guide on **predicted clean** structures, never raw noisy intermediates.
- `head` cannot line-buffer: never end a Monitor filter with `| head -N`.
- Low step counts give nonsense geometry (CA-CA 23 A at 25 steps), not better
  proteins. Never read a low-step arm as a quality win.
