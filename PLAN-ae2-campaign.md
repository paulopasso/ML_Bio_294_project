# AE2 parity campaign — the 20-hour plan

**Goal, in Paul's words:** a model at least 10× smaller than La-Proteina's
autoencoder (20× would be better) that gets *very close* to its reconstruction
quality. Criteria are frozen in `PREREG-ae2.md`; this file is the schedule and
the decision log, updated as runs land.

## What "La-Proteina" is, in parameters

Three things get conflated and only the first two are ours to retrain:

| component | parameters | what it does | status here |
|---|---|---|---|
| AE1 **encoder** | 128.24 M | all-atom structure → 8-d per-residue `z` | retrained as AE2 |
| AE1 **decoder** | 127.94 M | (Ca trace, `z`) → all heavy atoms + sequence | **retrained as AE2** |
| **AE1 total** | **256.18 M** | the partial autoencoder | the parity target |
| LD1 flow net | ~158 M | flow-matches (Ca, `z`) jointly — the generative model | **not retrained** |
| LD1 checkpoint | 414.6 M | the flow net **plus a frozen copy of AE1** | — |

So the decoder is not a separate thing we have been ignoring: it is half of
AE1 and every AE2 number already includes it. Encoder and decoder are trained
jointly, as La-Proteina trains them, and the reported parameter count is both.

The flow model is genuinely separate and genuinely untouched. See
§"The flow model" below for what retraining it would and would not show.

## Size targets

| config | token / pair | layers | params | vs AE1 |
|---|---|---|---|---|
| matched (S1 control) | 256 / 64 | 6+6 | 6.43 M | 39.9× |
| **A** | 288 / 96 | 8+8 | **10.79 M** | **23.7×** |
| **B** | 384 / 96 | 10+10 | **23.83 M** | **10.8×** |

A satisfies "20× would be great"; B satisfies "at least 10×" with room.
Both are run; A is the headline if it gets there.

## The target, decomposed

AE1 on our held-out proteins, by atom class — this is the budget to beat:

| class | share | AE1 | mean-conformer baseline | 6.43 M at 11k steps |
|---|---|---|---|---|
| backbone N/CA/C/O | 50.6% | **0.0602 Å** | 0.483 Å | 0.141 Å |
| CB | 11.8% | **0.0604 Å** | 0.261 Å | 0.102 Å |
| side chain | 37.6% | **0.0991 Å** | 1.325 Å | 0.216 Å |
| pooled | | **0.0778 Å** | 0.886 Å | 0.170 Å |
| χ1 MAE | | **2.110°** | — | 4.01° |

**The gap is uniform across classes (≈2×), not side-chain-specific.** That is
why this campaign spends its hours on capacity and steps rather than on a
torsion/ideal-geometry head: such a head can only touch the 37.6% side-chain
share, while backbone is the worst relative offender. Revisit only if the
class profile stops being flat.

## Schedule and decision gates

| phase | what | gate |
|---|---|---|
| 0 | S1 matched arms, 3 seeds × 2 arms, 20k steps | local beats global at every seed → S1 met |
| 1 | prior ablation at 6.43 M / 20k, against the measured no-prior curve | keep the prior only if it wins by 20k; variants: scaled / unscaled / learnable |
| 2 | **A and B, long runs, concurrently** | the parity push |
| 3 | fresh-draw re-measure (`--seed 1 --n 120`), rotation audit, clean re-timing | S2 |

**Concurrency rule.** Two jobs on this GPU cost 1.23× each, so two together
give 1.63× the throughput of one. Long runs therefore go two at a time, and
every concurrent run carries `note: contended` in its summary. Because
training seconds are a frozen endpoint (E4), the **final** model is re-timed
alone over a short segment before any speed claim is made.

## The flow model — what it would and would not show

Retraining LD1 on an invariant latent is the natural next question and is
**out of scope for these 20 hours**, for a reason worth writing down rather
than discovering at hour 19:

- The metric that matters for a generative model is designability (scTM via
  ESMFold) and `generate.py`'s own entry point hard-asserts CUDA. This machine
  has no CUDA. Everything AE2 claims is reconstruction, which needs no folding
  model.
- `EXPLORATORY-learnability.md` already ran the cheap version: surrogate flow
  models on raw vs canonicalised latents. The raw code demonstrably wants the
  frame (t = 36) and the one generation-quality metric available saw nothing.
  Repeating that at AE2 scale would reproduce a known result, not add one.
- An honest flow experiment needs AE2 latents for the *whole* training set,
  a ~158 M flow net, and a designability pipeline. That is a separate
  multi-day job on a GPU.

What this campaign *can* say about generation, and will: whether an invariant
8-d code is cheaper to autoencode at equal capacity. If it is, that is a
prediction about the flow model's job — not evidence about its output.

## Decision log

*Times below 00:49 and 01:23 are observed (from tool output and process
elapsed time); the four entries between them were reconstructed from run
durations after I noticed I had written clock times I never actually read.
Corrected 01:36.*

- **00:49** AE1 re-measured on our held-out set: 0.0753 A / 2.110 deg / 1.0000.
- **~00:50** OXT (atom37 slot 36) excluded from loss and metric; it had held
  99.2% of pooled squared deviation.
- **~00:52** S1 launched, 3 seeds x 2 arms, 20k steps, sequential.
- **~01:10** Prior ablation launched concurrently; contention measured at
  1.23x per job (1.63x aggregate throughput). Prior is behind at step 1000
  (0.438 vs 0.390 A no-prior) -- suspected cause is the residual scaling
  squashing gradients for tight atoms, so unscaled and learnable variants
  were implemented.
- **~01:15** Class diagnostic at 11k steps: gap to AE1 is flat across atom
  classes -> torsion head deprioritised.
- **~01:23** S1 seed 0 local complete: 6.43 M, 20k steps, **1738 s** train.
  Scored on 40 held-out proteins: pooled **0.1619 A**, bb 0.132 / cb 0.095 /
  sc 0.207, chi1 **3.826 deg**, sequence recovery 1.0000. Gap to AE1 is
  **2.15x and still flat across classes** (2.2x / 1.6x / 2.1x), which
  confirms the capacity-and-steps reading.
- **~01:23** Step budget from seed 0's curve: 0.390 A at 1k to 0.160 A at
  20k, i.e. RMSD proportional to steps^-0.30. Closing the remaining 2.12x on
  that exponent needs ~12x more steps, ~230k at this size. Power laws
  flatten, so this is a plan, not a prediction.
- **~01:23** **Run A launched: 10.79 M (23.7x smaller), 250k steps, no offset
  prior.** The no-prior parameterisation is the only one with a measured 20k
  endpoint (0.160 A), and the prior is behind at every matched step.
  Launching the headline run on an unvalidated parameterisation was the
  alternative and was rejected.
- **~01:23** Length generalisation is a non-issue: seed 0 trained on
  128-residue crops scores 0.1619 A on full chains up to 320 against 0.160 A
  on its crop-sized validation. Crop 128 stays.
- **01:36** S1 seed 0 global-arm curve, against local at matched steps:
  2.50x worse at 1k, 1.72x at 2k, 1.46x at 3k, 1.22x at 4k, 1.41x at 5k.
  **The deficit narrows sharply with training.** The 20k endpoint, not the
  early curve, is what S1 rests on -- and an earlier remark of mine that
  local was "tracking 2.6x ahead" described step 200 and must not be
  carried into the write-up.
- **01:36** Run B held back deliberately: run A is getting 4.9 steps/s
  against four competing jobs. B launches when S1 and the ablation finish.
- **02:20 — INCIDENT: the machine was thrashing, not training.** Four jobs
  wired **14.8 GB**, drove free RAM to 18 MB and used 14.7 of 16 GB swap
  (12.1 M swapouts). Throughput collapsed: run A fell from 4.9 steps/s to
  **0.69**, the S1 global arm from 7.0 to 0.98. Not thermal -- `pmset -g
  therm` recorded no warning. The cost is invisible in `ps`, because MPS
  allocations are *wired*, not process RSS, so every job looked like 0.3 GB.
  **The earlier 1.23x contention measurement was taken before memory was
  exhausted and does not generalise; the concurrency plan built on it was
  wrong.** Fixed by going strictly sequential: prior ablation killed, S1
  killed and re-queued behind A, A left alone. A trainer-level fix
  (`torch.mps.empty_cache()` every 200 steps) is in for all future runs; it
  cannot be retrofitted into the running A.
- **02:21 Prior ablation NOT adopted, and stopped early at 13k/20k** to
  relieve the memory pressure. It was behind the no-prior baseline at all 13
  matched checkpoints (0.438 vs 0.390 A at 1k, narrowing to 0.190 vs 0.171 at
  13k). The narrowing is real, so **"it would still have lost at 20k" is
  untested, not established** -- the honest statement is that it never led,
  so it did not earn a 10-hour run.
- **02:21** S1 re-queued to run after A, sequentially, via
  `scratchpad/queue_s1.sh`. Seed 0's local arm is already complete and
  scored; the queue re-runs it so all six arms share one machine condition.
- **02:46 Root cause of the slowdown found, and it was mine.** Run A alone
  still managed only **1.64 steps/s**, which made no sense against the 4.9 it
  had under four-way contention. The reason: A was launched *before* the
  `torch.mps.empty_cache()` fix, so its allocator cache grew for the whole
  run and never shrank. Killing everything brought wired memory 14.8 -> 9.9 GB.
  A clean 300-step probe of the identical architecture then ran at
  **8.8 steps/s** -- 5.4x the degraded rate and faster than A ever was.
  **Lesson for the rest of the campaign: throughput measured on a long-lived
  MPS process is not a property of the configuration, it is a property of how
  long that process has been leaking.** Probe fresh, every time.
- **02:50 Run A relaunched** at 10.79 M (23.7x smaller), 250k steps, crop 128,
  batch 8, lr 3e-4, with the cache fix. At 8.8 steps/s that is ~7.9 h, which
  fits the budget with room for S1 (~2.9 h sequential) and possibly run B.
  The 8k steps of the first attempt are discarded rather than resumed: its
  optimiser and LR schedule were shaped by a 42-hour trajectory.
- **02:50 Standing constraint discovered:** with no training job at all, this
  machine sits at ~10 GB wired and under 1 GB free, because the user's own
  applications hold most of RAM. Training has to fit in what is left, which
  is why one job is the limit and why run B is now contingent rather than
  planned. The health monitor alerts below 0.5 GB free or above 15.5 GB swap.
- **03:20 The 10.79 M configuration does not fit this machine, and the 8.8
  steps/s probe was a transient.** Relaunched with the cache fix and running
  alone, A still did not reach step 2000 in 24 minutes (<1.4 steps/s). Free
  RAM goes from ~2 GB to ~0.2 GB within minutes of starting, and the 16-layer
  / pair_dim 96 / crop 128 configuration crosses whatever threshold this
  leaves. A 300-step probe is too short to see it: it measures the state
  before the allocator reaches equilibrium.
- **03:24 Pivot, and it favours the goal.** The 6.43 M configuration
  *provably* sustains 11.5 steps/s here for 20k steps, and a fresh probe
  confirms **13.9 steps/s** over 400 steps. It is also **39.9x smaller than
  AE1** -- past the 20x Paul called great. So the long run goes on the small
  model rather than fighting the memory ceiling with a larger one.
  **Run A2: 6.43 M, 250k steps, ~5-6 h.** The extrapolation that sets 250k
  was measured on this exact architecture (0.160 A at 20k, RMSD ~ steps^-0.30
  predicts **0.071 A** at 250k against AE1's 0.0753) rather than on a config
  never run to convergence.
  Honest risk: 6.43 M may plateau on capacity rather than steps. The fallback
  is this config at crop 96 with capacity traded in, not a return to 10.79 M
  at crop 128.
- **03:24** S1 chained to start automatically when A2 finishes, still strictly
  sequential (`scratchpad/launch_a2.sh`).
- **03:05 Monitoring bug fixed:** macOS `pgrep` has no `-c`, so the health
  monitor's `|| echo 0` fallback reported "no training job running" while A
  was alive. A false death alert is as dangerous as a missed one; the check
  now uses `ps aux | grep -c`.
- **04:30 THE REAL CAUSE, and both earlier diagnoses were wrong.** A probe at
  crop 64 / batch 4 logged step 200 at **916 s** and step 400 at **924 s** --
  the first 200 steps took 916 seconds, the next 200 took **8** (25 steps/s).
  So there is no thermal throttling and no persistent degradation: the machine
  is fast. What I had been measuring was a **~900 s startup stall that occurs
  when a new MPS process launches while a previously killed one is still
  tearing down.** I had been killing and relaunching with 15-25 s of settle
  time all night, so nearly every "throughput measurement" was contaminated by
  it, including the ones that drove the 10.79 M -> 6.43 M pivot.
  Corrections to the record:
    * the `empty_cache` patch is **exonerated** -- a control run with it
      disabled was equally slow (0.96 steps/s to step 1000, which was itself
      mostly stall);
    * the claim that "the 10.79 M configuration does not fit this machine"
      (03:20) is **not established** -- it was never measured on a clean GPU;
    * the single-job memory story (02:46) is also unsupported; swap activity
      during it was ~24 swapins per 20 s, i.e. nothing. Only the ORIGINAL
      four-job collapse was genuine memory exhaustion.
- **04:43 Settle-gap protocol adopted** (`scratchpad/run_campaign.sh`): one
  MPS process at a time, **90 s of idle between processes**, no kill-and-
  immediately-relaunch. Campaign relaunched under it: A2 (6.43 M, 250k steps)
  then the six S1 arms, sequentially.
- **04:43** 6.43 M stays the headline size for now because its 20k endpoint
  (0.1619 A) is measured and its extrapolation is grounded. Whether 10.79 M is
  actually viable here is now an **open question wrongly closed earlier**, and
  worth one clean probe once A2 is underway and the GPU state is trustworthy.
- **05:30 Two instrumentation bugs, both mine, both of which produced the
  fake throughput numbers this campaign kept acting on.**
  1. **`train_secs` measured only the forward/backward region.** It excluded
     everything else in the loop, so it reported 13.9 steps/s while the
     process had been alive 44 minutes and reached step 6000 -- a true rate
     near 2.3. Every steps/s figure quoted before 06:15 came from this timer.
     Wall time is now logged beside it on every line.
  2. **Variable-length batches forced endless MPSGraph recompilation.**
     Batches padded to each batch's own longest protein, so sequence length
     varied over ~97 values and MPSGraph compiles and caches one executable
     per shape; a `sample` of a stalled run was full of
     MPSGraphExecutable queues with ids past 10,000. `collate(pad_to=...)`
     now pads to a fixed length. Padded positions were already masked
     everywhere, so **no reported number changes** -- 19/19 self-tests still
     pass.
- **06:15 First trustworthy throughput measurement of the night:**
  **13.16 steps/s wall-clock** over the step 500->2000 window, 6.43 M,
  crop 128, batch 8, fixed shapes. There is also a **one-time ~1000 s startup
  stall per process** (graph compilation on a cold cache), which is what the
  0->500 window was measuring. Both facts together explain every
  "degradation" seen tonight; the thermal, memory and `empty_cache`
  explanations are all withdrawn.
- **06:15 Campaign relaunched** (`scratchpad/campaign2.sh`): A2 (6.43 M, 250k
  steps, ~5.3 h) with evaluation chained, then the six S1 arms with
  evaluation each. Budget note: the startup stall costs ~1.7 h across the six
  S1 processes and is included in the estimate.
- **06:50 The binding constraint is free RAM, and it is not ours to free.**
  With A2 running: **free RAM 0.10 GB**, swap 13.2 of 14.3 GB, GPU allocation
  14.4 GB. The fixed-shape fix did NOT give a sustained rate in the real run:
  A2's first clean window (2000->4000) was **1.90 steps/s**, ETA 36 h, against
  the probe's 13.1. The difference between probe and run is not configuration
  -- it is how much RAM happened to be free at the time. The probe ran when
  ~2 GB was free; killing A2 released memory back to 1.29 GB immediately.
  The memory is held by the user's own applications (Arc with many tabs, VS
  Code, Spotify) plus 13 GB of their swapped pages. **Closing them would be
  the single highest-leverage action available and it is Paul's call, not
  mine** -- it risks his open work, so it will be asked, never done
  unilaterally.
  Note this also means the fixed-shape and `train_secs` fixes were still
  worth making (they were real bugs, and the probe's 13.1 steps/s proves the
  configuration is capable), but they were not the cause of the slowdown.
- **07:04 Testing a footprint that fits:** batch 3 at crop 128 (384 residues
  per step, ~0.37x the activation memory of batch 8). Throughput has to be
  compared in **residues/second**, not steps/second, once batch size changes.
  Targets, extrapolating RMSD proportional to residues^-0.30 from the measured
  20.5 M residues -> 0.1619 A:
    * parity (0.0753 A) needs ~252 M residues;
    * at batch 8 / 1.90 st/s (1,946 res/s) that is 36 h -- infeasible;
    * at batch 3 / 13 st/s (4,992 res/s) it is ~14 h -- tight but possible;
    * at batch 8 / 13 st/s (13,312 res/s) it is 5.3 h -- the memory-blocked ideal.
- **07:10 A3 launched** -- 6.43 M, batch 3, crop 128, 600k steps, lr 2.5e-4,
  warmup 3000, cosine. Probe sustained 15.5-18 steps/s over 5000 steps
  (5,963-6,906 res/s) with no startup stall. Six S1 control arms chained
  after it, all at batch 3 so they are matched to each other.
  S1's claim is local-vs-global at a matched budget; the budget itself
  need not match A3's.
- **07:10 Resume support added to the trainer** as insurance for a ~10 h run:
  `--resume <ckpt>` restores weights and EMA and runs a fresh (short,
  annealing) schedule. Without it, a run that has to be cut short loses its
  cosine anneal and the final model is left un-annealed at a high learning
  rate. Checkpoints land every 20k steps, so the worst case is now "stop and
  anneal from the last checkpoint" rather than "discard the run".
- **07:38 First validation point is ahead of the extrapolation.** Step 20k
  (7.7 M residues): **0.1983 A observed vs 0.2174 predicted**, about 9%
  better than the residues^-0.30 power law. Sequence recovery is 1.000, which
  per PREREG-ae2.md is **not** a result and will not be reported as one.
- **07:38 Rate is drifting down**: windows 13.0, 12.1, 11.8 steps/s, median
  12.1. At that rate 600k steps finishes 20:59, which leaves no room for the
  six pre-registered S1 control arms (~2.8 h).
- **07:38 Decision: do NOT restart A3 at a lower step count.** Restarting to
  fit the cosine into budget would throw away the 20k steps already done.
  Instead, let A3 run on its 600k schedule until ~16:15, then stop it and use
  `--resume` for a short annealing phase (~15k steps, lr decaying to ~0) to
  land the model properly, then evaluate, then run S1. This keeps every step
  AND gets a proper anneal -- the reason resume was added an hour ago.
  Projected: ~395-410k steps (152-157 M residues) by 16:15, anneal to ~16:40,
  eval ~16:50, S1 arms to ~19:40.
  Predicted endpoint ~0.0879 A from the power law, or ~0.080 A if the
  current 9% outperformance holds -- against AE1's 0.0753 A at 39.9x the
  parameters. **That is 1.06-1.17x AE1's error, not parity.** If it lands
  there, the honest claim is "within ~17% of AE1's reconstruction error at
  1/40th the parameters", not "matched La-Proteina".
- **08:09 The 9% outperformance is gone, and the fitted exponent is flatter
  than assumed.** Validation step 40k (15.4 M residues): **0.1759 A vs
  0.1765 predicted -- exactly on the power law**, where step 20k had been 9%
  ahead. So the optimistic ~0.080 A figure quoted at 07:38 is withdrawn.
  Worse, A3's own two validation points fit an exponent of **-0.173**, not
  the **-0.300** assumed from the batch-8 run. Extrapolating A3's own slope
  to ~145 M residues gives **~0.119 A (1.58x AE1)** rather than 0.090 A.
  Caveat, stated plainly: two points this early in training are a weak basis
  for an exponent, and power laws in training curves are not stable over the
  first few percent of a run. I will refit at 60k and 80k before treating
  either number as the projection. But the direction of the revision is
  unfavourable and the user has been told.

## 08:41 Parity is not reachable by training longer. Campaign restructured.

- **The 6.43 M curve, four measured points** (batch 3, crop 128, 384 res/step):

  | step | residues | val RMSD |
  |---|---|---|
  | 20k | 7.7 M | 0.1983 A |
  | 40k | 15.4 M | 0.1759 A |
  | 60k | 23.0 M | 0.1670 A |

  Three-point log-log fit: exponent **-0.159**, against the **-0.300** I had
  assumed from the batch-8 run and the **-0.173** two-point fit at 08:09.
  The slope got flatter each time I refitted it.
- **What that implies.** Projections at this slope: 0.1264 A at 130 M
  residues (1.68x AE1), 0.1154 A at the full 600k plan (1.53x AE1). Reaching
  AE1's 0.0753 A would take **~3.45 billion residues, about 192 hours (8
  days)** of continuous training. **A flat exponent is the signature of a
  capacity floor, not a compute shortfall.** More hours on this model cannot
  close the gap, so spending the remaining ~12 h on it would buy a marginally
  better number and no new knowledge.
- **The earlier projections are withdrawn in order:** ~0.080 A (07:38,
  optimistic), ~0.0899 A (08:09, assumed exponent), ~0.119 A (08:09,
  two-point). The measured answer for this model is ~0.12-0.13 A.
- **Remaining time reallocated to the two answerable questions:**
  1. **S1, the pre-registered gate** -- local vs global at matched budget,
     3 seeds x 2 arms, 20k steps each (~2.8 h). This is the actual
     scientific claim of the project and it was still unrun.
  2. **Capacity scaling at matched residues** -- 10.79 M and 23.83 M, each
     40k steps = 15.4 M residues, exactly where 6.43 M scored 0.1759 A
     (~4 h). Three measured points of error-floor vs parameter count answer
     "how many parameters do we need for AE1 quality" with data instead of
     a single extrapolation. It also reopens, properly this time, the
     10.79 M question I closed wrongly at 03:20.
- A3/A4 (the 6.43 M long run) is **stopped at 60k steps** with its curve
  established. Its checkpoint and four validation points are kept as the
  smallest point on the capacity curve.
- **09:30 Paul raises a real flaw in the capacity sweep.** A larger model
  needs more residues simply to amortise its extra parameters, so at a
  matched 15.4 M-residue budget the 23.83 M arm may well land *behind* the
  6.43 M arm. Reading that as "capacity does not help" would be wrong -- it
  would mean "undertrained at this budget". Single-endpoint comparison at
  matched data cannot separate capacity from data.
  **Fix:** `--val-every 2500` on both sweep arms, giving ~16 validation
  points each instead of 4. The comparison becomes **curve vs curve** --
  each size's own fitted slope and its own extrapolated floor -- rather than
  one point against another. A bigger model that is behind at 15.4 M but
  decaying faster is the signature of capacity helping with a later
  crossover, and that is visible in slopes and invisible in endpoints.
  Expect the crossover to sit beyond tonight's budget; the deliverable is
  the slope comparison, not a winner.
- **09:30 Paul: "I don't want you to diagnostic, I want you to do it."**
  Fair. The matched-budget capacity sweep and the remaining S1 arms are
  cancelled; all remaining time goes to one long run of the 23.83 M model
  (10.8x smaller than AE1), launched 09:27, 400k steps, batch 3, crop 128.
- **09:30 Partial S1 evidence, worth keeping even though the gate is now
  unrun.** Seed 0 only, before cancellation:
    * local 10k steps **0.2160 A**, 20k steps **0.1759 A**
    * global 10k steps **0.3244 A**
  At the matched 10k-step budget the local (rotation-free) arm is
  **1.50x better** than the global arm. That is one seed, so S1 as
  pre-registered (all three seeds) is **NOT** satisfied and must not be
  reported as satisfied. But the direction is large and matches the
  hypothesis. Worth finishing on another day; the arms are ~30 min each.
- **10:20 The 30k "regression" on BIG is a reporting artifact of my own
  making, not a real one.** The validation RMSD read 0.1961 at 20k and
  0.2178 at 30k, which looks like divergence. It is not: `val_loss` improved
  monotonically throughout (0.00244 -> 0.00205 -> 0.00178). The cause is the
  trainer's "report whichever of raw/EMA is better" logic -- it **selects by
  loss but reports that model's RMSD**, so 10k and 20k are EMA numbers while
  30k (`ema_better=False`) is a raw number. Mixing the two makes the RMSD
  curve non-monotone for no real reason.
  **Fixes:** the trainer now logs `val_rmsd_raw_A` and `val_rmsd_ema_A`
  separately so no future curve can mix them (takes effect on the next run,
  not on BIG, which is mid-flight). For BIG, the authoritative endpoint will
  come from `scripts/ae2_eval.py` on the saved checkpoint, which is a single
  consistent measurement on full held-out chains.
  **Consequence for the comparison I reported:** BIG's 10k and 20k gaps
  (1.16x, 1.11x) are EMA-vs-EMA against the small model and stand. The 30k
  point should not be compared to them, and the "slope -0.151" fit computed
  over the mixed points is unreliable -- withdrawn.
- **10:48 CROSSOVER. The 23.82 M model has overtaken the 6.43 M model at a
  matched residue budget.** Both at batch 3 / crop 128, both EMA weights:

  | step | 6.43 M | 23.82 M | |
  |---|---|---|---|
  | 5k | 0.2858 | 0.4400 | 1.54x behind |
  | 10k | 0.2164 | 0.2503 | 1.16x behind |
  | 20k | 0.1759 | 0.1961 | 1.11x behind |
  | **40k** | 0.1759 | **0.1711** | **ahead** |

  Verified EMA-vs-EMA: BIG's 40k point is an EMA number (`ema_better=True`),
  so it is comparable to the 6.43 M curve. The 30k point remains a raw
  number and is excluded.
  **This vindicates Paul's objection at 09:30.** A matched-endpoint sweep at
  15.4 M residues would have measured the 23.82 M model while it was still
  1.11x *behind* and concluded that capacity does not help. The crossover
  sits between 20k and 40k steps -- just past where that sweep would have
  stopped looking.
  Status: 0.1711 A vs AE1's 0.0753 A = **2.27x**, with ~7.5 h and ~110 M
  residues still to run.

## 11:05 The real bottleneck was never compute. It was data we never downloaded.

- **We trained on 1.2% of the data we already had identifiers for.**
  `data/AFDB_IDs-512.txt` lists **344,507** AFDB accessions. Only **4,217**
  structures were ever fetched, and **4,212** passed filters into
  `data/ae2_cache.npz` (753,909 residues). At 400k steps x 384 residues that
  is **203 epochs over the same 4,212 proteins**. The flattening exponents
  measured all morning (-0.159 on the 6.43 M model, -0.227 on BIG) are
  consistent with data repetition, not with a parameter ceiling -- so the
  "capacity floor" language from 08:41 is further weakened.
  For scale: La-Proteina trained on ~46,000,000 structures (its model card),
  about **12,000x** more.
- **Two bugs found while fixing this, both in the project's own tooling:**
  1. **`AFDB_IDs-512.txt` is stale.** It names `model_v4` files; AFDB now
     serves **`model_v6`** and every v4 URL 404s. Any future fetch using that
     list verbatim silently downloads nothing.
  2. **BSD `xargs` refuses a long `-I{}` inline script** ("command line
     cannot be assembled, too long"), which made the first two fetch attempts
     report success while downloading zero files. Per-file logic now lives in
     its own `one.sh`.
- **Version caveat, to be handled at cache-build time.** Structures already
  on disk are v4; new ones are v6. AE1's 0.0753 A reference was measured on
  the current v4 validation proteins, so **the validation split must stay
  exactly as it is** -- new structures go to training only. Otherwise the
  comparison against AE1 silently changes its own test set.
- Fetch is running at 32-way parallelism with an 8 GB free-disk guard.
  BIG continues undisturbed (it is GPU-bound; fetching is network/CPU).
- **12:25 Plan changed again, and this time on evidence: switch BIG to the
  enlarged dataset rather than grinding out 400k steps on the old one.**
  BIG's EMA curve is flattening hard: 70k=0.1593, 90k=0.1555, 110k=0.1544 --
  deltas of -0.0038 then **-0.0011 per 20k steps**. The remaining 290k steps
  on 4,212 proteins would buy perhaps 0.01 A. That is the expected shape when
  the model has seen the same proteins ~60 times already.
  The 11:25 "keep the curve clean" decision is superseded: the clean curve is
  already secured through 110k, and the crossover result against the 6.43 M
  model is established at 40k-60k. Extending it on repeated data adds a
  number, not knowledge.
  **New plan:** when the fetch reaches ~12,000 proteins (~14:30), stop BIG,
  rebuild the cache, and `--resume` the same weights onto ~3x the data for
  the remaining hours. That yields a controlled single-variable experiment --
  **same model, same weights, same optimiser, 3x the data** -- which is a
  better result than either arm alone.
- **12:25 Guard added to the cache builder (`--val-ids`).** The split was
  `val_fraction(pid) < 0.1`, a hash of the accession, so simply enlarging the
  dataset would have moved ~10% of the *new* proteins into validation --
  silently changing the test set that AE1's 0.0753 A reference was measured
  on, mid-comparison. `data/ae2_val_ids.txt` now pins the **exact 402
  validation accessions**, and the builder **refuses to write** if any of
  them is missing, so the test set cannot silently shrink either.
- **12:35 The AFDB id list is not merely mis-versioned, it is stale.**
  The first sweep issued all 30,000 queued requests in ~54 min (~9 req/s)
  but only **2,324 succeeded (7.8%)**. Sampling confirms why: most of those
  accessions **404 under v6**. AFDB v6 is built on a newer UniProt release
  and dropped entries that existed at v4, so `data/AFDB_IDs-512.txt` points
  largely at structures that no longer exist. Anyone reusing that file
  should expect ~8% yield, not 100%.
  Relaunched across the remaining **310,291** untried accessions at 48-way
  parallelism; 404s are cheap, so the limit is request rate, not bandwidth.
  At ~9 req/s and 8% yield that is ~6,300 more proteins by 15:00, for
  ~12,800 total -- about **3x** the original 4,212.

## 13:15 Full clean rebuild, per Paul: everything from scratch, no leak.

Paul's instruction: retrain the autoencoder, the decoder and the flow
matching model from scratch, on a properly sized dataset, with train and
validation split properly and no data leak, in one clean run.

- **Data: bulk proteome tarballs, not per-file HTTP.** The per-file sweep was
  capped twice over -- `AFDB_IDs-512.txt` is stale (only ~7.75% of its
  accessions still resolve under v6) so it tops out near 28,000, and at
  ~1.2 files/s it would need 8 h. AFDB publishes **v6 proteome tarballs**:
  the first 14 by size (bacteria and archaea, 4.33 GB) hold ~43,000
  structures, and bacterial chains are mostly <=512 residues at high pLDDT so
  the filter pass rate is good. Single stream measures **5.4 MB/s** while 3
  parallel streams aggregate only 2.5 MB/s, so the fetch is sequential by
  design. Half of each tar is `.cif.gz` that is skipped; only `.pdb.gz` is
  extracted, gunzipped to `{accession}.pdb`, and the tar deleted immediately
  so peak disk stays near one tarball plus the structures.
  This host truncates long transfers, so each tarball is re-requested with
  `-C -` until its local size matches Content-Length. A first version of that
  loop crawled at 0.1 MB/s against an available 5.4 MB/s and was rewritten.
- **The split is now homology-aware, and the first version of it was wrong.**
  `mmseqs2` was not installed, so the first attempt clustered MinHash
  signatures over 5-mer sets. A self-test on synthetic homologues at 90%
  identity caught **19 of 120 true pairs**: at 90% identity about
  `0.9**5 = 59%` of 5-mers survive, giving Jaccard ~0.42, just under the 0.45
  threshold -- and k-mer Jaccard cannot see remote homology at any threshold.
  **A leak check that reports "no leak" because it is blind is worse than
  none**, which is why it was self-tested before use.
  `mmseqs2` was then installed via Homebrew, and `scripts/ae2_split.py`
  clusters at **30% sequence identity** (the usual redundancy-removal
  threshold) and assigns **whole clusters** to one side, so no validation
  protein has a homologue above 30% identity in training.
  This matters specifically here: four of the 14 proteomes (E. coli,
  Salmonella, Shigella, Klebsiella) are Enterobacteriaceae sharing thousands
  of orthologues, and paralogue families inside each proteome do the same. A
  random split would have leaked heavily.
  Sanity check on the old random-AFDB cache: 4,212 proteins -> 4,133 clusters
  (1.02 proteins per cluster), i.e. almost no redundancy, as expected for a
  random sample. The proteome data will show real redundancy and is where
  this matters.
- **Consequence for the AE1 reference.** The 0.0753 A figure was measured on
  the old 402-protein validation set. The new split has a different
  validation set, so **AE1 must be re-measured on it** before any ratio is
  quoted. Comparing a new number against the old reference would be invalid.

## 13:35 AE1's own config settles the data question: AFDB, and we already match it.

Read out of `checkpoints/AE1_ucond_512.ckpt` (`hyper_parameters.cfg_ae`):

- **`database_name: afdb_rep_v4`** -- the shipped autoencoder trained on the
  AFDB **representative** set, not the PDB. Its selector:
  `min_length: 32, max_length: 512, min_plddt_avg: 80, fraction: 1.0`.
  Our cache builder already uses `MIN_LEN, MAX_LEN, MIN_PLDDT = 32, 512, 80`
  -- an exact match, so the AFDB choice in this project was correct and
  deliberate. (`configs/dataset/pdb/pdb_train_ucond.yaml`, which
  `training_ae.yaml` defaults to, is a different template with max_length 256
  and `fraction: 0.001`; it is not what the released 512-residue checkpoint
  used. Reading the repo config alone would have been misleading.)
- **Architecture:** latent_z_dim 8; encoder and decoder each 12 layers,
  token_dim 768, nheads 12, pair_repr_dim 256, seq_sep_dim 127,
  update_pair_repr False. Encoder pair features
  `rel_seq_sep, x1_bb_pair_dists_nm, x1_bb_pair_orientation`; decoder
  `rel_seq_sep, ca_coors_nm_pair_dists`.
- **Parameter count verified by prefix:** encoder 128.24 M + decoder
  127.94 M = **256.18 M**, with no EMA copy inflating it. So "23.82 M is
  10.8x smaller" rests on a measured count.
- **`normalize_latent: False` in AE1, while our `AEConfig` defaults to
  `True`.** This is a genuine mismatch and the fresh run will match AE1.
- **`GlobalRotationTransform` is in their training transforms**: AE1 sees
  every structure in a random global orientation. That is exactly the
  nuisance degree of freedom the local-frame arm removes by construction, so
  the comparison is aimed at the intended question.
- **`afdb_rep` is redundancy-reduced by construction.** Our bulk proteome
  data is the opposite -- four Enterobacteriaceae proteomes plus paralogue
  families within each organism. The 30%-identity cluster split is therefore
  not a nicety here; without it our validation number would not be
  comparable to a number measured on a representative set.

## 14:30 Flow matching model written, verified, and sized against theirs.

- **`laprot/ae2/flow.py`** -- rectified-flow velocity model over `(Ca, z)`,
  the exact pair the frozen decoder consumes, so the generative half matches
  La-Proteina's factorisation. 14.40 M params at token_dim 384 / 12 layers.
- **Canonicalisation instead of equivariance.** A sample's global orientation
  is arbitrary, so generation does not need an equivariant network -- it needs
  an orientation-consistent training distribution. Structures are rotated
  onto their Ca principal axes, axis signs fixed by the third moment, frame
  forced right-handed. This is the project's rotation-removal idea applied to
  generation, and it is why the trunk can be a plain transformer.
  Verified: rotation-invariant to **1e-14**, Ca pairwise distances preserved
  to **6e-15**, padding zeroed, gradients flow, sampling runs.
- **Limitation found by testing, then measured rather than hand-waved.**
  Near-degenerate inertia makes the frame unstable: on a synthetic helix a
  1e-3 nm perturbation swapped an axis and moved coordinates **2.4 nm**. No
  canonicalisation can avoid this (there is no continuous section of SO(3)
  over shape space). Prevalence on 1,500 real proteins: **0.8%** have a top-2
  eigenvalue ratio below 1.10 (**1.9%** for mid-2), median top-2 ratio 2.67.
  So ~98% of chains get a stable frame and the rest contribute a little label
  noise, not a correctness bug.
- **`scripts/ae2_flow_train.py`** -- freezes a trained AE, takes the
  deterministic `z = ln_z(mean)`, standardises `z` per dimension and Ca by one
  global scale (flow matching couples data to an isotropic N(0,I) prior; an
  unstandardised block would dominate the velocity target), stores both in the
  checkpoint so sampling inverts them.
- **Validation made deterministic.** The first version drew random `t` and
  random noise per validation; measured spread across repeats was **0.395 on
  a loss of ~3.8**, about 10%, which would have masked any real improvement.
  It now uses a fixed t-grid (0.125/0.375/0.625/0.875) and seeded noise:
  spread **0.00**.
- **Whole-system size, both measured from checkpoints.** `LD1_ucond_notri_512`
  bundles a frozen AE (256.18 M, `fm.*`) plus the flow network itself
  (158.40 M, `nn.*`):

  | | La-Proteina | ours | ratio |
  |---|---|---|---|
  | autoencoder | 256.18 M | 23.82 M | 10.8x |
  | flow network | 158.40 M | 14.40 M | 11.0x |
  | **whole system** | **414.58 M** | **38.22 M** | **10.8x** |

- **Honest limit on evaluating the flow model here:** designability needs
  sampling plus ESMFold, and `vendor/.../generate.py` hard-asserts CUDA. On
  this machine the flow model can be reported as held-out loss plus
  structural statistics (Ca-Ca distance distribution, radius of gyration,
  clash rate) against real data -- **not** as designability. Any claim about
  generation quality has to wait for a CUDA box.
- **14:45 `scripts/ae2_flow_eval.py`** -- held-out flow loss plus structural
  statistics, with the reference values measured on real validation chains
  rather than asserted. Sanity check on 120 real chains:

  | statistic | real (val) | textbook expectation |
  |---|---|---|
  | consecutive Ca-Ca | **0.3839 nm** | 3.8 A virtual bond |
  | spread within chain | **0.0037 nm** | very tight |
  | clash rate (<0.35 nm, non-adjacent) | **0.0000** | ~0 |
  | Rg length exponent | **0.4362** | ~0.4 for compact chains |

  The metric therefore reproduces known protein geometry before being pointed
  at a model, and samples are drawn at the SAME chain lengths as the real
  comparison set so the Rg numbers are like-for-like.
  **Stated in the script itself: these are necessary conditions, not
  designability.** A model can produce plausible Ca geometry and still
  generate nothing foldable. Designability needs CUDA and ESMFold.

## 13:40 Cache builder memory peak halved before the big build, not after.

Measured the existing cache at **266 bytes/residue** (coords in float16 are
83% of it). The old assembly built a list of per-protein records and then
called `np.concatenate` over it while the list was still fully alive, so two
complete copies existed at once:

| build size | data | old peak | new peak |
|---|---|---|---|
| 34,000 proteins (~6.1 M residues) | 1.62 GB | ~3.24 GB | ~1.7 GB |
| 45,000 proteins (~8.1 M residues) | 2.14 GB | ~4.29 GB | ~2.2 GB |

That mattered because at the time of measuring, swap was at **9.66 of
10.24 GB** and free RAM was 0.1 GB. A 4.3 GB transient during a two-hour
build is how a build dies at the end.

Now the builder fills preallocated arrays and drops each record as it is
copied, and refuses to write unless the volume has 1.3x headroom.

**Verified, because a silent change here would poison everything downstream:**
- new assembly vs old `np.concatenate` on synthetic records: all five arrays
  **byte-identical, dtypes included**;
- real 140-structure build: completes, disk check prints, `--val-ids
  /dev/null` accepted (0 of 0 requested, no crash);
- 78 accessions shared with the known-good `ae2_cache.npz`: **0 mismatches**
  across coords, mask, aatype, plddt and resseq, so the parser and the new
  assembly reproduce the existing cache exactly.

## 13:55 Measured the filter yield on bulk proteomes, which the old ID list hid.

`AFDB_IDs-512.txt` was pre-filtered to <=512 residues, so the random sweep
kept ~99.9% and told us nothing about real yield. Whole proteomes are not
pre-filtered. Measured on a 400-structure spread sample:

| outcome | count | share |
|---|---|---|
| kept | 297 | **74.25%** |
| rejected, pLDDT < 80 | 54 | 13.5% |
| rejected, length outside 32-512 | 49 | 12.25% |

Two consequences:
- **Raw downloads must exceed the target by ~35%.** 18,222 raw bulk is
  ~13,530 usable; with the random sweep that is ~21,100 usable now.
  Finishing the remaining proteomes (~25,000 raw) gives **~39,700 usable
  proteins**, clearing Paul's 34,000 with margin.
- **Bulk proteins are much longer**: median 242 residues against 149 in the
  random sweep (256 mean vs the old cache's 179). So the residue count rises
  faster than the protein count: **~9.1 M residues expected against the old
  cache's 0.75 M, about 12x more unique data.**

Disk is not a constraint: 4.2 GB holds 25,834 structures (tars are deleted
after extraction), ~4.1 GB more is needed, and 20 GB is free against a 10 GB
stop guard.

## 14:10 BIG has stopped improving, and why is NOT yet established.

Val loss over the last stretch: 0.00165 at 110k -> **0.00151 at 200k**, 8.5%
for 90,000 steps. Fitted exponent **-0.201** on loss over 150k->200k, so
about **-0.10 on RMSD**. At that rate, halving RMSD needs roughly **981x more
steps**. So this run cannot reach AE1 parity by training longer, whatever the
remaining compute. That part is solid.

**What the cause is, is not solid, and an earlier note in this plan leaned too
far toward "data-limited".** The logged val/train ratio sits at 0.85-0.94,
i.e. validation loss BELOW training loss, which would normally say there is no
overfitting after 203 epochs and therefore no data shortage. That inference
does not hold here, for two reasons:

1. the logged train loss is a **single batch** at that step (observed range
   0.00170-0.00202, so the noise is comparable to the effect being measured),
   while val is averaged over many batches;
2. validation reports whichever of raw/EMA weights scores better, and EMA is
   normally better, so part of the gap is EMA smoothing rather than
   generalisation.

A fair test needs train and val measured with the **same weights and the same
averaging**. Until then, "BIG is data-limited" is an open question, not a
finding, and the earlier 12x-data framing should be read as a hypothesis.

Conveniently, the fresh run is itself the experiment: same architecture and
step budget on ~12x the unique residues. If it lands well below 0.151, data
was the binding constraint; if it plateaus near the same place, the limit is
capacity, architecture or optimisation, and the next lever is not more data.

## 14:25 The whole campaign is chained and armed, with a guard before each step.

`scratchpad/launch.sh` is running and waiting on the downloads. It will, in
order: build the cache over both structure directories, cluster-split at 30%
identity, apply the split, **stop the BIG reference run**, re-measure AE1 on
the new split, train the fresh autoencoder (encoder + decoder together), then
train the flow model on that AE's latents, then evaluate it.

Ten abort guards, so a long run cannot start on data that failed a check:
- at least 30,000 raw structures before building anything;
- at least 25,000 proteins in the built cache;
- cache build, split and split-application each must exit clean;
- **val fraction must land in 4-18%** -- catches both a rounding-error holdout
  and a split that swallowed half the data;
- BIG must actually be gone before the GPU is reused (`pkill` then verify),
  since two MPS trainers at once is the one thing that reliably wrecks a run;
- the AE checkpoint must exist before the flow model is launched.

Sequencing is strict rather than parallel: the flow model starts only after
the AE exits, so they never share the GPU.

Budget: AE 400,000 steps (BIG measured 13.6 steps/s, so ~8 h), flow 200,000
steps. 400k steps at batch 3 and crop 128 is ~153 M residue-samples, about 17
epochs over the expected 9.1 M residues -- no heavy repetition, unlike the
203 epochs the earlier runs did over 4,212 proteins.

Verified before arming: checkpoints land at `checkpoints/ae2/<tag>_<arm>.pt`
so the flow step's path is right, and `--no-normalize-latent` really does set
`normalize_latent False`, which makes `ln_z` an Identity. That leaves the
latent at an arbitrary scale, which is exactly why the flow trainer
standardises `z` per dimension.

## 14:00 Found 1,602 downloaded structures that were never extracted.

The MYCLE proteome had no line in `bulk.log` at all -- not OK, not FAIL, not
SKIP -- because it was fetched by the first version of the script, before the
rewrite. Its 176 MB tar was sitting in the scratchpad: a **valid archive**
(`tar -tf` listed it cleanly, 1,602 `.pdb.gz` members) whose contents had
never reached `data/structures_bulk`. All 40 sampled accessions were absent.

Extracted it: **+1,602 structures, raw total 36,332**, spot-checked as a real
AlphaFold model (6,303 ATOM lines, correct header). Stale tar removed.

Also found and dismissed a scarier-looking line: `running total: 0 bulk
structures`. That is a glob overflow -- `ls data/structures_bulk/*.pdb` blows
past ARG_MAX once the directory holds 27,000+ files, so it prints nothing.
Cosmetic: every count in this plan comes from `find`, and the download loop's
disk guard uses `df`, so neither was affected. Not worth patching a script
that is nearly finished running.

## 14:15 Cross-proteome redundancy measured; the split holds up.

Whole bacterial proteomes raise a leakage risk the random AFDB sweep did not:
ECOLI and SALTY are both Enterobacteriaceae, and their orthologues often run
80-95% identical, so a 30%-identity clustering could in principle collapse the
dataset. Measured on a 4,000-structure sample spread across every downloaded
proteome (3,037 kept, 74.9% -- consistent with the 74.25% yield measured
earlier):

| | random AFDB sweep | cross-proteome sample |
|---|---|---|
| proteins | 4,212 | 3,037 |
| clusters at 30% id | 4,133 | **2,340** |
| proteins per cluster | 1.02 | **1.30** |
| largest cluster | 4 | 23 |
| singletons | 4,063 | 1,892 |

So redundancy does rise, but modestly: ~1.30x. The effective independent
dataset is roughly 39,700 / 1.30 = **~30,500 clusters**, which is still 7x the
entire old dataset. The split itself passed its own check -- 305 validation
proteins in 232 clusters, and **no cluster spans the split**, so no held-out
protein has a homologue above 30% identity in training.

**One bug found and fixed, in the log rather than the logic.** The script
printed `--min-seq-id --min-seq-id 0.3` and omitted `--cov-mode`, because the
line sliced `cmd[1:6]` (ending on the flag itself) and then re-appended the
flag. The actual subprocess call was always correct. Fixed anyway: the log
line that documents the parameter underwriting the no-leakage claim must be
trustworthy on its face, since that line is what ends up quoted in a writeup.
It now prints `easy-cluster <fasta> <out> <tmp> --min-seq-id 0.3 -c 0.5
--cov-mode 1 --threads 8 -v 1`.

## 14:30 Found and fixed a real flaw at chain ends. Worth ~5%, not ~48%.

Paul's target is now explicit: **under 0.1 A**. The reference run plateaued at
0.148 A and step-scaling is ~-0.10, so steps alone would need ~41x more. That
forced a look at WHERE the error lives, and the per-residue parquet answered
it: the worst 10% of residues carry **51.9%** of the squared error, and our
pooled/median ratio is 1.47 against AE1's 1.26 -- our tail is relatively worse
than theirs, which is a model weakness rather than a hard task property.

Decomposing the tail found the cause:

| distance from chain end | ours | AE1 | ratio |
|---|---|---|---|
| **0 (first/last residue)** | **0.4679** | 0.1229 | **3.81** |
| 1 | 0.1883 | 0.0932 | 2.02 |
| >=6 (interior) | 0.1520 | 0.0738 | 2.06 |

Residues within one of a terminus are **2.6% of residues but 12.8% of all
squared error**. The MET anomaly (3.80x, the worst of any amino acid) was
mostly this effect: terminal MET 0.4571 vs interior MET 0.2191 -- initiator
methionine sits at position 0.

**Cause.** At a terminus `curv` becomes parallel to `e1`, so `good=False` and
`_fill_nearest` replaced the ENTIRE frame -- including a perfectly valid
one-sided `e1` -- with a frame built around a *different* residue's geometry.
The old comment justified this by noting that no perpendicular to a single
vector can be chosen equivariantly. True, but it gave up too early: residue 0
has Ca_0, Ca_1, Ca_2, and three points span a plane. The docstring also
claimed ends "fall back to a one-sided frame", which the code did not do.

**Fix.** Three-point terminal frames, mirrored at the other end, functions of
the Ca trace alone. Verified: orthonormal to 2.3e-15, determinant exactly
1.000000, **exactly equivariant to 1.1e-14**, every chain end now a genuine
frame with zero neighbour copies, `frame_ok` semantics unchanged, and the full
suite at **23/23**.

**Regression-checked so the data experiment survives:** frames changed in
**0** places where the old code had a two-sided frame, and in 12 places (3.8%)
where it had been borrowing. The interior representation is untouched, so
matched-step comparisons against BIG stay valid for interior residues.

**Honest size of the win: ~5%.** From the measured error shares, 0.148 ->
~0.140 A, leaving 1.40x still to find. This was worth doing because it is a
genuine correctness bug and it is free at training time, but it is not the
route to 0.1 A. That route is data (tonight's 12x, measured by ~16:30) and
capacity.

## 14:35 What it would actually take to get under 0.1 A.

Paul's requirement is explicit now, so all three levers were measured rather
than assumed.

**Steps: dead end.** Val-loss exponent -0.201, so RMSD ~ steps^-0.10.
Halving needs ~981x more steps.

**Capacity: nearly flat, at least on the small dataset.** A3 (6.43 M) against
BIG (23.82 M), same data, matched steps:

| step | 6.43 M | 23.82 M | gain |
|---|---|---|---|
| 20k | 0.1983 | 0.1961 | 1.1% |
| 40k | 0.1759 | 0.1711 | 2.7% |
| 60k | 0.1666 | 0.1634 | 1.9% |

3.7x the parameters bought 1-3%: exponent **-0.015**. Important caveat: this
was measured where data was plausibly the binding constraint, so it is a lower
bound on what capacity is worth in a data-rich regime, not a verdict.

**Data: the only lever with room, and it is shallow.** Estimating its exponent
from the AE1 gap -- AE1 saw ~15,252x BIG's residues and is 1.86x better than
our post-fix 0.140 A -- gives **d = 0.064**. That estimate is deliberately
generous to us: it credits none of AE1's advantage to its 10.8x parameter
count, so the true data exponent is probably lower still.

**Consequences, stated plainly:**
- tonight (12x data, 0.140 A baseline): 12^0.064 = 1.17x -> **~0.119 A**;
- reaching 0.100 A by data alone needs **~186x** BIG's data, about 140 M
  residues or ~610,000 proteins -- a ~37 GB cache against **11 GB free**, so
  it does not fit this machine even with PDBs deleted after caching;
- the disk ceiling here (~11 GB) caps us near 180,000 proteins, which projects
  to ~0.108 A. Still not under 0.1.

So **0.1 A is very unlikely tonight, and is probably not reachable on this
machine by data alone.** The honest routes are: scale capacity as well as data
once the data-rich capacity exponent is known (which tonight measures, and
which costs some of the 10.8x size advantage), or find more architectural wins
of the kind the terminal-frame fix was. That fix is evidence such wins exist
-- our interior error is a fairly uniform ~2.06x AE1, and a uniform factor is
what scale or architecture has to close.

## 14:38 Fresh run launched. Every gate passed, and one number came in worse.

The chain ran unattended from downloads to training:

| step | result |
|---|---|
| raw structures | 50,894 (two dirs, de-duplicated to 50,892 accessions) |
| cache | **40,493 proteins / 9,930,514 residues** / 2,645 MB (79.6% yield: 5,127 failed pLDDT, 5,272 failed length) |
| split at 30% id | **18,807 clusters**, largest 242, 13,344 singletons |
| validation | **4,053 (10.01%) in 1,851 clusters**, no cluster spans the split |
| AE1 re-measured on THIS split | **0.07589 A** (120 proteins, 21,696 residues) |
| fresh AE | launched 14:37:54, 23.82 M, normalize_latent False |

**The honest reference is now 0.07589 A**, measured on the same held-out
proteins our model will be scored on. It is close to the old 0.0753 A, so the
new split is comparably hard -- but it is the figure to quote from here, and
the old one should not be used again.

**The number that came in worse than estimated: redundancy.** The 4,000-
structure sample suggested 1.30 proteins per cluster; the full set gives
**2.15**, with a largest cluster of 242. Whole proteomes share far more
orthologous families than a spread sample revealed -- ribosomal and other core
machinery recur across all twelve bacteria. So the data increase is two
different numbers depending on what drives scaling:

- raw residues: **13.2x** -> projects to 0.119 A
- independent clusters at 30% id: **4.55x** -> projects to 0.127 A

Tonight's realistic range is therefore **0.119-0.127 A**, slightly worse than
the 0.119 A quoted to Paul earlier, and that correction belongs on the record.
Diversity, not volume, is the thing we are short of: adding more bacterial
proteomes would keep inflating residues while barely moving cluster count.
If data turns out to be the binding lever, the next download should target
diverse organisms (eukaryotes, archaea, phages) rather than more bacteria.

## 14:50 The diversity lever is available, and it is all eukaryotic.

Since redundancy turned out to be 2.15 proteins per cluster and the shortage
is diversity rather than volume, the question is what else AFDB offers. The
cached proteome listing has 46 whole proteomes; we have 14. **All 32 remaining
are eukaryotes** (plus one actinobacterium): fungi (YEAST, SCHPO, CANAL,
AJECG, PARBA and five more), protists (PLAF7, DICDI, TRYB2, TRYCC, LEIIN),
plants (ARATH, MAIZE, SOYBN, ORYSJ) and animals (HUMAN, MOUSE, RAT, DANRE,
DROME, CAEEL and six helminths).

These sit at enormous phylogenetic distance from twelve bacteria and one
archaeon, so at 30% identity they would form almost entirely new clusters --
precisely the axis we are short on. A diversity-first queue is prepared in
`scratchpad/diverse.txt`, ordered small-and-distant first.

**Not started, deliberately.** Two reasons: eukaryotic proteomes are large and
12 GB of disk remains, so this needs incremental caching (download, cache,
delete the PDBs, repeat) rather than the current download-everything-first
flow; and the running job is the experiment that tells us whether data is the
binding lever at all. Spending disk and I/O on more data before reading that
result would be guessing. The decision point is the 50k-step comparison
against BIG's 0.165 A.

Expect lower yield from eukaryotes than the 79.6% seen here: more proteins
exceed 512 residues and disordered regions fail the pLDDT >= 80 filter.
- **14:52 KL weight checked against AE1, and it matches.** The first loss row
  showed KL contributing 54% of total (`struct 0.00143`, `kl 16.72 x 1e-4 =
  0.00167`), which would be worth chasing if we were over-regularising
  relative to the reference. We are not: AE1's own config carries
  `kl: {weight: 0.0001}`, identical to ours. All three latent-side settings
  are now verified equal to AE1 -- `latent_z_dim 8`, `normalize_latent False`,
  `kl weight 1e-4` -- so none of them explains the gap, and none of them is a
  confound in the comparison.

## 14:53 First FRESH validation: 0.2490 A at 10k, against BIG's 0.2503 A.

Identical, 0.5% apart. That is **not** evidence that data does not matter, and
it would be a mistake to read it that way. At batch 3 and crop 128 each step
consumes 384 residues, so:

| step | BIG epochs (0.75 M residues) | FRESH epochs (9.93 M) |
|---|---|---|
| 10k | 5.1 | 0.39 |
| 50k | 25.5 | 1.93 |
| 100k | 50.9 | 3.87 |
| 400k | 203.7 | 15.5 |

At 10k neither run is repetition-limited -- BIG had cycled its data only ~5
times and FRESH had not finished a single pass -- so the extra data has had no
opportunity to pay. The two curves *should* coincide here, and they do, which
is a mild check that nothing about the new cache or the terminal-frame change
broke the model.

The divergence, if it comes, appears where BIG's repetition accumulates: 25
epochs against 1.9 at 50k, 51 against 3.9 at 100k. **The 50k and 100k points
are the real test**, and the honest reading of 10k is "no information yet".

## 15:00 Diversity path unblocked (built, tested, NOT started).

The eukaryotic queue is ~22 GB of PDBs against ~11 GB free, so it only works
if each proteome is cached and its PDBs deleted before the next is fetched.
That produces several cache files, which then have to become one.

**`scripts/ae2_cache_merge.py`** does that without the memory blow-up a naive
merge would cause (`np.concatenate` over loaded caches holds every input plus
the output; one 40,000-protein cache is 2.65 GB). Each output field is built
as a memory-mapped `.npy`, filled one input at a time, and the finished files
are zipped into the `.npz` with `zipfile` directly, so the archive is never in
RAM either. Peak is one input's largest array.

Two correctness decisions worth recording:
- **duplicate accessions dropped, first file winning.** Reference proteomes
  overlap, and a protein present twice could otherwise land in both train and
  validation -- leakage by bookkeeping rather than by homology.
- **`is_val` deliberately not carried over.** A cluster that is a singleton in
  one file may have homologues in another, so the split must be recomputed
  over the merged set. The merged file is written all-training and the script
  says so on exit.

Verified on two overlapping 90-protein caches: 170 proteins out (10
duplicates dropped), **0 mismatches** against the sources across all five
arrays, no duplicates in the output, `starts` consistent with
`cumsum(lengths)`, `is_val` all False, and `Cache` loads the result.

**`scratchpad/diverse_fetch.sh`** drives it: fetch, cache, delete PDBs,
repeat, with a 7 GB disk floor. Writing it exposed a real bug -- `one_tar.sh`
hardcoded `data/structures_bulk` and silently ignored any destination passed
to it, so every eukaryotic proteome would have landed in the bacterial
directory and been merged into the wrong cache. It now takes the destination
as its second argument, defaulting to the old path.

**Still not started**, for the same reason as before: the 50k comparison
decides whether data is the lever worth spending disk and I/O on.

## 15:40 Correction: data IS helping. My fit-gap inference was wrong.

**The direct measurement, EMA against EMA at matched steps:**

| step | FRESH (9.93 M res) | BIG (0.75 M res) | FRESH better |
|---|---|---|---|
| 10k | 0.24854 | 0.2503 | 0.7% |
| 20k | 0.18679 | 0.1961 | 4.7% |
| 40k | 0.15836 | 0.1711 | **7.4%** |

The gap widens exactly as the epoch arithmetic predicted: nothing at 10k when
neither run is repeating, growing as BIG starts cycling. **Data is the lever
after all.**

**Where my reasoning went wrong.** I ran a train-vs-val fit gap on BIG, got
1.035 on RMSD after 117 epochs, and concluded "no generalisation gap, so the
model is underfitting, so more data cannot help". The first two clauses are
fine; the third does not follow. A fit gap measures **memorisation**, and its
absence does not imply more data is worthless -- data can also help by
reducing repetition staleness and covering more of conformational space, which
is an optimisation effect rather than a generalisation one. BIG's own history
shows it plainly: its exponent was -0.197 over 20k-40k and collapsed to
**-0.083** over 40k-230k, which is when repetition set in. FRESH holds
**-0.238** at the same point, steeper than BIG ever was.

The lesson for this project: an inference from a diagnostic lost to a direct
matched-step experiment. Where both are available, the experiment wins.

**Updated projection at 400k, by how the exponent flattens:**

| exponent held from 40k | RMSD at 400k |
|---|---|
| -0.08 (BIG's repetition-era rate) | 0.132 A |
| -0.12 | 0.120 A |
| -0.15 | 0.112 A |
| **-0.20** | **0.100 A** |
| -0.24 (current rate) | 0.091 A |

So **under 0.1 A is genuinely in play tonight**, needing the exponent to hold
near -0.20. That is plausible rather than wishful: FRESH reaches only 15.5
epochs by 400k against BIG's 203.7, and repetition is what flattened BIG.

**Paul's decision recorded: accuracy over size.** If FRESH plateaus above
0.1 A, scale capacity even though it costs the 10.8x size claim, and report
the honest ratio achieved.
- **15:40 Decision: the eukaryotic fetch stays parked, even though data is now
  proven to be the lever.** Three reasons. The data cannot help the run already
  in flight -- only a future one. The current trajectory (-0.210 over 30k-40k)
  projects **0.098 A at 400k**, so the run on track to Paul's target should not
  be put at risk. And the fetch's caching bursts compete for CPU with the
  trainer's data loading; a 20% slowdown would add ~1.7 h and push the flow
  model past midnight. Revisit when FRESH's curve flattens or finishes -- at
  that point more data (or capacity, which Paul has authorised at the cost of
  the size claim) becomes the next arm rather than a parallel distraction.

## 15:55 50k point in. Data confirmed; the extrapolation is calibrated, and honest.

| step | FRESH | BIG | FRESH better |
|---|---|---|---|
| 10k | 0.2485 | 0.2503 | +0.7% |
| 20k | 0.1868 | 0.1961 | +4.7% |
| 40k | 0.1584 | 0.1711 | +7.4% |
| **50k** | **0.1542** | 0.1654 | **+6.7%** |

**Step efficiency: FRESH reaches 0.1542 A at 50k; BIG needed 120k. 2.4x.**

**On projecting forward, with the over-optimism measured rather than guessed.**
A fit on FRESH's 20k-50k range gives exponent -0.213 and predicts 0.098 A at
400k. Before trusting that, the same method was tested on BIG, where the
answer is known:

- BIG fitted on 20k-50k only: exponent -0.186, predicting **0.125 A** at 230k;
- BIG actually finished at **0.148 A**, so the early fit **over-predicted by
  19%**, because its exponent flattened from -0.186 to -0.115 over the full
  range.

Applying that measured bias to FRESH gives **~0.116 A at 400k**, and the
defensible range is **0.107-0.121 A**. So the 0.098 A figure quoted at 15:40
was an uncalibrated early-range extrapolation and should be read as the
optimistic end, not the expectation.

**Consequence: under 0.1 A probably needs the capacity arm**, which Paul has
pre-authorised at the cost of the size claim. The sensible moment to decide is
around 100k-150k, when FRESH's own flattening is visible rather than inferred
from BIG's. Shortening FRESH and spending the remaining night on a larger
model may then beat running FRESH to 400k -- but that depends on the
data-rich capacity exponent, which has never been measured, so it will be
measured before a night is committed to it.
- **16:10 60k: FRESH 0.1490 A vs BIG 0.1634 A (+8.8%, gap still widening).**
  **FRESH has matched BIG's entire 230,000-step run in 60,000 steps** --
  BIG finished at 0.1480 A. That is ~3.8x step efficiency from data alone, on
  identical architecture and hyperparameters. Raw 20k-60k fit now -0.203,
  projecting 0.101 A at 400k; calibrated by BIG's measured 19% early-fit bias,
  **~0.120 A**. AE1 on this split remains 0.07589 A.

## 16:20 70k: already past BIG's final value. And a better route to 0.1 A.

FRESH at 70k is **0.1479 A**, against BIG's **0.1480 A final after 230,000
steps** -- beaten at 3.3x fewer steps, same architecture, same hyperparameters.
+7.2% at matched step.

**The projection, now calibrated at matched fit ranges.** Applying a bias
measured on an early range to a later fit would double-count flattening, so
BIG was re-used to measure the bias for each fit range separately:

| fit range | BIG's bias | FRESH exp | FRESH at 400k |
|---|---|---|---|
| 20k-70k | x1.141 | -0.188 | 0.1195 A |
| 40k-70k | x1.072 | -0.130 | 0.1259 A |
| 50k-70k | x1.056 | -0.127 | 0.1246 A |

Three ranges converge on **~0.120-0.126 A at 400k**. Tonight will not reach
0.1 A.

**But the lever is wall-clock, not architecture.** Extrapolating the
bias-corrected 40k-70k fit:

| steps | hours at 13 st/s | RMSD |
|---|---|---|
| 0.4 M | 8.5 | 0.126 A |
| 0.8 M | 17 | 0.115 A |
| 1.5 M | 32 | 0.106 A |
| **2.3 M** | **~50** | **0.100 A** |
| 3.0 M | 64 | 0.097 A |

So **0.1 A is reachable with the current 23.82 M model** -- about 50 hours of
continuous training, roughly two days -- **and the 10.8x size claim survives
intact.** Paul pre-authorised dropping it; on this evidence he does not have
to.

**A bigger model looks worse, not better, for this target.** At 50.66 M the
rate falls to ~6.1 steps/s, so a night buys ~143k steps instead of ~400k.
Even granting capacity an optimistic -0.25 exponent (vs the -0.015 measured on
starved data), that lands near 0.113 A -- worse than simply running the small
model longer. Capacity only becomes the right lever if the small model's
exponent collapses.

**Caveat stated plainly: the 2.3 M figure extrapolates 33x beyond the measured
range**, and BIG's exponent kept flattening, so it is a floor on the effort
rather than a promise. Adding the parked eukaryotic data would hold the
exponent steeper for longer and cut that number -- which is now the strongest
argument for running that fetch, once FRESH is done competing for CPU.

**Plan: let FRESH finish its 400k and the flow model tonight, then resume the
same checkpoint (`--resume` exists) rather than switching architecture.**
- **16:35 80k: EMA 0.14415 A** (console showed 0.169 A because the trainer
  reported the RAW model, which had the lower loss). Fit from 40k on EMA-only
  points: -0.134, calibrated **0.125 A at 400k** -- unchanged.
- **A reporting bug caught before it cost us the headline number.** The
  trainer picks raw-vs-EMA by validation **loss**, which carries KL and
  sequence terms; `ae2_eval.py` then followed that stored flag. At step 80,000
  raw won on loss while its RMSD was **0.16895 A against the EMA's
  0.14415 A** -- so had the final checkpoint been saved on a raw-wins step,
  the reported result would have been **17% worse for no reason but a
  criterion mismatch**. `--weights {auto,ema,raw}` is now explicit, and the
  final number will be reported by scoring both and naming which was used.
  Selecting between raw and EMA on the validation set is legitimate model
  selection, not test-set shopping, since that is the set we select on
  throughout -- but it has to be disclosed, so it is written down here.

## 16:50 FRESH scored on AE1's exact protocol at 90k: 0.14613 A, 1.93x AE1.

The training curve is measured on 128-residue crops; AE1's 0.07589 A came from
`ae2_eval.py` on full proteins. Those are different protocols, so FRESH was
scored the same way AE1 was -- **same split, same 120 proteins, same 21,696
residues, EMA weights**:

| metric | FRESH @90k | AE1 | ratio |
|---|---|---|---|
| **pooled all-atom RMSD** | **0.14613 A** | **0.07589 A** | **1.93x** |
| median residue RMSD | 0.09681 A | 0.06021 A | 1.61x |
| backbone | 0.11815 A | 0.05846 A | 2.02x |
| side chain | 0.18848 A | 0.09869 A | 1.91x |
| chi1 MAE | 3.593 deg | 2.157 deg | 1.67x |
| AE parameters | 23.82 M | 256.18 M | **10.8x fewer** |

Two notes on honesty here:
- A first run at n=40 gave 0.13337 A (1.76x). That was sample noise, not a
  better result; matching AE1's n=120 moved it to 0.14613 A. The matched
  figure is the one that counts.
- **The median residue is already 0.09681 A, under Paul's 0.1 A target.** That
  is a real number but a more forgiving statistic -- AE1 scores 0.06021 A on
  it -- and the pre-registered metric E1 is the **pooled** RMSD. So the
  headline stays 0.146 A and the median is reported beside it, never instead
  of it.

Useful byproduct: the eval-protocol figure (0.14613) sits close to the
crop-based training curve at the same step (0.14368), so the training curve
can be read as roughly protocol-comparable, and the 400k projection of
~0.127 A translates to ~1.67x AE1.

Also notable: **backbone is our weakest ratio (2.02x)**, worse than side
chains, which is counter-intuitive given the Ca trace is handed to the
decoder -- N, C and O still have to be placed from the latent. Worth a look
once the run is done.
- **17:00 100k: EMA 0.14101 A vs BIG 0.155 = +9.0%, the widest gap yet.**
  **The exponent-collapse trigger is NOT hit.** The interval exponents
  oscillate -0.118, -0.191, -0.048, -0.191, -0.028, -0.178, which is a
  +-2% noise band on a 72-protein validation set, not a trend -- the two flat
  readings at 60k-70k and 80k-90k that prompted the warning were noise, and
  the following intervals recovered. Individual intervals are therefore
  uninformative here; only multi-point fits are.
  Four fit ranges now converge tightly: from 20k **0.1261 A**, from 40k
  **0.1271 A**, from 60k **0.1278 A**, from 70k **0.1249 A**. So **~0.125-0.128 A
  at 400k**, and the wall-clock route to 0.1 A with the current 23.82 M model
  stands. No switch to capacity.
- **17:15 110k: EMA 0.14077 A vs BIG 0.1544 = +8.8%.** Inside the noise band;
  nothing material.
- **Chased the backbone weakness (2.02x, worse than side chains at 1.91x) to a
  promising lead, then disqualified the evidence for it.** `offset_prior`
  makes the decoder predict each atom's mean position in the Ca-frame plus a
  residual, which is exactly where backbone atoms are nearly constant, so it
  should help precisely where we are weakest. The archive appeared to support
  it: `p1prior_local` (prior on) beat `n0_local` (prior off) by **10.4% at 5k
  and 7.2% at 10k** on validation loss, same 256/6+6 architecture, same lr,
  seed, crop, KL and EMA.
  **But the two runs used different batch sizes -- 8 against 3 -- so the prior
  arm saw 2.67x more residues per step.** At matched *steps* that alone
  predicts an advantage, and the comparison cannot separate it from the
  prior's effect. The lead stays open and well-motivated; the evidence for it
  does not survive, and it needs a clean matched-batch test before it goes
  anywhere near a recommendation. Noting it rather than acting on it, and
  FRESH cannot adopt it mid-run in any case: the prior adds parameters, so the
  state dict would not load.
- **17:30 120k: EMA 0.13954 A vs BIG 0.1533 = +9.0%.** On track; fits agree on
  ~0.128 A at 400k.

### The 'resume to 2.3 M steps' plan was broken, and the obvious fix is not enough

Tested `--resume` rather than trusting it, because the whole path to 0.1 A
rested on it. It restored weights and the EMA shadow but **not** the optimizer
moments, the scheduler position or the step counter, and `lr_at` is computed
from the loop step. So a resume re-ran warmup and restarted the cosine:
tonight's run anneals to the 5% floor at **1.5e-05**, and a naive continuation
would have climbed straight back to **3.0e-04 -- a 20x jump into a converged
model.** Nothing would have crashed; the model would simply have been damaged
and the projection quietly invalidated.

Added `--start-step` (shifts the schedule by the global step), `--const-lr`
(holds the rate flat), optimizer state in every checkpoint with restore on
resume, `global_step` in the blob, and clamping so an overrun cannot make the
cosine rise again. Unit-tested, asserts passing.

**But `--start-step` is necessary and not sufficient.** At step 400,000 of a
2.3 M cosine the rate is **2.79e-04 -- still 19x the annealed value.** A
schedule that has already annealed cannot be extended; any cosine continuation
is a warm restart, whatever the offset. The three real options:

| option | what it is | cost | risk |
|---|---|---|---|
| **A: single 2.3 M run** | one cosine over the full budget | ~50 h from scratch | none to the method; matches the basis the projection was fitted on |
| **B: warm restart** | continue tonight's weights, cosine to 2.3 M | reuses tonight's 8.5 h | unproven here; SGDR-style restarts usually dip then recover, and may end better than A |
| **C: constant low LR** | `--const-lr 1.5e-05` | reuses tonight's work | safe but slow; likely leaves gains on the table |

A matches the extrapolation's basis and is the defensible headline attempt.
B is probably better in practice, since it starts from a good model, but it is
not something to promise. **It is also cheap to settle empirically: a 20,000
step warm restart is ~26 minutes.** Running that test once FRESH finishes, and
choosing A or B on the measurement rather than on the literature.

### 18:05 CORRECTION: designability IS measurable on this Mac. I was wrong.

I wrote "designability needs CUDA + ESMFold and cannot be measured here"
repeatedly in this plan and in every loop prompt. **That is false, and Paul
caught it.** `facebook/esmfold_v1` runs here on **CPU in fp32** and has
already been used in this project: `scripts/a2_designability.py` holds 461
scored rows, loads the model in 12.7 s, peaks at 3.61 GB RSS, and takes a
**median 25.7 s per sequence** (max 255 s). The 180 s/sequence abort threshold
in `AGENT-2-designability.md` was never approached.

So the one experiment I had just told Paul was blocking a workshop submission
is not blocked at all. ~100 samples is about an hour of CPU, which can run
while the GPU trains.

**This changes tonight's plan.** After the flow model finishes, the chain
continues: sample from the flow, decode to all-atom with sequence, refold the
generated sequence with ESMFold, and score scRMSD against the generated
structure -- co-designability, the metric that actually matters, and the one
La-Proteina is judged on. `a2_designability.py` is resume-aware, so it can be
run incrementally and interrupted safely.

Every earlier claim in this file that designability is out of reach is
withdrawn. Note for calibration: the existing `etaz1.5_a3bank` arm scored
scTM 0.635 and scRMSD 8.06 A, so this pipeline has produced poor designability
before -- the measurement is available, but a good number is not assured.

### 17:45 140k: a real plateau, but not the end of the run. Projection revised down.

130k 0.13999 and 140k 0.14103 put three points flat-to-rising from 120k's
0.13954, which is the multi-point signal I said was required before re-raising
the plateau question. **And it is not RMSD noise this time: `val_loss` is
identical at 0.001490 across 120k, 130k and 140k, with the structure term flat
at 0.000200 since 100k.** The model has genuinely stopped improving at the
current learning rate. Fits over the last 4-5 points give exponents of +0.009
and -0.008 -- flat -- projecting 0.139-0.142 rather than 0.128.

**But reading that as the final answer would be as wrong as the optimistic
fit was.** At 140k the rate is still **2.22e-04, 74% of peak**; most of the
cosine anneal is ahead (53% of peak at 200k, 19% at 300k, 5% at 400k), and
cosine schedules deliver much of their gain in that final descent. BIG's own
history shows it: from 0.1533 at 120k -- 52% through its schedule -- it fell
to 0.1480 by 230k, a **3.5% late-anneal gain**, while looking similarly stuck
beforehand.

FRESH is only 35% through, so it has more anneal left than BIG had:

| scenario | 400k estimate |
|---|---|
| gains BIG's 3.5% | **0.135 A** |
| anneal pays double, for its longer remaining descent | **0.130 A** |

**Revised honest range: 0.130-0.135 A at 400k, against the 0.128 I reported
earlier.** Logging the downgrade rather than quietly keeping the better
number. The plateau also strengthens the case for more data over more steps,
since the loss is flat while the learning rate is still high -- and it says
the 2.3 M-step route to 0.1 A is optimistic, because it was fitted on the
pre-plateau slope. That gets re-fitted after the anneal, not now.
- **17:55 150k: 0.13937, a new best, and the loss moved too (0.001490 ->
  0.001460). My "genuine plateau" call at 140k was too strong.** Three
  identical loss readings were a slow patch, not a ceiling; one more point
  broke it. The lesson from the 60k-90k noise episode applied again and I
  still over-read it: on this validation set, three points are not enough to
  declare a plateau either. What I should have said is that improvement had
  slowed to the point where the late anneal carries the result.
  The revised **0.130-0.135 A** range is unaffected and still stands -- window
  fits now give 0.141 (last 4), 0.137 (last 6), 0.133 (last 8), 0.129 (last
  10), which straddle it. The downgrade from 0.128 was right; the reason I
  gave for it was overstated.

### 18:20 Designability pipeline built and tested, ahead of the flow model

160k: 0.13910, a third consecutive best, loss still falling (0.001430).
Nothing to decide, so the idle time went on Paul's standing instruction.

`scripts/ae2_sample.py` samples the flow, un-standardises z and Ca with the
scales stored in the flow checkpoint, decodes to all-atom with sequence, and
writes the npz the existing scorer reads. `ae2_small` is registered as an arm
in `a2_designability.py`, so scoring is one command once the flow exists.

Two traps the script exists to neutralise, both documented in it:
* **Units.** The decoder returns nanometres and the scorer reads Angstrom;
  the protocol notes this trap explicitly, since reading one as the other
  scales every structure by 10x and destroys every scTM silently. Converted
  once, and `--self-test` asserts the spacing of what we write.
* **The unknown-residue slot.** The sequence head has N_AA + 1 classes and
  `decode_seq` raises on anything outside 0..19, so the argmax is taken over
  the 20 real classes; the script reports how often class 20 would have won,
  because a high rate would mean the head is unreliable.

**Verified now rather than at midnight**, using the AE on real validation
proteins since no flow checkpoint exists yet:
- Ca-Ca spacing of the written coordinates **3.8934 A** (nanometres would read
  0.38) -- units correct.
- aatype range **0..19**, unknown slot won **0** times.
- The scorer's own readers accept the file: `decode_seq` returned a
  128-residue sequence, `ref_atom37_mask` gave (128, 37) expecting 1,035
  atoms, Ca-Ca **3.845 A** after the npz round trip. **Contract OK.**

Everything is tested except flow sampling itself, which needs the checkpoint.
- **18:45 180k: 0.13694, new best and +9.3% over BIG -- the widest gap of the
  run.** A clear 1.6% step down from the 160k best, which retires the plateau
  question for good. Window fits now 0.1283 (last 5), 0.1346 (last 8), 0.1312
  (last 12); the **0.130-0.135 A** range holds, toward its optimistic end.
  The 18-point fit says 0.114 but spans the steep early phase and is ignored.
- **18:55 190k: 0.13542, a second consecutive best** (0.13973 -> 0.13694 ->
  0.13542). The recent slope has steepened sharply: the last 4 points fit
  -0.174, projecting **0.1193 A**, and the last 6 give 0.1250 -- while the
  longer windows still say 0.1319 (last 9) and 0.1304 (last 13). This is what
  the anneal paying out should look like.
  **Not revising the 0.130-0.135 range on two points.** Having twice
  over-read short windows pessimistically, the same discipline applies to an
  optimistic swing: the long windows are the ones that have survived, and they
  still straddle the stated range. If 210k and 220k hold this slope the range
  comes down, and that is when to say so.
- **19:35 230k: 0.13322, new best -- and 230,000 steps is exactly where BIG
  stopped, at 0.1480.** So at **identical architecture, identical
  hyperparameters, identical step count, differing only in training data
  (9.93 M residues against 0.75 M), FRESH is 10.0% better.** No extrapolation,
  no calibration, no fitting: a matched endpoint. This is the cleanest number
  the campaign has produced and the one to lead with on the data question.
  FRESH still has 170,000 steps and most of its anneal left.

### 21:00 Retracting the "~2 days to 0.1 A" route. It was wrong by orders of magnitude.

290k: 0.13229, a marginal best. The last 8 points (220k-290k) move only
0.13393 -> 0.13229: **1.2% over 70,000 steps.** That is now 8 points, past the
~5-point bar I set for myself, so this is a trend and not another noise scare.

Fits from 200k, 230k and 250k give exponents of -0.054, -0.044 and -0.113,
projecting **0.127-0.131 A at 400k** -- the stated range holds, at its
optimistic end.

**But extrapolating the current slope to 0.100 A needs ~1.8e+08 steps, about
five months of continuous training.** The anneal still to come will beat that
figure, and the exact number is not the point: **the earlier estimate of
2.3 M steps / ~50 hours is retracted.** It was fitted on the steep pre-100k
phase, and I carried it forward for hours after the slope had changed. More
steps will not reach 0.1 A with this model on this data.

**What I now think the result actually is.** The honest reading:
1. **0.1 A is not a training-time problem.** It needs more capacity or more
   data, or it needs to be abandoned as a target.
2. **It is probably the wrong target.** 0.132 A against AE1's 0.076 A -- both
   sit roughly 7x below the coordinate uncertainty of the pLDDT >= 80
   AlphaFold structures being reconstructed. Spending months of compute to
   move 0.132 -> 0.100 plausibly changes nothing downstream.
3. **The banked results are the valuable ones**: 10.0% better than the
   identical model at a matched 230k steps on 13x the data (no fitting, no
   extrapolation), and a 10.8x smaller autoencoder within 1.93x of
   La-Proteina.
4. **Designability decides the project**, and if it comes back poor, AE
   accuracy was never the bottleneck -- the generator would be.

So the recommendation is to stop chasing 0.1 A on the autoencoder and spend
the remaining effort on the flow model, designability, and the extra
eukaryotic data, which produced the only clean win of the campaign.

### 21:10 Paul: co-designability is a GOAL to score high on, not just a check

Recorded as a standing objective. That changes the plan for tonight's tail in
one important way: **the cheap sampling knobs get swept before any conclusion
is drawn about the model.** Co-designability depends on the generated backbone
being foldable AND the generated sequence encoding that same fold, and both
are sensitive to sampling settings that cost minutes rather than hours:

1. **Latent noise scale.** This project's own protocol states that a novelty
   claim must beat a *tuned* noise baseline, not the default -- tuned noise
   was decisive for the earlier arms. `ae2_sample.py` samples z from the flow
   directly; a scale knob on the latent is the first thing to try.
2. **Euler steps.** Currently 100. The flow evaluator uses 200. Cheap to raise.
3. **Chain length.** 128 for comparability with the B1 arm; shorter chains are
   easier to fold and the length dependence is worth knowing.

Retraining is the expensive last resort, not the first move. The order is:
dry-run the sampler, score a small batch, sweep noise and steps, and only then
judge the model. Logged so the tail of the night does not spend an hour
scoring one unconsidered setting and call it the answer.

### 22:10 Two corrections: the "expect 8 A" warning was wrong, and reconstruction does not gate designability

Paul asked whether failing to reach 0.1 A reconstruction blocks chasing
designability. Checking `results/a2_designability.parquet` (461 rows, **all of
them produced with La-Proteina's own AE1 at 0.076 A reconstruction**):

| arm | n | median scRMSD | mean scTM | fraction < 2 A |
|---|---|---|---|---|
| B4_mpnn | 120 | 0.572 | 0.969 | **93.3%** |
| mpnn_etaz1.5 | 21 | 0.626 | 0.970 | 95.2% |
| mpnn_highnoise | 60 | 0.689 | 0.967 | 96.7% |
| **B0_default** | 100 | **0.703** | 0.947 | **90.0%** |
| rep_hyd6 | 30 | 0.711 | 0.929 | 83.3% |
| highnoise_global_1.0 | 100 | 2.781 | 0.787 | 46.0% |
| etaz1.5_a3bank | 30 | 9.480 | 0.635 | 23.3% |

**Correction 1.** I have repeatedly warned Paul to "expect a poor number,
this project scored scRMSD 8.06 A". That figure is from `etaz1.5_a3bank`, a
**deliberately detuned high-latent-noise exploration arm** -- the worst of
seven. The *default* settings score **0.703 A median and 90% designable**.
Quoting the worst arm as the expectation was wrong and I repeated it in every
loop prompt for hours. Withdrawn.

**Correction 2, answering the question.** Designability across these arms
spans **0.572 A to 9.480 A median -- a 13x swing -- with the autoencoder held
constant at 0.076 A.** The variation is driven almost entirely by sampling
settings, chiefly latent noise scale. So reconstruction accuracy is not what
gates designability here; sampling is. Our deficit is 0.132 against 0.076, a
gap of 0.056 A, which is **under 3% of the 2 A designable bar** and about 8%
of a good arm's median scRMSD. It is not nothing, but it is not the binding
constraint, and it is far smaller than the 13x the sampling knobs move.

This strengthens the plan already in place: sweep `--z-temp` and `--steps`
before drawing any conclusion about the model, and compare against B0_default
rather than against the detuned arm.

### 22:20 Paul is right about canonicalisation, and I argued against my own data

Asked whether simplifying the latent space should help the generator mimic the
distribution, I had just told him the opposite: that frame instability makes
the generative target discontinuous and was my main structural worry. **That
contradicted a measurement already in this file** (line ~577): the 2.4 nm axis
swap was a **synthetic perfect helix**, and on 1,500 real proteins only
**0.8%** have a top-2 inertia ratio below 1.10, **1.9%** for mid-2, median
ratio **2.67** -- which I myself concluded was "a little label noise, not a
correctness bug". Quoting the synthetic worst case as a general generation
risk was wrong.

**His argument is sound and the measurement supports it.** Without
canonicalisation the distribution contains every rotation of every structure,
so the model must either be equivariant by construction or spend capacity on
SO(3) orbits. Canonicalising collapses each orbit to one representative,
removing **3 nuisance dimensions** from what has to be modelled -- cleanly for
~98% of chains, at the cost of label noise on the ~2% that are near-degenerate.
For a 14.4 M-parameter flow trained for a few hours, not spending capacity on
rotations is a real advantage, and it is why the trunk can be a plain
transformer at all.

**Revising my confidence up: ~25% -> ~40%** for clearing 50% designable
tonight. The dominant remaining risk is not canonicalisation; it is simply
that the flow is small and briefly trained against La-Proteina's 158 M.

Falsifiable prediction, worth checking when samples exist: if canonicalisation
were hurting generation through frame instability, bad samples should
concentrate among chains whose inertia tensor is near-degenerate. That
correlation is cheap to compute from the generated Ca traces, so it can be
tested rather than argued.

## 23:15 THE AUTOENCODER IS FINISHED. 400,000 steps, 30,880 s wall.

**Final: 0.13148 A EMA** at 400k (raw 0.13499, so EMA is the right choice and
the checkpoint's own `use_ema` flag agrees). Best over the run **0.13106 A at
320k**. Validation loss 0.001180, still falling at the end.

**Against BIG -- identical architecture, identical hyperparameters, 13x the
data: 0.13148 vs 0.1480 = 11.2% better.** BIG needed 230,000 steps to reach
0.1480; FRESH passed that value at **70,000** steps.

The projection history, for the record: I quoted 0.120, then 0.125, then
0.127-0.131 after the mid-run slowdown. **The outcome, 0.1315, is at the
pessimistic edge of the final range and outside every earlier one.** Every
revision was downward, which says the early fits were systematically
optimistic -- worth remembering next time a power law is fitted on the first
third of a run.

Launched the definitive scoring in the background: `ae2_eval.py` on the **full
4,053-protein validation split** for both `--weights ema` and `--weights raw`.
All the +-2% wobble tonight came from scoring only 120 proteins; this removes
that. AE1 gets re-scored on the same set for an honest final ratio.

### 23:20 The chain aborted on my own bug. Diagnosed, fixed, relaunched; ~7 minutes lost.

Six seconds after the AE finished, `launch.sh` started the flow trainer and it
died:

```
TypeError: Cannot convert a MPS Tensor to float64 dtype as the MPS
framework doesn't support float64.
  laprot/ae2/flow.py:83 in canonicalise -> torch.linalg.eigh(cov.double())
```

**My bug, and my testing gap.** I wrote `canonicalise` to do the 3x3
eigendecomposition in float64 -- correctly, because the eigenvectors of a
near-degenerate covariance are ill-conditioned and float32 visibly perturbs
the frame -- and then verified the function **only on CPU**: rotation
invariance 1e-14, distances 6e-15, degenerate shapes, 23/23 self-tests. The
flow trainer runs on MPS, which has no float64 at all, so **the one device
that mattered was the one device never exercised.** Nine hours of GPU time
hung on a code path that had never run.

Fix: on MPS, do the decomposition on the CPU in float64 and cast back to
float32 **before** moving the result to the device -- a float64 tensor cannot
even be transferred onto MPS, which was the second error after the first
patch. The tensor is B x 3 x 3, so the round trip is free next to not running
at all. Precision is kept where it matters.

Verified on the device this time: **MPS matches CPU to 1.79e-06**, rotation
invariance **1.07e-06**, pairwise distances preserved to 1.95e-03 nm
(0.02 A, float32 accumulation on MPS -- an order of magnitude below the
0.131 A the AE itself achieves, and three orders below the 2 A designability
bar).

Relaunched the flow stage as `scratchpad/flowstage.sh`, which repeats
`launch.sh`'s step 7 and 8 and appends to the same `launch.log`. Confirmed
exactly one trainer (PID 92709) -- the rule against two MPS trainers holds.
Training now past the failure point: **14.40 M params, ca_scale 1.1157 nm,
z_std range [0.593, 0.971]**, 36,440 train / 4,053 val chains.

### 23:30 The definitive autoencoder number, and the flow is away

**Full validation split, EMA weights: pooled 0.13143 A over 2,902 proteins /
523,551 residues.** That is **24x more residues** than the 120-protein
measurements used all night, so the +-2% sampling wobble is gone. It lands on
top of the training-loop figure (0.13148), which is a good consistency check
on both. (2,902 of the 4,053 held-out proteins fall inside the evaluator's
length window.)

AE1 is now being scored on the identical set in the background -- 256 M
parameters on CPU, so budget around an hour. The 1.93x ratio quoted all night
came from 120 proteins; this will replace it with a number worth printing.

Flow training is away and healthy: **step 5,000 at 278 s, ~18 steps/s**, loss
1.8788 (x 0.6905, z 1.1884). 200,000 steps lands near **02:30**. It saves a
checkpoint whenever validation loss improves, so an intermediate checkpoint
will exist long before the end -- which is what makes the early designability
read possible rather than a 2:30 a.m. scramble.
- **23:40 Both weight sets scored on the full split: EMA 0.13143 A, raw
  0.13394 A.** EMA is better by 1.9%, so the checkpoint's own `use_ema: True`
  flag was right and the headline number is the EMA one. Worth recording
  because the trainer selects between them by *loss*, and at step 80,000
  tonight that criterion picked raw while raw's RMSD was 17% worse -- the
  `--weights` flag added earlier exists exactly so this is stated rather than
  inherited. **Reported number: 0.13143 A, EMA weights, 2,902 proteins /
  523,551 residues.**

### 23:50 The full pipeline runs end to end, and the early read has one clear problem

`ae2_sample.py` works against a real flow checkpoint -- the last untested link
is now tested. 16 chains of 128 residues, 200 Euler steps, z_temp 1.0, at flow
step **10,000 of 200,000 (5%)**:

| statistic | generated | real chains | verdict |
|---|---|---|---|
| radius of gyration | **15.03 A** (sd 2.48) | ~13-15 A for L=128 | **correct** |
| residue types used | **20 / 20** | 20 | **correct** |
| composition | A 11%, G 10%, L 9%, V 9%, S 6% | close to natural frequencies | **plausible** |
| clash rate (\|i-j\|>=3, <3.5 A) | 0.0065 | 0.0000 | low, not clean |
| Ca-Ca consecutive, mean | 3.511 A | 3.84 A | 9% short |
| **Ca-Ca consecutive, sd** | **1.157 A** | **~0.04 A** | **29x too variable** |

**The spread is the problem, not the mean.** A real protein's consecutive Ca
distance is nearly fixed; ours varies by more than a whole bond length, which
means the generated backbone is locally broken in places even while the
overall size and composition are already right. Global shape is learned before
local chain geometry, which is the expected order, and there are 190,000 steps
left.

**This gives a principled trigger instead of guessing when to spend CPU.**
Scoring designability now would measure a defect that is still training away,
on structures ESMFold cannot match for a reason unrelated to the model's
ceiling -- and it would contend with the AE1 evaluation for CPU. So:
**re-measure the Ca-Ca spread at each flow validation and start designability
once the sd falls under ~0.3 A.** If it plateaus high instead, that is itself
the finding, and a far more specific one than "designability was poor".
- **00:05 flow step 20k: the chain geometry is converging.** VAL loss 1.7235
  -> 1.6394. Regenerated 16 chains:

  | | step 10k | step 20k | target |
  |---|---|---|---|
  | Ca-Ca mean | 3.511 A | **3.602 A** | 3.84 A |
  | **Ca-Ca sd** | 1.157 A | **0.969 A** | ~0.04 (trigger 0.30) |
  | clash rate | 0.0065 | **0.0032** | 0.0000 |
  | radius of gyration | 15.03 A | 19.17 A | ~13-15 A |

  Mean, spread and clashes all improved; the spread fell 16% in 10,000 steps.
  Extrapolating that decay, sd 0.30 arrives around **step 90,000**, roughly
  an hour away -- comfortably inside the 200,000-step run, so the designability
  trigger should fire while the GPU is still working.
  **Radius of gyration moved the wrong way** (15.03 -> 19.17, against ~13-15
  expected), so chains are getting more extended even as they become locally
  valid. Watching it; on 16 samples this may be noise, and a model that first
  learns a valid chain and then compacts it would show exactly this.

### 00:35 The final autoencoder comparison, both models on the same 2,902 proteins

| | AE1 (La-Proteina) | FRESH (ours) | |
|---|---|---|---|
| all-atom RMSD | **0.07552 A** | **0.13143 A** | **1.74x** |
| parameters | 256,178,432 | 23,823,730 | **10.8x fewer** |
| proteins / residues | 2,902 / 523,551 | same | matched |

**1.74x the error at 10.8x fewer parameters**, both scored on the identical
held-out set with the identical protocol. This supersedes the 1.93x from 120
proteins -- the honest number is *better* than the one I quoted all night,
because AE1 also scored slightly worse on the full set (0.07552 vs the 0.07589
measured on 120). Every number in this row is now measured rather than
projected, and this is the comparison to publish.

**Flow geometry at step 30k** (16 chains, 200 steps):

| step | Ca-Ca mean | Ca-Ca sd | clash | Rg |
|---|---|---|---|---|
| 10k | 3.511 | 1.157 | 0.0065 | 15.03 |
| 20k | 3.602 | 0.969 | 0.0032 | 19.17 |
| 30k | **3.662** | **0.861** | 0.0034 | **17.30** |

Mean still climbing toward 3.84. **The Rg worry has partly resolved itself:**
15.03 -> 19.17 -> 17.30 is a wobble on 16 samples, not a climb, which is why
it was worth refusing to call it at two points.

**But the spread's decay is slowing: 16.2% then 11.1% per 10,000 steps.** At
the first rate the 0.30 trigger arrived near step 86k; at the second, near
step 120k. Three points, so no declaration either way -- recorded so the next
two checks settle it. If the decay keeps decelerating, the trigger may not be
reached inside 200,000 steps at all, and that is the scenario to watch for,
because it would mean scoring designability on a chain that is still
measurably broken.
- **00:55 flow step 40k: the "slowing decay" was itself a three-point
  artifact.** VAL 1.5739. Spread series now **1.157 -> 0.969 -> 0.861 ->
  0.644**, per-10k ratios 0.838, 0.889, **0.748** -- the newest interval is the
  *fastest* of the four, so the deceleration I flagged one tick earlier does
  not exist. I recorded it as three points and explicitly declined to declare
  it; that was the right call, and it is the fourth time tonight the discipline
  has paid.

  | step | Ca-Ca mean | Ca-Ca sd | clash | Rg |
  |---|---|---|---|---|
  | 10k | 3.511 | 1.157 | 0.0065 | 15.03 |
  | 20k | 3.602 | 0.969 | 0.0032 | 19.17 |
  | 30k | 3.662 | 0.861 | 0.0034 | 17.30 |
  | 40k | 3.621 | **0.644** | **0.0024** | **16.08** |

  **All four measures are now converging on the real-chain values**, including
  Rg, which has walked back 19.17 -> 17.30 -> 16.08 toward the expected 13-15
  and so was a transient, as the refusal to call it assumed. At the latest rate
  the 0.30 trigger lands near **step 66,000**; on the average of all four
  intervals, near step 80,000. Either way it arrives inside the run, around
  01:00-01:20, and CPU is free now that both evaluations have finished.

### 01:55 The radius-of-gyration worry was my own bad reference. Withdrawn.

I spent four ticks watching Rg "drift the wrong way" against an expected
**13-15 A**, a figure I carried from general knowledge about compact globular
proteins. I never measured the actual reference. It takes 30 seconds:

| | real 128-residue val crops (n=200) | ours (5 checkpoints) |
|---|---|---|
| radius of gyration | **18.11 A** (sd 4.37, range 13.0-56.7) | **17.20** (sem 0.75) |
| Ca-Ca spacing mean | **3.8413 A** | 3.682 |
| Ca-Ca spacing sd | **0.0433 A** | 0.639 |

**Our generated chains are 5% *below* the real mean, well inside noise --
0.21 of one chain-to-chain standard deviation.** The 13-15 A range does not
apply here at all: these are 128-residue *crops* of larger proteins, not whole
compact domains, so their Rg is both larger and far more variable (the real
range runs to 56.7 A). Every "Rg is too extended" note tonight was comparing
against the wrong number. Withdrawn.

That is the fifth correction tonight and the most avoidable: the other four
were over-reading noise, which at least took real data. This one took a
remembered constant where the measured one was one command away. **Rule: when a
generated statistic needs a reference, compute the reference from the same
data and the same crop procedure, never from recall.**

What survives is a single, specific gap. Real Ca-Ca spacing has sd **0.0433 A**;
ours at step 50k is **0.639 A, still 15x too variable**, and the mean is 4%
short at 3.682. Global shape and size are already right; local spacing is the
whole remaining problem.

Spread series 1.157 -> 0.969 -> 0.861 -> 0.644 -> **0.639**: the newest
interval is flat (ratio 0.992) after four declining ones. Five points, so by
my own rule this is now worth stating -- but as one flat interval, not a
plateau; the four prior ratios were 0.838, 0.889, 0.748, and I have already
called a plateau twice tonight and been wrong twice. The next two checkpoints
decide whether 0.64 is a shelf or a pause.
- **02:15 flow step 60k, and the spacing defect is diffuse, which points
  somewhere cheap.** VAL 1.5484. Rg **18.09 against the real 18.11** -- now
  essentially exact, which closes the withdrawn concern properly. Clash down to
  0.0015. Spread 0.614, series 1.157 -> 0.969 -> 0.861 -> 0.644 -> 0.639 ->
  0.614 (ratios 0.838, 0.889, 0.748, 0.992, 0.961), so the flat interval at
  50k was a pause, not a shelf -- the third time tonight that declining to call
  a plateau was right.

  I then asked *where* the spread comes from, which I should have done two
  checks ago. Of all consecutive joints, only **49.1%** sit within 0.3 A of the
  real spacing, and even those have sd 0.164 (4x real); the distribution runs
  p05 2.47 to p95 4.51. **So this is not a handful of broken joints in
  otherwise clean chains -- the looseness is spread evenly over every joint.**

  That distinction matters because it changes what the likely cause is. A few
  bad joints would mean the model mishandles particular local motifs. A
  diffuse, everywhere-slightly-wrong spacing is the signature of *integration
  error at sampling time* -- too few Euler steps along the flow -- or of
  sampling temperature, neither of which is a defect in the trained model.
  Both are free to test on the checkpoint in hand, so testing them comes
  before any conclusion about the model: 100 / 200 / 500 / 1000 steps at a
  fixed seed, running now.

### 00:45 Found the mechanism behind the loose chain, and it is not the model's capacity

(A note on the record: my timestamps in the last few entries ran ~1.5 h fast --
I was writing clock times from the narrative rather than from the logs. The
measurements and their ordering are unaffected; flow step 70,000 landed at
3,715 s of a run that started 23:17, so this entry is 00:45, not 02:15.)

Three experiments, in the order that each one made the next worth doing.

**1. The sampler is not at fault.** Integration steps, same checkpoint, same
seed:

| Euler steps | spacing mean | sd |
|---|---|---|
| 100 | 3.576 | 0.626 |
| 200 | 3.599 | 0.626 |
| 500 | 3.610 | 0.631 |
| 1000 | 3.614 | **0.632** |

A 10x finer integration changes nothing -- the spread is flat, even marginally
worse. Discretisation error is dead as an explanation, and so is any further
sweeping of `--steps`.

**2. The decoder is not at fault either.** Feeding the flow's own Ca trace
through the decoder leaves the spacing *bit-identical*: mean 3.599 sd 0.626 in,
mean 3.599 sd 0.626 out. The decoder is conditioned on the Ca trace and
reproduces it, so every bit of the looseness is the generator's.

**3. The objective has no term that could fix it.** `FlowModel.loss` is a pure
per-coordinate MSE on the velocity:

```python
lx = (((vx - (x1 - x0)) ** 2) * m).sum() / (n * 3)
```

**Nothing in it mentions the distance between neighbouring residues.** A 0.614 A
spacing spread corresponds to a per-coordinate error of ~0.44 A, which in the
flow's standardised units (ca_scale 11.157 A) is **0.0397** -- squared, that is
1.6e-03 against an x-loss of 0.4726. The gradient pressure to fix the bond is
three orders of magnitude below the pressure to fix everything else, so the
model learns global shape first and essentially never learns the bond. That is
a mechanism, and it predicts precisely what we see: **Rg already exact (18.09
vs 18.11), spacing diffusely loose over every joint, immune to more integration
steps, improving only slowly with training.**

**The fix is free and standard.** A SHAKE-style projection -- split each bond's
correction between its two atoms, iterate -- converges in 20 passes:

| | spacing | sd | clash | Rg |
|---|---|---|---|---|
| generated, raw | 3.638 | 0.614 | 0.0015 | 18.09 |
| after 20 passes | **3.8413** | **0.000** | 0.0018 | **18.12** |
| real chains | 3.8413 | 0.0433 | 0.0000 | 18.11 |

Exact spacing, clashes no worse, **global shape untouched** (18.09 -> 18.12
against a real 18.11; the 19.79 in the end-to-end run is a different 8-chain
sample, not an effect).

Shipped as `ae2_sample.py --refine PASSES`, defaulting to **0**, and the pass
count is written into the npz as `{tag}_refined` and printed in the sample
line. **This is post-processing, not a better model**, and the flag plus the
recorded field exist so it can never be applied silently or forgotten when the
number is quoted. Designability will be scored **both ways**, because the
honest claim is about the model and the useful claim is about the pipeline, and
they are not the same claim.

### 01:10 Designability is bad, and the reason is one coherent defect -- but it is not the one I fixed

First real rows, arm `ae2_small_refined`, off the 80k checkpoint:
**scRMSD 16.0-19.6 A, scTM ~0.26, pLDDT 28-37.** Against B0_default's 0.703 A
and 90% designable, that is a failure, not a near miss.

pLDDT near 30 says ESMFold has no confidence in what it was given, so I chased
the cause rather than collecting more rows.

**Sequence is not the problem.** The AE recovers 100.0% of residues on real
validation proteins (7,591/7,591) -- which is trivially true and I should have
predicted it: the encoder *takes aatype as input*, so z carries the sequence by
construction. That measurement was worthless for this question and I should not
have run it.

**Structure is the problem, and I first over-called it.** A crude joint helix
test put us at 9.4% against a real 30.4% with a bond-correct random walk at
5.1%, which looked like "barely better than random". The marginal distribution
of the Ca(i)->Ca(i+3) distance -- the secondary-structure fingerprint -- is
more honest:

| Ca(i)->Ca(i+3) | real | ours | |
|---|---|---|---|
| 4-5 A | 4.0% | 8.5% | |
| **5-6 A (tight helix)** | **34.1%** | **16.4%** | half the real mass |
| 6-7 A | 3.3% | 13.3% | **smeared into the gap** |
| 7-8 A | 5.4% | 13.5% | **smeared into the gap** |
| 8-9 A | 13.7% | 17.8% | |
| **>9 A (extended)** | **28.0%** | **28.3%** | **essentially exact** |

So the chains are **not** random walks. The extended fraction is right to within
0.3 points. What is missing is *sharpness*: real chains put 34% of their mass in
a narrow helical band, ours put 16% there and pile 27% into the 6-8 A gap that
real proteins barely occupy. Helices are present but blurred.

**That is the same defect as the loose bond, not a second one.** Bond spacing
approximately right but spread 14x too wide; helices approximately right but
smeared across the gap. Both are fine local geometry, and both are exactly what
a per-coordinate MSE on velocity applies almost no pressure to -- the same
three-orders-of-magnitude argument from the 00:45 entry. One root cause, two
symptoms.

**Which means the bond projection I shipped cannot rescue designability, and I
should say so plainly.** It makes every bond exactly 3.8413 A, and the refined
arm still scores 16-19 A, because ESMFold needs *secondary structure* to agree
with a sequence and no amount of bond correction creates a helix. The fix was
real, cheap and correctly measured, but it addresses the smaller half of one
problem. I was too pleased with it an hour ago.

**Where that leaves the generator:** at 80,000 of 200,000 steps it has the
global distribution (Rg exact, extended fraction exact) and blurred local
geometry. Validation loss is still falling (1.5204, down every single check),
so sharpening may well continue -- the test is to re-score at 200k, not to
argue about it now. What I will not claim is that 200k will be enough: a 14.4M
generator trained ~3 hours against La-Proteina's 158M is the one place tonight
where the size reduction is doing visible damage, and the autoencoder's 1.74x
result does not transfer to the generator.
- **01:35 An inconclusive experiment, recorded as inconclusive.** I measured
  the generator's velocity error against its own target across the generation
  path, hoping to localise the failure to the fine-detail phase:

  | t | phase | x-loss |
  |---|---|---|
  | 0.10 | global layout | 0.8139 |
  | 0.30 | global layout | 0.5206 |
  | 0.50 | transition | 0.3668 |
  | 0.70 | transition | 0.3423 |
  | 0.90 | fine detail | 0.5474 |
  | 0.99 | fine detail | **0.8826** |

  The error is worst at the very end of the path, which is where secondary
  structure would be sharpened -- and that is suggestive. **But it is also
  worst at the very start (0.8139), and a U-shaped velocity loss is intrinsic
  to rectified flow: at t near 1 the state is almost data, so recovering the
  velocity means inferring the noise, which is hard for reasons that have
  nothing to do with training.** The two ends are within 8% of each other.
  Without the same curve from a well-trained generator I cannot tell an
  anomaly from the shape the objective has anyway, so this supports nothing.
  Logged so I do not later mistake it for evidence.

  Meanwhile: designability n=10, **median scRMSD 17.246, scTM 0.278, 0% under
  2 A** -- stable across 3, 6 and 10 proteins, so the number is real. Flow at
  90k: VAL 1.5168, still falling but the last two intervals are -0.0185 then
  -0.0036, a 5x deceleration. Two intervals is not a plateau and I have called
  that wrong twice tonight; 200k is the test.

### 02:05 Prepared the decisive test of my own diagnosis

The diagnosis -- "the objective is blind to local geometry" -- is an assertion
until adding the missing term changes something. So `FlowModel.loss` now takes
an optional `bond_weight`, defaulting to **0.0**, which changes nothing unless
asked for.

The velocity is an affine reparameterisation of the data estimate,
`x1_hat = x_t + (1 - t) * v`, so penalising `x1_hat`'s bond lengths penalises
the velocity, and gives the bond its own gradient at every t instead of none.

Verified on CPU, and the first verification was wrong in a way worth recording:
it reported real chains at sd 1.3584, which is impossible against the measured
0.0433. The cause was my *test*, not the term -- I computed spacing across
padded positions, where the coordinates are zero and every boundary is a huge
jump. The loss itself masks correctly (`link = mask[:, 1:] * mask[:, :-1]`).
Re-run with masking:

| | spacing | sd | bond term |
|---|---|---|---|
| real chains | 3.8367 A | 0.0626 | **3.2e-05** |
| same, stretched 10% | 4.2204 A | 0.0689 | 1.2e-03 (38x) |
| **our generated** | 3.7321 A | 0.5037 | **2.1e-03 (67x real)** |

The term is **67x larger on our samples than on real data**, so it has a real
gradient to act on, and it is 3.2e-05 on real data against an x-loss of ~0.46,
so even at weight 1 it cannot distort the main objective. Gradient confirmed to
reach the model (sum |grad| 7474).

That makes the experiment worth running once the GPU frees: fine-tune the
finished checkpoint briefly *with* the term and see whether the bond tightens
and the helix band sharpens faster than the baseline trend. If it does, the
diagnosis is demonstrated rather than argued, and the fix is a one-line
addition to the objective rather than a bigger model. **I will not start it
without asking Paul** -- it is his GPU and his call, and the 200k re-score
comes first.

### 02:20 Designability: the answer, and a resource mistake of my own

**Final refined-arm result, n=23 proteins off the 80k checkpoint:**

| | ours | B0_default (AE1) |
|---|---|---|
| median scRMSD | **16.94 A** | 0.703 A |
| median scTM | **0.272** | 0.947 |
| median pLDDT | **32.3** | - |
| under the 2 A bar | **0.0%** | 90.0% |
| best single sample | 12.33 A | - |

Not a near miss, and stable from n=3 through n=23, so no amount of extra
sampling changes it. **Co-designability is a clear failure for this generator**,
exactly as the blurred-helix measurement predicted, and the best single sample
out of 23 is still 12.33 A.

**My mistake, caught by checking rather than assuming.** I launched ESMFold on
CPU alongside the MPS trainer on the stated reasoning that CPU and GPU work do
not contend. They do: MPS training needs CPU to feed it, ESMFold took six
threads, and **the flow fell from 18.8 steps/s to 3.0** -- the 5,000 steps to
95k took 1,645 s against the usual ~265 s. Left alone, the remaining 105,000
steps would have taken **9.6 hours**, finishing near noon instead of 02:14. I
had the slowdown in front of me twice (the 90k interval was already stretched)
and read it as normal variation.

Stopped the designability run rather than the training: the answer was already
conclusive at n=23, and the raw arm would differ only in being geometrically
worse, so the remaining ~37 refolds bought nothing against a 6x slowdown on the
one thing still capable of changing the result. Trainer confirmed alone on the
machine and back to full speed.

Second-order mistake worth recording: my `pkill -f a2_designability` also killed
my own monitor, because the monitor's inner query names
`a2_designability.parquet`. A pattern broad enough to catch the job was broad
enough to catch the watcher watching it.

### 02:15 The slowdown is the machine, not the job -- swap is nearly exhausted

Killing ESMFold recovered the rate from 2.9 to only **4.0 steps/s**, not the
18.8 the run held through step 90,000. So my attribution to CPU contention was
at most half the story, and the honest reading of the step log is:

| interval | rate |
|---|---|
| 0 -> 70,000 | 18.8/s |
| 85,000 -> 90,000 | 18.2/s |
| 90,000 -> 95,000 | 3.0/s |
| 95,000 -> 100,000 | 2.9/s |
| 100,000 -> 105,000 (ESMFold dead) | **4.0/s** |

No thermal warning is recorded and load average is 4.09, but:

```
vm.swapusage: total = 17408.00M  used = 16274.38M  free = 1133.62M
Pageins: 179,241,744
```

**Swap is 93% consumed with 1.1 GB left, after 15 days of uptime.** ESMFold's
~3.6 GB peak pushed the system into heavy paging, and freeing it did not free
the swap -- the trainer's working set is still partly paged out, so every batch
pays disk latency. That is a 4.7x slowdown the GPU cannot help with.

At 4.0 steps/s the remaining 95,000 steps need **~6.5 hours**, finishing around
09:00 instead of 02:14.

**I am not going to kill the run on my own judgment, and I am not going to
clear any cache without asking** (the standing rule on this machine, and the
right rule -- 16 GB of swap in use is not mine to decide about). The run saves
a checkpoint on every validation improvement, so nothing already earned is at
risk, and letting it continue costs only time.

But the choice is worth stating plainly for Paul, because the two options are
not close in value:

- **Let it finish (~6.5 h).** The mechanism says this cannot create helices:
  the objective applies almost no pressure to local geometry, and 120,000 more
  steps of the same objective buys more of the same slow sharpening. Designability
  is 16.94 A with 0% designable and will not become competitive.
- **Stop near 105,000 and run the bond-term fine-tune instead.** That tests the
  diagnosis directly, on a checkpoint that already exists, and is the only path
  tonight that could move designability rather than confirm it.

The second is what I would choose, and it needs his word, not mine. Everything
for it is already written and verified; nothing else will touch the machine
until then.
- **03:40 Revised finish time, and the monitors have stopped being useful.**
  The trainer is healthy -- step 120,000, VAL still falling -- but the
  sustained rate over the last 20,000 steps is **3.17 steps/s** (intervals 4.0,
  3.1, 4.0, 2.3), not the 4.0 I quoted from a single interval. Remaining 80,000
  steps need **7.0 hours, finishing about 10:37**, against the 09:30 I last
  told Paul. I took one favourable interval as the rate; the four-interval
  average is the honest number and I should have used it the first time.
  Swap free is slowly recovering (1,133 -> 1,726 MB) while the rate falls, so
  paging alone does not explain all of it.

  Separately: two consecutive 30-minute monitors expired reporting **no
  events** while the log gained a step line inside both windows. The watcher is
  silently failing under memory pressure, and a watcher that reports nothing
  looks exactly like a quiet system -- which is the failure mode its own
  instructions warn about. **Switching to explicit checks on the scheduled
  wakeups**, which have been reliable all night. Not worth debugging a monitor
  to watch a run whose outcome is already decided.

## 09:35 - the flow run finished, and the canonicalisation worry is largely FALSIFIED

FRESHFLOW done: 200,000 steps in 35,246 s (9.8 h). Best val **1.4523 at step 190,000**;
the 200k validation was 1.4545, slightly worse, so the saved checkpoint is 190k.
14.40M params, ca_scale 1.1157. Zero errors. VAL never flattened: gains per 10k over the
last eight intervals -0.0129, -0.0091, -0.0023, -0.0103, -0.0002, -0.0055, -0.0021, -0.0036.
Declining five times to call a plateau was right every time.

### The canonicalisation hypothesis: tested, mechanism confirmed, magnitude too small

The worry was that PCA canonicalisation is a *discontinuous* function of the shape, so the
distribution the flow has to learn is jagged - and that we did this to ourselves by removing
rotation. Reading the code there are two candidate discontinuities, not one:
  (a) eigenvector **swap** when two covariance eigenvalues are close;
  (b) **sign flip**, because `canonicalise` picks each axis' sign from the sign of the third
      moment along it - so a shape whose third moment is near zero sits on a knife edge.

Test (n=300 real val crops, L=128): perturb the Ca trace by an amount far below real
structural variation, re-canonicalise, measure the rotation between the two canonical frames
by Kabsch. A continuous map gives ~0 deg; a discontinuity gives 90-180 deg.

| noise | median shift | p90 | >10 deg | >45 deg | >90 deg |
|---|---|---|---|---|---|
| 0.10 A | 0.16 | 0.57 | 1.3% | 1.3% | 1.3% |
| 0.25 A | 0.39 | 1.47 | 1.7% | 1.3% | 1.3% |
| 0.50 A | 0.80 | 3.06 | 2.7% | 2.7% | 2.7% |
| 1.00 A | 1.67 | 13.15 | 11.3% | 9.0% | 9.0% |

**(a) is outright falsified.** 128-residue crops are elongated, not round: median relative
gap lam1-lam2 **0.604**, lam2-lam3 **0.478**; only 2.0% and 1.7% of crops have a gap under
0.10, and none under 0.05. There is no near-degenerate inertia tensor population to blame.

**(b) is real and confirmed as the mechanism, but small.** The crops whose frame moved more
than 10 deg under 0.1 A noise have median min|standardised 3rd moment| **0.003** against
**0.086** for the stable ones - a 29x separation, so the flips are unambiguously the sign
rule, not the axis swap. But only **1.3%** of crops flip at 0.1 A and **9.0%** at 1.0 A.
The latent fragility is widespread (24.3% of individual axes have |3rd moment| < 0.10, and
54.3% of crops have at least one such axis) yet it mostly does not *fire*: a small
perturbation rarely pushes the moment across zero.

**Honest reading: a contributor at most, not the cause.** Roughly 1-9% of training targets
carrying a scrambled orientation would degrade the fit; it cannot produce 16.94 A blobs
across the board. One caveat kept explicitly: the generator does not see small perturbations
of a fixed shape, it sees *different proteins*, and neighbouring training examples are far
more than 1 A apart - so the operative rate is at least the 9% figure, not the 1.3% one.
That is still the wrong order of magnitude to be the primary defect.

DECISION: do **not** redesign canonicalisation. It is not where the failure lives, and the
AE result (0.13143 A) is built on it. The objective's blind spot to local geometry, plus
9.8 h of training against La-Proteina's scale, remain the standing explanation.
Cost of this test: ~2 minutes, no model needed. It should have been run before the
designability run, not after.

## 09:55 - designability did NOT move, and MPNN says why: the BACKBONE, not the sequence

### The null result

Arm `ae2_small_200k`, n=30, raw samples off the finished run (best checkpoint 190k):

| arm | n | scRMSD | scTM | pLDDT | <2A |
|---|---|---|---|---|---|
| B4_mpnn | 120 | 0.572 | 0.983 | 88.5 | - |
| B0_default | 100 | 0.703 | 0.978 | 86.8 | 90% |
| etaz1.5_a3bank | 30 | 9.480 | 0.542 | 46.9 | - |
| **ae2_small_200k** | 30 | **16.904** | **0.293** | **34.0** | **0.0%** |
| ae2_small_refined (80k) | 23 | 16.936 | 0.272 | 32.3 | 0.0% |

**16.904 against 16.936.** 120,000 extra steps, the helix band up from 16.4% to 36.1%,
the bond spread halved - and designability did not move at all. Best single sample 12.689
against 12.33 before. Nothing here is a trend; it is a flat null.

### This falsifies my own diagnosis

The standing explanation all night was that the objective's blindness to local geometry was
what broke designability. Local geometry then improved a lot on its own and designability did
not follow. **Local geometry was never the bottleneck.** The bond term I built and verified is
aimed at a non-bottleneck, so it will NOT be run - spending hours on it now would be spending
them on the thing just measured not to matter. The code stays in place, default 0.0, unused.

### MPNN's composition is an independent instrument, and it is decisive

Sequences were redesigned with ProteinMPNN on the SAME backbones (identity to ours 0.123, so
MPNN genuinely disagrees). What MPNN *chooses* is the diagnostic, before any refolding:

| arm | A% | G% | P% | A+G+P% | distinct aa/seq | parent scRMSD |
|---|---|---|---|---|---|---|
| B4_mpnn | 9.3 | 3.3 | 2.5 | 15.1 | 16.8 | 0.703 |
| mpnn_highnoise | 13.9 | 4.9 | 3.5 | 22.4 | 16.9 | 2.781 |
| mpnn_etaz1.5 | 16.5 | 5.5 | 4.4 | 26.4 | 16.9 | 9.480 |
| **mpnn_ae2_200k** | **31.3** | **22.0** | **12.4** | **65.6** | **9.8** | **16.904** |

A+G+P tracks the parent's designability monotonically across all four arms, and ours is a
massive outlier: **65.6%**, 2.5x the worst previous arm, using only **9.8** distinct amino
acids per sequence against ~17 everywhere else. Alanine, glycine and proline are what a
structure-conditioned designer reaches for when no real residue fits the local environment.
ProteinMPNN never saw our training data or our model: this is an outside instrument reporting
that our backbones are not protein-like in the way a designer needs.

### What the failure actually is

Taken together: bond lengths nearly right, helix content most of the way to real, radius of
gyration right (17.04 vs 18.02), clashes near zero - and still not a foldable protein. So the
defect is not local geometry and not the sequence head; it is **tertiary organisation** - how
the secondary structure packs into a core. That is the genuinely hard part of generative
protein modelling, and it is what capacity, compute and data buy. 14.4M parameters and 9.8 h
on one laptop against La-Proteina's 158M and a cluster is the honest explanation of record.

### Standing conclusions
- Do NOT run the bond-term fine-tune. Measured to target a non-bottleneck.
- Do NOT redesign canonicalisation (tested earlier: 1.3-9.0%, wrong order of magnitude).
- RULED OUT and not to be retested: sampler, decoder, sequence composition (entropy 2.853 vs
  real 2.875, every frequency within 10%), local geometry.
- The autoencoder result stands alone and is unaffected: 0.13143 A at 23.8M params vs AE1's
  0.07552 A at 256.2M - 1.740x the error at 10.8x fewer parameters, same 2,902 proteins.
- The generator is a negative result WITH a measured cause, which is worth more than a
  negative result without one.

## 10:45 - CONFIRMED: the backbone is unfoldable. The sequence head is not the problem.

MPNN sequences refolded against the SAME backbones they were designed for. Stopped early at
n=54 sequences over 14 backbones once the answer was unambiguous (the remaining ~60 min of
ESMFold bought nothing); 13 backbones had all 4 sequences scored, so best-of-4 is computed on
those 13.

| | median scRMSD | best single | median scTM | <2A | <5A |
|---|---|---|---|---|---|
| mpnn_ae2_200k, all 54 seqs | 16.678 | 10.944 | 0.285 | 0.0% | 0.0% |
| **mpnn_ae2_200k, best-of-4 (n=13)** | **14.281** | **10.944** | **0.308** | **0.0%** | **0.0%** |
| our own sequences (ae2_small_200k, n=30) | 16.904 | 12.689 | 0.293 | 0.0% | 0.0% |
| **B4_mpnn best-of-N on good backbones (n=30)** | **0.455** | - | - | - | - |

**Four attempts from the best available sequence designer leave our backbones 14.3 A from
folding, against 0.455 A on good backbones - a factor of 31.** Our own sequence head gives
16.9; MPNN's best-of-4 gives 14.3. Marginally better, nowhere near a different outcome.

### Final attribution

The sequence side is EXONERATED. Composition was already near-perfect (entropy 2.853 vs real
2.875, every frequency within 10%), and now a different, independently trained designer cannot
do better on these backbones either. The defect is the backbone, and specifically its
**tertiary organisation** - everything local is close to real (bond length 3.720 vs 3.842,
spread 0.327, helix band 36.1% vs 48.0%, Rg 17.04 vs 18.02, clashes ~0) yet the chain does not
pack into a foldable core. One more consistent reading of pLDDT: our sequences score 34 and
MPNN's score 39 while both refold ~15-17 A away, i.e. the predictor is not confident about
either sequence AND what little it does predict is not our shape.

### The campaign closes with two results

1. **AUTOENCODER - a genuine win.** 0.13143 A at 23,823,730 params against AE1's 0.07552 A at
   256,178,432, on the identical 2,902-protein / 523,551-residue split: **1.740x the error at
   10.8x fewer parameters**, trained in ~10 h on one laptop. Canonicalisation is load-bearing
   for this result and was tested, not assumed.
2. **GENERATOR - a negative result with a measured cause, which is worth more than a negative
   result without one.** 16.90 A, 0% designable, and the cause localised to tertiary packing by
   three independent routes: the 80k->200k null (local geometry improved, designability did
   not), MPNN's chosen composition (65.6% Ala+Gly+Pro, 9.8 distinct residues, both far outside
   the range of every other arm), and MPNN's refold (14.3 A best-of-4).

### Diagnoses I held and measurement overturned
- "The objective's blindness to local geometry breaks designability." FALSE - geometry improved
  on its own, designability did not move. The bond term was built, verified, and NOT run.
- "Canonicalisation's discontinuity is scrambling the target." FALSE at the magnitude needed -
  1.3% of crops at 0.1 A, 9.0% at 1.0 A; the eigenvector-swap version outright falsified.
- "The sequence head is fine because recovery is 100%." The REASONING was worthless (the
  encoder takes aatype as input) even though the conclusion now holds for a real reason.
- A real helix-band reference quoted as 34.1% all night is actually 46-48%.

### What would actually be needed, stated once and not re-litigated
Tertiary packing is what capacity, compute and data buy. 14.4M parameters and 9.8 h on a
memory-starved laptop against La-Proteina's 158M on a cluster is the honest explanation of
record. No change available on this hardware is a plausible route to 90% designable; the AE
result does not transfer to the generator and must not be quoted as if it does.

## (after crash) - THE CONTROL ARM LANDED AND IT RESETS THE BAR

`real_crops` n=30: REAL 128-residue val crops carrying their REAL sequences,
through the identical ESMFold pipeline.

| | scRMSD med | mean | min | max | scTM | pLDDT | <2A | <5A |
|---|---|---|---|---|---|---|---|---|
| REAL crops | **3.450** | 5.102 | 0.717 | **15.165** | 0.794 | 69.4 | 40.0% | 63.3% |
| ours (ae2_small_200k) | 16.904 | - | 12.689 | - | 0.293 | 34.0 | 0.0% | 0.0% |
| B0_default (different bank) | 0.703 | - | - | - | 0.978 | 86.8 | - | - |

**Two things follow, and the first is a correction of my own reporting.**

1. **I was comparing against the wrong bar.** The 0.57-0.70 A arms are not the
   target for this setup. On 128-residue fragments cut out of 139-503 residue
   parents - which is 100% of what we train and sample - real protein with its
   real sequence scores **3.45 A median and only 40% under 2 A**, and the worst
   real crop reaches **15.2 A**. A 128-residue fragment is not a self-contained
   protein and ESMFold is right to refuse to fold some of them. Every earlier
   entry that framed 16.9 A against 0.70 A overstated the gap by a factor of 5.

2. **The model is still genuinely bad.** 16.9 vs 3.45 is a factor of 4.9, our
   median sits past the *worst* real crop, and 0% vs 40% under 2 A is not a
   framing artefact. The 09:55 conclusion - the defect is tertiary
   organisation - survives. It is just not a 24x failure, it is a ~5x one.

**And it reconciles the contradiction I could not explain.** VAL loss fell for
all 200k steps while designability did not move at all. Those are consistent if
the model is large enough to keep reducing velocity MSE and too small to
represent global packing: 12 layers, token 384, pair 96, 14.4M params against
La-Proteina's 158M. "Underfit on the training objective" and "lacks the
capacity for tertiary structure" are different statements and I conflated them
when I argued against more parameters. That argument was weaker than I made it
sound.
