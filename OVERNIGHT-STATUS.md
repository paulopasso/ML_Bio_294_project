# Overnight status — written 00:40 PST 2026-12-03

**My usage allowance was reached shortly after dispatching the overnight
agents.** This file is the entry point for reading what state the work is in.
The seven agents were left running: they commit to `latent-knob` as they go, so
whatever they complete is preserved in git history even though I can no longer
coordinate them. **Read `git log --oneline latent-knob` first** — the commits
after `db39e43` are agent work I never saw or reviewed.

## What is established and trustworthy (reviewed, committed, audited)

See `PROTOCOL-benchmark.md` amendments 1-20 for full detail. The frontier, on
the canonical bank (`results/correction_samples.npz`, L=128, n=30, seeds 0/1/2):

| arm | scTM [95% CI] | pLDDT >= 70 | gap-to-natural closed (identity-free) |
|---|---|---|---|
| **B4** ProteinMPNN best-of-2 | **0.979** [0.966, 0.987] | **100%** | patch 29.6% / surf_ratio 40.1% |
| **B0** default (eta_z 0.1) | 0.933 [0.882, 0.970] | 93% | 0% (baseline) |
| eta_z = 1.0 (**B1**) | 0.791 [0.724, 0.851] | 53% | patch **38.2%** / surf_ratio **73.6%** |
| eta_z = 1.5 | 0.635 [0.556, 0.718] | 20% | (rejected on our own criterion) |

Headline conclusions, each independently audited:
- **No arm dominates another on both axes.** This is a genuine two-point
  frontier, not a win.
- **B0 is Pareto-dominated by B4**, so B4 — not default La-Proteina — is the
  baseline any method must beat. Our target is the ~40% of the gap MPNN already
  closes, not 0%.
- **The best figure anywhere in the study is 38.2%** of the identity-free patch
  gap. Neither method gets close to natural. This belongs in any abstract.
- **Composition is solved by both methods; placement by neither.**
- Patch recovery **survives** co-designability filtering (~95% of the effect).
  The real cost is **yield: co-designability 86.7% -> 48.3%**.
- **SAP stays inside the natural range** for every arm, so patch recovery does
  not blow up aggregation risk — but "inside natural range" is not "optimal for
  a therapeutic", and Ovo's antibody argument is narrowed, not refuted.
- The defensible novelty is narrow and precise: **eta_z > eta_x is unexplored
  upstream, and the latent axis is the only one free of the Rg confound.**

## What was in flight when I stopped

| agent | assignment | state |
|---|---|---|
| 1 | does selective sequence repair already exist? | dispatched, no report |
| 2 | ESMFold queue; `mpnn_highnoise` was ~12 min from done | **was running** |
| 3 | parent manifest; eta_z = 0.5 intermediate arm | dispatched |
| 4 | selective sequence repair (tonight's primary method) | dispatched, revised design sent |
| 5 | FASPR/SAP/H-bonds on redesign arms; combination-arm verdict | dispatched |
| 6 | **calibrate the six per-protein U3 bounds + `clash30` floor** | dispatched, blocking |
| 7 | joint quality-diversity metric (new agent) | dispatched |

**The single most valuable outstanding result** is the combination arm
(`mpnn_highnoise`): ProteinMPNN redesign on high-noise backbones. It tests
whether MPNN rescues high noise's designability collapse while the backbones
keep their diversity. The live hypothesis is **tension**: MPNN's identity to
LD1 is **0.384 on high-noise backbones vs 0.566 on default**, i.e. it disagrees
most precisely where the diversity lives. Check `results/a2_designability.parquet`
for `arm == "mpnn_highnoise"`.

## Caveats on anything the agents committed after `db39e43`

I did not review it. In particular:
- **The frozen criterion is incomplete.** `OVERNIGHT-PROTOCOL.md` section 1
  defines a "usable design", but **U3's six per-protein bounds were still being
  calibrated by Agent 6** and the `clash30` floor (owed since amendment 17a)
  may not exist. Without the floor, `proj_at_late` passes every gate while
  being partially unfolded with H-bonds -62%, and would rank as the best
  diversity result in the study. **Do not trust any usable-design count until
  that floor is in place.**
- Any selective-repair result needs the checks in `OVERNIGHT-PROTOCOL.md`
  section 7, especially: did ProteinMPNN actually preserve every protected
  residue, position by position, and do the packed coordinates correspond to
  the redesigned sequence? The B4 artifact overstated `surf_ratio` by **72.6%**
  through exactly that mismatch.
- Mutation budgets are **not comparable across parents**: full redesign mutates
  ~43% on B0 but ~62% on B1, so a "20% budget" is 47% of the way to full
  redesign on one and 32% on the other.

## Housekeeping

- `main` untouched at `8fdc159`. Nothing pushed.
- A watchdog logs system state every 5 min to
  `results/overnight_watchdog.log` (gitignored) until 08:50, independent of any
  agent. Use it to see what ran and whether anything stalled.
- Disk was 44 GiB free (90% used). RAM is fine: `memory_pressure` reported 74%
  free. **Do not use `vm_stat` free pages or `vm.swapusage` on this machine** —
  both are misleading; I briefly throttled throughput on that misreading and
  corrected it in `db39e43`.
