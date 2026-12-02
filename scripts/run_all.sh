#!/bin/bash
# Full pipeline, T2 -> T7. T0/T1 are assumed done (they write data/chains.parquet,
# results/ceiling.parquet and cache/latents/). Run from the repo root.
#
# NOTE: every src->dst pair is single-quoted. Unquoted, bash reads the `>` as
# a redirection: `--pairs mt->tp tp->mt` becomes `--pairs mt- tp-` with two
# stray files named `tp` and `mt`, and the sweep writes zero rows without
# erroring. The empty Parquet files are the only symptom.
#
# Sizing note: every stage is capped so the whole run finishes in a few hours on
# CPU. The caps are recorded in each output's JSON sidecar, and the ones that
# trade statistical power for time are called out in the reports.
set -euo pipefail
PY=.venv/bin/python
log() { echo "=== $* ($(date +%H:%M:%S))"; }

log "T2a canonical-frame identity sample"
$PY scripts/t2_identity_canon.py --n-chains 60 --per-chain 40

log "T2b probes and directions"
$PY scripts/t2_probes.py

log "T3 main sweep (LEU mt<->tp, held-out chains)"
$PY scripts/t3_sweep.py --aa LEU --which test --n-residues 200 \
    --pairs 'mt->tp' 'tp->mt' --out results/sweep.parquet

log "T3 breadth: the minor LEU transitions, fewer residues, headline kinds only"
$PY scripts/t3_sweep.py --aa LEU --which test --n-residues 70 \
    --pairs 'mt->mp' 'mt->tt' 'tp->mp' 'tp->tt' 'mp->mt' 'tt->mt' \
    --frames canonical --kinds d_raw_mean --no-forced-seq \
    --out results/sweep_minor.parquet

log "T3 in-domain comparison (LEU, fitting chains)"
$PY scripts/t3_sweep.py --aa LEU --which fit --n-residues 100 \
    --pairs 'mt->tp' 'tp->mt' --frames canonical --kinds d_raw_mean \
    --no-forced-seq --out results/sweep_fit.parquet

log "T5 controls"
$PY scripts/t5_controls.py --n-residues 80 --n-random 20 --n-perm 10 --n-alpha 10

log "T6 stratified transfer + novelty"
$PY scripts/t6_transfer.py --n-residues 240 --n-alpha 8

log "T6 residue generalisation: VAL (three-state chi1 control)"
$PY scripts/t3_sweep.py --aa VAL --which test --n-residues 150 \
    --pairs 't->m' 'm->t' 't->p' 'p->t' --frames canonical \
    --kinds d_raw_mean --no-forced-seq --out results/sweep_VAL.parquet

log "T6 residue generalisation: MET (high-entropy case)"
$PY scripts/t3_sweep.py --aa MET --which test --n-residues 150 \
    --pairs 'mt->mm' 'mm->mt' 'mt->tt' 'tt->mt' --frames canonical \
    --kinds d_raw_mean --no-forced-seq --out results/sweep_MET.parquet

log "T4 reference distributions"
$PY analysis/baselines.py | tee reports/_t4_baselines.txt

log "T7 aggregate and figures"
$PY analysis/aggregate.py | tee reports/_t7_aggregate.txt

log "done"
