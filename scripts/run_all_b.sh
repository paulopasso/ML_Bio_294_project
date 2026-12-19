#!/bin/bash
# Part B pipeline, T8 -> T13. Run from the repo root.
#
# Prerequisite: Part A must have been run (data/chains.parquet,
# results/ceiling.parquet, results/probes/directions.json, cache/latents/).
#
# The one expensive step is the canonical-frame encode, which costs one
# encoder pass per residue for all 35,843 residues of all 20 types --- T1 only
# cached the three types Part A steered. It is sharded eight ways because
# threading inside the forward pass buys about 1.3x on this model while running
# eight single-threaded shards buys about 3.5x.
#
# Every cap below trades statistical power for wall-clock time, is recorded in
# the JSON sidecar of the table it produced, and is named in the report that
# uses it.
set -euo pipefail
mkdir -p logs
PY=.venv/bin/python
SHARDS=${SHARDS:-8}
log() { echo "=== $* ($(date +%H:%M:%S))"; }

log "T-prep: canonical-frame latents for every residue, all 20 types"
if [ "$(ls cache/canon 2>/dev/null | wc -l)" -lt 200 ]; then
  for k in $(seq 0 $((SHARDS - 1))); do
    $PY scripts/tb_canon_encode.py --shard "$k" --n-shards "$SHARDS" \
        > "logs/canon_$k.log" 2>&1 &
  done
  wait
else
  echo "  cache/canon already populated; skipping"
fi

log "Part B unit tests (87 assertions; nothing downstream runs if these fail)"
$PY scripts/test_partb.py > logs/_tb_tests.txt 2>&1
tail -1 logs/_tb_tests.txt

log "T8 shadow-atom readout (hard gate runs first; stops if it fails)"
$PY scripts/t8_shadow.py

log "T9 budget: scatter, fiber dimension, payload, confusion geometry, MI"
$PY scripts/t9_budget.py

log "T11 payload: GLY/ALA null probes and the ablation ladder"
$PY scripts/t11_payload.py --ablate-chains 60

log "T12 symmetry: swap displacement, controls, decoder ordering"
for k in $(seq 0 $((SHARDS - 1))); do
  $PY scripts/t12_symmetry.py --shard "$k" --n-shards "$SHARDS" \
      --per-type 40 --out "results/symmetry_$k.parquet" \
      --meta "results/symmetry_${k}_meta.json" > "logs/t12_$k.log" 2>&1 &
done
wait
$PY scripts/t12_merge.py

log "T10 the steerability law (predictions are written BEFORE measurement)"
$PY scripts/t10_law.py

log "T13 figures G1-G6"
$PY analysis/aggregate_b.py

log "T13 budget table (prints its own non-orthogonality caveat)"
$PY analysis/budget_table.py

log "done"
