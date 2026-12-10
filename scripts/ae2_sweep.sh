#!/bin/sh
# The S2 parity push: local arm only, against AE1's 0.0753 A / 2.110 deg.
#
# Run AFTER the matched S1 runs, never beside them -- training seconds are a
# frozen endpoint (PREREG-ae2.md E4) and two jobs on one GPU corrupt both.
#
#   sh scripts/ae2_sweep.sh stage1
#
# stage1 asks one question: how much does the normalised output
# parameterisation (the offset prior) buy at a budget we have already
# measured without it? Same size, same steps as the matched runs, so the
# only difference is the prior.
#
# stage2 then spends capacity and steps on whichever parameterisation won.
set -e
cd "$(dirname "$0")/.."

case "$1" in
stage1)
  python scripts/ae2_offset_stats.py --n 1200
  python scripts/ae2_train.py --arm local --tag p1prior --offset-prior \
    --steps 20000 --crop 128 --batch 8 --log-every 1000 --val-every 1000
  python scripts/ae2_eval.py --ckpt checkpoints/ae2/p1prior_local.pt --n 40 \
    --label p1prior
  ;;
stage2)
  # Bigger, longer, on the winning parameterisation. ~14M params.
  python scripts/ae2_train.py --arm local --tag p2big --offset-prior \
    --token-dim 384 --pair-dim 96 --enc-layers 8 --dec-layers 8 --nheads 12 \
    --steps 40000 --crop 128 --batch 8 --lr 2.5e-4 \
    --log-every 1000 --val-every 2000
  python scripts/ae2_eval.py --ckpt checkpoints/ae2/p2big_local.pt --n 40 \
    --label p2big
  ;;
small)
  # The other direction: how small can it get and still beat the matched
  # global arm? This is the "smaller" half of the claim.
  for td in 96 128 192; do
    python scripts/ae2_train.py --arm local --tag s$td --offset-prior \
      --token-dim $td --pair-dim 48 --enc-layers 4 --dec-layers 4 --nheads 4 \
      --steps 20000 --crop 128 --batch 8 --log-every 2000 --val-every 2000
    python scripts/ae2_eval.py --ckpt checkpoints/ae2/s${td}_local.pt --n 40 \
      --label s$td
  done
  ;;
*)
  echo "usage: $0 stage1|stage2|small" >&2
  exit 2
  ;;
esac
