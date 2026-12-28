# AE2 reconstruction checkpoint

[FRESH_local.pt](FRESH_local.pt) contains the original 23,823,730-parameter
AE2 autoencoder checkpoint. Its default weights are the exponential moving
average (EMA). It also includes the raw weights from the same update.
Git LFS stores the original file, which is 190,790,435 bytes.

[Download the weights](https://media.githubusercontent.com/media/paulopasso/ML_Bio_294_project/main/checkpoints/ae2/FRESH_local.pt) · [AE2 source code](https://github.com/paulopasso/ML_Bio_294_project/tree/9eb0875aa4f562a5003da76f7acac2e2f4bea8c3/laprot/ae2)

## Which checkpoint was saved?

The [FRESH run](https://github.com/paulopasso/ML_Bio_294_project/blob/9eb0875aa4f562a5003da76f7acac2e2f4bea8c3/results/ae2/FRESH_local.json) finished at 400,000
updates. The checkpoint itself records **step 390,000** and
`use_ema=True`. The trainer saved improvements in total validation loss.
The [training log](https://github.com/paulopasso/ML_Bio_294_project/blob/9eb0875aa4f562a5003da76f7acac2e2f4bea8c3/results/ae2/FRESH_local.jsonl) records the lowest
crop RMSD at step 320,000 (0.13106 Å), but no separate checkpoint for that
step was found. Crop RMSD and full-chain RMSD use different inputs.

## Full-chain evaluation

Both rows use the same 2,902 validation proteins and 523,551 residues.
The RMSD pools squared distances over the evaluated atoms before taking the
square root.

| Weights | All-atom RMSD | Mean absolute χ₁ error |
| --- | ---: | ---: |
| [EMA](https://github.com/paulopasso/ML_Bio_294_project/blob/9eb0875aa4f562a5003da76f7acac2e2f4bea8c3/results/ae2/eval_FRESH_final_ema.json) | 0.13143 Å | 3.263° |
| [Raw](https://github.com/paulopasso/ML_Bio_294_project/blob/9eb0875aa4f562a5003da76f7acac2e2f4bea8c3/results/ae2/eval_FRESH_final_raw.json) | 0.13394 Å | 3.320° |

The run summary was recorded in `97ed229`, the full-chain comparisons in
`2da6940` and `ea4175f`, and the detailed evaluation tables in `5a46bf1`.
A CPU check of 16 validation proteins reproduced the archived EMA per-residue
RMSDs exactly across 3,259 residues.

## File integrity

SHA-256 of the checkpoint after Git LFS download

```text
f8e5e2fb55354226d116b69afb001cdec795e2aa6ced8bda3aeed42aae4251bb
```
