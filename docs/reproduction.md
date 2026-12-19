# Reproducing the analyses

[Project overview](../README.md) · [Checkpoint and API notes](API_NOTES.md)

Run commands from the repository root. The [saved results](../results/) and
[figures](../figures/) can be inspected without downloading model weights.
The [environment lockfile](../env/requirements.lock) records the package versions
used for the X-ray analyses. Generated data, checkpoints and run logs are ignored.

## Setup

```bash
mkdir -p data checkpoints
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python numpy scipy scikit-learn pandas \
  matplotlib tqdm requests biopython mdtraj torch pyarrow dm-tree \
  lightning einops jaxtyping loguru wandb ml-collections hydra-core omegaconf

git clone --depth 1 https://github.com/NVIDIA-BioNeMo/la-proteina.git vendor/la-proteina

# AE1 (pairs with the 512-residue unconditional models), 4.1 GB
curl -L -o checkpoints/AE1_ucond_512.ckpt \
  "https://api.ngc.nvidia.com/v2/resources/nvidia/clara/ae1_ucond_512.ckpt/versions/1.0/files/AE1_ucond_512.ckpt"
# verify: sha256 starts 898da17022cdeaaaea7c
shasum -a 256 checkpoints/AE1_ucond_512.ckpt

# Published AFDB ID lists for the training-set exclusion check
curl -L -o /tmp/ids.zip \
  "https://api.ngc.nvidia.com/v2/resources/nvidia/clara/la_proteina_afdb_ids.zip/versions/1.0/files/La-Proteina_AFDB_IDs.zip"
unzip -j /tmp/ids.zip AFDB_IDs-512.txt AFDB_IDs-896.txt -d data/
```

CPU only is fine: no CUDA kernels are involved, and encoding runs at roughly
0.2 s for a 142-residue chain. (MPS is *not* recommended — the side-chain-angle
feature runs in float64, which MPS does not support.)

The Lightning checkpoint includes optimizer state and moving averages. The
encoder and decoder each use about 128 million parameters.

## Run

### AFDB analysis

```bash
.venv/bin/python scripts/build_dataset.py --n 5000 --out data/residues.parquet
.venv/bin/python scripts/selftest.py --model      # validate before trusting anything
.venv/bin/python scripts/reconstruction.py --n 250
.venv/bin/python scripts/equivariance.py --n 10
.venv/bin/python scripts/pose_cost.py --n 24 --reps 24   # what the entanglement costs
.venv/bin/python scripts/redundancy.py --n 24 --reps 24
.venv/bin/python scripts/harmonics.py --n 2 --axes 3 --steps 128
.venv/bin/python scripts/crystal_burial.py --n 300       # downloads from the RCSB
.venv/bin/python scripts/burial_control.py               # needs crystal_burial.py first
.venv/bin/python scripts/flow_latents.py --lengths 100 200 --nsamples 8
.venv/bin/python scripts/flow_latents.py --reuse   # redo the analysis, no resampling
.venv/bin/python scripts/part_a.py --data data/residues.parquet --tsne
.venv/bin/python scripts/audit.py                 # read this before the Part A tables
.venv/bin/python scripts/jacobian.py --proteins 40 --per-protein 4
.venv/bin/python scripts/code_rank.py             # needs jacobian.py's eigenbasis first
.venv/bin/python scripts/irreps.py --proteins 4 --per-protein 2 --rotations 48
.venv/bin/python scripts/canonicalise.py --pids results/canonicalised.parquet
.venv/bin/python scripts/part_b.py --test-proteins 140 --per-protein 6
```

#### Dependencies between analyses

- `audit.py` before `pose_cost.py`. It writes `results/channel_capacity.csv`,
  which carries the posterior noise power `sqrt(E[sigma^2])` that `pose_cost.py`
  needs for `Sp`. (`pose_cost.py` exits with a message rather than silently
  falling back to the wrong quantity — see the [orientation analysis](representation.md).)
- `part_a.py` before `audit.py`'s alignment null, which reads
  `results/rotamer_direction_cosine.csv` and skips that section if it is absent.
- `jacobian.py` before `code_rank.py`, for the eigenbasis.
- `crystal_burial.py` before `burial_control.py`, which compares the two
  populations.
- `canonicalise.py` before `part_b.py`: it writes the latents the steering
  directions are fitted on.

#### Reusing the AFDB sample

`--proteins N` takes the first N of `sorted(data/structures/*.pdb)`, and that
directory grows as more structures are downloaded, so the same N selects a
different set after every download. The published
`results/canonicalised.parquet` was produced when the directory held about
1,079 files; `--proteins 420` against today's 4,217 cannot reproduce it, which
is why the command here reads the protein set back out of the artifact. A
fresh selection is `--proteins N`, and it writes
`results/canonicalised_manifest.csv` so the set stays recoverable. `--reuse`
recomputes the table from stored latents with no GPU.

`flow_latents.py` additionally needs the LD1 checkpoint (2.9 GB), which pairs
with AE1:

```bash
curl -L -o checkpoints/LD1_ucond_notri_512.ckpt \
  "https://api.ngc.nvidia.com/v2/resources/nvidia/clara/ld1_ucond_notri_512.ckpt/versions/1.0/files/LD1_ucond_notri_512.ckpt"
# verify: sha256 6d9ec013f73be6bc305876a02f2aa5dbf3183a938332bac9262aa30f8c963f66
```

### X-ray evaluation

```bash
.venv/bin/python scripts/smoke_encode_decode.py   # T0 gate, must pass first
.venv/bin/python scripts/test_metrics.py          # T4 unit tests
.venv/bin/python scripts/t1_validate_chi.py       # chi cross-validation
.venv/bin/python scripts/t1_dataset.py --target-chains 200
.venv/bin/python scripts/t1_ceiling.py            # ~45 min, writes cache/latents/
bash scripts/run_all.sh                           # T2 -> T7, ~5 h on CPU
```

`t1_ceiling.py` is the expensive step and everything downstream reads its
latent cache, so it runs once. Each output Parquet carries a JSON sidecar with
the git SHA, the checkpoint SHA256 and the full config.

Tables land in `results/`, figures in `figures/`.

### Identity and conformation on X-ray structures

```bash
.venv/bin/python scripts/test_partb.py            # 87 assertions, must pass first
.venv/bin/python scripts/t8_shadow.py --gate-only  # hard gate: stop if it fails
for k in 0 1 2 3 4 5 6 7; do                      # ~45 min sharded 8 ways
  .venv/bin/python scripts/tb_canon_encode.py --shard $k --n-shards 8 &
done; wait
bash scripts/run_all_b.sh                         # T8 -> T13
```

The X-ray analysis assumes that the coordinate head emits all 37 atom slots
before residue-type masking. `t8_shadow.py --gate-only` checks this assumption.

`tb_canon_encode.py` is this half's expensive step, for the same reason
`t1_ceiling.py` was: the canonical frame costs one encoder pass per residue,
and T9 through T12 all read its cache. It extends T1's cache (LEU/VAL/MET
only) to every residue of all 20 types.

`selftest.py` checks the things that fail silently: our residue constants
against the vendored openfold, our dihedrals against mdtraj (agreement is
<2e-4 degrees), and the autoencoder round trip against the paper's reported
fidelity. Run it after any change to `constants.py` or `features.py`.

## Layout

```
laprot/
  constants.py   Atom37 order, chi definitions, rotamer bins, max-ASA  (verified vs openfold)
  circular.py    circular statistics; sin/cos targets; wrapped error
  afdb.py        AFDB download via the prediction API, with retry
  features.py    per-residue biophysics: torsions, chi, DSSP, SASA, pLDDT, Ca-trace baseline
  encoder.py     La-Proteina autoencoder wrapper (hand-built batch, no graphein/PyG needed)
  recon.py       round-trip decoding: the ground truth for what z contains
  canonical.py   read a residue's latent in its own backbone frame
  probes.py      grouped-CV probes (linear / conditional / quadratic / boosted)
  geometry.py    latent capacity, variance decomposition, direction transfer
  steering.py    Part B: rotamer directions, clash and backbone-shift metrics
  jacobian.py    decoder Jacobian: what each latent direction does, and how far it reaches
  flow.py        LD1 latent flow sampler (CPU; bypasses the CUDA-only entry point)
  rcsb.py        fetch and clean experimental structures from the PDB
  figures.py     figures (validated palette, 3-hue scatter cap, small multiples)
latentrot/       X-ray analyses built on laprot.
  constants.py   rotamer library (Lovell), Engh-Huber geometry + bond graph (from openfold), vdW radii
  rotamers.py    chi1/chi2, Dunbrack-style classes with an `outlier` class, cross-validated
  dataset.py     held-out PDB selection, training-set exclusion, UniRef50 novelty, DSSP/SASA
  model.py       autoencoder access, seq logits, forced-sequence decoding
  metrics.py     T4: rotamer state, backbone displacement, geometry z-scores, MolProbity-style clashes
  probes.py      T2: rotamer/identity probes, null-space test, four direction families
  steer.py       T3: edit-and-decode harness, dose grid, neighbour sets
  plots.py       T7: validated light/dark palette, direct labels, reference rules
  io.py          Parquet + JSON provenance sidecar, canonical column vocabulary
  shadow.py      T8: the coordinate head's gate, shadow-atom chi, slot agreement + null
  budget.py      T9: scatter, effective rank, fiber dimension, payload accounting, MI
  law.py         T10: identity margin, its gradient, alpha_break, the steerability law
  payload.py     T11: circular/categorical/continuous probes with shuffled controls
  symmetry.py    T12: equivalent-atom swaps, periodic-chi folding, ordering labels
analysis/
  aggregate.py   T7: load, schema-check, chain-level bootstrap, all six figures
  baselines.py   T4 step 6: every metric on natives and on reconstructions
  aggregate_b.py T13: figures G1-G6, light and dark, chain-level bootstrap
  budget_table.py T13: the budget table, assembled from the task outputs
scripts/
  build_dataset.py  AFDB -> one parquet of residue rows with latents attached
  reconstruction.py what z contains, measured by decoding it back
  equivariance.py   rotation/translation sensitivity of the latent
  pose_cost.py      what the entanglement costs: bits spent on pose, degrees lost
  redundancy.py     is the pose recoverable from the frame the decoder already has? (no)
  harmonics.py      angular frequency content of z(theta), and the shared-plane test
  burial_control.py matched baselines: what z adds with the model class held fixed
  crystal_burial.py the burial null, repeated on X-ray structures
  flow_latents.py   does LD1, the flow model, pay for the entanglement?
  canonicalise.py   does removing the global frame make z linearly readable?
  part_a.py         the Part A analysis end to end
  part_b.py         steer the chi1 rotamer, against a matched-norm random control
  jacobian.py       what each latent direction physically does (the decoder's own basis)
  code_rank.py      rank of the code vs rank of the decoder's geometry; the context control
  irreps.py         is z an SO(3) representation? (no) and does it have a vector block? (no)
  audit.py          baselines (incl. the MAE-optimal constant), basis dependence,
                    rate vs capacity, the SAE sparsity threshold, the orthogonality null
  selftest.py       validates constants vs openfold, torsions vs mdtraj, AE fidelity
  --- X-ray evaluation ---
  smoke_encode_decode.py  T0 gate: six architectural checks, exits non-zero on failure
  test_metrics.py         T4 unit tests, 23 assertions against hand-computed cases
  t1_validate_chi.py      chi vs two independent implementations
  t1_dataset.py           held-out chains + training-set exclusion
  t1_ceiling.py           the unedited round trip, and the latent cache everything reads
  t2_identity_canon.py    canonical-frame latents for all 20 types (identity probe)
  t2_probes.py            probes, null-space test, direction construction
  t3_sweep.py             the main steering sweep
  t5_controls.py          random / shuffled / off-target / collateral / sampled-z
  t6_transfer.py          stratified transfer matrix + UniRef50 novelty
  run_all.sh              T2 -> T7 end to end
  --- Representation analysis on X-ray structures ---
  test_partb.py           87 assertions for the five new modules, incl. a cross-check
                          of shadow chi against the per-type chi implementation
  tb_canon_encode.py      canonical-frame latents for every residue of all 20 types,
                          plus backbone/environment columns; shardable
  t8_shadow.py            the coordinate-head gate, then shadow chi for every gamma slot
  t9_budget.py            the budget: scatter, fiber dimension vs chi count, payload
  t10_law.py              predict steerability, then measure it (predictions first)
  t11_payload.py          GLY/ALA as the non-conformational null probe
  t12_symmetry.py         swap displacement, sharded
  t12_merge.py            pool the shards; ordering probe, decoder behaviour, the cost
  run_all_b.sh            T8 -> T13 end to end
vendor/
  la-proteina/   upstream repo (shallow clone)
  shims/         pure-torch stand-in for the torch_scatter extension
```

Features and latents live in **one parquet**, so they cannot fall out of
alignment.
