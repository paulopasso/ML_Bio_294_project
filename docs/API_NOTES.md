# La-Proteina autoencoder: API notes

Every answer below is cited to the vendored upstream source at
`vendor/la-proteina/` (shallow clone of
[NVIDIA-BioNeMo/la-proteina](https://github.com/NVIDIA-BioNeMo/la-proteina)),
or to the checkpoint's own stored config. Upstream source is never edited;
`latentrot/` and `laprot/` wrap it.

**Checkpoint.** `checkpoints/AE1_ucond_512.ckpt`,
SHA256 `898da17022cdeaaaea7caace41c8b6fe7bfcb78be4876b0113127eb9bb1527e6`,
3.8 GiB, which matches the blob digest NGC serves for
`nvidia/clara/ae1_ucond_512.ckpt` v1.0. Fat Lightning file; of it, 128,240,128
encoder + 127,938,304 decoder parameters are used.

**Environment.** `env/requirements.lock` (86 packages, Python 3.11.14 arm64,
torch 2.15.0). CPU only. The native arm64 interpreter matters: the macOS
x86_64 Conda build has no wheels for current `pyarrow`, and the side-chain
angle feature runs in float64, which MPS does not support.

## The training set, which is what T1's exclusion rests on

The checkpoint stores its own training config under `hyper_parameters.cfg_ae`
(printed by `scripts/smoke_encode_decode.py`'s sibling in T0's log):

```
dataset.database_name: afdb_rep_v4
dataselector: FoldCompDataSelector(fraction=1.0, min_length=32, max_length=512,
                                   min_plddt_avg=80, max_plddt_avg=100)
datasplitter:  train_val_test=[0.998, 0.0019, 0.0001], split_type=random
run_name_:     AEF_kl4_z8_allfeats_8gpus_finetune500kema_32_512_lrhalf_4nodesss
```

So the autoencoder was trained on **AFDB predictions** — the FoldComp
`afdb_rep_v4` representative set, chains of 32–512 residues with mean pLDDT
≥ 80 — and on all of it (`fraction: 1.0`). Upstream says the same in prose:
"all our models are trained on subsets of the AFDB, not on the PDB"
(`vendor/la-proteina/README.md:61`). The `dataset: pdb/pdb_train_ucond`
default in `configs/training_ae.yaml:12` is the minimal released dataloader,
**not** what this checkpoint saw — a trap worth naming, because that config
would suggest PDB structures are in-distribution when they are not.

NVIDIA publishes the resulting ID list; `data/AFDB_IDs-512.txt` holds 344,507
`AF-<accession>-F1-model_v4` ids. `latentrot/dataset.py` excludes any
candidate chain whose UniProt accession appears there, and also against
`AFDB_IDs-896.txt` (46,942,694 ids), because this checkpoint was fine-tuned
from an earlier run (`pretrain_ckpt_path`, 500k steps) whose length range the
config does not record.

Consequence for every number in this project: an experimental X-ray chain is
**out of distribution** for this autoencoder in two ways at once — predicted
vs. experimental coordinates, and pLDDT ≥ 80 vs. real disorder. T1 measures
what that costs rather than assuming it away.

## 1. Instantiating the autoencoder apart from the flow model

The autoencoder is a self-contained `LightningModule`; the flow/denoiser
network lives in a different checkpoint and is not needed.

- `proteinfoundation/partial_autoencoder/autoencoder.py:50` — `class AutoEncoder(L.LightningModule)`
- `:60` builds `EncoderTransformer(**cfg_ae.nn_ae)`, `:62-67` builds the decoder
  (`DecoderTransformer` unless `decoder.type == "ff_local"`).

```python
import sys
sys.path.insert(0, "vendor/shims")        # pure-torch torch_scatter stand-in
sys.path.insert(0, "vendor/la-proteina")
from proteinfoundation.partial_autoencoder.autoencoder import AutoEncoder

model = AutoEncoder.load_from_checkpoint(
    "checkpoints/AE1_ucond_512.ckpt", map_location="cpu",
    strict=False, store_dir="/tmp/_ae_tmp", weights_only=False)
model.eval()
```

`weights_only=False` is required, not merely convenient: Lightning stored a
`collections.defaultdict` inside `hyper_parameters`, and torch ≥ 2.6's
restricted unpickler refuses `SETITEM` on it however the globals are
allowlisted. Integrity is established by the SHA256 above instead.
`store_dir` must be writable — the constructor creates a validation scratch
directory at `autoencoder.py:57`.

Wrapped for use: `laprot.encoder.Autoencoder`, extended by
`latentrot.model.Model`.

## 2. Encoder input signature

`EncoderTransformer.forward` (`encoder.py:107`) reads a batch dict. Features
requested by this checkpoint's config:

```
encoder.feats_seq:       chain_break_per_res, x1_aatype, x1_a37coors_nm,
                         x1_a37coors_nm_rel, x1_bb_angles, x1_sidechain_angles
encoder.feats_pair_repr: rel_seq_sep, x1_bb_pair_dists_nm, x1_bb_pair_orientation
```

The batch keys these need, and the conventions that are easy to get wrong:

| key | shape | convention |
|---|---|---|
| `coords_nm` | `[b, n, 37, 3]` | **nanometres**, centred on the Cα centroid |
| `coords` | `[b, n, 37, 3]` | **Ångström**, *not* centred; feeds only the rotation-invariant torsion features |
| `coord_mask` | `[b, n, 37]` | which atom37 slots exist |
| `residue_type` | `[b, n]` | OpenFold `restype_order` indices |
| `residue_pdb_idx` | `[b, n]` | author numbering; torsions are zeroed across gaps |
| `mask_dict["coords"]` | `[b, n, 37, 3]` | padding mask; `encode` derives `batch["mask"]` from `[..., 0, 0]` (`autoencoder.py:121`) |

- Atom37 ordering is OpenFold's `residue_constants`; `laprot.constants` is
  asserted equal to the vendored `openfold.np.residue_constants` by
  `scripts/selftest.py`.
- Unit and centring convention: `CoordsToNanometers`
  (`datasets/transforms.py:254-259`) then `CenterStructureTransform`
  (`:195-203`), which subtracts the **Cα** centroid, not the all-atom one.
- Training also applied `GlobalRotationTransform` (`:93-113`), i.e. random
  global rotation augmentation. The encoder is not architecturally
  rotation-invariant and is not invariant in fact (Part A, §1).
- There is no exported featurisation helper for a loose PDB file; the batch
  is hand-built in `laprot.encoder.build_batch`.

**Coordinate normalisation (Q7).** The only transform is Å → nm (×0.1) plus
Cα-centroid centring. Nothing is rescaled per structure, and
`normalize_latent: false` with `ln_z = torch.nn.Identity()`
(`encoder.py:105`) means the latent is not normalised either. Inversion is
therefore ×10 back to Å; the centring offset is the native Cα centroid, which
`latentrot.model.centred_native` applies to the native side so both live in
one frame.

## 3. What the encoder returns

`encoder.py:148-163` returns a dict, not a tensor:

```python
mean, log_scale = torch.chunk(self.latent_decoder_mean_n_log_scale(seqs), 2, dim=-1)
z = mean + torch.randn_like(log_scale) * torch.exp(log_scale)
return {"mean": mean, "log_scale": log_scale, "z_latent": z, ...}
```

- Latent dim is **8**: `configs/nn_ae/nn_130m.yaml:3` (`latent_z_dim: &latent_z_dim 8`),
  and the checkpoint's own config agrees; `model.latent_dim == 8` at runtime.
- **Upstream uses the sample, not the mean, at inference.**
  `AutoEncoder.predict_step` (`autoencoder.py:807-815`) feeds
  `output_enc["z_latent"]` to the decoder. The paper's reported AE fidelity is
  therefore a sampled-z number.
- This project's primary analysis uses `mean` (deterministic, and the point
  estimate of the posterior), and T5 step 5 repeats a reduced sweep on
  `z_latent` — which is upstream's own setting, so that check is a
  faithfulness test and not only a robustness test.
- β = 1e-4 against `N(0, I)`: `loss.kl.weight = 0.0001`, `anneal: false` in the
  checkpoint config; the penalty itself is
  `(scale² + mean² − 1 − 2·log_scale)/2` at `autoencoder.py:495`.

## 4. Decoder input signature and return structure

`AutoEncoder.decode(z_latent, ca_coors_nm, mask)` (`autoencoder.py:125-152`)
→ `DecoderTransformer.forward` (`decoder.py:116`). It consumes **only** the
latent and the Cα trace: `decoder.feats_seq: [ca_coors_nm, z_latent_seq]`,
`feats_pair_repr: [rel_seq_sep, ca_coors_nm_pair_dists]`. Returns
`coors_nm [b,n,37,3]`, `seq_logits [b,n,20]`, `aatype_max [b,n]`,
`atom_mask [b,n,37]`.

All three facts the plan asks to confirm hold, and the smoke test checks each
numerically (`reports/_t0_smoke.txt`):

- **Cα is copied from the input, not predicted.** `decoder.py:173-176`. This
  checkpoint has `abs_coors: False`, so the relative branch runs: slot 1 is
  zeroed and `ca_coors_nm` is added to every slot, making Cα exactly the
  input. Measured residual ≤ 1.8e-7 nm (float32 round-off), and Part A's
  Jacobian gives `d(Cα)/dz` as exactly 0.
- **Atom selection uses the decoded sequence at inference.**
  `decoder.py:179-185`: `aatype_max = argmax(logits)`, then
  `atom_mask = RESTYPE_ATOM37_MASK[aatype_max]`. In training the mask comes
  from the batch instead (`autoencoder.py:392`,
  `atom_mask_true = batch["coord_mask"]`), so the ground-truth sequence
  selects the slots there. Identity preservation is a hard gate at inference.
- **The atom head is a factorized unit-variance Gaussian.**
  `loss.struct.type: l2`, and `compute_struct_rec_loss`
  (`autoencoder.py:410-414`) sums squared per-coordinate error over existing
  atoms with no learned variance and no covariance. That is −log p up to a
  constant for `N(μ, I)`, so `struct_linear` emits a conditional **mean**.
  Predicted consequence, which T3 step 4 looks for directly: an intermediate
  edit can smear a side chain *between* rotamer wells instead of flipping it.

## 5. Forcing a supplied sequence (Q5) — no patch needed

There is **no flag or hook**: `AutoEncoder.decode` takes only
`(z_latent, ca_coors_nm, mask)`, and nothing downstream accepts a sequence.

But a patch is unnecessary, for an architectural reason rather than a
convenient one. At `decoder.py:163-171` the two heads are independent linear
maps off the same trunk representation:

```python
logits_out    = self.logit_linear(seqs)      # [b, n, 20]
coors_flat_nm = self.struct_linear(seqs)     # [b, n, 37*3]
```

The decoded sequence enters only at `:184`, selecting which of the 37 slots
are declared to exist. **Coordinates do not depend on the argmax at all.** So
forcing a sequence is exactly a re-selection of slots over unchanged
coordinates, and is bit-identical to what a patched decoder would emit.
`latentrot.model.Model.decode_full(..., force_aatype=...)` does this;
the smoke test confirms the coordinate delta is exactly `0.0` on all five
chains.

Two caveats this ablation does **not** escape, stated so T3 does not overclaim:

1. It does not make a decoder that was *told* the identity. This decoder is
   never told, in training or at inference; pinning the sequence changes the
   readout, not the computation.
2. Because coordinates are identity-independent, a "forced LEU" decode of a
   latent the decoder reads as VAL still emits LEU-shaped slots filled with
   whatever the trunk produced. The resulting χ2 is then meaningful only if
   CD1/CD2 were placed at all, which `geometry_validity` is what catches.

`decode_full` also returns coordinates **unmasked**, unlike upstream's
`decode`, which zeroes absent slots. Zeroing would make the array depend on
`force_aatype` and hide the fact the ablation rests on.

## 6. Loading structures into model inputs

Upstream's loaders are dataset-specific (FoldComp for AFDB,
`datasets/pdb_data.py` via graphein for PDB) and neither takes a loose file,
so this project parses structures itself:

- `laprot.features.load_atom37` — AFDB models: first chain, standard residues
  with a Cα, pLDDT from the B-factor column.
- `latentrot.dataset.load_chain` — crystal structures: a named auth chain,
  hetero flag `" "` only (no waters or modified residues), insertion codes
  recorded, and **the highest-occupancy altloc per atom**. Returns occupancy
  and B-factor instead of pLDDT.

No trimming, no missing-atom completion: an absent atom stays absent in
`coord_mask`, which is the encoder's own convention. That choice has a
measurable consequence documented in T0's log — a Glu with zero modelled
side-chain atoms decodes as ALA, correctly, because a bare backbone is all the
encoder was given. Four such residues in 1CSP are the whole of its 0.94
sequence recovery. T1 therefore requires complete side-chain density for any
residue it measures, and reports sequence recovery over those residues.

## Smoke test

`scripts/smoke_encode_decode.py` (log: `reports/_t0_smoke.txt`).

| pdb | L | sc missing | seq rec. (complete) | seq rec. (all) | all-atom RMSD Å | χ1 MAE ° | n LEU | LEU rotamer round-trip | Cα err nm | forced-seq Δ |
|---|---|---|---|---|---|---|---|---|---|---|
| 1UBQ | 76 | 0 | 1.000 | 1.000 | 0.187 | 8.06 | 9 | 1.000 | 1.8e-07 | 0 |
| 2IGD | 61 | 0 | 1.000 | 1.000 | 0.145 | 2.80 | 2 | 1.000 | 1.7e-07 | 0 |
| 1CSP | 67 | 4 | 1.000 | 0.940 | 0.258 | 7.51 | 2 | 1.000 | 9.0e-08 | 0 |
| 1PGA | 56 | 0 | 1.000 | 1.000 | 0.194 | 7.00 | 3 | **0.667** | 1.8e-07 | 0 |
| 5PTI | 58 | 0 | 1.000 | 1.000 | 0.226 | 5.08 | 2 | 1.000 | 1.2e-07 | 0 |

All six hard checks pass. Two numbers deserve attention before T1 rather than
after:

- **Crystal structures reconstruct about 3× worse than AFDB models.** All-atom
  RMSD 0.15–0.26 Å and χ1 MAE 2.8–8.1 Å here, against 0.067 Å and 2.15° that
  Part A measured on 250 AFDB chains. This is the out-of-distribution cost of
  the AFDB-only training set, and it is the reason T1's ceiling is a
  measurement and not a formality.
- **One of 1PGA's three leucines already fails to round-trip its rotamer
  class**, with no editing at all. The ceiling is visibly below 1.0 at n = 18.

## Contradictions with the paper

None. Every architectural fact the plan lists (8-d latent, β = 1e-4,
`p(s|x_Cα,z)·p(x_¬Cα|x_Cα,z)` factorisation, unit-variance Gaussian atom head,
decoded-sequence atom selection, copied Cα, pair-biased non-local decoder) is
confirmed in source or in the checkpoint's own config.

Two clarifications rather than contradictions:

1. Upstream's AE inference path uses the **sampled** latent, not the mean
   (`autoencoder.py:807-815`). The plan's T2 is right to fix the choice
   explicitly in config; T5 step 5 covers the other setting.
2. The released `configs/training_ae.yaml` points at a PDB dataloader, which
   is **not** what the released checkpoints trained on. Taking that config at
   face value would invert T1's exclusion argument.
