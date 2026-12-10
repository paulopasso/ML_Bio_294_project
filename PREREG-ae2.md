# Pre-registration: AE2, a rotation-invariant re-training of the partial autoencoder

**Frozen 2026-12-10, before any arm was trained past the 200-step timing
probe.** Written in the style of `PREREG-motif.md`: the criteria below are
fixed now so they cannot be chosen after the fact.

## The question

Part A established that La-Proteina's latent `z` is **frame-entangled**: it
stores side-chain geometry relative to the deposited global frame, a rotation
moves `z` by ~86% of its norm, and canonicalising the frame turns a
below-trivial linear readout into the best one in the report (README §1, §3c).
§1b priced the entanglement at 2.37–7.28 bits of an 8-d channel depending on
how a 4.91-bit overlap is attributed — 19.1% to 58.7% of the code.

If a real share of the code is spent on pose, then a model whose code **cannot**
carry pose should need less capacity to do the same job. That is a prediction
about training, not about interpretability, and it has not been tested. This
tests it.

## The intervention — one idea, three places

Arm **`global`** reproduces La-Proteina's parameterisation. Arm **`local`**
removes the rotational degree of freedom:

| | `global` (La-Proteina) | `local` (ours) |
|---|---|---|
| encoder atom input | absolute Ca-centred nm **and** offset-from-Ca, both in the deposited frame | offset-from-Ca read in the residue's own Ca-trace frame |
| decoder Ca input | absolute Ca in nm | neighbouring Ca offsets in that same frame |
| decoder output | 37 offsets in the global frame | 37 offsets in the local frame, rotated out by it |

The frame is built from the **Ca trace alone** (`laprot.ae2.frames`), not from
N-CA-C, because La-Proteina's generative model emits `(Ca, z)` and never N or
C — a frame the decoder could not reconstruct at generation time would be
useless however much cleaner it is to canonicalise with.

Everything else is shared code: the pair representation (sequence separation
plus RBFs of backbone pair distances — rotation-invariant in **both** arms, so
the pair stack cannot smuggle the frame into either), the trunk, widths,
depths, the 8-d latent, the losses, the optimiser, the data, the seed. A
difference between the arms therefore cannot be a capacity or feature-count
difference.

## Frozen endpoints

Scored by `scripts/ae2_eval.py` on **held-out proteins** (hash split on the
accession, 402 of 4,212), full chains, never crops, using
`laprot.recon.roundtrip`'s conventions so the numbers are comparable to the
README's AE1 reproduction.

- **E1 (primary): pooled all-atom RMSD, Å.** Pooled over atoms, not averaged
  over residues, which would weight a glycine like a tryptophan.
- **E2: χ1 MAE, degrees.** Recomputed from decoded coordinates using the
  **true** residue identities, π-periodic angles folded, so a χ1 error is a
  geometry error and never a mislabelled atom.
- **E3: sequence recovery.**
- **E4: training seconds to reach a given E1**, and **parameter count**. "Faster
  and smaller" is a claim about these two and is reported with them or not at
  all.

Atoms are scored only where the residue **type** has them
(`laprot.ae2.atoms`). Slot 36 is OXT, real in a structure and absent from every
type, so no decoder can emit it; including it put 99.2% of the pooled squared
deviation into one residue per protein and made AE1 look like 0.81 Å against
its true 0.075 Å.

## The reference, and the way it is unfair to us

AE1 measured on these same 40 held-out proteins, by the same code:

| | AE1 |
|---|---|
| pooled all-atom RMSD | **0.0753 Å** |
| median per-residue RMSD | 0.0598 Å |
| sequence recovery | 1.0000 |
| χ1 MAE | **2.110°** |
| χ2 MAE | 2.527° |
| φ / ψ MAE | 2.335° / 2.157° |
| parameters | 256.2 M |

**These proteins are held out from our training, not from AE1's.**
`data/structures` was sampled from La-Proteina's own published AFDB training ID
list, so AE1's figures above are effectively training-set figures while ours
are held-out. The comparison is therefore biased **in AE1's favour**, and any
parity we reach is a conservative claim. It is not a like-for-like benchmark
and will not be presented as one.

## Frozen success criteria

- **S1 (the controlled claim — matched budget).** At identical parameters,
  steps, data, and seed, `local` beats `global` on E1. Declared if the
  improvement holds at **all three seeds** (0, 1, 2) with no seed reversed.
- **S2 (the parity claim).** A `local` model reaches **E1 ≤ 0.0753 Å and
  E2 ≤ 2.110°** — AE1's numbers above — with **fewer than 256.2 M parameters**
  and a training wall-clock we report in full. Sequence recovery must be
  ≥ 0.9990; it is not a discriminating metric here, because an autoencoder that
  sees the residue type and has 8 free dimensions passes identity through
  trivially, and AE1 scores 1.0000 for the same reason.
- **S3 (the audit that licenses the mechanism).** `local` must be numerically
  invariant under a random global rotation of the input — E1, E2 and E3
  unchanged to float precision — and `global` must not be. Already verified at
  initialisation (|Δz| 4e-6 vs 3.9 for a code of norm ~0.86); re-verified on
  every trained checkpoint with `--rotate`.

## Declared in advance as *not* evidence

- **Sequence recovery is not a result.** See S2.
- **Training loss is not an endpoint.** The arms predict in different
  parameterisations; only E1–E3, which are rotation-invariant geometry
  measured in Ångström and degrees, are comparable across arms.
- **This says nothing about generation.** AE2 is an autoencoder. Whether a
  flow model trained on an invariant latent generates better proteins is a
  separate experiment needing a GPU, and `EXPLORATORY-learnability.md` already
  records that the one generation-quality metric tried there saw nothing.
- **Parity with AE1 is not "reproducing La-Proteina".** It is matching one
  checkpoint's reconstruction numbers on 40 proteins that AE1 trained on.

## Stopping rule

Architecture search on the `local` arm is allowed and expected — that is the
"smaller and faster" question. It is conducted against the **validation**
split only, and the final S2 claim is re-measured once, at the end, on a
**fresh held-out draw** of proteins not used during the search
(`--seed 1 --n 120`), reported alongside the search-set number. If the two
disagree by more than 10% on E1, the search-set number is discarded and the
fresh one stands.
