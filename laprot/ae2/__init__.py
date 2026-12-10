"""AE2: a smaller, rotation-invariant re-training of La-Proteina's partial autoencoder.

Arm `global` reproduces La-Proteina's feature parameterisation (absolute
nanometre coordinates in, global-frame offsets out). Arm `local` removes the
rotational degree of freedom: every input is read in the residue's own
Ca-trace frame and every output is emitted in it, so the encoder is SE(3)-
invariant and the decoder equivariant by construction.
"""
