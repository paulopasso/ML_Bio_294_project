"""Latent-space rotamer steering in La-Proteina.

A wrapper package. La-Proteina's own source is never edited: `latentrot.model`
loads it from `vendor/la-proteina` through the `laprot.encoder` adapter that
Part A of this project already validated against the paper's reported fidelity.

Module map, in dependency order:

    constants   rotamer libraries, ideal geometry, van der Waals radii
    rotamers    chi angles and Dunbrack-style rotamer classes  (T1)
    dataset     held-out PDB chain selection and parsing        (T1)
    model       autoencoder access, forced-sequence decoding    (T0)
    metrics     geometry, clashes, backbone displacement        (T4)
    probes      rotamer/identity probes and edit directions     (T2)
    steer       the edit-and-decode harness                     (T3)
    io          Parquet writing with a JSON provenance sidecar
"""

__all__ = [
    "constants", "rotamers", "dataset", "model", "metrics", "probes", "steer", "io",
]
