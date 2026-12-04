"""The cheapest experiment capable of invalidating the central hypothesis.

La-Proteina's flow trains on `z_latent` (proteina.py:301), which the encoder
builds as

    z_latent = LayerNorm( mean + eps * exp(log_scale) )        encoder.py:152-158

My previous round compared flow-sampled latents against `mean`. That differs
from the flow's actual training target in TWO ways at once: no posterior noise,
and no LayerNorm. If generated latents match `z_latent` but not `mean`, the
"dimension-specific latent spread mismatch" I reported is an artefact of
comparing incompatible conventions, and the central hypothesis of this round
loses its main support.

This script does not assume the answer either way.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from laprot.encoder import Autoencoder, _add_paths                # noqa: E402

_add_paths()
from openfold.np import residue_constants as rc                   # noqa: E402

AE = "checkpoints/AE1_ucond_512.ckpt"
OUT = {}


def boot_ratio(a, b, rng, n=4000):
    """Paired protein-level bootstrap of sd(a)/sd(b), per dimension."""
    k = len(a)
    out = []
    for _ in range(n):
        i = rng.integers(0, k, k)
        A = np.concatenate([a[j] for j in i])
        B = np.concatenate([b[j] for j in i])
        out.append(A.std(0) / B.std(0))
    o = np.array(out)
    return o.mean(0), np.percentile(o, 2.5, axis=0), np.percentile(o, 97.5, axis=0)


def main():
    ae = Autoencoder(AE)
    d = dict(np.load("results/cf/cf1_structures.npz", allow_pickle=True))
    n = int(d["n"])
    rng = np.random.default_rng(0)

    print("=== AUDIT: what distribution was the flow actually trained on? ===")
    print("proteina.py:301  -> encoded_batch['z_latent']")
    print("encoder.py:152   -> z = mean + randn * exp(log_scale)")
    print("encoder.py:158   -> z = self.ln_z(z)        <-- LAYERNORM")
    print("\nSo the flow's target is a LayerNormed POSTERIOR SAMPLE, not the")
    print("mean. My previous round used ['mean']. Quantifying that now.\n")

    gen, mean, samp, pre, scale = [], [], [], [], []
    for b in range(n):
        X, aa = d[f"p0_{b}_X"], d[f"p0_{b}_aa"]
        am = rc.restype_atom37_mask[np.clip(aa, 0, 19)].astype(bool)
        e = ae.encode(X, am, aa)
        gen.append(d[f"p0_{b}_z"])
        mean.append(e["mean"])
        samp.append(e["z_latent"])
        pre.append(e["z_latent_pre_ln"])
        scale.append(np.exp(e["log_scale"]))

    G = np.concatenate(gen)
    print(f"(1) global sd, pooled over {n} proteins x {G.shape[0]//n} residues")
    for nm, V in (("flow-sampled z0", G), ("encoder mean", np.concatenate(mean)),
                  ("z_latent (FLOW TARGET)", np.concatenate(samp)),
                  ("z_latent_pre_ln", np.concatenate(pre))):
        print(f"    {nm:<24s} sd = {V.std():.4f}")
    S = np.concatenate(scale)
    print(f"    posterior scale exp(log_scale): mean {S.mean():.4f}, "
          f"median {np.median(S):.4f}")
    print(f"    -> posterior noise is {S.mean()/np.concatenate(mean).std():.1%} "
          f"of the mean's own sd")

    print("\n(2) per-dimension sd ratio, generated z0 / reference")
    print("    (protein-level paired bootstrap, 95% CI; 1.0 = no mismatch)")
    for nm, ref in (("vs encoder MEAN (what I did before)", mean),
                    ("vs z_latent  (THE FLOW'S ACTUAL TARGET)", samp)):
        r, lo, hi = boot_ratio(gen, ref, rng)
        excl = int(((lo > 1.0) | (hi < 1.0)).sum())
        print(f"\n    {nm}")
        for k in range(len(r)):
            flag = "*" if (lo[k] > 1.0 or hi[k] < 1.0) else " "
            print(f"      dim {k}: {r[k]:.3f} [{lo[k]:.3f}, {hi[k]:.3f}] {flag}")
        print(f"      dims whose CI excludes 1.0: {excl}/8")
        OUT[nm] = dict(ratio=[round(float(x), 4) for x in r],
                       lo=[round(float(x), 4) for x in lo],
                       hi=[round(float(x), 4) for x in hi],
                       n_dims_excluding_one=excl)

    print("\n(3) VERDICT")
    a = OUT["vs encoder MEAN (what I did before)"]["n_dims_excluding_one"]
    b_ = OUT["vs z_latent  (THE FLOW'S ACTUAL TARGET)"]["n_dims_excluding_one"]
    print(f"    against the mean:        {a}/8 dims mismatched")
    print(f"    against the flow target: {b_}/8 dims mismatched")
    if b_ < a:
        print(f"    -> The mismatch SHRINKS under the correct convention.")
        print(f"       My previous latent-spread finding is confounded by the")
        print(f"       posterior/LayerNorm convention, exactly as this brief's")
        print(f"       'posterior confound' warned.")
    if b_ == 0:
        print(f"    -> AND IT VANISHES ENTIRELY. The central hypothesis loses")
        print(f"       its latent-distribution support and must be reformulated.")
    OUT["verdict"] = dict(n_mismatch_vs_mean=a, n_mismatch_vs_flow_target=b_,
                          mismatch_shrinks=bool(b_ < a),
                          mismatch_vanishes=bool(b_ == 0))
    json.dump(OUT, open("results/ad1_posterior_audit.json", "w"), indent=2)
    print("\nwrote results/ad1_posterior_audit.json")


if __name__ == "__main__":
    main()
