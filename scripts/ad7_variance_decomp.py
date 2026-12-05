"""The one positive mechanistic finding, made precise.

ad1: generated latents match the flow's training target in POOLED per-dimension
     spread (ratio 0.944-1.016, 3/8 dims differing by <= 5.6%).
ad6: yet CONDITIONED ON RESIDUE IDENTITY, sigma_nat/sigma_gen = 1.65.

Those are only consistent if the variance is distributed differently between
levels. Decompose it:

    Var_total = Var_between_identity + Var_within_identity

If generated latents put too MUCH variance between residue types and too
LITTLE within type, the total can match while the conditional law is wrong --
and too little within-type variance decodes to rotamer choices that are too
deterministic, which is exactly the collapsed chi1 entropy we measure.

This is a measurement, not a correction: ad6 showed that pushing generated
latents onto natural's conditional law does NOT improve decoded rotamer
statistics.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

from laprot.constants import AA_INDEX                             # noqa: E402
from laprot.encoder import Autoencoder                            # noqa: E402
from laprot.features import load_atom37                           # noqa: E402

OUT = {}


def decomp(items, min_n=30):
    """-> (between, within, total) variance, pooled over the 8 dims."""
    acc = {}
    for Z, aa in items:
        for k in range(len(aa)):
            acc.setdefault(int(aa[k]), []).append(Z[k])
    acc = {k: np.stack(v) for k, v in acc.items() if len(v) >= min_n}
    allz = np.concatenate(list(acc.values()))
    gm = allz.mean(0)
    n = sum(len(v) for v in acc.values())
    btw = sum(len(v) * (v.mean(0) - gm) ** 2 for v in acc.values()) / n
    wth = sum(len(v) * v.var(0) for v in acc.values()) / n
    return btw.mean(), wth.mean(), allz.var(0).mean(), len(acc)


def main():
    ae = Autoencoder("checkpoints/AE1_ucond_512.ckpt")
    nat = []
    for p in sorted(Path("data/crystal").glob("*.pdb"))[:105]:
        try:
            st = load_atom37(p)
        except Exception:
            continue
        L = len(st["resname"])
        if not 40 <= L <= 320:
            continue
        aa = np.array([AA_INDEX.get(r, 20) for r in st["resname"]])
        if (aa >= 20).any():
            continue
        X, M = np.nan_to_num(st["coords"]), st["mask"]
        nat.append((ae.encode(X, M, aa, st["resseq"])["z_latent"], aa))

    bank = np.load("results/knob_samples.npz", allow_pickle=True)
    tags = sorted({k.split("_", 1)[1] for k in bank.files if k.startswith("z_")})
    gen = [(bank[f"z_{t}"], bank[f"aatype_{t}"]) for t in tags]

    print("=== latent variance decomposition by residue identity ===")
    print("convention: natural = z_latent, the flow's ACTUAL training target\n")
    print(f"{'population':<16s} {'between':>9s} {'within':>9s} {'total':>9s} "
          f"{'within/tot':>11s} {'types':>6s}")
    r = {}
    for nm, items in (("natural", nat), ("generated", gen)):
        b, w, t, k = decomp(items)
        r[nm] = (b, w, t)
        print(f"{nm:<16s} {b:9.4f} {w:9.4f} {t:9.4f} {w/t:11.4f} {k:6d}")
        OUT[nm] = dict(between=round(float(b), 4), within=round(float(w), 4),
                       total=round(float(t), 4),
                       within_frac=round(float(w / t), 4), n_types=k)

    bn, wn, tn = r["natural"]
    bg, wg, tg = r["generated"]
    print(f"\n  total variance ratio   gen/nat = {tg/tn:.4f}"
          f"   <-- matches, as ad1 found")
    print(f"  BETWEEN-identity ratio gen/nat = {bg/bn:.4f}")
    print(f"  WITHIN-identity ratio  gen/nat = {wg/wn:.4f}")
    print(f"\n  sqrt(within) ratio nat/gen = {np.sqrt(wn/wg):.4f}"
          f"   <-- ad6 measured 1.65 this way")
    OUT["ratios"] = dict(total=round(float(tg/tn), 4),
                         between=round(float(bg/bn), 4),
                         within=round(float(wg/wn), 4),
                         sd_within_nat_over_gen=round(float(np.sqrt(wn/wg)), 4))

    print("\n=== INTERPRETATION ===")
    if bg / bn > 1.2 and wg / wn < 0.85:
        print("  Generated latents put MORE variance between residue types and")
        print("  LESS within type than encoder latents do. The totals agree, so")
        print("  a per-dimension marginal check -- which is what I ran last")
        print("  round -- cannot see this at all. The deficit is a variance")
        print("  ALLOCATION error across levels, not a scale error.")
        print("\n  Mechanistically this means the flow has learned residue")
        print("  identity too CONFIDENTLY: given the type, it has too little")
        print("  residual freedom left, so decoded rotamers are too")
        print("  deterministic. That is the collapsed chi1 entropy")
        print("  (0.94 vs 1.20 bits on the shared contexts) seen upstream.")
        OUT["verdict"] = "variance allocated too far between-identity"
    else:
        print(f"  The allocation difference is modest (between {bg/bn:.2f}x,")
        print(f"  within {wg/wn:.2f}x). Stated as measured, without a")
        print(f"  mechanistic story the numbers do not carry.")
        OUT["verdict"] = "allocation difference modest"
    print("\n  AND THE CORRECTION STILL FAILS: ad6 fitted exactly this")
    print("  conditional law on held-out proteins and decoded it. chi1 TVD")
    print("  moved 0.1395 -> 0.1392 and entropy FELL. Measuring the mechanism")
    print("  is not the same as being able to exploit it, because the decoder")
    print("  is conditioned on a backbone that is itself generated.")
    json.dump(OUT, open("results/ad7_variance_decomp.json", "w"), indent=2)
    print("\nwrote results/ad7_variance_decomp.json")


if __name__ == "__main__":
    main()
