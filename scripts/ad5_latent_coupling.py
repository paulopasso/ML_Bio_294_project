"""Where does the dependency deficit live in latent space?

Phase A established (ad4, matched-size inference):
  * the autoencoder reproduces natural pairwise rotamer dependence
    (-0.3748 [-0.4646, -0.2767] below its own no-dependence null),
  * generated structures have effectively NO pairwise dependence
    (+0.0156 [-0.0744, +0.1007] vs their own null),
  * ordinary repacking closes only ~29% of the gap on a clash-free statistic.

ad1 established that the generated latents match the flow's training target in
PER-DIMENSION spread (3/8 dims deviate, all by <= 5.6%). So the marginal latent
scale is right while the decoded dependence is absent. That points at the
CROSS-RESIDUE structure of the latent field rather than its marginals.

This measures that directly, with no decoding, on context-conditioned residuals

    r_i = z_i - mu(aa_i)

for CONTACTING residue pairs, against two negative controls:
  * partner-shuffled pairs (destroys real coupling, keeps everything else),
  * NON-contacting pairs at matched sequence separation.

CONVENTION, per ad1: encoded natural latents are taken as `z_latent`, the
LayerNormed posterior sample the flow was actually trained on -- NOT `mean`.
Both are reported so the size of the convention effect stays visible.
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

from laprot.constants import AA_INDEX, ATOM37_INDEX                # noqa: E402
from laprot.encoder import Autoencoder, _add_paths                 # noqa: E402
from laprot.features import load_atom37                            # noqa: E402

_add_paths()
from openfold.np import residue_constants as rc                    # noqa: E402

iCA, iCB = ATOM37_INDEX["CA"], ATOM37_INDEX["CB"]
CB_CUT, SEQ_SEP = 8.0, 3
OUT = {}


def pairs_of(X, am, contacting=True):
    """Contacting (or matched non-contacting) residue pairs by C-beta."""
    ok = np.flatnonzero(am[:, iCB])
    if len(ok) < 2:
        return np.zeros((0, 2), int)
    cb = X[ok, iCB]
    D = np.linalg.norm(cb[:, None] - cb[None], axis=-1)
    sep = np.abs(ok[:, None] - ok[None])
    if contacting:
        m = (D < CB_CUT) & (sep >= SEQ_SEP)
    else:
        # matched NON-contacting control: same sequence-separation regime,
        # but spatially distant, so any coupling cannot be a contact effect
        m = (D > 12.0) & (sep >= SEQ_SEP) & (sep <= 40)
    iu = np.triu(m, 1)
    a, b = np.nonzero(iu)
    return np.stack([ok[a], ok[b]], 1)


def coupling(Z, aa, prs, mu, rng, shuffle=False):
    """Mean |correlation| between partner latent residuals, over 8 dims."""
    if len(prs) < 20:
        return np.nan
    R = Z - np.array([mu.get(int(a), np.zeros(Z.shape[1])) for a in aa])
    i, j = prs[:, 0], prs[:, 1]
    A, B = R[i], R[j]
    if shuffle:
        B = B[rng.permutation(len(B))]
    out = []
    for d in range(Z.shape[1]):
        a, b = A[:, d], B[:, d]
        sa, sb = a.std(), b.std()
        if sa < 1e-9 or sb < 1e-9:
            continue
        out.append(abs(float(((a - a.mean()) * (b - b.mean())).mean()
                             / (sa * sb))))
    return float(np.mean(out)) if out else np.nan


def ctx_means(items):
    """mu(aa) pooled over a population."""
    acc = {}
    for Z, aa in items:
        for k in range(len(aa)):
            acc.setdefault(int(aa[k]), []).append(Z[k])
    return {k: np.mean(v, 0) for k, v in acc.items() if len(v) >= 20}


def main():
    ae = Autoencoder("checkpoints/AE1_ucond_512.ckpt")
    rng = np.random.default_rng(3)

    # ---- generated: latents straight from the bank --------------------
    bank = np.load("results/knob_samples.npz", allow_pickle=True)
    tags = sorted({k.split("_", 1)[1] for k in bank.files if k.startswith("z_")})
    gen = []
    for t in tags:
        Z, aa = bank[f"z_{t}"], bank[f"aatype_{t}"]
        X = bank[f"coords_{t}"]
        am = rc.restype_atom37_mask[np.clip(aa, 0, 20)].astype(bool)
        gen.append((Z, aa, X, am))
    print(f"generated: {len(gen)} samples, latent sd {np.concatenate([g[0] for g in gen]).std():.4f}")

    # ---- natural: BOTH conventions ------------------------------------
    nat_s, nat_m = [], []
    paths = sorted(Path("data/crystal").glob("*.pdb"))[:105]
    for n, p in enumerate(paths, 1):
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
        e = ae.encode(X, M, aa, st["resseq"])
        nat_s.append((e["z_latent"], aa, X, M))
        nat_m.append((e["mean"], aa, X, M))
        if n % 25 == 0:
            print(f"  {n}/{len(paths)}", flush=True)
    print(f"natural: {len(nat_s)} crystals, z_latent sd "
          f"{np.concatenate([g[0] for g in nat_s]).std():.4f}, mean sd "
          f"{np.concatenate([g[0] for g in nat_m]).std():.4f}")

    pops = {"generated": gen,
            "natural (z_latent, FLOW TARGET)": nat_s,
            "natural (mean, wrong convention)": nat_m}

    print("\n(1) cross-residue latent residual coupling, CONTACTING pairs")
    print("    mean |correlation| between partner residuals over 8 dims")
    print("    with two negative controls on the same structures\n")
    for nm, items in pops.items():
        mu = ctx_means([(Z, aa) for Z, aa, _, _ in items])
        real, shuf, noncon = [], [], []
        for Z, aa, X, am in items:
            pc = pairs_of(X, am, True)
            pn = pairs_of(X, am, False)
            real.append(coupling(Z, aa, pc, mu, rng))
            shuf.append(coupling(Z, aa, pc, mu, rng, shuffle=True))
            noncon.append(coupling(Z, aa, pn, mu, rng))
        real, shuf, noncon = (np.array(x) for x in (real, shuf, noncon))
        def ci(v):
            v = v[np.isfinite(v)]
            bs = [np.mean(v[rng.integers(0, len(v), len(v))])
                  for _ in range(2000)]
            return v.mean(), *np.percentile(bs, [2.5, 97.5])
        r, rl, rh = ci(real)
        s, sl, sh = ci(shuf)
        nc, nl, nh = ci(noncon)
        exc = (r - s) > 0 and rl > sh
        print(f"    {nm}")
        print(f"      contacting      {r:.4f} [{rl:.4f}, {rh:.4f}]")
        print(f"      partner-shuffled{s:.4f} [{sl:.4f}, {sh:.4f}]  (control)")
        print(f"      non-contacting  {nc:.4f} [{nl:.4f}, {nh:.4f}]  (control)")
        print(f"      excess over shuffle: {r - s:+.4f}"
              f"{'   REAL COUPLING' if exc else '   not distinguishable'}")
        OUT[nm] = dict(contacting=round(float(r), 4),
                       contacting_ci=[round(float(rl), 4), round(float(rh), 4)],
                       shuffled=round(float(s), 4),
                       noncontacting=round(float(nc), 4),
                       excess=round(float(r - s), 4),
                       real_coupling=bool(exc))

    print("\n(2) THE COMPARISON")
    g = OUT["generated"]
    n = OUT["natural (z_latent, FLOW TARGET)"]
    m = OUT["natural (mean, wrong convention)"]
    print(f"    excess coupling over shuffle:")
    print(f"      natural (flow target) {n['excess']:+.4f}")
    print(f"      generated             {g['excess']:+.4f}")
    if n["excess"] > 1e-4:
        frac = g["excess"] / n["excess"]
        print(f"      generated retains {frac:.1%} of natural latent coupling")
        OUT["retained_fraction"] = round(float(frac), 4)
    print(f"\n    convention check: natural excess is {n['excess']:+.4f} under")
    print(f"    z_latent and {m['excess']:+.4f} under mean. Reporting the "
          f"wrong one\n    would change this conclusion by "
          f"{abs(n['excess'] - m['excess']):.4f}.")

    print("\n(3) WHAT THIS MEANS FOR THE CORRECTION")
    if g["real_coupling"] and OUT.get("retained_fraction", 0) > 0.7:
        print("    Generated latents ALREADY carry most of natural's")
        print("    cross-residue coupling. A graph-structured latent")
        print("    correction therefore has little to restore, and the")
        print("    decoded-dependence deficit must arise elsewhere -- most")
        print("    likely in the latent->torsion mapping's operating point")
        print("    rather than in latent coupling. The dependency-aware")
        print("    latent correction loses its motivation.")
    elif not g["real_coupling"]:
        print("    Generated latents show NO detectable cross-residue")
        print("    coupling while natural encoder latents do. That is a")
        print("    concrete, directly correctable mechanism and it motivates")
        print("    a graph-structured latent correction.")
    else:
        print(f"    Generated latents retain "
              f"{OUT.get('retained_fraction', float('nan')):.1%} of natural "
              f"coupling: a partial\n    deficit. Worth correcting, but the "
              f"ceiling is set by how much of\n    the decoded deficit this "
              f"actually explains.")
    json.dump(OUT, open("results/ad5_latent_coupling.json", "w"), indent=2)
    print("\nwrote results/ad5_latent_coupling.json")


if __name__ == "__main__":
    main()
