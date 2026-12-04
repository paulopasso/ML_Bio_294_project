"""Phase C: does the physical improvement survive the frozen autoencoder?

The Phase C gate (PREREG Amendment 1 A1.1) is PASSED: the `T` arm reaches a
surf_ratio gain of +0.1945 [+0.0853, +0.3260] with clash unchanged, H-bonds
unchanged (+0.53%), cn_bad at zero and no backbone movement.

cf8 did not save coordinates, so the S* structures are regenerated here with
the identical search, seeds and constraints, and then put through the cycle.

Arms, as preregistered in C1:
    S0            = D(X, z0)                 the generated structure
    cyc(S0)       = D(X, E(S0))              ordinary cycle -- THE control
    S*_T          the natural-target improvement      (surf_ratio ~ natural)
    cyc(S*_T)     = D(X, E(S*_T))
    S*_C0         the strict-validity maximiser       (surf_ratio ~1.7x nat)
    cyc(S*_C0)    = D(X, E(S*_C0))
    S_rp          ordinary repacking                  (repacking control)
    cyc(S_rp)     = D(X, E(S_rp))
    natural + cyc(natural)                            reference reconstruction

Retention is the PAIRED CYCLE-CONTROLLED quantity
    R_F = [F(cyc(S*)) - F(cyc(S0))] / [F(S*) - F(S0)]
and per the prereg it is reported ONLY when the denominator is >= +0.02 with a
CI excluding zero. Absolute changes are the primary evidence.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

import cf_hbond as H                                            # noqa: E402
from cf_clash import clash_near                                 # noqa: E402
from cf_fastsasa import FastRSA                                 # noqa: E402
from cf5_phaseB import metrics                                   # noqa: E402
from cf8_phaseB2 import HYD, repack_full, search                 # noqa: E402
from laprot.constants import (AA3, AA_INDEX,                    # noqa: E402
                              ATOM37_INDEX as A37)
from laprot.encoder import Autoencoder, _add_paths              # noqa: E402
from laprot.features import load_atom37                         # noqa: E402

_add_paths()
from openfold.np import residue_constants as rc                 # noqa: E402

iCA = A37["CA"]
AE = "checkpoints/AE1_ucond_512.ckpt"
OUT = {}


def cycle(ae, X, aa, ca):
    am = rc.restype_atom37_mask[np.clip(aa, 0, 19)].astype(bool)
    z = ae.encode(X, am, aa)["mean"]
    d = ae.decode(z, ca)
    return d["coords_ang"], d["aatype"], z


def main():
    ae = Autoencoder(AE)
    d = dict(np.load("results/cf/cf1_structures.npz", allow_pickle=True))
    n = int(d["n"])
    rows, store, t0 = [], {}, time.time()

    for b in range(n):
        X0, aa, ca = d[f"p0_{b}_X"], d[f"p0_{b}_aa"], d[f"ca_{b}"]
        am = rc.restype_atom37_mask[np.clip(aa, 0, 19)].astype(bool)
        names = np.array([AA3[int(c)] if int(c) < len(AA3) else "GLY"
                          for c in aa], dtype=object)
        frsa = FastRSA(X0, am, aa, names)
        hyd = np.isin(names, HYD)
        clash0, _ = clash_near(X0, am)
        hb0 = len(H.hbonds(X0, am, aa))

        # --- regenerate S* with the identical search and seeds -----------
        best = {}
        for tag, targ in (("T", True), ("C0", False)):
            bX, bs = None, -1e9
            for ini in range(2):
                seed = (8000 if targ else 6000) + 97 * b + 7 * ini
                rng = np.random.default_rng(seed)
                Xo, sc_, _, _ = search(X0, am, aa, frsa, hyd, clash0, hb0,
                                       rng, target=targ,
                                       init_random=(ini > 0))
                if sc_ > bs:
                    bX, bs = Xo, sc_
            best[tag] = bX
        Xrp = repack_full(X0, am, aa, np.random.default_rng(900 + b))

        # --- the arms -----------------------------------------------------
        pairs = [("S0", X0, aa), ("S_T", best["T"], aa),
                 ("S_C0", best["C0"], aa), ("S_rp", Xrp, aa)]
        for nm, Xs, aas in pairs:
            rows.append(dict(arm=nm, prot=b,
                             **metrics(Xs, aas, am, X0, f"C_{nm}_{b}")))
            Xc, aac, z = cycle(ae, Xs, aas, ca)
            amc = rc.restype_atom37_mask[np.clip(aac, 0, 19)].astype(bool)
            rows.append(dict(arm=f"cyc_{nm}", prot=b,
                             ident_changed=int((aac != aa).sum()),
                             z_sd=float(z.std()),
                             **metrics(Xc, aac, amc, X0, f"C_cyc{nm}_{b}")))
            store[f"{nm}_{b}_X"] = Xs
            store[f"cyc_{nm}_{b}_X"] = Xc
            store[f"z_{nm}_{b}"] = z
        store[f"z0_{b}"] = d[f"p0_{b}_z"]
        print(f"  protein {b}: {time.time() - t0:.0f}s", flush=True)

    # --- natural reference, complete side chains only ------------------
    used = 0
    for p in sorted(Path("data/crystal").glob("*.pdb")):
        if used >= 8:
            break
        try:
            st = load_atom37(p)
        except Exception:
            continue
        L = len(st["resname"])
        if not 60 <= L <= 200:
            continue
        aa = np.array([AA_INDEX.get(r, 20) for r in st["resname"]])
        if (aa >= 20).any():
            continue
        Xn, Mn = np.nan_to_num(st["coords"]), st["mask"]
        ideal = rc.restype_atom37_mask[np.clip(aa, 0, 19)].astype(bool)
        if int((ideal & ~Mn).sum()) > 0:
            continue
        Xc0 = Xn - Xn[:, iCA].mean(0)
        can = (Xn[:, iCA] - Xn[:, iCA].mean(0)) / 10.0
        Xc, aac, z = cycle(ae, Xn, aa, can)
        rows.append(dict(arm="nat", prot=2000 + used,
                         **metrics(Xc0, aa, ideal, Xc0, f"C_nat_{used}")))
        amc = rc.restype_atom37_mask[np.clip(aac, 0, 19)].astype(bool)
        rows.append(dict(arm="cyc_nat", prot=2000 + used, z_sd=float(z.std()),
                         ident_changed=int((aac != aa).sum()),
                         **metrics(Xc, aac, amc, Xc0, f"C_cycnat_{used}")))
        store[f"z_nat_{used}"] = z
        used += 1
    print(f"  {used} natural proteins")

    t = pd.DataFrame(rows)
    t.to_parquet("results/cf/cf10_phaseC.parquet")
    np.savez_compressed("results/cf/cf10_structures.npz", n=n,
                        n_nat=used, **store)
    json.dump(dict(n_proteins=n, n_natural=used,
                   seconds=round(time.time() - t0, 1)),
              open("results/cf/cf10_meta.json", "w"), indent=2)
    print(f"\n{len(t)} rows, {time.time() - t0:.0f}s -> "
          f"results/cf/cf10_phaseC.parquet")


if __name__ == "__main__":
    main()
