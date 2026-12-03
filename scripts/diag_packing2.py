"""DIAGNOSTIC 3b: the packing gap, with density and composition controlled.

diag_packing.py found generated proteins near-clash at 0.0388 against 0.0230
for crystals, with the AE round trip at 0.0234 -- so the gap is generation
error, not reconstruction error. But generated proteins carry 489 neighbour
pairs to the crystals' 446 at a SHORTER mean length, i.e. they are denser, and
denser packing mechanically produces more near contacts. That confound has to
die before the gap means anything.

Fix: emit PAIR-level rows and condition on the pair's CB-CB distance and on
the two residues' size class. Within a CB-CB bin the geometric opportunity for
a clash is held fixed, so a residual difference is about coordination rather
than density. Stratifying by size class does the same for composition.

Statistical unit is the PROTEIN (rates are computed per protein, then
bootstrapped over proteins), because residue pairs within a protein are not
independent.

    .venv/bin/python scripts/diag_packing2.py --proteins 120
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from laprot import knob  # noqa: E402
from laprot.constants import AA3, AA_INDEX, ATOM37_INDEX  # noqa: E402
from laprot.encoder import Autoencoder  # noqa: E402
from laprot.features import load_atom37  # noqa: E402

RES = Path("results")
iN, iCA, iC, iCB, iO = (ATOM37_INDEX[a] for a in ("N", "CA", "C", "CB", "O"))
BACKBONE = {iN, iCA, iC, iO}
# size class by heavy side-chain atom count, so composition can be stratified
BIG = {"ARG", "LYS", "PHE", "TYR", "TRP", "MET", "GLU", "GLN", "HIS", "LEU", "ILE"}


def pairs(X, am, aa, seq_sep: int = 3, cb_cut: float = 8.0) -> pd.DataFrame:
    L = len(aa)
    notbb = ~np.isin(np.arange(am.shape[1]), list(BACKBONE))
    sc = [np.flatnonzero(am[i] & notbb) for i in range(L)]
    names = np.array([AA3[int(a)] if int(a) < len(AA3) else "GLY" for a in aa],
                     dtype=object)
    cb = np.where(am[:, iCB][:, None], X[:, iCB], X[:, iCA])
    d_cb = np.linalg.norm(cb[:, None] - cb[None], axis=-1)
    ii, jj = np.triu_indices(L, k=seq_sep)
    keep = d_cb[ii, jj] < cb_cut
    ii, jj = ii[keep], jj[keep]
    rows = []
    for i, j in zip(ii, jj):
        if not len(sc[i]) or not len(sc[j]):
            continue
        d = np.linalg.norm(X[i, sc[i]][:, None] - X[j, sc[j]][None], axis=-1)
        nbig = (names[i] in BIG) + (names[j] in BIG)
        rows.append((float(d_cb[i, j]), float(d.min()), int(nbig)))
    return pd.DataFrame(rows, columns=["cb", "dmin", "nbig"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proteins", type=int, default=120)
    ap.add_argument("--crystal", type=Path, default=Path("data/crystal"))
    ap.add_argument("--near", type=float, default=3.0)
    args = ap.parse_args()

    ae = Autoencoder("checkpoints/AE1_ucond_512.ckpt")
    out = []

    def add(pop, pid, L, df):
        if df.empty:
            return
        df = df.copy()
        df["pop"], df["pid"], df["L"] = pop, pid, L
        out.append(df)

    paths = sorted(args.crystal.glob("*.pdb"))[:args.proteins]
    print(f"{len(paths)} crystal structures")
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
        add("experimental", p.stem, L, pairs(X, M, aa))
        z = ae.encode(X, M, aa, st["resseq"])["mean"]
        ca_nm = (X[:, iCA] - X[:, iCA].mean(0)) / 10.0
        dec = ae.decode(z, ca_nm)
        add("ae_recon", p.stem, L,
            pairs(dec["coords_ang"], dec["atom_mask"], dec["aatype"]))
        if n % 20 == 0:
            print(f"  {n}/{len(paths)}", flush=True)

    from openfold.np import residue_constants as rc
    for s in knob.load_bank(RES / "knob_samples.npz"):
        am = rc.restype_atom37_mask[np.clip(s["aa"], 0, 20)].astype(bool)
        add("generated", s["tag"], s["L"], pairs(s["X"], am, s["aa"]))

    df = pd.concat(out, ignore_index=True)
    df["near"] = df.dmin < args.near
    df["cb_bin"] = pd.cut(df.cb, [0, 5, 6, 7, 8],
                          labels=["<5", "5-6", "6-7", "7-8"])
    df.to_parquet(RES / "diag_packing_pairs.parquet", index=False)
    print(f"\nwrote results/diag_packing_pairs.parquet: {len(df):,} pairs, "
          f"{df.pid.nunique()} proteins\n")

    print("=== UNCONTROLLED (what diag_packing.py reported) ===")
    print(df.groupby("pop").near.mean().to_string(
        float_format=lambda v: f"{v:.4f}"))

    print("\n=== CONTROLLED: near-clash rate within each CB-CB distance bin ===")
    t = df.pivot_table(index="cb_bin", columns="pop", values="near",
                       aggfunc="mean", observed=True)
    cnt = df.pivot_table(index="cb_bin", columns="pop", values="near",
                         aggfunc="size", observed=True)
    print(t.to_string(float_format=lambda v: f"{v:.4f}"))
    print("\n  pair counts per bin:")
    print(cnt.to_string())

    print("\n=== CONTROLLED: also stratified by how many of the pair are big ===")
    t2 = df.pivot_table(index=["cb_bin", "nbig"], columns="pop",
                        values="near", aggfunc="mean", observed=True)
    print(t2.to_string(float_format=lambda v: f"{v:.4f}"))

    # protein-level bootstrap of the stratum-weighted difference, using the
    # EXPERIMENTAL stratum weights so composition/density cannot drive it
    w = (df[df["pop"] == "experimental"].groupby(["cb_bin", "nbig"], observed=True)
         .size())
    w = w / w.sum()
    print("\n=== stratum-weighted difference vs experimental "
          "(experimental weights, protein bootstrap) ===")
    rng = np.random.default_rng(0)
    per = (df.groupby(["pop", "pid", "cb_bin", "nbig"], observed=True)
           .near.mean().rename("rate").reset_index())
    for pop in ("ae_recon", "generated"):
        est = []
        for pop_name in (pop, "experimental"):
            sub = per[per["pop"] == pop_name]
            pids = sub.pid.unique()
            vals = []
            for _ in range(2000):
                take = rng.choice(pids, len(pids), replace=True)
                r = (sub[sub.pid.isin(take)]
                     .groupby(["cb_bin", "nbig"], observed=True).rate.mean())
                vals.append(float((r * w).sum() / w[r.index].sum()))
            est.append(np.array(vals))
        d = est[0] - est[1]
        print(f"  {pop:12s} - experimental = {d.mean():+.4f}  "
              f"[{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}]")


if __name__ == "__main__":
    main()
