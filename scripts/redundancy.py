#!/usr/bin/env python
"""Is the pose information in `z` redundant with the Ca trace the decoder gets?

Section 1b measures that ~59% of the code's bits describe the global frame
rather than the residue's content. Calling that WASTED needs one more step,
because the decoder is handed `(z, Ca)` and `d(Ca)/dz` is exactly zero -- the
Ca trace passes through untouched and already pins the frame approximately.
If the pose in `z` is recoverable from that Ca trace, the code is re-encoding
something the decoder already has.

The test is a decomposition. Write z for residue i in orientation m as

    z[i,m] = zbar[i]  +  delta[i,m]
             content     pose deviation

and ask how well `delta` is predicted by a bilinear model in (frame, content):
pose should be a frame acting on the residue's content, so the design is
vec(F) outer [1, zbar]. Two frames are tried:

  * TRUE backbone frame from N, CA, C -- an upper bound on "pose is just the
    frame", since this is the frame that actually orients the residue. N and C
    reach the decoder only THROUGH z, so this is not available to it for free.
  * CA-TRACE frame from CA(i-1), CA(i), CA(i+1) -- what the decoder already
    holds independently of z.

R2(ca) / R2(true) is then the fraction of the frame signal that duplicates the
Ca channel. High means the 59% is genuinely redundant capacity; low means `z`
is carrying frame detail the Ca trace cannot supply, and "wasted" is too
strong a word.

    python scripts/redundancy.py --n 24 --reps 24
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from laprot.canonical import backbone_frame
from laprot.constants import AA_INDEX, ATOM37_INDEX
from laprot.encoder import LATENT_DIM, Autoencoder
from laprot.features import load_atom37


def random_rotation(rng) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def ca_frame(ca: np.ndarray, i: int) -> np.ndarray | None:
    """Right-handed frame at residue i from the CA trace alone (virtual frame).

    e1 along CA(i+1)-CA(i-1); e2 the component of the bisector orthogonal to
    it. This is the frame a decoder holding only the Ca trace can build.
    """
    if i == 0 or i + 1 >= len(ca):
        return None
    e1 = ca[i + 1] - ca[i - 1]
    n1 = np.linalg.norm(e1)
    if n1 < 1e-6:
        return None
    e1 = e1 / n1
    v = 0.5 * (ca[i + 1] + ca[i - 1]) - ca[i]
    v = v - v.dot(e1) * e1
    n2 = np.linalg.norm(v)
    if n2 < 1e-6:
        return None
    e2 = v / n2
    return np.stack([e1, e2, np.cross(e1, e2)])


def frame_poly(F: np.ndarray, degree: int) -> np.ndarray:
    """Monomials in the 9 frame entries, up to `degree` (no constant term).

    Degree matters for a reason that is not a tuning detail. If `z` were an
    equivariant code, z[i,m] = rho(R_m) content[i], and the pose deviation
    would be LINEAR in the entries of rho(R). But rho need not be linear in
    the 3x3 frame: a degree-d polynomial in the frame entries spans angular
    momenta up to l = d, so degree 1 can only reach the l=1 (vector) part --
    and section 1 showed this code has no vector block at all. Reporting R2
    against degree is therefore the honest way to ask the question, and it
    doubles as a measure of how nonlinear the frame dependence is.
    """
    from itertools import combinations_with_replacement
    cols = [F]
    for d in range(2, degree + 1):
        idx = list(combinations_with_replacement(range(F.shape[1]), d))
        cols.append(np.stack([F[:, list(c)].prod(axis=1) for c in idx], axis=1))
    return np.concatenate(cols, axis=1)


def bilinear_design(F: np.ndarray, zbar: np.ndarray, degree: int = 1) -> np.ndarray:
    """frame_poly(F) outer [1, zbar].

    Pose is a frame acting on content, so the model has to be multiplicative:
    a purely additive frame term cannot express "this frame rotates THIS side
    chain to here".
    """
    P = frame_poly(F, degree)
    g = np.concatenate([np.ones((len(zbar), 1)), zbar], axis=1)      # (N, 1+8)
    return (P[:, :, None] * g[:, None, :]).reshape(len(F), -1)


ALPHAS = np.logspace(-2, 6, 17)


def oof_r2(X: np.ndarray, Y: np.ndarray, groups: np.ndarray,
           alpha: float | None = None, n_splits: int = 5) -> tuple[float, np.ndarray]:
    """Out-of-fold R2, grouped by protein. Returns (overall, per-dimension).

    Overall is variance-weighted across the 8 latent dimensions, so a
    dimension with little pose variance cannot dominate the headline.

    The ridge penalty is chosen INSIDE each training fold (RidgeCV, one alpha
    per target). Without that, the higher-degree designs -- 486 and 1971
    features -- simply overfit, and R2 falls with degree for a reason that has
    nothing to do with the question being asked.
    """
    pred = np.zeros_like(Y)
    n_splits = min(n_splits, len(set(groups)))
    for tr, te in GroupKFold(n_splits=n_splits).split(X, Y, groups):
        sc = StandardScaler().fit(X[tr])
        m = RidgeCV(alphas=ALPHAS if alpha is None else [alpha],
                    alpha_per_target=True).fit(sc.transform(X[tr]), Y[tr])
        pred[te] = m.predict(sc.transform(X[te]))
    ss_res = ((Y - pred) ** 2).sum(0)
    ss_tot = ((Y - Y.mean(0)) ** 2).sum(0)
    per_dim = 1.0 - ss_res / ss_tot
    overall = 1.0 - ss_res.sum() / ss_tot.sum()
    return float(overall), per_dim


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--structures", type=Path, default=Path("data/structures"))
    ap.add_argument("--ckpt", type=Path, default=Path("checkpoints/AE1_ucond_512.ckpt"))
    ap.add_argument("--n", type=int, default=24, help="proteins")
    ap.add_argument("--reps", type=int, default=24, help="random orientations each")
    ap.add_argument("--alpha", type=float, default=None,
                    help="fixed ridge penalty; default tunes it inside each fold")
    ap.add_argument("--degrees", type=int, nargs="+", default=[1, 2, 3],
                    help="polynomial degrees in the frame entries to try")
    ap.add_argument("--max-rows", type=int, default=40000,
                    help="subsample rows for the fit (whole proteins kept)")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    iN, iCA, iC = (ATOM37_INDEX[a] for a in ("N", "CA", "C"))
    ae = Autoencoder(str(args.ckpt))
    rng = np.random.default_rng(args.seed)
    paths = sorted(args.structures.glob("*.pdb"))[: args.n]

    Z, FBB, FCA, PID, RESI = [], [], [], [], []
    for i, p in enumerate(paths, 1):
        st = load_atom37(p)
        coords, mask = np.nan_to_num(st["coords"]), st["mask"]
        aa = np.array([AA_INDEX[r] for r in st["resname"]])
        # residues with a full backbone and an interior Ca neighbourhood
        ok = [j for j in range(1, len(aa) - 1)
              if mask[j, iN] and mask[j, iCA] and mask[j, iC]
              and mask[j - 1, iCA] and mask[j + 1, iCA]]
        if not ok:
            continue
        ok = np.array(ok)

        for m in range(args.reps):
            R = np.eye(3) if m == 0 else random_rotation(rng)
            cr = coords @ R.T
            z = ae.encode(cr, mask, aa, st["resseq"])["mean"]
            ca = cr[:, iCA, :]
            fbb = np.stack([backbone_frame(cr[j, iN], cr[j, iCA], cr[j, iC])
                            for j in ok]).reshape(len(ok), 9)
            fca = [ca_frame(ca, int(j)) for j in ok]
            keep = np.array([f is not None for f in fca])
            if not keep.any():
                continue
            FCA.append(np.stack([f for f in fca if f is not None]).reshape(keep.sum(), 9))
            FBB.append(fbb[keep])
            Z.append(z[ok][keep])
            PID.append(np.full(keep.sum(), p.stem))
            RESI.append(ok[keep])
        print(f"  {i}/{len(paths)} {p.stem}")

    Z = np.concatenate(Z); FBB = np.concatenate(FBB); FCA = np.concatenate(FCA)
    PID = np.concatenate(PID); RESI = np.concatenate(RESI)
    print(f"\n{len(Z):,} residue-orientation rows, "
          f"{len(set(PID)):,} proteins")

    # content = per-residue mean over orientations; pose = the deviation
    key = pd.Series([f"{a}:{b}" for a, b in zip(PID, RESI)])
    df = pd.DataFrame(Z, columns=[f"z{k}" for k in range(LATENT_DIM)])
    zbar = df.groupby(key.values).transform("mean").to_numpy()
    delta = Z - zbar
    print(f"pose share of total latent variance (trace): "
          f"{delta.var(0).sum() / Z.var(0).sum():.1%}")

    # subsample whole proteins if asked, so grouped CV stays meaningful
    sel = np.ones(len(Z), dtype=bool)
    if args.max_rows and len(Z) > args.max_rows:
        rs = np.random.default_rng(args.seed)
        order = rs.permutation(sorted(set(PID)))
        take, n = set(), 0
        for pid in order:
            if n >= args.max_rows:
                break
            take.add(pid); n += int((PID == pid).sum())
        sel = np.isin(PID, list(take))
        print(f"fitting on {sel.sum():,} rows from {len(take)} proteins "
              f"(subsampled from {len(Z):,})")

    rows = []
    for deg in args.degrees:
        for name, F in (("true backbone frame (N, CA, C)", FBB),
                        ("Ca-trace frame (CA i-1, i, i+1)", FCA)):
            X = bilinear_design(F[sel], zbar[sel], degree=deg)
            r2, per = oof_r2(X, delta[sel], PID[sel], alpha=args.alpha)
            rows.append(dict(frame=name, degree=deg, n_features=X.shape[1],
                             r2_pose=r2,
                             **{f"r2_z{k}": per[k] for k in range(LATENT_DIM)}))
            print(f"  deg {deg}  {name:34s} {X.shape[1]:5d} feat "
                  f"-> out-of-fold R2 on pose = {r2:.4f}")

    # control: content alone must not explain the pose deviation
    Xc = np.concatenate([np.ones((sel.sum(), 1)), zbar[sel]], axis=1)
    r2c, _ = oof_r2(Xc, delta[sel], PID[sel], alpha=args.alpha)
    rows.append(dict(frame="content only (no frame) [control]", degree=0,
                     n_features=Xc.shape[1], r2_pose=r2c))
    print(f"  control, content only, no frame -> out-of-fold R2 on pose = {r2c:.4f}")

    out = pd.DataFrame(rows)
    out.to_csv(args.out / "redundancy.csv", index=False)

    print("\n== verdict ==")
    best = out[out.degree > 0]
    for deg in args.degrees:
        d = best[best.degree == deg]
        bb = float(d[d.frame.str.startswith("true")].r2_pose.iloc[0])
        ca = float(d[d.frame.str.startswith("Ca")].r2_pose.iloc[0])
        frac = f"{ca/bb:.1%}" if bb > 1e-6 else "n/a"
        print(f"degree {deg}: true frame {bb:6.1%} | Ca frame {ca:6.1%} "
              f"| Ca/true = {frac}")
    print(f"\nwrote {args.out/'redundancy.csv'}")


if __name__ == "__main__":
    main()
