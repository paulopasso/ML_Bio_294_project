"""Phase B, decode part: the CAUSAL test of the conditioning account.

hb9 showed post-hoc spectral flooring moves median kappa 5.03 -> 2.00 while
held-out R^2 moves only 0.6598 -> 0.6452, so conditioning is manipulable
nearly independently of accuracy. This script asks whether that manipulation
actually closes the J^T - J^+ gap on the DECODED endpoint (hit_strict), which
is what B-H1 pre-registered.

If flooring collapses the gap, the 85% attribution in FINDINGS §3 earns the
word "causal". If the gap survives flooring, it does not, and the conditioning
story is wrong however well the stratification fitted.

Everything matched across arms: samples, residues, latents, targets, doses,
seeds, scorer. Only the Jacobian's singular values differ.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
import laprot.knob as kb  # noqa: E402
from laprot.encoder import Autoencoder  # noqa: E402
from laprot.constants import AA3, ATOM37_INDEX as _A37  # noqa: E402

RC = [f"R{a}{b}" for a in range(3) for b in range(3)]
FLOORS = [0.0, 0.1, 0.2, 0.5]          # 0.0 = the original map
DOSES = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 6.0])
MAXB = 72
_iN, _iCA, _iC = (_A37[a] for a in ("N", "CA", "C"))


def floor_jac(J, s):
    if s <= 0:
        return J
    U, S, Vt = np.linalg.svd(J)
    return (U * np.maximum(S, s * S[0])) @ Vt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cases", type=int, default=400)
    ap.add_argument("--lengths", nargs="+", type=int, default=[64, 100])
    ap.add_argument("--ckpt", default="checkpoints/AE1_ucond_512.ckpt")
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--out", default="results/hb/hb10_floor.parquet")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    t = pd.read_parquet("results/canon_frames.parquet")
    sp = pd.read_parquet("results/hb/hb_split.parquet")
    t["split"] = t.pid.map(sp.split)
    tr = t[t.split == "train"]
    fm = kb.FrameMap(tr[kb.RAW].to_numpy(float), tr[RC].to_numpy(float),
                     tr[kb.CAN].to_numpy(float), alpha=1.0)
    dirs_can = kb.fit_chi1_directions(tr, kb.CAN)
    iso = {}
    for key in dirs_can:
        c = tr[(tr.aa3 == key[0]) & (tr.rotamer == key[1])][kb.RAW].to_numpy(float)
        iso[key] = float(np.sqrt(np.trace(np.cov(c.T)) / 8)) if len(c) > 3 else np.nan
    print(f"{len(dirs_can)} directions; floors {FLOORS}")

    ae = Autoencoder(a.ckpt)
    bank = np.load("results/knob_samples.npz", allow_pickle=True)
    tags = [k[2:] for k in bank.files if k.startswith("z_")]
    tags = [g for g in tags if int(g.split("_")[0][1:]) in a.lengths]
    rng.shuffle(tags)

    from laprot.features import chi_angles, rotamer_state
    from openfold.np import residue_constants as _rc
    rows, ncase, nfail = [], 0, 0
    t0 = time.time()
    for tag in tags:
        if ncase >= a.n_cases:
            break
        z_raw = bank[f"z_{tag}"].astype(float)
        ca = bank[f"ca_{tag}"].astype(float)
        X = bank[f"coords_{tag}"].astype(float)
        aa = bank[f"aatype_{tag}"].astype(int)
        resnames = np.array([AA3[c] if c < len(AA3) else "UNK" for c in aa],
                            dtype=object)
        mask = _rc.restype_atom37_mask[np.clip(aa, 0, 20)].astype(bool)
        rot0 = rotamer_state(chi_angles(X, mask, resnames)[:, 0])
        ca_nm = ca - ca.mean(0)          # already nm

        for i in rng.permutation(len(z_raw)):
            if ncase >= a.n_cases:
                break
            if not mask[i, [_iN, _iCA, _iC]].all():
                continue
            keys = [k for k in dirs_can
                    if k[0] == resnames[i] and k[1] == rot0[i]]
            if not keys:
                continue
            key = keys[rng.integers(len(keys))]
            if not np.isfinite(iso[key]):
                continue
            try:
                r_flat = kb.residue_frame_flat(X, i)
            except Exception:
                nfail += 1
                continue
            J0 = fm.jac(r_flat)
            d_can = dirs_can[key][0]

            plan = []
            for s in FLOORS:
                J = floor_jac(J0, s)
                sv = np.linalg.svd(J, compute_uv=False)
                kap = float(sv[0] / sv[-1])
                Jtd = J.T @ d_can
                vT = Jtd / np.linalg.norm(Jtd)
                vP = np.linalg.pinv(J) @ d_can
                nP = np.linalg.norm(vP)
                if nP == 0:
                    continue
                plan.append((s, kap, "JT", vT))
                plan.append((s, kap, "Jp", vP / nP))

            Zb, meta = [], []
            for s, kap, op, v in plan:
                for dose in DOSES:
                    zz = z_raw.copy()
                    zz[i] += dose * iso[key] * v
                    Zb.append(zz)
                    meta.append((s, kap, op, float(dose)))
            try:
                outs = [ae.decode(np.asarray(Zb[k:k + MAXB]), ca_nm)
                        for k in range(0, len(Zb), MAXB)]
                dec = {k: np.concatenate([o[k] for o in outs])
                       for k in ("coords_ang", "atom_mask", "aatype")}
            except Exception as e:
                nfail += 1
                print(f"  decode failed ({type(e).__name__}) {tag} res {i}")
                continue

            for m, (s, kap, op, dose) in enumerate(meta):
                sc = kb.score_chi1(dec["coords_ang"][m], dec["atom_mask"][m],
                                   dec["aatype"][m], resnames, int(i), key[2])
                rows.append(dict(tag=tag, resi=int(i), aa3=resnames[i],
                                 floor=s, kappa_floored=kap, op=op,
                                 dose=dose, kappa_orig=float(
                                     np.linalg.cond(J0)), **sc))
            ncase += 1
            if ncase % 50 == 0:
                print(f"  {ncase} cases, {len(rows)} decodes, "
                      f"{time.time() - t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out)
    print(f"\n{ncase} cases, {len(df)} decodes, {nfail} failures, "
          f"{time.time() - t0:.0f}s -> {a.out}")
    json.dump(dict(n_cases=ncase, n_decodes=len(df), n_failures=nfail,
                   floors=FLOORS), open("results/hb/hb10_meta.json", "w"),
              indent=2)


if __name__ == "__main__":
    main()
