"""Stage 2b: damped least squares, the arm the robotics literature predicts.

Amendment 2, P8/P9. v_lambda ~ (G + lambda^2 I)^-1 J^T d_can, which damps each
singular direction instead of either inverting it (alpha=1) or ignoring the
metric entirely (alpha=0). lambda is scale-free: expressed as a multiple of
median(sv(J)).

Internally matched: the alpha=0 and alpha=1 reference arms are re-run on the
exact same cases, in the same batch, with the same dose grid and scorer, so the
DLS comparison never relies on numbers from a different run.

lambda is selected on a VALIDATION half of samples and evaluated on the
held-out half; the split is by sample `tag`, assigned here and stored, so no
sample contributes to both.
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
from laprot.constants import AA3  # noqa: E402

RC = [f"R{a}{b}" for a in range(3) for b in range(3)]
LAMS = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
DOSES = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 6.0])
MAXB = 72
from laprot.constants import ATOM37_INDEX as _A37
_iN, _iCA, _iC = (_A37[a] for a in ('N', 'CA', 'C'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cases", type=int, default=800)
    ap.add_argument("--lengths", nargs="+", type=int, default=[64, 100])
    ap.add_argument("--ckpt", default="checkpoints/AE1_ucond_512.ckpt")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default="results/hb/hb6_dls.parquet")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    rng_null = np.random.default_rng(a.seed + 999)

    t = pd.read_parquet("results/canon_frames.parquet")
    sp = pd.read_parquet("results/hb/hb_split.parquet")
    t["split"] = t.pid.map(sp.split)
    tr = t[t.split == "train"]
    fm = kb.FrameMap(tr[kb.RAW].to_numpy(float), tr[RC].to_numpy(float),
                     tr[kb.CAN].to_numpy(float), alpha=1.0)
    dirs_can = kb.fit_chi1_directions(tr, kb.CAN)
    print(f"{len(dirs_can)} directions; frame map on {tr.pid.nunique()} "
          f"train proteins")

    iso = {}
    for key in dirs_can:
        c = tr[(tr.aa3 == key[0]) & (tr.rotamer == key[1])][kb.RAW].to_numpy(float)
        iso[key] = float(np.sqrt(np.trace(np.cov(c.T)) / 8)) if len(c) > 3 else np.nan

    ae = Autoencoder(a.ckpt)
    bank = np.load("results/knob_samples.npz", allow_pickle=True)
    tags_all = [k[2:] for k in bank.files if k.startswith("z_")]
    tags_all = [g for g in tags_all if int(g.split("_")[0][1:]) in a.lengths]
    rng.shuffle(tags_all)
    # lambda-selection split, by SAMPLE, fixed here
    half = {g: ("valid" if i % 2 == 0 else "test")
            for i, g in enumerate(sorted(tags_all))}
    json.dump(half, open("results/hb/hb6_half.json", "w"), indent=2)

    rows, ncase, nfail = [], 0, 0
    t0 = time.time()
    from laprot.features import chi_angles, rotamer_state
    for tag in tags_all:
        if ncase >= a.n_cases:
            break
        z_raw = bank[f"z_{tag}"].astype(float)
        ca = bank[f"ca_{tag}"].astype(float)
        X = bank[f"coords_{tag}"].astype(float)
        aa = bank[f"aatype_{tag}"].astype(int)
        resnames = np.array([AA3[c] if c < len(AA3) else "UNK" for c in aa],
                            dtype=object)
        from openfold.np import residue_constants as _rc
        mask = _rc.restype_atom37_mask[np.clip(aa, 0, 20)].astype(bool)
        chi0 = chi_angles(X, mask, resnames)[:, 0]
        rot0 = rotamer_state(chi0)
        ca_nm = ca - ca.mean(0)   # bank ca is ALREADY nm (3.8 A = 0.38)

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
            J = fm.jac(r_flat)
            G = J.T @ J
            sv = np.linalg.svd(J, compute_uv=False)
            kappa, smed = float(sv[0] / sv[-1]), float(np.median(sv))
            d_can = dirs_can[key][0]
            Jtd = J.T @ d_can

            plan = []
            # reference endpoints, re-run here so the comparison is internal
            v = Jtd / np.linalg.norm(Jtd)
            plan.append(("a0", v))
            vp = np.linalg.pinv(J) @ d_can
            plan.append(("a1", vp / np.linalg.norm(vp)))
            for lam in LAMS:
                l2 = (lam * smed) ** 2
                vd = np.linalg.solve(G + l2 * np.eye(8), Jtd)
                n = np.linalg.norm(vd)
                if n == 0:
                    continue
                plan.append((f"dls{lam:g}", vd / n))
            # one reversed control on the best-damped middle of the grid
            vmid = np.linalg.solve(G + (0.1 * smed) ** 2 * np.eye(8), Jtd)
            plan.append(("dls0.1_rev", -vmid / np.linalg.norm(vmid)))
            plan.append(("random", kb.rand_unit(rng_null)))

            Zb, meta = [], []
            for arm, v in plan:
                for dose in DOSES:
                    zz = z_raw.copy()
                    zz[i] += dose * iso[key] * v
                    Zb.append(zz)
                    meta.append((arm, float(dose)))
            Zb = np.asarray(Zb)
            try:
                outs = [ae.decode(Zb[s:s + MAXB], ca_nm)
                        for s in range(0, len(Zb), MAXB)]
                dec = {k: np.concatenate([o[k] for o in outs])
                       for k in ("coords_ang", "atom_mask", "aatype")}
            except Exception as e:
                nfail += 1
                print(f"  decode failed ({type(e).__name__}) {tag} res {i}")
                continue

            for m, (arm, dose) in enumerate(meta):
                sc = kb.score_chi1(dec["coords_ang"][m], dec["atom_mask"][m],
                                   dec["aatype"][m], resnames, int(i), key[2])
                rows.append(dict(
                    tag=tag, half=half[tag], resi=int(i), aa3=resnames[i],
                    transition=f"{key[1]}->{key[2]}", target=key[2],
                    arm=arm, dose=dose, kappa=kappa, **sc,
                    clashes=kb.adjacent_clashes(dec["coords_ang"][m],
                                                dec["atom_mask"][m], int(i))))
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
                   lambdas=LAMS, doses=DOSES.tolist()),
              open("results/hb/hb6_meta.json", "w"), indent=2)


if __name__ == "__main__":
    main()
