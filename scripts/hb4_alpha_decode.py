"""Stage 2: does the decoder's chi1 outcome follow GAIN or ALIGNMENT?

The alpha family v_alpha ~ G^-alpha J^T d_can interpolates frameJT (alpha=0,
max canonical displacement per unit raw norm, imperfect alignment) and frameJp
(alpha=1, perfect alignment, less displacement). Stage 1 showed it is exactly a
gain-vs-alignment dial and that the gap is conditioning-driven.

This script decides empirically which end the decoder rewards, under TWO
budgets, which is the discriminating test (pre-reg P3/P4):

  rawnorm    every arm takes an identical raw-latent step. The scale is the
             source cell's ISOTROPIC rms spread, which does not depend on
             alpha, so no arm is handed a longer step.
  canonnorm  every arm is rescaled to produce the same PREDICTED canonical
             displacement ||J dz||. alpha=1 needs a longer raw step to get
             there; that cost is the point.

Everything else is matched across arms by construction: same sample, same
residue, same initial latent, same target, same dose grid, same decoder, same
scorer, same seed. Frame map and concept directions are fitted on TRAIN
proteins only; evaluation is on LD1-generated samples, so no evaluated residue
was ever fitted on.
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
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
DOSES = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 6.0])
MAXB = 72
from laprot.constants import ATOM37_INDEX as _A37
_iN, _iCA, _iC = (_A37[a] for a in ('N', 'CA', 'C'))


def frac_power(G, a):
    w, V = np.linalg.eigh(G)
    return (V * np.maximum(w, 1e-12) ** (-a)) @ V.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cases", type=int, default=800)
    ap.add_argument("--lengths", nargs="+", type=int, default=[64, 100])
    ap.add_argument("--ckpt", default="checkpoints/AE1_ucond_512.ckpt")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default="results/hb/hb4_alpha.parquet")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    t = pd.read_parquet("results/canon_frames.parquet")
    sp = pd.read_parquet("results/hb/hb_split.parquet")
    t["split"] = t.pid.map(sp.split)
    tr = t[t.split == "train"]
    print(f"frame map + directions fitted on {tr.pid.nunique()} TRAIN proteins "
          f"({len(tr)} residues)")
    fm = kb.FrameMap(tr[kb.RAW].to_numpy(float), tr[RC].to_numpy(float),
                     tr[kb.CAN].to_numpy(float), alpha=1.0)
    dirs_can = kb.fit_chi1_directions(tr, kb.CAN)
    sh_dirs = kb.shuffled_directions(tr, kb.CAN, seed=a.seed)
    print(f"{len(dirs_can)} chi1 directions")

    # alpha-independent dose scale: isotropic rms spread of the source cell in
    # RAW space. Using a per-arm projected spread would hand each arm a
    # different step length, which is the confounder this script exists to
    # remove.
    iso = {}
    for key in dirs_can:
        c = tr[(tr.aa3 == key[0]) & (tr.rotamer == key[1])][kb.RAW].to_numpy(float)
        iso[key] = float(np.sqrt(np.trace(np.cov(c.T)) / 8)) if len(c) > 3 else np.nan
    # canonical-space reference scale, likewise alpha-independent
    isoc = {}
    for key in dirs_can:
        c = tr[(tr.aa3 == key[0]) & (tr.rotamer == key[1])][kb.CAN].to_numpy(float)
        isoc[key] = float(np.sqrt(np.trace(np.cov(c.T)) / 8)) if len(c) > 3 else np.nan

    ae = Autoencoder(a.ckpt)
    knob = kb.Knob(ae)
    bank = np.load("results/knob_samples.npz", allow_pickle=True)
    tags_all = [k[2:] for k in bank.files if k.startswith("z_")]
    tags_all = [g for g in tags_all
                if int(g.split("_")[0][1:]) in a.lengths]
    rng.shuffle(tags_all)

    rows, ncase, nfail = [], 0, 0
    t0 = time.time()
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
        from laprot.features import chi_angles, rotamer_state
        chi0 = chi_angles(X, mask, resnames)[:, 0]
        rot0 = rotamer_state(chi0)
        ca_nm = ca - ca.mean(0)   # bank ca is ALREADY nm (3.8 A = 0.38)

        order = rng.permutation(len(z_raw))
        for i in order:
            if ncase >= a.n_cases:
                break
            if not mask[i, [_iN, _iCA, _iC]].all():
                continue
            keys = [k for k in dirs_can
                    if k[0] == resnames[i] and k[1] == rot0[i]]
            if not keys:
                continue
            key = keys[rng.integers(len(keys))]
            if not (np.isfinite(iso[key]) and np.isfinite(isoc[key])):
                continue
            try:
                r_flat = kb.residue_frame_flat(X, i)
            except Exception:
                nfail += 1
                continue
            J = fm.jac(r_flat)
            G = J.T @ J
            sv = np.linalg.svd(J, compute_uv=False)
            kappa = float(sv[0] / sv[-1])
            d_can = dirs_can[key][0]

            # ---- build every edit vector for this case, then ONE decode -----
            plan = []            # (arm, sarm, conv, unit8, scale)
            for al in ALPHAS:
                v = frac_power(G, al) @ (J.T @ d_can)
                n = np.linalg.norm(v)
                if n == 0:
                    continue
                v = v / n
                gain = float(np.linalg.norm(J @ v))
                plan.append((f"a{al:g}", "direction", "rawnorm", v, iso[key]))
                plan.append((f"a{al:g}", "direction", "canonnorm", v,
                             isoc[key] / max(gain, 1e-9)))
                if al in (0.0, 1.0):
                    plan.append((f"a{al:g}", "reversed", "rawnorm", -v,
                                 iso[key]))
                    plan.append((f"a{al:g}", "reversed", "canonnorm", -v,
                                 isoc[key] / max(gain, 1e-9)))
            if key in sh_dirs:
                dsh = sh_dirs[key][0]
                for al in (0.0, 1.0):
                    v = frac_power(G, al) @ (J.T @ dsh)
                    n = np.linalg.norm(v)
                    if n == 0:
                        continue
                    v = v / n
                    plan.append((f"a{al:g}", "shuffled", "rawnorm", v,
                                 iso[key]))
            plan.append(("a0", "random", "rawnorm", kb.rand_unit(rng),
                         iso[key]))

            # one batch: (len(plan) x len(DOSES)) latents
            Zb, meta = [], []
            for arm, sarm, conv, v, sc in plan:
                for dose in DOSES:
                    zz = z_raw.copy()
                    zz[i] += dose * sc * v
                    Zb.append(zz)
                    meta.append((arm, sarm, conv, float(dose),
                                 float(dose * sc)))
            Zb = np.asarray(Zb)
            try:
                outs = []
                for s in range(0, len(Zb), MAXB):
                    outs.append(ae.decode(Zb[s:s + MAXB], ca_nm))
                dec = {k: np.concatenate([o[k] for o in outs])
                       for k in ("coords_ang", "atom_mask", "aatype")}
            except Exception as e:
                nfail += 1
                print(f"  decode failed ({type(e).__name__}) at {tag} res {i}")
                continue

            for m, (arm, sarm, conv, dose, step) in enumerate(meta):
                sc_ = kb.score_chi1(dec["coords_ang"][m], dec["atom_mask"][m],
                                    dec["aatype"][m], resnames, int(i),
                                    key[2])
                rows.append(dict(
                    tag=tag, resi=int(i), aa3=resnames[i],
                    transition=f"{key[1]}->{key[2]}", target=key[2],
                    arm=arm, sarm=sarm, conv=conv, dose=dose,
                    raw_step=step, kappa=kappa, **sc_,
                    clashes=kb.adjacent_clashes(dec["coords_ang"][m],
                                                dec["atom_mask"][m], int(i)),
                    cacb=kb.cacb_length(dec["coords_ang"][m],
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
    with open("results/hb/hb4_meta.json", "w") as f:
        json.dump(dict(n_cases=ncase, n_decodes=len(df), n_failures=nfail,
                       alphas=ALPHAS, doses=DOSES.tolist(),
                       n_directions=len(dirs_can),
                       train_proteins=int(tr.pid.nunique()),
                       seconds=round(time.time() - t0, 1)), f, indent=2)


if __name__ == "__main__":
    main()
