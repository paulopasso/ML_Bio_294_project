#!/usr/bin/env python
"""AGENT 4: the closed-form projection operator, characterised before it is
put in the sampling loop.

Three questions, none of which needs the flow model, so all three are cheap:

  A  OPERATOR VALIDITY. Applied to finished structures, does the projection
     reduce heavy-atom clashes while keeping CA-CA geometry inside the
     protocol's V1 band? What does it cost?

  B  THE RE-DECODE QUESTION, which decides whether in-loop projection can work
     at all. The projection writes a corrected Ca trace. Because the decoder
     has `abs_coors: False`, every atom is (offset + CA), so translating CA
     translates the residue rigidly and the correction is exact *for a fixed
     latent*. But in the sampling loop the decoder is re-run on the corrected
     Ca at the next step. If the decoder simply re-predicts the same offsets
     and puts the overlap back, in-loop projection is fighting the decoder and
     only the final, post-decode correction survives. This measures that
     directly: project, then re-decode with the corrected Ca, and compare
     against the rigid-translation result.

  C  THE POST-HOC ARM. Projection applied once to the finished sample. This is
     the cheapest thing in the whole study and it is the baseline that in-loop
     projection has to beat to justify touching the trajectory at all.

    .venv/bin/python scripts/a4_projection.py --part A,B,C
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

from a4_guide import (_pad_atoms, decode_grad, project_ca,  # noqa: E402
                      residue_shortfall)
from exp_correction_noise import measure  # noqa: E402
from laprot.constants import ATOM37_INDEX  # noqa: E402
from laprot.encoder import Autoencoder, _add_paths  # noqa: E402

_add_paths()
from openfold.np import residue_constants as rc  # noqa: E402

AE = "checkpoints/AE1_ucond_512.ckpt"
RES = Path("results")
iCA = ATOM37_INDEX["CA"]


iN, iC = ATOM37_INDEX["N"], ATOM37_INDEX["C"]


def geom(C, am, L):
    """Protocol covalent-geometry checks plus clashes.

    The peptide bond C(i)-N(i+1) is the one thing a per-residue RIGID
    translation can break: each residue's internal geometry is untouched, but
    neighbouring residues can be pulled apart. Ideal C-N is 1.329 A. Omega is
    measured too, since a stretched peptide bond usually shows up there.
    """
    cc = C[:, iCA]
    dd = (cc[1:] - cc[:-1]).norm(dim=-1)
    P = C[am]
    ri = torch.arange(L).repeat_interleave(am.sum(1))
    D = torch.cdist(P, P)
    D.fill_diagonal_(9e9)
    adj = (ri[:, None] - ri[None]).abs() <= 1
    cn = (C[1:, iN] - C[:-1, iC]).norm(dim=-1)
    ok = am[:-1, iC] & am[1:, iN]
    # Gate V6, corrected form: the mean is taken over bonds BELOW a 2.0 A
    # chain-break cut. Taken literally the uncut version rejects real crystals
    # where one chain junction drags the mean.
    cn = cn[ok]
    cn = cn[cn < 2.0] if (cn < 2.0).any() else cn
    return dict(ca_mean=float(dd.mean()), ca_sd=float(dd.std()),
                clash=float(((D < 2.2) & ~adj).sum() / 2 / L),
                near=float(((D < 3.0) & ~adj).sum() / 2 / L),
                cn_mean=float(cn.mean()), cn_sd=float(cn.std()),
                cn_bad=float((cn - 1.329).abs().gt(0.1).float().mean()))


def contacts(X, am, aa, tag):
    """H-bonds, salt bridges and buried unsatisfied polars, per residue.

    MEASURED, NOT INFERRED. This agent previously argued from the decoder's
    identity-Jacobian structure that a rigid per-residue translation "cannot
    cause" H-bond loss. That inference was WRONG: the offset+CA construction
    preserves INTRA-residue geometry exactly, but a hydrogen bond is an
    INTER-residue contact between atoms on two residues that translate
    independently. Inter-residue contacts must be measured.
    """
    from audit_structural import analyse
    g = np.load(RES / "sidechain_geometry.npy", allow_pickle=True).item()
    df = analyse(X, am, np.clip(aa, 0, 19), tag, g)
    return dict(n_hbond=float(df.n_hbond.sum() / len(df)),
                n_saltbridge=float(df.n_saltbridge.sum() / len(df)),
                n_unsat_buried=float(df.n_unsat_buried.sum() / len(df)))


def part_d(args):
    """Did making the steric term element-aware stop it breaking H-bonds?

    Agent 5 measured the uncorrected operator at -21.6% H-bonds (FASPR
    -4.7%), because tau = 3.4 A sits above the 2.8-3.2 A hydrogen bond while
    the protocol's clash definition is < 2.2 A. The fix gives N/O-to-N/O pairs
    their own 2.6 A threshold, below the H-bond range.
    """
    print("\n=== D: element-aware steric threshold vs H-bond loss ===")
    d = np.load("results/correction_samples.npz", allow_pickle=True)
    X, AA = d["noise_global_1.0_X"], d["noise_global_1.0_aa"]
    rows = []
    for tag, tp in (("uncorrected tau_polar=3.4", 3.4),
                    ("corrected tau_polar=2.6", 2.6),
                    ("corrected tau_polar=2.2", 2.2)):
        t0 = time.time()
        for b in range(min(args.nb, len(AA))):
            aa = np.clip(AA[b], 0, 19)
            am = torch.tensor(rc.restype_atom37_mask[aa].astype(bool))
            co = torch.tensor(np.asarray(X[b]), dtype=torch.float32)
            _, co2, _ = project_one(X[b], AA[b], "atom", tau_polar=tp)
            L = len(aa)
            pre = dict(**geom(co, am, L), **contacts(np.asarray(X[b]), am.numpy(),
                                                     aa, f"pre{b}"))
            post = dict(**geom(co2, am, L), **contacts(co2.numpy(), am.numpy(),
                                                       aa, f"post{b}"))
            rows.append(dict(variant=tag, sample=b,
                             **{f"pre_{k}": v for k, v in pre.items()},
                             **{f"post_{k}": v for k, v in post.items()}))
        print(f"  {tag}: {(time.time() - t0) / args.nb:.2f} s/protein",
              flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(RES / "a4_proj_hbond.parquet", index=False)
    print(f"\n  n={args.nb} proteins (noise 1.0). FASPR reference: "
          f"H-bonds -4.7%, our uncorrected operator -21.6% (Agent 5).")
    print(f"\n  {'variant':>26s} {'clash':>16s} {'H-bonds':>18s} {'dHB%':>6s} "
          f"{'saltbr':>14s} {'unsat':>14s}")
    for v, g in df.groupby("variant", sort=False):
        dhb = (g.post_n_hbond.mean() / g.pre_n_hbond.mean() - 1) * 100
        print(f"  {v:>26s} "
              f"{g.pre_clash.mean():7.4f}->{g.post_clash.mean():<8.4f} "
              f"{g.pre_n_hbond.mean():8.3f}->{g.post_n_hbond.mean():<9.3f} "
              f"{dhb:+6.1f} "
              f"{g.pre_n_saltbridge.mean():6.3f}->{g.post_n_saltbridge.mean():<7.3f} "
              f"{g.pre_n_unsat_buried.mean():6.3f}->{g.post_n_unsat_buried.mean():<7.3f}")


def project_one(X_b, aa_b, mode, **kw):
    """Returns (corrected Ca in Angstrom, rigidly translated coords)."""
    aa = np.clip(aa_b, 0, 19)
    am = torch.tensor(rc.restype_atom37_mask[aa].astype(bool))
    co = torch.tensor(np.asarray(X_b), dtype=torch.float32)
    ca = co[:, iCA]
    dres, ex = None, {}
    tau_polar = kw.pop("tau_polar", 2.6)
    if mode == "atom":
        pad, msk, pol = _pad_atoms(co[None], am[None])
        dres = residue_shortfall(pad[0], msk[0], pol[0],
                                 tau=kw.get("tau", 3.4), tau_polar=tau_polar)
        ex = dict(off_c=co[:, ATOM37_INDEX["C"]] - ca,
                  off_n=co[:, ATOM37_INDEX["N"]] - ca)
    new = project_ca(ca, dres, **kw, **ex)
    return new, co + (new - ca)[:, None, :], am


def part_a(args):
    print("=== A: operator validity on finished structures ===")
    d = np.load("results/correction_samples.npz", allow_pickle=True)
    rows = []
    for tag in ("baseline", "noise_global_1.0"):
        X, AA = d[f"{tag}_X"], d[f"{tag}_aa"]
        for mode in ("ca", "atom"):
            t0 = time.time()
            for b in range(len(AA)):
                new, co2, am = project_one(X[b], AA[b], mode)
                co = torch.tensor(np.asarray(X[b]), dtype=torch.float32)
                L = len(AA[b])
                rows.append(dict(arm=tag, mode=mode, sample=b,
                                 max_shift=float((new - co[:, iCA]).norm(dim=-1).max()),
                                 **{f"pre_{k}": v for k, v in
                                    geom(co, am, L).items()},
                                 **{f"post_{k}": v for k, v in
                                    geom(co2, am, L).items()}))
            el = time.time() - t0
            print(f"  {tag:>18s} mode={mode:5s} {el / len(AA) * 1e3:6.1f} "
                  f"ms/protein")
    df = pd.DataFrame(rows)
    df.to_parquet(RES / "a4_proj_operator.parquet", index=False)
    print(f"\n  {'arm':>18s} {'mode':>5s} {'ca_mean':>16s} {'ca_sd':>14s} "
          f"{'clash/res':>16s} {'near 3.0A':>16s} {'max shift':>9s}")
    for (a, m), g in df.groupby(["arm", "mode"]):
        print(f"  {a:>18s} {m:>5s} "
              f"{g.pre_ca_mean.mean():7.3f}->{g.post_ca_mean.mean():<8.3f} "
              f"{g.pre_ca_sd.mean():6.3f}->{g.post_ca_sd.mean():<7.3f} "
              f"{g.pre_clash.mean():7.4f}->{g.post_clash.mean():<8.4f} "
              f"{g.pre_near.mean():7.3f}->{g.post_near.mean():<8.3f} "
              f"{g.max_shift.mean():9.2f}")
    print("  (V1 band: ca_mean in [3.75, 3.85], sd <= 0.10;  V2: clash <= 0.10)")
    print(f"\n  PEPTIDE BOND C(i)-N(i+1), ideal 1.329 A -- the geometry a "
          f"rigid per-residue translation can break:")
    print(f"  {'arm':>18s} {'mode':>5s} {'cn_mean':>18s} {'cn_sd':>16s} "
          f"{'frac |dev|>0.1A':>24s}")
    for (a, m), g in df.groupby(["arm", "mode"]):
        print(f"  {a:>18s} {m:>5s} "
              f"{g.pre_cn_mean.mean():8.3f}->{g.post_cn_mean.mean():<9.3f} "
              f"{g.pre_cn_sd.mean():7.3f}->{g.post_cn_sd.mean():<8.3f} "
              f"{g.pre_cn_bad.mean():11.3f}->{g.post_cn_bad.mean():<12.3f}")


def part_b(args):
    """Does re-decoding with the corrected Ca undo the correction?"""
    print("\n=== B: the re-decode question ===")
    ae = Autoencoder(AE)
    d = np.load("results/flow_samples.npz", allow_pickle=True)
    rows = []
    for i in range(args.nb):
        z, ca_nm = d[f"z_{i}"], d[f"ca_{i}"]
        base = ae.decode(z, ca_nm)
        X0, aa0 = base["coords_ang"], base["aatype"]
        L = len(aa0)
        am0 = torch.tensor(rc.restype_atom37_mask[np.clip(aa0, 0, 19)]
                           .astype(bool))
        co0 = torch.tensor(X0, dtype=torch.float32)
        new, co_rigid, _ = project_one(X0, aa0, "atom")
        re = ae.decode(z, (new / 10.0).numpy())
        aa1 = re["aatype"]
        am1 = torch.tensor(rc.restype_atom37_mask[np.clip(aa1, 0, 19)]
                           .astype(bool))
        co_re = torch.tensor(re["coords_ang"], dtype=torch.float32)
        rows.append(dict(
            sample=i, ident_changed=int((aa0 != aa1).sum()), L=L,
            **{f"orig_{k}": v for k, v in geom(co0, am0, L).items()},
            **{f"rigid_{k}": v for k, v in geom(co_rigid, am0, L).items()},
            **{f"redec_{k}": v for k, v in geom(co_re, am1, L).items()}))
    df = pd.DataFrame(rows)
    df.to_parquet(RES / "a4_proj_redecode.parquet", index=False)
    print(f"  n={len(df)} LD1 samples, L={int(df.L.iloc[0])}")
    for k in ("ca_mean", "ca_sd", "clash", "near"):
        print(f"  {k:>9s}: original {df[f'orig_{k}'].mean():8.4f}  "
              f"rigid-translate {df[f'rigid_{k}'].mean():8.4f}  "
              f"re-decoded {df[f'redec_{k}'].mean():8.4f}")
    print(f"  identities changed by the corrected Ca: "
          f"{df.ident_changed.mean():.1f}/{int(df.L.iloc[0])} "
          f"({df.ident_changed.mean() / df.L.iloc[0] * 100:.1f}%)")
    rec = ((df.redec_clash.mean() - df.rigid_clash.mean())
           / max(df.orig_clash.mean() - df.rigid_clash.mean(), 1e-9))
    print(f"\n  RE-DECODE RECOVERY of the clash reduction: {rec * 100:.0f}% "
          f"of the gain is given back by one decoder pass.")
    print("  (0% = the decoder keeps the correction; 100% = it undoes it "
          "entirely and in-loop projection cannot persist.)")


def part_c(args):
    """The post-hoc projection arm, scored with the protocol's metrics."""
    print("\n=== C: post-hoc projection arm ===")
    d = np.load("results/correction_samples.npz", allow_pickle=True)
    rows = []
    for tag in ("baseline", "noise_global_1.0"):
        X, AA = d[f"{tag}_X"], d[f"{tag}_aa"]
        for mode in ("none", "atom"):
            t0 = time.time()
            for b in range(len(AA)):
                if mode == "none":
                    Xo = np.asarray(X[b])
                else:
                    _, co2, _ = project_one(X[b], AA[b], mode)
                    Xo = co2.numpy()
                m = measure(Xo, AA[b])
                if m:
                    rows.append(dict(arm=tag, proj=mode, sample=b, **m))
            print(f"  {tag} proj={mode}: "
                  f"{(time.time() - t0) / len(AA) * 1e3:.0f} ms/protein "
                  f"(includes SASA scoring)")
    df = pd.DataFrame(rows)
    df.to_parquet(RES / "a4_proj_posthoc.parquet", index=False)
    print(f"\n  {'arm':>18s} {'proj':>5s} {'clash':>7s} {'ca_sd':>7s} "
          f"{'rsa':>6s} {'surf_ratio':>11s} {'largest':>8s} {'P>=6':>6s}")
    for (a, m), g in df.groupby(["arm", "proj"]):
        print(f"  {a:>18s} {m:>5s} {g.clash.mean():7.4f} {g.ca_sd.mean():7.4f} "
              f"{g.mean_rsa.mean():6.3f} {g.surf_ratio.mean():11.3f} "
              f"{g.largest_patch.mean():8.2f} "
              f"{(g.largest_patch >= 6).mean():6.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="A,B,C")
    ap.add_argument("--nb", type=int, default=5)
    args = ap.parse_args()
    for p in args.part.split(","):
        {"A": part_a, "B": part_b, "C": part_c, "D": part_d}[p.strip()](args)


if __name__ == "__main__":
    main()
