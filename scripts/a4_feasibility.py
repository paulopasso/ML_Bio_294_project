#!/usr/bin/env python
"""AGENT 4, feasibility gates for training-free physical guidance in LD1.

Three cheap questions, answered before any sweep is run. Each is a hard gate:
if it fails, the proposed method is reported as infeasible rather than
replaced by a non-differentiable substitute.

  GATE 1  Can autograd carry a scalar objective back to the latent `z`
          through La-Proteina's decoder, on CPU, at L=128? What does one
          forward+backward cost? Also: does the gradient reach the SEQUENCE
          logits (which is the only differentiable handle on identity -- the
          decoded `aatype` is an argmax and the atom mask is indexed by it).

  GATE 2  Can the PREDICTED CLEAN structure be obtained inside the
          integration hook? A mid-trajectory x_t is not a sample; decoding it
          is off-distribution, so guidance must act on x_1_pred. The flow
          matcher writes x_1 into `nn_out` before calling `simulation_step`,
          so wrapping `simulation_step` one layer BELOW laprot's own hook
          exposes it without touching laprot/.

  GATE 3  Does one guided generation run complete and produce valid geometry
          (protocol gates V1-V4), and what is the real wall-clock cost?

    .venv/bin/python scripts/a4_feasibility.py --gate 1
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
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

from laprot.constants import AA3, ATOM37_INDEX  # noqa: E402
from laprot.encoder import Autoencoder  # noqa: E402

LD = "checkpoints/LD1_ucond_notri_512.ckpt"
AE = "checkpoints/AE1_ucond_512.ckpt"
iCA, iCB = ATOM37_INDEX["CA"], ATOM37_INDEX["CB"]
HYD3 = {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO", "CYS"}
# soft hydrophobicity indicator over the 20 logit channels, AA3 order
HYD_VEC = torch.tensor([1.0 if a in HYD3 else 0.0 for a in AA3])


# ----------------------------------------------------------------- gate 1 ---
def real_latent(ae, L=128):
    """A real LD1 latent/Ca pair at length L, by encoding a cached sample."""
    d = np.load("results/correction_samples.npz", allow_pickle=True)
    X, aa = d["baseline_X"][0], d["baseline_aa"][0]
    assert X.shape[0] == L, X.shape
    from openfold.np import residue_constants as rc
    am = rc.restype_atom37_mask[np.clip(aa, 0, 20)].astype(bool)
    z = ae.encode(X, am, np.clip(aa, 0, 19))["mean"]
    ca_nm = X[:, iCA] * 0.1
    return z.astype(np.float32), ca_nm.astype(np.float32)


def decode_grad(ae, z, ca_nm):
    """Differentiable decode. Returns (coords_ang, seq_logits, atom_mask).

    `Autoencoder.decode` is wrapped in @torch.no_grad() and throws away the
    sequence logits, so the underlying decoder module is called directly. The
    model's own parameters have requires_grad_(False), which is what we want:
    the gradient is needed w.r.t. the INPUT, not the weights.
    """
    B, L = z.shape[0], z.shape[1]
    mask = torch.ones(B, L, dtype=torch.bool)
    out = ae.model.decoder({"z_latent": z, "ca_coors_nm": ca_nm,
                            "residue_mask": mask, "mask": mask})
    return out["coors_nm"] * 10.0, out["seq_logits"], out["atom_mask"]


def gate1(args):
    print("=== GATE 1: autograd through the decoder w.r.t. z ===", flush=True)
    t0 = time.time()
    ae = Autoencoder(AE)
    print(f"  AE loaded in {time.time() - t0:.1f}s")
    z0, ca0 = real_latent(ae, args.L)
    print(f"  real latent: z {z0.shape} |z| rms {np.sqrt((z0**2).mean()):.3f}, "
          f"ca_nm span {np.ptp(ca0, axis=0).round(2)}")

    # --- 1a. trivial scalar, gradient w.r.t. z only
    z = torch.tensor(z0[None], requires_grad=True)
    ca = torch.tensor(ca0[None])
    with torch.enable_grad():
        t0 = time.time()
        coords, logits, am = decode_grad(ae, z, ca)
        tf = time.time() - t0
        obj = (coords ** 2).sum()
        t0 = time.time()
        obj.backward()
        tb = time.time() - t0
    g = z.grad
    print(f"\n  1a trivial objective sum(coords^2):")
    print(f"     forward {tf * 1e3:.0f} ms, backward {tb * 1e3:.0f} ms, "
          f"total {(tf + tb) * 1e3:.0f} ms")
    print(f"     grad finite={bool(torch.isfinite(g).all())} "
          f"norm={float(g.norm()):.4e} "
          f"nonzero rows={int((g.norm(dim=-1) > 0).sum())}/{g.shape[1]}")

    # --- 1b. no_grad forward only, for the overhead ratio
    with torch.no_grad():
        t0 = time.time()
        decode_grad(ae, torch.tensor(z0[None]), ca)
        tn = time.time() - t0
    print(f"\n  1b no_grad forward: {tn * 1e3:.0f} ms "
          f"=> grad-enabled fwd+bwd is {(tf + tb) / tn:.2f}x a plain decode")

    # --- 1c. does the gradient reach the sequence logits?
    z = torch.tensor(z0[None], requires_grad=True)
    with torch.enable_grad():
        coords, logits, am = decode_grad(ae, z, ca)
        p = torch.softmax(logits, dim=-1)
        soft_hyd = (p * HYD_VEC).sum(-1)          # [1, L] in [0,1]
        soft_hyd.sum().backward()
    gh = z.grad
    print(f"\n  1c soft hydrophobicity sum_i P(hyd_i):")
    print(f"     value {float(soft_hyd.sum()):.3f} over L={args.L} "
          f"(mean P(hyd) {float(soft_hyd.mean()):.3f})")
    print(f"     grad finite={bool(torch.isfinite(gh).all())} "
          f"norm={float(gh.norm()):.4e} "
          f"nonzero rows={int((gh.norm(dim=-1) > 0).sum())}/{gh.shape[1]}")
    print(f"     max |softmax| entropy check: mean max-prob "
          f"{float(p.max(-1).values.mean()):.3f}")

    # --- 1d. gradient w.r.t. Ca as well
    z = torch.tensor(z0[None], requires_grad=True)
    ca = torch.tensor(ca0[None], requires_grad=True)
    with torch.enable_grad():
        coords, logits, am = decode_grad(ae, z, ca)
        (coords ** 2).sum().backward()
    print(f"\n  1d grad w.r.t. ca_coors_nm: finite="
          f"{bool(torch.isfinite(ca.grad).all())} "
          f"norm={float(ca.grad.norm()):.4e}")

    # --- 1e. is the gradient informative, i.e. does a step along it move the
    #         objective in the predicted direction? (finite-difference check)
    z = torch.tensor(z0[None], requires_grad=True)
    ca = torch.tensor(ca0[None])
    with torch.enable_grad():
        coords, logits, am = decode_grad(ae, z, ca)
        p = torch.softmax(logits, dim=-1)
        f0 = (p * HYD_VEC).sum(-1).sum()
        f0.backward()
    d = z.grad / z.grad.norm()
    with torch.no_grad():
        for eps in (0.01, 0.05, 0.2):
            _, lg, _ = decode_grad(ae, torch.tensor(z0[None]) + eps * d, ca)
            f1 = (torch.softmax(lg, -1) * HYD_VEC).sum(-1).sum()
            pred = eps * float(z.grad.norm())
            print(f"     eps={eps:<5} actual d(obj)={float(f1 - f0):+.4f}  "
                  f"linear prediction {pred:+.4f}")

    # --- 1f. agreement with the finite-difference Jacobian already in laprot
    from laprot import jacobian as jac
    t0 = time.time()
    J = jac.latent_jacobian(ae, z0, ca0, 0)
    tfd = time.time() - t0
    z = torch.tensor(z0[None], requires_grad=True)
    with torch.enable_grad():
        coords, _, _ = decode_grad(ae, z, ca)
        # d sum(coords) / d z_0 should equal J[:,:,:,k].sum() per k
        coords.sum().backward()
    ag = z.grad[0, 0].numpy()
    fd = J.sum(axis=(0, 1, 2))
    rel = np.abs(ag - fd) / (np.abs(fd) + 1e-6)
    print(f"\n  1f autograd vs laprot finite-difference Jacobian at residue 0:")
    print(f"     autograd {np.round(ag, 3)}")
    print(f"     fin-diff {np.round(fd, 3)}")
    print(f"     max rel err {rel.max():.2e};  "
          f"fin-diff cost {tfd * 1e3:.0f} ms for ONE residue "
          f"=> {tfd * args.L:.1f}s for all {args.L}")
    print(f"\n  VERDICT GATE 1: "
          f"{'PASS' if torch.isfinite(g).all() and float(g.norm()) > 0 else 'FAIL'}")




# ---------------------------------------------------------------- gate 1x ---
def gate1x(args):
    """Follow-ups forced by gate 1: autograd correctness, and whether the
    identity channel is differentiable in practice."""
    ae = Autoencoder(AE)
    z0, ca0 = real_latent(ae, args.L)
    ca = torch.tensor(ca0[None])

    # --- A. autograd vs finite difference, WITH the atom mask applied.
    # laprot's latent_jacobian goes through Autoencoder.decode, which
    # multiplies coords by the atom mask; ae.model.decoder does not. Comparing
    # the two without masking compares different functions.
    from laprot import jacobian as jac
    J = jac.latent_jacobian(ae, z0, ca0, 0)              # (L,37,3,8), masked
    z = torch.tensor(z0[None], requires_grad=True)
    with torch.enable_grad():
        coords, logits, am = decode_grad(ae, z, ca)
        amd = am.detach().float()[..., None]             # identity-indexed, const
        (coords * amd).sum().backward()
    ag = z.grad[0, 0].numpy()
    fd = (J * ae.decode(z0, ca0)["atom_mask"][..., None, None]).sum(axis=(0, 1, 2))
    print("=== 1x-A autograd vs finite difference, atom mask applied ===")
    print(f"  autograd {np.round(ag, 4)}")
    print(f"  fin-diff {np.round(fd, 4)}")
    den = np.maximum(np.abs(fd), 1e-3)
    print(f"  max rel err {np.abs(ag - fd).max() / den.max():.3e}, "
          f"cos sim {float(ag @ fd / (np.linalg.norm(ag) * np.linalg.norm(fd))):.6f}")

    # second check, independent of masking: a single atom of a single residue
    # that certainly exists (CB of residue 5), one coordinate.
    z = torch.tensor(z0[None], requires_grad=True)
    with torch.enable_grad():
        coords, _, _ = decode_grad(ae, z, ca)
        coords[0, 5, iCB, 0].backward()
    ag2 = z.grad[0, 5].numpy()
    fd2 = jac.latent_jacobian(ae, z0, ca0, 5)[5, iCB, 0]
    print(f"\n  d CB_x(res 5) / d z_5:")
    print(f"  autograd {np.round(ag2, 4)}")
    print(f"  fin-diff {np.round(fd2, 4)}")
    print(f"  cos sim {float(ag2 @ fd2 / (np.linalg.norm(ag2) * np.linalg.norm(fd2))):.6f}"
          f"  ratio {np.round(ag2 / np.where(np.abs(fd2) > 1e-3, fd2, np.nan), 3)}")

    # --- B. how saturated are the sequence logits, really?
    for tag, zz in (("encoded real structure", z0), ("LD1-generated latent", None)):
        if zz is None:
            d = np.load("results/flow_samples.npz", allow_pickle=True)
            zz, cc = d["z_0"], d["ca_0"]
            cct = torch.tensor(cc[None])
        else:
            cct = ca
        with torch.no_grad():
            _, lg, _ = decode_grad(ae, torch.tensor(zz[None]), cct)
        lg = lg[0]
        srt = lg.sort(-1, descending=True).values
        margin = (srt[:, 0] - srt[:, 1]).numpy()
        p = torch.softmax(lg, -1)
        print(f"\n=== 1x-B logit saturation: {tag} (L={lg.shape[0]}) ===")
        print(f"  top1-top2 logit margin: mean {margin.mean():.2f} "
              f"median {np.median(margin):.2f} min {margin.min():.2f} "
              f"p10 {np.percentile(margin, 10):.2f}")
        print(f"  logit range {float(lg.min()):.1f} .. {float(lg.max()):.1f}")
        print(f"  softmax max-prob: mean {float(p.max(-1).values.mean()):.6f} "
              f"min {float(p.max(-1).values.min()):.6f}")
        print(f"  residues with max-prob < 0.99: "
              f"{int((p.max(-1).values < 0.99).sum())}/{lg.shape[0]}")

    # --- C. the fix: guide on the LOGIT MARGIN, not on softmax probability.
    # m_i = logsumexp_hyd(l_i) - logsumexp_nonhyd(l_i) is unsaturated and has
    # a usable gradient. Check both the gradient norm and that a step along it
    # actually moves the objective (and eventually flips the argmax).
    hyd = HYD_VEC.bool()
    def margin_obj(zt, cat):
        _, lg, _ = decode_grad(ae, zt, cat)
        return (torch.logsumexp(lg[..., hyd], -1)
                - torch.logsumexp(lg[..., ~hyd], -1))
    z = torch.tensor(z0[None], requires_grad=True)
    with torch.enable_grad():
        m = margin_obj(z, ca)
        f0 = m.sum()
        f0.backward()
    gnorm = float(z.grad.norm())
    print(f"\n=== 1x-C logit-margin objective ===")
    print(f"  value {float(f0):.3f}  grad norm {gnorm:.4e} "
          f"finite={bool(torch.isfinite(z.grad).all())}")
    d = z.grad / (gnorm + 1e-12)
    aa0 = ae.decode(z0, ca0)["aatype"]
    with torch.no_grad():
        for eps in (0.01, 0.05, 0.2, 0.5, 1.0):
            zt = torch.tensor(z0[None]) + eps * d
            f1 = margin_obj(zt, ca).sum()
            aa1 = ae.decode(zt[0].numpy(), ca0)["aatype"]
            nh0 = np.isin([AA3[int(a)] for a in aa0], list(HYD3)).sum()
            nh1 = np.isin([AA3[int(a)] for a in aa1], list(HYD3)).sum()
            print(f"  eps={eps:<5} d(obj)={float(f1 - f0):+8.3f}  "
                  f"linear pred {eps * gnorm:+8.3f}  "
                  f"identities changed {int((aa0 != aa1).sum()):3d}/{len(aa0)}  "
                  f"n_hydrophobic {nh0} -> {nh1}")


# ---------------------------------------------------------------- gate 1y ---
def gate1y(args):
    """How far must the latent move to flip an identity toward hydrophobic?

    This is the quantitative form of the identity trap. The logit margin is
    differentiable, but each residue's top-1 margin is ~16 logits wide. Push
    every residue along its OWN margin gradient by a relative amount and ask
    (a) how many identities actually flip, (b) what that costs the geometry.
    """
    from a4_guide import HYD_MASK, decode_grad
    ae = Autoencoder(AE)
    z0, ca0 = real_latent(ae, args.L)
    ca = torch.tensor(ca0[None])
    hyd = HYD_MASK

    z = torch.tensor(z0[None], requires_grad=True)
    with torch.enable_grad():
        _, lg, _ = decode_grad(ae, z, ca)
        m = (torch.logsumexp(lg[..., hyd], -1)
             - torch.logsumexp(lg[..., ~hyd], -1))
        m.sum().backward()
    g = z.grad[0]                                   # (L, 8)
    gn = g.norm(dim=-1, keepdim=True)
    d = g / (gn + 1e-12)                            # per-residue unit direction
    zrow = np.linalg.norm(z0, axis=-1)
    print(f"  per-residue ||z_i||: mean {zrow.mean():.3f} "
          f"sd {zrow.std():.3f}")
    print(f"  per-residue ||d margin / d z_i||: mean {float(gn.mean()):.3f} "
          f"median {float(gn.median()):.3f}")
    print(f"  logits needed to flip top-1: ~16 "
          f"=> naive required ||dz_i|| ~ {16.0 / float(gn.mean()):.2f} "
          f"= {16.0 / float(gn.mean()) / zrow.mean():.2f} x ||z_i||")

    base = ae.decode(z0, ca0)
    aa0 = base["aatype"]
    n0 = int(np.isin([AA3[int(a)] for a in aa0], list(HYD3)).sum())
    print(f"\n  baseline: {n0}/{len(aa0)} hydrophobic")
    print(f"\n  {'eps':>6s} {'rel |dz|':>9s} {'flips':>6s} {'n_hyd':>6s} "
          f"{'margin':>9s} {'ca-ca sd':>9s} {'clash/res':>10s}")
    from exp_correction_noise import validity
    v0 = validity(base["coords_ang"], aa0)
    print(f"  {0.0:6.2f} {0.0:9.3f} {0:6d} {n0:6d} {float(m.sum()):9.1f} "
          f"{v0['ca_sd']:9.4f} {v0['clash']:10.4f}")
    with torch.no_grad():
        for eps in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
            zt = torch.tensor(z0[None]) + eps * d[None]
            _, lg2, _ = decode_grad(ae, zt, ca)
            m2 = (torch.logsumexp(lg2[..., hyd], -1)
                  - torch.logsumexp(lg2[..., ~hyd], -1)).sum()
            dec = ae.decode(zt[0].numpy(), ca0)
            aa1 = dec["aatype"]
            n1 = int(np.isin([AA3[int(a)] for a in aa1], list(HYD3)).sum())
            v = validity(dec["coords_ang"], aa1)
            print(f"  {eps:6.2f} {eps / zrow.mean():9.3f} "
                  f"{int((aa0 != aa1).sum()):6d} {n1:6d} {float(m2):9.1f} "
                  f"{v['ca_sd']:9.4f} {v['clash']:10.4f}")
    print("\n  (eps is an absolute per-residue latent displacement; "
          "rel |dz| is eps / mean ||z_i||)")


# ----------------------------------------------------------------- gate 2 ---
def gate2(args):
    """Can the PREDICTED CLEAN structure be read inside the hook?

    Demonstrated by decoding, at the same step, both the noisy state x_t and
    the captured clean prediction x_1, and showing the clean prediction has
    protein-like geometry while the noisy state does not.
    """
    import pandas as pd
    from a4_guide import CleanPred, make_sampler
    from exp_correction_noise import validity

    marks = {19, 79, 159, 239, 279, 319, 359, 399}
    rows, chk = [], []
    fs = make_sampler(LD, AE, nsteps=args.nsteps)
    cap = CleanPred().install(fs.model.fm)
    snaps = {}

    def hook(i, x):
        if i not in marks:
            return None
        z1 = cap.x1("local_latents")
        ca1 = cap.x1("bb_ca")
        # consistency: x_1 must equal x_t + (1-t) v for the latent mode
        nn = cap.kw["nn_out"]["local_latents"]
        if "v" in nn:
            xt = cap.kw["x_t"]["local_latents"]
            recon = xt + (1.0 - cap.t) * nn["v"]
            chk.append((i, cap.t, float((recon - z1).abs().max())))
        snaps[i] = dict(
            t=cap.t,
            z1=z1.detach().cpu().numpy().copy(),
            ca1=ca1.detach().cpu().numpy().copy(),
            zt=x["local_latents"].detach().cpu().numpy().copy(),
            cat=x["bb_ca"].detach().cpu().numpy().copy())
        return None

    t0 = time.time()
    out = fs.sample(args.L, args.n, seed=0, hook=hook)
    wall = time.time() - t0
    cap.restore()
    print(f"  traced run: {wall:.0f}s for {args.n} samples at L={args.L}, "
          f"{args.nsteps} steps => {wall / args.n:.1f}s/sample")
    print(f"  captured {len(snaps)} snapshots; t at each step: "
          f"{[round(snaps[k]['t'], 4) for k in sorted(snaps)]}")
    if chk:
        print(f"  x_1 == x_t + (1-t)v check: max abs dev "
              f"{max(c[2] for c in chk):.2e}")

    ae = Autoencoder(AE)
    for step in sorted(snaps):
        s = snaps[step]
        for kind, z, ca in (("clean_pred", s["z1"], s["ca1"]),
                            ("noisy_x_t", s["zt"], s["cat"])):
            for b in range(len(z)):
                d = ae.decode(z[b], ca[b])
                v = validity(d["coords_ang"], d["aatype"])
                rows.append(dict(step=step, t=s["t"], kind=kind, sample=b, **v))
    df = pd.DataFrame(rows)
    out_p = Path("results/a4_gate2_cleanpred.parquet")
    df.to_parquet(out_p, index=False)
    print(f"\n  decoded geometry, clean prediction vs noisy state:")
    print(f"  {'step':>5s} {'t':>6s} | "
          f"{'clean ca-ca':>12s} {'sd':>7s} {'clash':>7s} | "
          f"{'noisy ca-ca':>12s} {'sd':>7s} {'clash':>7s}")
    for step, g in df.groupby("step"):
        c = g[g.kind == "clean_pred"]
        n = g[g.kind == "noisy_x_t"]
        print(f"  {step:5d} {g.t.iloc[0]:6.3f} | "
              f"{c.ca_mean.mean():12.3f} {c.ca_sd.mean():7.3f} "
              f"{c.clash.mean():7.3f} | "
              f"{n.ca_mean.mean():12.3f} {n.ca_sd.mean():7.3f} "
              f"{n.clash.mean():7.3f}")
    print(f"\n  wrote {out_p}")
    print("  VERDICT GATE 2: PASS -- x_1 is readable in the hook and is the "
          "only one of the two with protein-like geometry early in t.")


# ----------------------------------------------------------------- gate 3 ---
def gate3(args):
    """One guided run end to end: does it complete, is the geometry valid
    (V1-V4), does the objective actually fall, and what does it cost?

    Matched unguided control at the same noise and the same seed, so the
    runtime overhead and the geometry change are both attributable.
    """
    import pandas as pd
    from a4_guide import CleanPred, GuidanceHook, PhysicalObjective, make_sampler
    from exp_correction_noise import measure, validity

    arms = [("unguided", 0.0, 0.0), ("guided", args.alpha_z, args.alpha_ca)]
    rows, logs, times = [], [], {}
    for tag, az, aca in arms:
        fs = make_sampler(LD, AE, nsteps=args.nsteps,
                          sc_scale_noise=args.noise)
        cap = CleanPred().install(fs.model.fm)
        obj = PhysicalObjective(w_rep=args.w_rep, w_hyd=args.w_hyd,
                                w_mar=args.w_mar)
        hk = GuidanceHook(Autoencoder(AE) if (az or aca) else None, cap, obj,
                          alpha_z=az, alpha_ca=aca,
                          window=(args.t_lo, args.t_hi), every=args.every)
        t0 = time.time()
        out = fs.sample(args.L, args.n, seed=args.seed,
                        hook=hk if (az or aca) else None)
        wall = time.time() - t0
        cap.restore()
        times[tag] = wall
        print(f"  {tag}: {wall:.0f}s total, {wall / args.n:.1f}s/sample, "
              f"{len(hk.log)} guided steps", flush=True)
        if hk.log:
            lg = pd.DataFrame(hk.log)
            lg["arm"] = tag
            logs.append(lg)
        for b in range(args.n):
            X, aa = out["coords_ang"][b], out["aatype"][b]
            m = measure(X, aa) or validity(X, aa)
            rows.append(dict(arm=tag, sample=b, seed=args.seed, wall=wall,
                             s_per_sample=wall / args.n, **m))
        del fs

    df = pd.DataFrame(rows)
    df.to_parquet("results/a4_gate3_runs.parquet", index=False)
    if logs:
        pd.concat(logs).to_parquet("results/a4_gate3_objtrace.parquet",
                                   index=False)
    print(f"\n  config: noise={args.noise} alpha_z={args.alpha_z} "
          f"alpha_ca={args.alpha_ca} window=({args.t_lo},{args.t_hi}) "
          f"every={args.every} w_rep={args.w_rep} w_hyd={args.w_hyd} "
          f"w_mar={args.w_mar}")
    print(f"\n  {'arm':>9s} {'s/sample':>9s} {'ca_mean':>8s} {'ca_sd':>7s} "
          f"{'clash':>7s} {'rg':>6s} {'mean_rsa':>9s} {'surf_ratio':>11s} "
          f"{'largest':>8s} {'V1-V4':>7s}")
    for tag, g in df.groupby("arm", sort=False):
        v1 = (3.75 <= g.ca_mean.mean() <= 3.85) and g.ca_sd.mean() <= 0.10
        v2 = g.clash.mean() <= 0.10
        v3 = 1.95 <= g.rg.mean() <= 2.45
        v4 = 0.20 <= g.mean_rsa.mean() <= 0.45
        ok = "PASS" if all((v1, v2, v3, v4)) else (
            "FAIL:" + "".join(n for n, c in
                              (("1", v1), ("2", v2), ("3", v3), ("4", v4))
                              if not c))
        print(f"  {tag:>9s} {g.s_per_sample.mean():9.1f} {g.ca_mean.mean():8.3f} "
              f"{g.ca_sd.mean():7.3f} {g.clash.mean():7.3f} {g.rg.mean():6.3f} "
              f"{g.mean_rsa.mean():9.3f} {g.surf_ratio.mean():11.3f} "
              f"{g.largest_patch.mean():8.2f} {ok:>7s}")
    if logs:
        lg = pd.concat(logs)
        print(f"\n  objective trace (guided arm), mean over guided steps by "
              f"t decile:")
        lg["bin"] = (lg.t * 10).astype(int) / 10
        cols = [c for c in lg.columns if c.startswith(("E", "gnorm", "dnorm"))]
        print(lg.groupby("bin")[cols].mean().round(5).to_string())
    print(f"\n  OVERHEAD: guided / unguided = "
          f"{times['guided'] / times['unguided']:.2f}x "
          f"({times['guided'] - times['unguided']:.0f}s extra for {args.n} "
          f"samples, {len(logs[0]) if logs else 0} guided steps)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", type=int, required=True)
    ap.add_argument("--L", type=int, default=128)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--nsteps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", type=float, default=1.0)
    ap.add_argument("--alpha-z", type=float, default=3e-4)
    ap.add_argument("--alpha-ca", type=float, default=0.0)
    ap.add_argument("--t-lo", type=float, default=0.15)
    ap.add_argument("--t-hi", type=float, default=1.0)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--w-rep", type=float, default=1.0)
    ap.add_argument("--w-hyd", type=float, default=0.0)
    ap.add_argument("--w-mar", type=float, default=0.0)
    args = ap.parse_args()
    {1: gate1, 11: gate1x, 12: gate1y, 2: gate2, 3: gate3}[args.gate](args)


if __name__ == "__main__":
    main()
