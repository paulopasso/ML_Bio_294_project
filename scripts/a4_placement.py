#!/usr/bin/env python
"""AGENT 4: can guidance reach side-chain PLACEMENT, the dominant 60%?

WHY THIS IS A SEPARATE QUESTION FROM THE IDENTITY RESULT.

GATE 1x showed gradient guidance cannot touch residue identity: the decoder's
`logit_linear` head is a 20-way classifier saturated by ~16 logit units, so a
softmax objective is locally CONSTANT. That argument is specific to that head
and does **not** transfer to placement:

  * placement comes from `struct_linear`, a linear regression head onto 37x3
    coordinates, with no saturating nonlinearity anywhere in it;
  * its gradient w.r.t. `z` was already measured large (norm 7.8e3) and exact
    (cos sim 1.000000 against laprot's finite-difference Jacobian);
  * GATE 3 already demonstrated a pure coordinate objective moving decoded
    geometry enough to cut clashes 85% at alpha_z = 1e-3 while passing V1-V4,
    and -- unlike Ca projection -- the change PERSISTED to the final sample.

There is also a structural guarantee worth stating: `d(CA)/dz` is identically
zero (the decoder takes Ca as an input and passes it through), so guiding
`local_latents` ONLY leaves every Ca position exactly unchanged. Gates V1
(CA-CA distance) and V3 (Rg) are therefore satisfied *by construction*. The
gates genuinely at risk are V2 (clashes), V4 (mean RSA) and the new V6
(peptide bond), because N, C and the side chains are all decoder outputs.

THE DECISIVE AND CHEAP EXPERIMENT. Before any in-loop arm, ask whether the
decoder's reachable output set even CONTAINS exposed hydrophobic rotamers for
a backbone LD1 already produced. Post-hoc gradient descent on the latent of a
finished sample answers that with no flow model at all: ~0.3 s per iteration.
If descent cannot move `surf_ratio` with the latent free and unconstrained by
any flow dynamics, then no in-loop schedule can, because in-loop guidance is
strictly more constrained.

PRE-REGISTERED PREDICTIONS, recorded before running (see AGENT-4-guidance.md):
  P1  descent WILL move surf_ratio by more than FASPR/PyRosetta's +-0.010,
      because the placement channel is unsaturated.
  P2  the gain will be accompanied by a proportional rise in exposed
      hydrophobic SASA, which is this project's own AGGREGATION PROXY -- i.e.
      the gain and the aggregation cost are largely the same quantity measured
      twice, which is exactly the caveat the protocol demands be tested.
  P3  V1 and V3 hold exactly; V6 and V2 are the gates at risk.

    .venv/bin/python scripts/a4_placement.py --src hinoise --seed 0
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

from a4_guide import PhysicalObjective, decode_grad  # noqa: E402
from a4_projection import contacts  # noqa: E402
from a4_projection import geom as covalent_geom  # noqa: E402
from exp_correction_noise import measure  # noqa: E402
from laprot.constants import AA3  # noqa: E402
from laprot.encoder import Autoencoder, _add_paths  # noqa: E402

_add_paths()
from diag_hydrophobic_patches import HYD  # noqa: E402
from openfold.np import residue_constants as rc  # noqa: E402

AE = "checkpoints/AE1_ucond_512.ckpt"
RES = Path("results")
BANK = RES / "a4_samples.npz"


def hyd_rsa(X, aa):
    """RSA split by hydrophobicity -- Agent 6's quantity, so our numbers are
    directly comparable to protocol 9b."""
    from diag_hydrophobic_patches import rsa_of
    aa = np.clip(aa, 0, 19)
    am = rc.restype_atom37_mask[aa].astype(bool)
    names = np.array([AA3[int(a)] for a in aa], dtype=object)
    sasa, rsa = rsa_of(X, am, aa, names)
    if sasa is None:
        return {}
    h = np.isin(names, list(HYD))
    return dict(
        p_exposed_hyd=float((rsa[h] > 0.5).mean()) if h.any() else np.nan,
        p_exposed_pol=float((rsa[~h] > 0.5).mean()) if (~h).any() else np.nan,
        exp_hyd_sasa=float(sasa[h & (rsa >= 0.25)].sum()),
        mean_rsa_hyd=float(rsa[h].mean()) if h.any() else np.nan)


def descend(ae, z0, ca0, obj, alpha, iters):
    """Relative-step gradient descent on the latent. Same update rule as the
    in-loop hook, so the two are directly comparable."""
    z = torch.tensor(z0[None], dtype=torch.float32)
    ca = torch.tensor(ca0[None], dtype=torch.float32)
    trace = []
    for k in range(iters):
        z = z.detach().requires_grad_(True)
        with torch.enable_grad():
            coords, lg, am = decode_grad(ae, z, ca)
            E, terms = obj(coords, lg, am)
            E.backward()
        g = z.grad
        gr = g.norm() / np.sqrt(g.numel())
        zr = z.detach().norm() / np.sqrt(z.numel())
        z = z.detach() - alpha * (zr / (gr + 1e-12)) * g
        trace.append(dict(it=k, E=float(E), **terms))
    rel = float((z[0].numpy() - z0).__abs__().mean()
                / np.abs(z0).mean())
    disp = float(np.linalg.norm(z[0].numpy() - z0, axis=-1).mean()
                 / np.linalg.norm(z0, axis=-1).mean())
    return z[0].numpy(), disp, rel, pd.DataFrame(trace)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="hinoise")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--bank", default=str(BANK),
                    help="read latents from a snapshot copy, so this can run "
                         "while a4_sweep.py is still writing the live bank")
    args = ap.parse_args()

    bank = dict(np.load(args.bank, allow_pickle=True))
    key = f"{args.src}_s{args.seed}"
    assert f"{key}_z" in bank, f"{key}_z not cached; run the {args.src} arm"
    Z, CA = bank[f"{key}_z"], bank[f"{key}_ca"]
    ae = Autoencoder(AE)

    # declared configurations: one weight ladder, one n_target sensitivity
    cfgs = [
        ("control",      dict(w_rep=1.0, w_place=0.0), 0.0, 0),
        ("place_a3e3",   dict(w_rep=1.0, w_place=1.0), 3e-3, 30),
        ("place_a1e2",   dict(w_rep=1.0, w_place=1.0), 1e-2, 30),
        ("place_a1e2_t8", dict(w_rep=1.0, w_place=1.0, n_target=8.0),
         1e-2, 30),
    ]
    rows, traces = [], []
    out_bank = dict(np.load(BANK, allow_pickle=True)) if BANK.exists() else {}
    for tag, kw, alpha, iters in cfgs:
        Xs, aas = [], []
        obj = PhysicalObjective(**kw)
        t0 = time.time()
        for b in range(min(args.n, len(Z))):
            if iters == 0:
                znew, disp, rel = Z[b], 0.0, 0.0
                tr = None
            else:
                znew, disp, rel, tr = descend(ae, Z[b], CA[b], obj, alpha,
                                              iters)
                tr["arm"], tr["sample"] = tag, b
                traces.append(tr)
            d = ae.decode(znew, CA[b])
            X, aa = d["coords_ang"], d["aatype"]
            am = torch.tensor(rc.restype_atom37_mask[np.clip(aa, 0, 19)]
                              .astype(bool))
            cg = covalent_geom(torch.tensor(X, dtype=torch.float32), am,
                              len(aa))
            Xs.append(X)
            aas.append(aa)
            m = measure(X, aa) or {}
            ident = int((aa != bank[f"{key}_aa"][b]).sum())
            # INTER-RESIDUE contacts, measured not inferred -- the lesson
            # from the Ca operator's H-bond loss (section 3c).
            ct = contacts(X, am.numpy(), aa, f"pl_{tag}_{b}")
            rows.append(dict(arm=tag, sample=b, alpha=alpha, iters=iters,
                             lat_disp=disp, ident_changed=ident, **m,
                             cn_mean=cg["cn_mean"], cn_sd=cg["cn_sd"],
                             cn_bad=cg["cn_bad"], near=cg["near"],
                             **ct, **hyd_rsa(X, aa)))
        el = time.time() - t0
        # hand the structures to Agent 2 for refolding: this agent never runs
        # ESMFold. Keyed the same way as every other arm in the bank.
        bk = f"place_{tag}_s{args.seed}"
        out_bank[f"{bk}_X"] = np.stack(Xs)
        out_bank[f"{bk}_aa"] = np.stack(aas)
        out_bank[f"{bk}_wall"] = np.array(el)
        print(f"  {tag}: {el / max(1, min(args.n, len(Z))):.1f}"
              f" s/protein -> bank key {bk}", flush=True)
    np.savez_compressed(BANK, **out_bank)
    df = pd.DataFrame(rows)
    df.to_parquet(RES / "a4_placement.parquet", index=False)
    if traces:
        pd.concat(traces, ignore_index=True).to_parquet(
            RES / "a4_placement_trace.parquet", index=False)

    ref = df[df.arm == "control"]
    print(f"\n  source: {key}, n={len(ref)} proteins. Matched control is the "
          f"SAME samples at zero steps, not B0.")
    print(f"\n  {'arm':>15s} {'lat_disp':>8s} {'surf_ratio':>10s} "
          f"{'P(exp|hyd)':>10s} {'P(exp|pol)':>10s} {'expSASA':>8s} "
          f"{'largest':>7s} {'clash':>7s} {'rsa':>5s} {'C-N sd':>7s} "
          f"{'cn_bad':>6s} {'idΔ':>4s} {'gates':>7s}")
    for tag in df.arm.unique():
        g = df[df.arm == tag]
        v1 = (3.75 <= g.ca_mean.mean() <= 3.85) and g.ca_sd.mean() <= 0.10
        v2 = g.clash.mean() <= 0.10
        v3 = 1.95 <= g.rg.mean() <= 2.45
        v4 = 0.20 <= g.mean_rsa.mean() <= 0.45
        v6 = (1.30 <= g.cn_mean.mean() <= 1.36) and g.cn_bad.mean() <= 0.05
        bad = "".join(k for k, c in zip("12346", (v1, v2, v3, v4, v6))
                      if not c)
        print(f"  {tag:>15s} {g.lat_disp.mean():8.3f} "
              f"{g.surf_ratio.mean():10.3f} {g.p_exposed_hyd.mean():10.3f} "
              f"{g.p_exposed_pol.mean():10.3f} {g.exp_hyd_sasa.mean():8.0f} "
              f"{g.largest_patch.mean():7.2f} {g.clash.mean():7.4f} "
              f"{g.mean_rsa.mean():5.2f} {g.cn_sd.mean():7.4f} "
              f"{g.cn_bad.mean():6.3f} {g.ident_changed.mean():4.1f} "
              f"{('PASS' if not bad else 'FAIL' + bad):>7s}")
    print(f"\n  INTER-RESIDUE contacts (measured, not inferred):")
    print(f"  {'arm':>15s} {'H-bonds':>9s} {'dHB%':>7s} {'saltbr':>8s} "
          f"{'unsat':>8s}")
    hb0 = ref.n_hbond.mean()
    for tag in df.arm.unique():
        g = df[df.arm == tag]
        print(f"  {tag:>15s} {g.n_hbond.mean():9.3f} "
              f"{(g.n_hbond.mean() / hb0 - 1) * 100:+7.1f} "
              f"{g.n_saltbridge.mean():8.3f} {g.n_unsat_buried.mean():8.3f}")
    print("\n  reference (Agent 6, protocol 9b): P(RSA>0.5 | hydrophobic) "
          "LD1 0.193 vs crystal 0.386; polar LD1 0.542 vs crystal 0.524.")
    print("  FASPR moves surf_ratio +0.002, PyRosetta -0.010 -- the bar P1 "
          "has to clear.")
    print("  P2 check: compare the surf_ratio gain against the expSASA rise "
          "(the aggregation proxy).")


if __name__ == "__main__":
    main()
