#!/usr/bin/env python
"""AGENT 4, control 2: does per-position ProteinMPNN probability predict
folding at all?

The coordinator's caution, tested rather than assumed. Costs ZERO refolds: it
reuses the proteins Agent 2 has already refolded and only adds cheap MPNN
forward passes (4.6 s/protein at L=128).

Two questions, both pre-registered in AGENT-4-redesign.md section 0 as P0:

  P0a  per-PROTEIN: does mean conditional log p(s_i | rest, backbone) of a
       protein's own sequence correlate with that protein's scTM?
       Registered prediction: Spearman rho > 0.3, positive, significant.

  P0b  per-POSITION: WHERE are the badly supported positions -- buried or
       exposed? Registered prediction: disproportionately EXPOSED, i.e. the
       bottom-decile-probability positions have a LOWER mean virtual-CB
       neighbour count than the protein mean.

P0b was registered as the central tension of selective repair: if the
positions MPNN dislikes are the exposed ones, they are also the positions
carrying the surface-hydrophobic diversity. That premise has since been
refuted from the other direction by Agent 5 (full redesign IMPROVES the
chemistry), so this now stands as mechanism: it says what MPNN is actually
fixing when it resequences a high-noise backbone.

Sets (all L=128, seeds 0/1/2, n=10 each):
  B0_default            baseline backbone  + LD1's sequence
  highnoise_global_1.0  high-noise backbone + LD1's sequence
  B4_mpnn               baseline backbone  + MPNN's sequence (mpnn_i=0)
  mpnn_highnoise        high-noise backbone + MPNN's sequence (mpnn_i=0)

    .venv/bin/python scripts/a4_mpnnprob.py
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from a5_b4 import nbr_counts                                  # noqa: E402
from laprot import knob                                        # noqa: E402
from laprot.constants import ATOM37_INDEX                      # noqa: E402

REPO = HERE.parent
RES = REPO / "results"
SCRATCH = Path(
    "/private/tmp/claude-501/-Users-paulruiz-Documents-ML-Bio-294-project/"
    "09167c41-c4bd-452e-b62b-c40a175bbad5/scratchpad/a4cp")
MPNN = REPO / "vendor" / "proteinmpnn" / "repo" / "protein_mpnn_run.py"
OUT_RES = RES / "a4_mpnnprob.parquet"
OUT_POS = RES / "a4_mpnnprob_pos.parquet"

MPNN_ALPHA = "ACDEFGHIKLMNPQRSTVWYX"
BB = [ATOM37_INDEX[a] for a in ("N", "CA", "C", "O")]
NBR_CUT = 17

# (a2 arm name, bank key template, which sequence)
SETS = [
    ("B0_default", "baseline", "ld1"),
    ("highnoise_global_1.0", "noise_global_1.0", "ld1"),
    ("B4_mpnn", "baseline", "mpnn"),
    ("mpnn_highnoise", "noise_global_1.0", "mpnn"),
]
SEED_SUFFIX = {0: "", 1: "_s1", 2: "_s2"}
# which MPNN arm in a2_mpnn_seqs.parquet supplies the sequence
MPNN_ARM = {"baseline": "B4_mpnn", "noise_global_1.0": "mpnn_highnoise"}
# the tag prefix differs from the arm name for B4 (it is "b4_", not "B4_mpnn_")
TAG_PREFIX = {"B4_mpnn": "b4", "mpnn_highnoise": "mpnn_highnoise"}


def seq_to_aa(seq):
    from openfold.np import residue_constants as rc
    return np.array([rc.restype_order.get(c, 20) for c in seq])


def cond_probs(tag, X, aa):
    """MPNN conditional log p(s_i | rest of sequence, backbone). [L, 21]."""
    din, dout = SCRATCH / "in", SCRATCH / "out"
    din.mkdir(parents=True, exist_ok=True)
    pdb = din / f"{tag}.pdb"
    npz = dout / "conditional_probs_only" / f"{tag}.npz"
    if not npz.exists():
        m = np.zeros((X.shape[0], 37), dtype=bool)
        m[:, BB] = True
        knob.write_pdb(pdb, X, m, aa)
        r = subprocess.run(
            [str(REPO / ".venv" / "bin" / "python"), str(MPNN),
             "--pdb_path", str(pdb), "--out_folder", str(dout),
             "--model_name", "v_48_020", "--conditional_probs_only", "1",
             "--num_seq_per_target", "1", "--batch_size", "1",
             "--seed", "0", "--suppress_print", "1"],
            capture_output=True, text=True, cwd=str(REPO),
            env=dict(os.environ, OMP_NUM_THREADS="4"))
        if not npz.exists():
            print(f"  !! MPNN failed {tag}\n{r.stdout[-500:]}{r.stderr[-500:]}")
            return None, None
    d = np.load(npz)
    return d["log_p"][0], d["S"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()

    z = np.load(RES / "correction_samples.npz")
    mseqs = pd.read_parquet(RES / "a2_mpnn_seqs.parquet")
    des = pd.read_parquet(RES / "a2_designability.parquet")
    prot, pos = [], []

    for arm, base_key, which in SETS:
        marm = MPNN_ARM[base_key]
        for seed in (0, 1, 2):
            key = base_key + SEED_SUFFIX[seed]
            X_all, aa_all = z[f"{key}_X"], z[f"{key}_aa"]
            for i in range(min(a.n, len(X_all))):
                X = np.asarray(X_all[i], dtype=np.float64)
                if which == "ld1":
                    aa = np.asarray(aa_all[i]).astype(int)
                    mpnn_i = np.nan
                else:
                    tg = f"{TAG_PREFIX[marm]}_s{seed}_{i:02d}"
                    r = mseqs[(mseqs.arm == marm) & (mseqs.tag == tg)
                              & (mseqs.mpnn_i == 0)]
                    if not len(r):
                        continue
                    aa = seq_to_aa(r.iloc[0].seq)
                    mpnn_i = 0
                tag = f"{arm}_s{seed}_{i:02d}_{which}"
                lp, S = cond_probs(tag, X, aa)
                if lp is None:
                    continue
                # MPNN's S is in MPNN's own alphabet order; map to one-letter
                # and check it round-trips to the sequence we asked for
                got = "".join(MPNN_ALPHA[int(s)] for s in S)
                from openfold.np import residue_constants as rc
                want = "".join(rc.restypes[int(x)] if x < 20 else "X"
                               for x in aa)
                assert got == want, f"{tag}: MPNN read a different sequence"

                # log prob MPNN assigns to the residue actually present
                lp_self = lp[np.arange(len(S)), S]
                p = np.exp(lp)
                ent = -(p * np.where(p > 0, np.log(p), 0.0)).sum(1)
                top1 = p.max(1)
                nb, _ = nbr_counts(X)
                exposed = nb <= NBR_CUT
                q10 = np.quantile(lp_self, 0.10)
                worst = lp_self <= q10

                # per-protein row, joined to the EXISTING refold
                sel = des[(des.arm == arm) & (des.seed == seed)
                          & (des["index"] == i)]
                if which == "mpnn":
                    sel = sel[sel.mpnn_i == 0]
                sc = float(sel.iloc[0].scTM_indexed) if len(sel) else np.nan
                pl = float(sel.iloc[0].plddt_mean) if len(sel) else np.nan
                prot.append(dict(
                    arm=arm, which=which, seed=seed, index=i, L=len(S),
                    scTM_indexed=sc, plddt_mean=pl,
                    mean_logp=float(lp_self.mean()),
                    median_logp=float(np.median(lp_self)),
                    frac_logp_lt_m2=float((lp_self < -2.0).mean()),
                    mean_entropy=float(ent.mean()),
                    mean_top1=float(top1.mean()),
                    # P0b: burial of the worst-supported decile vs the mean
                    nbr_mean=float(nb.mean()),
                    nbr_worst_decile=float(nb[worst].mean()),
                    exposed_frac_all=float(exposed.mean()),
                    exposed_frac_worst=float(exposed[worst].mean()),
                    # correlation of support with burial, within protein
                    rho_logp_nbr=float(pd.Series(lp_self).corr(
                        pd.Series(nb.astype(float)), method="spearman")),
                ))
                for j in range(len(S)):
                    pos.append(dict(arm=arm, which=which, seed=seed, index=i,
                                    resi=j, logp_self=float(lp_self[j]),
                                    entropy=float(ent[j]),
                                    top1=float(top1[j]), nbr=int(nb[j]),
                                    exposed=bool(exposed[j]),
                                    aa=MPNN_ALPHA[int(S[j])]))
            print(f"  {arm}/{which} seed {seed}: {len(prot)} proteins",
                  flush=True)

    dp = pd.DataFrame(prot)
    dq = pd.DataFrame(pos)
    dp.to_parquet(OUT_RES, index=False)
    dq.to_parquet(OUT_POS, index=False)
    print(f"\nwrote {OUT_RES} ({len(dp)}) and {OUT_POS} ({len(dq)})\n")
    report(dp, dq)


def report(dp, dq):
    from scipy import stats
    print("=" * 96)
    print("P0a -- does mean MPNN conditional log-prob predict scTM?")
    print("=" * 96)
    print(f"{'set':24s} {'seq':5s} {'n':>3s} {'mean_logp':>10s} {'scTM':>7s} "
          f"{'rho':>7s} {'p':>9s}")
    for (arm, which), g in dp.groupby(["arm", "which"], sort=False):
        g = g.dropna(subset=["scTM_indexed", "mean_logp"])
        if len(g) < 5:
            continue
        rho, pv = stats.spearmanr(g.mean_logp, g.scTM_indexed)
        print(f"{arm:24s} {which:5s} {len(g):3d} {g.mean_logp.mean():10.4f} "
              f"{g.scTM_indexed.mean():7.4f} {rho:7.3f} {pv:9.2g}")
    g = dp.dropna(subset=["scTM_indexed", "mean_logp"])
    rho, pv = stats.spearmanr(g.mean_logp, g.scTM_indexed)
    print(f"\n{'POOLED (all sets)':24s} {'':5s} {len(g):3d} "
          f"{g.mean_logp.mean():10.4f} {g.scTM_indexed.mean():7.4f} "
          f"{rho:7.3f} {pv:9.2g}")
    gl = g[g.which == "ld1"]
    rho2, pv2 = stats.spearmanr(gl.mean_logp, gl.scTM_indexed)
    print(f"{'POOLED, LD1 seqs only':24s} {'':5s} {len(gl):3d} "
          f"{gl.mean_logp.mean():10.4f} {gl.scTM_indexed.mean():7.4f} "
          f"{rho2:7.3f} {pv2:9.2g}")
    print("\n  Registered P0a: rho > 0.3, positive, significant.")
    print(f"  => POOLED rho = {rho:.3f}, p = {pv:.2g}: "
          f"{'CONFIRMED' if rho > 0.3 and pv < 0.05 else 'REFUTED'}")
    print("  NOTE the pooled correlation is partly BETWEEN-arm (MPNN sequences "
          "have\n  both higher log-prob and higher scTM), so the within-arm "
          "rows above are the\n  honest test of whether it discriminates "
          "among comparable proteins.")

    print("\n" + "=" * 96)
    print("P0b -- WHERE are the badly supported positions?")
    print("=" * 96)
    print(f"{'set':24s} {'seq':5s} {'nbr(all)':>9s} {'nbr(worst 10%)':>15s} "
          f"{'exp(all)':>9s} {'exp(worst)':>11s} {'rho(logp,nbr)':>14s}")
    for (arm, which), g in dp.groupby(["arm", "which"], sort=False):
        print(f"{arm:24s} {which:5s} {g.nbr_mean.mean():9.2f} "
              f"{g.nbr_worst_decile.mean():15.2f} "
              f"{g.exposed_frac_all.mean():9.3f} "
              f"{g.exposed_frac_worst.mean():11.3f} "
              f"{g.rho_logp_nbr.mean():14.3f}")
    print("\n  Registered P0b: worst-decile positions are MORE EXPOSED, i.e.")
    print("  nbr(worst) < nbr(all) and rho(logp, nbr) > 0 (buried = better "
          "supported).")
    d = dp.dropna(subset=["nbr_worst_decile"])
    delta = (d.nbr_worst_decile - d.nbr_mean).mean()
    rr = d.rho_logp_nbr.mean()
    print(f"  => mean nbr(worst) - nbr(all) = {delta:+.2f}, "
          f"mean rho(logp,nbr) = {rr:+.3f}: "
          f"{'CONFIRMED' if delta < 0 and rr > 0 else 'REFUTED'}")

    print("\n" + "=" * 96)
    print("Per-position support by burial class (pooled over all sets)")
    print("=" * 96)
    for (arm, which), g in dq.groupby(["arm", "which"], sort=False):
        e = g[g.exposed].logp_self.mean()
        b = g[~g.exposed].logp_self.mean()
        print(f"  {arm:24s} {which:5s} exposed {e:7.3f}  buried {b:7.3f}  "
              f"difference {e - b:+.3f}")


if __name__ == "__main__":
    main()
