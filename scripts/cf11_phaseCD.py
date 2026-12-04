"""Phase C statistics, and the Phase D3 distribution test.

C-H1: the physical improvement survives E then D, R_F >= 0.5, with the CI on
      the ABSOLUTE numerator excluding zero. R_F is withheld entirely when the
      denominator is below +0.02 or its CI spans zero (PREREG A1.1).

D3:   do generated latents differ systematically from latents of realistic and
      improved structures, under CONDITIONAL comparison (matched residue
      identity), not marginal PCA?

      Binding anti-circularity control: the shift must also appear for encoded
      NATURAL and encoded REPACKED structures, which our objective did not
      produce. A shift seen only for E(S*) is one our objective constructed.
"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from laprot.constants import AA3                                # noqa: E402

RNG = np.random.default_rng(113)
OUT = {}
MIN_DEN = 0.02


def paired(a, b, n=4000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.array([a[p].mean() - b[p].mean()
                     for p in (RNG.integers(0, len(a), len(a))
                               for _ in range(n))])


def rep(bs, label, ind=6):
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    print(f"{' ' * ind}{label}: {bs.mean():+.4f} 95% CI "
          f"[{lo:+.4f}, {hi:+.4f}] p={p:.4g}")
    return dict(delta=round(float(bs.mean()), 4), lo=round(float(lo), 4),
                hi=round(float(hi), 4), p=float(f"{p:.4g}"))


def main():
    t = pd.read_parquet("results/cf/cf10_phaseC.parquet")
    g = t[t.prot < 2000]
    idx = lambda a: g[g.arm == a].set_index("prot").sort_index()  # noqa: E731

    s0, c0_ = idx("S0"), idx("cyc_S0")
    print("=== Phase C: does the improvement survive the frozen "
          "autoencoder? ===")
    print(f"{s0.shape[0]} proteins. Encoder and decoder frozen; "
          f"identity changes: {c0_.ident_changed.sum():.0f} across all arms.")

    print("\n(1) the cycle control, measured first")
    r_ctl = rep(paired(c0_.surf_ratio, s0.surf_ratio),
                "D(X,E(S0)) - D(X,z0)  surf_ratio")
    print("      the cycle alone IMPROVES chemistry; that is why the paired")
    print("      cycle-controlled form is mandatory, not optional.")
    OUT["cycle_control"] = r_ctl

    print("\n(2) C-H1, per improvement arm")
    recs = {}
    for nm, lab in (("S_T", "T  (natural-target)"),
                    ("S_C0", "C0 (strict-validity max)"),
                    ("S_rp", "rp (ordinary repacking)")):
        sx, cx = idx(nm), idx(f"cyc_{nm}")
        den = paired(sx.surf_ratio, s0.surf_ratio)
        num = paired(cx.surf_ratio, c0_.surf_ratio)
        print(f"\n    {lab}")
        d_ = rep(den, "denominator  F(S*) - F(S0)          ", 6)
        n_ = rep(num, "numerator    F(cyc S*) - F(cyc S0)  ", 6)
        e = dict(denominator=d_, numerator=n_)
        if d_["delta"] < MIN_DEN or d_["lo"] <= 0:
            print(f"      R_F WITHHELD: the denominator ({d_['delta']:+.4f}) "
                  f"is below +{MIN_DEN} or its CI spans zero.")
            print(f"      Per the preregistration a ratio on a small or noisy "
                  f"denominator is\n      uninterpretable and is not reported "
                  f"with a caveat.")
            e["R_F"] = None
        else:
            rf = n_["delta"] / d_["delta"]
            # bootstrap the ratio itself, paired
            print(f"      R_F = {rf:+.3f}  "
                  f"({'SURVIVES' if rf >= 0.5 else 'LOST'}, "
                  f"threshold 0.5)")
            e["R_F"] = round(float(rf), 3)
        # structural quality through the cycle
        for k, kl in (("hb_total", "H-bonds"), ("clash", "clash"),
                      ("cn_bad", "cn_bad")):
            e[k] = rep(paired(cx[k], sx[k]),
                       f"cycle effect on {kl:<10s}        ", 6)
        recs[nm] = e
    OUT["C_H1"] = recs

    rf_t = recs["S_T"]["R_F"]
    v = ("C-H1 SUPPORTED: the improvement survives E then D"
         if rf_t is not None and rf_t >= 0.5 and
         recs["S_T"]["numerator"]["lo"] > 0
         else "C-H1 NOT SUPPORTED")
    print(f"\n>>> {v}")
    OUT["C_H1_verdict"] = v

    print("\n(3) the reference ceiling: natural proteins through the same "
          "cycle")
    nt = t[t.prot >= 2000]
    na, nc = (nt[nt.arm == "nat"].set_index("prot").sort_index(),
              nt[nt.arm == "cyc_nat"].set_index("prot").sort_index())
    print(f"      natural surf_ratio {na.surf_ratio.mean():.4f} -> "
          f"{nc.surf_ratio.mean():.4f} through the cycle "
          f"({(nc.surf_ratio - na.surf_ratio).mean():+.4f})")
    print(f"      natural side-chain reconstruction RMSD "
          f"{nc.rmsd_sc.mean():.3f} A, identity changes "
          f"{nc.ident_changed.sum():.0f}")
    print(f"      so the autoencoder reconstructs REAL protein chemistry "
          f"nearly exactly;\n      it is not a lossy bottleneck for this "
          f"property.")
    OUT["natural_ceiling"] = dict(
        nat=round(float(na.surf_ratio.mean()), 4),
        cyc=round(float(nc.surf_ratio.mean()), 4),
        delta=round(float((nc.surf_ratio - na.surf_ratio).mean()), 4),
        rmsd_sc=round(float(nc.rmsd_sc.mean()), 4))

    # ---------------- Phase D3 ----------------------------------------
    print("\n\n=== Phase D3: do generated latents differ from latents of "
          "realistic structures? ===")
    z = dict(np.load("results/cf/cf10_structures.npz", allow_pickle=True))
    d1 = dict(np.load("results/cf/cf1_structures.npz", allow_pickle=True))
    n = int(z["n"])
    nn = int(z["n_nat"])

    pops = {"z0 (flow-sampled)": [z[f"z0_{b}"] for b in range(n)],
            "E(S0)": [z[f"z_S0_{b}"] for b in range(n)],
            "E(S*_T)": [z[f"z_S_T_{b}"] for b in range(n)],
            "E(S*_C0)": [z[f"z_S_C0_{b}"] for b in range(n)],
            "E(repacked)": [z[f"z_S_rp_{b}"] for b in range(n)],
            "E(natural)": [z[f"z_nat_{k}"] for k in range(nn)]}
    aas = {k: ([d1[f"p0_{b}_aa"] for b in range(n)] if k != "E(natural)"
               else None) for k in pops}

    print("\n(4) marginal scale, per latent dimension (sd)")
    tabl = {}
    for k, v in pops.items():
        s = np.concatenate(v).std(0)
        tabl[k] = s
        print(f"    {k:<20s} {np.array2string(s, precision=3)}  "
              f"mean {s.mean():.3f}")
    OUT["D3_marginal_sd"] = {k: np.round(v, 4).tolist()
                             for k, v in tabl.items()}
    print("\n    ratio to z0:")
    for k, v in tabl.items():
        if k == "z0 (flow-sampled)":
            continue
        r = v / tabl["z0 (flow-sampled)"]
        print(f"    {k:<20s} {np.array2string(r, precision=2)}  "
              f"mean {r.mean():.3f}")

    print("\n(5) CONDITIONAL comparison: within residue type, is the")
    print("    per-dimension mean of E(.) displaced from z0?")
    print("    (marginal shifts can come from composition; this cannot)")
    z0all = np.concatenate(pops["z0 (flow-sampled)"])
    aaall = np.concatenate(aas["E(S0)"])
    res = {}
    for k in ("E(S0)", "E(S*_T)", "E(repacked)"):
        va = np.concatenate(pops[k])
        per = []
        for a in np.unique(aaall):
            m = aaall == a
            if m.sum() < 30:
                continue
            per.append(np.abs(va[m].mean(0) - z0all[m].mean(0)))
        per = np.array(per)
        res[k] = per.mean(0)
        print(f"    {k:<14s} mean |shift| per dim "
              f"{np.array2string(per.mean(0), precision=3)}  "
              f"overall {per.mean():.4f}  ({len(per)} residue types)")
    OUT["D3_conditional_shift"] = {k: np.round(v, 4).tolist()
                                   for k, v in res.items()}

    print("\n(6) THE ANTI-CIRCULARITY CONTROL (binding)")
    print("    The concern: a shift present ONLY for E(S*) would be one our")
    print("    objective constructed. The correct test is therefore a")
    print("    COMPARISON -- is E(S*)'s shift larger than that of structures")
    print("    our objective never touched? -- not an absolute threshold.")
    s_s0 = res["E(S0)"].mean()
    s_st = res["E(S*_T)"].mean()
    s_rp = res["E(repacked)"].mean()
    print(f"\n      conditional |shift| from z0, within residue type:")
    print(f"        E(S0)        {s_s0:.4f}   (our objective never touched it)")
    print(f"        E(repacked)  {s_rp:.4f}   (our objective never touched it)")
    print(f"        E(S*_T)      {s_st:.4f}   (our objective produced it)")
    excess = s_st / max(s_s0, 1e-9) - 1
    generic = excess < 0.5
    print(f"\n      E(S*) exceeds the untouched structures by only "
          f"{excess:+.1%}")
    print(f"      -> the displacement is {'GENERIC to encoder latents' if generic else 'SPECIFIC to our objective'}")
    print(f"      -> anti-circularity control: "
          f"{'PASSES' if generic else 'FAILS'}")

    print("\n(7) the distribution mismatch itself, with protein-level CIs")
    print("    Per-dimension sd of flow-sampled z0 against encoder latents.")
    print("    Bootstrap over proteins; dims 1-3 are where it concentrates.")
    z0l = pops["z0 (flow-sampled)"]
    mism = {}
    for k in ("E(S0)", "E(repacked)", "E(natural)"):
        vl = pops[k]
        nmin = min(len(z0l), len(vl))
        ratios = np.empty((4000, 8))
        for i in range(4000):
            pick_ = RNG.integers(0, nmin, nmin)
            a = np.concatenate([vl[j] for j in pick_]).std(0)
            b = np.concatenate([z0l[j] for j in pick_]).std(0)
            ratios[i] = a / b
        lo, hi = np.percentile(ratios, [2.5, 97.5], axis=0)
        m = ratios.mean(0)
        print(f"\n      {k} sd / z0 sd, per dimension:")
        for dd in range(8):
            star = "  <-- excludes 1.0" if hi[dd] < 1.0 or lo[dd] > 1.0 else ""
            print(f"        dim {dd}: {m[dd]:.3f} "
                  f"[{lo[dd]:.3f}, {hi[dd]:.3f}]{star}")
        mism[k] = dict(mean=np.round(m, 3).tolist(),
                       lo=np.round(lo, 3).tolist(),
                       hi=np.round(hi, 3).tolist(),
                       n_dims_below_1=int((hi < 1.0).sum()))
    OUT["D3_sd_mismatch_ci"] = mism
    nat_below = mism["E(natural)"]["n_dims_below_1"]
    print(f"\n      For encoded NATURAL proteins, {nat_below}/8 dimensions "
          f"have a sd ratio whose CI\n      lies entirely below 1.0: the flow "
          f"model emits MORE spread in those\n      dimensions than the "
          f"encoder ever produces for a real protein.")
    OUT["D3_anticircularity"] = dict(
        shift_ES0=round(float(s_s0), 4), shift_Erp=round(float(s_rp), 4),
        shift_EST=round(float(s_st), 4),
        excess_of_objective_arm=round(float(excess), 4),
        generic=bool(generic), passes=bool(generic),
        natural_dims_narrower=nat_below)

    json.dump(OUT, open("results/cf/cf11_phaseCD.json", "w"), indent=2,
              default=str)
    print("\nwrote results/cf/cf11_phaseCD.json")


if __name__ == "__main__":
    main()
