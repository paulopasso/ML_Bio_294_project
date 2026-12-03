#!/usr/bin/env python
"""Joint usable-design yield: joins Agent 2's designability to Agent 5's chemistry.

U1 scTM_indexed >= 0.8 | U2 pLDDT >= 70 | U4 identity-free largest patch >= 6
U5 SAP_max in [0.143, 1.433].  U3 (per-protein geometry) PENDING Agent 6.

WARNING -- UNVERIFIED JOIN.  a5_b4.parquet keys rows by (arm, protein) while
a2_designability.parquet keys by (arm, seed, index, mpnn_i).  This script joins
them BY ORDER, assuming both are seed-major over the same 30 proteins.  That
assumption is exactly the class of indexing error this project has been bitten
by twice (the B4 RSA denominator, the nm/Angstrom field).  Agent 6 must verify
it against src_key before any number here is quoted.  Written by the
coordinator so the headline number exists on disk rather than only in a
transcript.
"""
import pandas as pd, numpy as np
from pathlib import Path

A5 = {"comb_i0": ("mpnn_highnoise", 0), "comb_i1": ("mpnn_highnoise", 1),
      "b4_i0": ("B4_mpnn", 0), "b4_i1": ("B4_mpnn", 1),
      "b0": ("B0_default", None), "high": ("highnoise_global_1.0", None)}
SAP_LO, SAP_HI, K = 0.143, 1.433, 6

# Expected physics per arm. Agent 2 found the arm STRING `B1_tuned_noise` had
# come to point at eta_z=1.5 after amendment 20 reassigned the letter B1 to
# eta_z=1.0 -- a label is not a safe join key once it has been reassigned. This
# script keys on strings for readability, so it asserts the physics instead:
# if an arm is ever renamed or re-pointed, this fails loudly rather than
# silently scoring the wrong population.
EXPECT_ETA_Z = {"mpnn_highnoise": 1.0, "B4_mpnn": 0.1,
                "B0_default": 0.1, "highnoise_global_1.0": 1.0}


def main():
    a5 = pd.read_parquet("results/a5_b4.parquet")
    a2 = pd.read_parquet("results/a2_designability.parquet")
    if "eta_z" in a2.columns:
        for arm, want in EXPECT_ETA_Z.items():
            got = sorted(a2[a2.arm == arm].eta_z.dropna().unique())
            if got and not (len(got) == 1 and abs(got[0] - want) < 1e-9):
                raise SystemExit(
                    f"ARM/PHYSICS MISMATCH: '{arm}' expected eta_z={want}, "
                    f"found {got}. An arm was renamed or re-pointed; fix the "
                    f"mapping rather than trusting the label.")
        print("arm/physics check: OK")
    rows = []
    for a5arm, (a2arm, mi) in A5.items():
        s = a5[a5.arm == a5arm]
        if (s.refiner == "faspr").any():
            s = s[s.refiner == "faspr"]
        q = a2[a2.arm == a2arm]
        if mi is not None and "mpnn_i" in q:
            q = q[q.mpnn_i == mi]
        if not (len(s) and len(q)):
            continue
        s = s.reset_index(drop=True)
        q = q.sort_values(["seed", "index"]).reset_index(drop=True)
        n = min(len(s), len(q))
        rows.append(pd.DataFrame({
            "arm": a5arm, "n_join": n,
            "U1": q.scTM_indexed[:n].values >= 0.8,
            "U2": q.plddt_mean[:n].values >= 70,
            "U4": s.largest_patch_free[:n].values >= K,
            "U5": ((s.sap_max[:n].values >= SAP_LO)
                   & (s.sap_max[:n].values <= SAP_HI)),
            "patch_free": s.largest_patch_free[:n].values,
            "sap_max": s.sap_max[:n].values,
            "scTM_indexed": q.scTM_indexed[:n].values}))
    M = pd.concat(rows, ignore_index=True)
    M["usable_1245"] = M.U1 & M.U2 & M.U4 & M.U5

    # protein-level bootstrap on the usable RATE (each row is one protein here)
    rng = np.random.default_rng(0)
    def ci(v, nb=4000):
        v = np.asarray(v, float)
        b = [rng.choice(v, len(v), replace=True).mean() for _ in range(nb)]
        return v.mean(), *np.percentile(b, [2.5, 97.5])

    tab = []
    for arm, g in M.groupby("arm"):
        m, lo, hi = ci(g.usable_1245)
        tab.append(dict(arm=arm, n=len(g), usable_n=int(g.usable_1245.sum()),
                        usable=m, lo=lo, hi=hi,
                        U1=g.U1.mean(), U2=g.U2.mean(), U4=g.U4.mean(),
                        U5=g.U5.mean(), patch_free=g.patch_free.mean(),
                        sap_max=g.sap_max.mean(),
                        scTM=g.scTM_indexed.mean()))
    for ref in ("crystal", "afdb"):
        s = a5[a5.arm == ref]
        if (s.refiner == "faspr").any():
            s = s[s.refiner == "faspr"]
        if not len(s):
            continue
        u = ((s.largest_patch_free >= K) & (s.sap_max >= SAP_LO)
             & (s.sap_max <= SAP_HI))
        m, lo, hi = ci(u)
        tab.append(dict(arm=f"{ref} (U4&U5 only, no refold)", n=len(s),
                        usable_n=int(u.sum()), usable=m, lo=lo, hi=hi,
                        U1=np.nan, U2=np.nan, U4=(s.largest_patch_free >= K).mean(),
                        U5=((s.sap_max >= SAP_LO) & (s.sap_max <= SAP_HI)).mean(),
                        patch_free=s.largest_patch_free.mean(),
                        sap_max=s.sap_max.mean(), scTM=np.nan))
    T = pd.DataFrame(tab).sort_values("usable", ascending=False)
    Path("results").mkdir(exist_ok=True)
    M.to_parquet("results/coord_joint_yield_rows.parquet", index=False)
    T.to_parquet("results/coord_joint_yield.parquet", index=False)
    print(T.round(4).to_string(index=False))
    print("\nU3 NOT APPLIED (pending Agent 6). JOIN IS BY ORDER, UNVERIFIED.")


if __name__ == "__main__":
    main()
