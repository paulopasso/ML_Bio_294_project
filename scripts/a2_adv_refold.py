"""Measure designability for the sequence-CHANGING adversary arms.

`results/a7_summary.parquet` carries scTM/pLDDT for scram_rand, scram_adv,
agg_F and agg_L with `inherited_quality=True`: they were assigned their
PARENT's refold scalars (scTM 0.9319, pLDDT 84.39, designable 0.867).

Inheritance is valid for the dup*/split* arms, whose sequence is unchanged and
whose coordinates alone are transformed -- ESMFold reads only the sequence, so
re-folding those would return bit-identical predictions (the same argument that
excused arm B2's repacking).

It is NOT valid here, because these four arms rewrite the sequence:
    scram_rand  109/128 residues moved (exact composition-preserving permutation of B0)
    scram_adv   118/128 moved
    agg_F        61 mutations -> 61 Phe of 128 (48%)
    agg_L        61 mutations -> 80 Leu of 128 (62%)
A 62%-leucine sequence cannot be credited with its parent's designability.

This matters beyond bookkeeping: "U1 and U2 are what exclude the nulls" is the
claim that makes U4/U5 meaningful, and it has never been measured. Inheritance
currently GRANTS the nulls a passing U1/U2. This script measures it.

Parent backbone verified: baseline / baseline_s1 / baseline_s2 in
results/correction_samples.npz, matched at every (seed, index).
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd

from scripts.a2_refold import (ESMFOLD_SLOTS, acquire_lock, compare, load_model,
                               refold, release_lock, PLDDT_CONFIDENT)
from scripts.a2_designability import decode_seq, U1_SCTM_INDEXED, U2_PLDDT

ADV_ARMS = ["scram_rand", "scram_adv", "agg_F", "agg_L"]
PARENT_KEYS = {0: "baseline", 1: "baseline_s1", 2: "baseline_s2"}
OUT = "results/a2_adv_designability.parquet"
DRY = "--dry" in sys.argv
SEEDS = [0]                      # overnight protocol: pilot arms are seed 0, n=10


def main():
    seqs = pd.read_parquet("results/a7_adv_seqs.parquet")
    z = np.load("results/correction_samples.npz")
    jobs = []
    for arm in ADV_ARMS:
        for seed in SEEDS:
            X = z[PARENT_KEYS[seed] + "_X"]          # (10, L, 37, 3) atom37
            aa = z[PARENT_KEYS[seed] + "_aa"]
            for i in range(X.shape[0]):
                r = seqs[(seqs.arm == arm) & (seqs.seed == seed)
                         & (seqs["index"] == i)]
                if not len(r):
                    continue
                q = r.seq.iloc[0]
                ref_ca = np.asarray(X[i][:, 1, :], dtype=np.float64)  # slot 1 = CA
                par = decode_seq(aa[i])
                assert len(q) == len(par) == ref_ca.shape[0], "length mismatch"
                jobs.append(dict(arm=arm, seed=seed, index=i, seq=q,
                                 parent_seq=par, ref_ca=ref_ca,
                                 n_mut=int(r.n_mut.iloc[0])))
    print(f"[a2-adv] {len(jobs)} jobs: " +
          ", ".join(f"{a}={sum(j['arm']==a for j in jobs)}" for a in ADV_ARMS))
    # sanity: composition vs parent, and Angstrom scale, BEFORE taking the lock
    for a in ADV_ARMS:
        j = next(x for x in jobs if x["arm"] == a)
        from collections import Counter
        perm = Counter(j["seq"]) == Counter(j["parent_seq"])
        span = float(np.ptp(j["ref_ca"], axis=0).max())
        print(f"[a2-adv] {a:11s} permutation_of_parent={perm}  "
              f"ref CA span {span:.1f} (Angstrom if ~20-60)")
    if DRY:
        print("[a2-adv] DRY RUN ok -- indexing verified, no model loaded")
        return
    rows = []
    if os.path.exists(OUT):
        rows = pd.read_parquet(OUT).to_dict("records")
        done = {(r["arm"], r["seed"], r["index"]) for r in rows}
        jobs = [j for j in jobs if (j["arm"], j["seed"], j["index"]) not in done]
        print(f"[a2-adv] resume: {len(rows)} scored, {len(jobs)} remaining")
    slot = acquire_lock("a2-adv", slots=ESMFOLD_SLOTS)
    try:
        load_model()
        for n, j in enumerate(jobs, 1):
            t = time.time()
            p = refold(j["seq"])
            c = compare(p["ca"], j["ref_ca"], pred_seq=j["seq"],
                        ref_seq=j["parent_seq"])
            row = dict(arm=j["arm"], seed=j["seed"], index=j["index"],
                       L=len(j["seq"]), n_mut=j["n_mut"],
                       scTM=c["tm"], scTM_indexed=c["tm_indexed"],
                       scRMSD=c["rmsd_aligned"], plddt_mean=p["plddt_mean"],
                       seconds=time.time() - t)
            row["U1"] = bool(row["scTM_indexed"] >= U1_SCTM_INDEXED)
            row["U2"] = bool(row["plddt_mean"] >= U2_PLDDT)
            rows.append(row)
            print(f"[a2-adv] {row['arm']} s{row['seed']} #{row['index']} "
                  f"scTM={row['scTM']:.3f} (idx {row['scTM_indexed']:.3f}) "
                  f"pLDDT={row['plddt_mean']:.1f} U1={row['U1']} U2={row['U2']} "
                  f"{row['seconds']:.1f}s  [{n}/{len(jobs)}]")
            pd.DataFrame(rows).to_parquet(OUT, index=False)
    finally:
        release_lock(slot)
    d = pd.DataFrame(rows)
    print("\n=== MEASURED vs INHERITED (inherited: scTM 0.932, pLDDT 84.4, pass 86.7%) ===")
    print(d.groupby("arm").agg(n=("scTM", "size"), scTM=("scTM", "mean"),
                               scTM_idx=("scTM_indexed", "mean"),
                               pLDDT=("plddt_mean", "mean"),
                               U1=("U1", "mean"), U2=("U2", "mean"),
                               both=("U1", lambda s: float((d.loc[s.index, "U1"]
                                     & d.loc[s.index, "U2"]).mean()))).round(3).to_string())


if __name__ == "__main__":
    main()
