#!/usr/bin/env python
"""AGENT 3: the shared parent-backbone manifest every redesign arm indexes.

Tonight's factorial ({B0, B1} parents x {no redesign, full MPNN+FASPR,
selective repair}) is only valid if every arm runs on the SAME parents. This
publishes `results/a3_parents.parquet` so Agents 4 and 5 can index parents
without guessing, and it VERIFIES rather than assumes that the populations are
the ones Agent 2 already refolded.

B1 was redesignated to eta_z = 1.0 by amendment 20 (Agent 3's pre-registered
reversal condition fired). Both parent arms therefore live on the canonical
bank `results/correction_samples.npz`:

    B0  eta_x 0.1 / eta_z 0.1   keys baseline, baseline_s1, baseline_s2
    B1  eta_x 0.1 / eta_z 1.0   keys noise_global_1.0{,_s1,_s2}

**The key name `noise_global_1.0` is misleading and is NOT a both-knobs arm.**
It sets `sc_scale_noise` on `local_latents` only; `bb_ca` stays at its 0.1
default. "global" there means "at all timesteps" (as opposed to the windowed
variant in `exp_correction_noise.py`), NOT "both knobs". Its true setting is
**eta_x = 0.1, eta_z = 1.0**. Every row here carries `eta_x` and `eta_z`
explicitly so the name never has to be interpreted, plus
`npz_key_note` recording this.

**NAMING HAZARD, read this before joining on arm name.** In
`results/a2_designability.parquet` the arm literally labelled
`B1_tuned_noise` is the OLD B1, eta_z = **1.5**, drawn from
`a3_samples.npz` (scTM 0.635). The NEW B1, eta_z = 1.0, appears there under
`highnoise_global_1.0` (scTM 0.791). Joining on the string "B1" gets the
retired arm. This manifest carries `a2_arm` so that join is explicit.

Verification performed (not assumed): per-protein Rg and CA-CA mean are
recomputed from the npz coordinates and matched against the values Agent 2
stored for the same (arm, seed, index) at 1e-3 tolerance. A SHA-256 over the
coordinate and aatype bytes is published per protein so any agent can prove it
is holding the same protein.

    .venv/bin/python scripts/a3_parents.py
"""
from __future__ import annotations

import hashlib
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
warnings.filterwarnings("ignore")

from laprot.constants import ATOM37_INDEX  # noqa: E402

RES = Path("results")
BANK = RES / "correction_samples.npz"
OUT = RES / "a3_parents.parquet"
iCA = ATOM37_INDEX["CA"]

# arm -> (eta_z, {seed: npz key prefix}, Agent 2's arm label for the same proteins)
PARENTS = {
    "B0": (0.1, {0: "baseline", 1: "baseline_s1", 2: "baseline_s2"},
           "B0_default"),
    "B1": (1.0, {0: "noise_global_1.0", 1: "noise_global_1.0_s1",
                 2: "noise_global_1.0_s2"}, "highnoise_global_1.0"),
}


def geom(X):
    ca = X[:, iCA]
    d = np.linalg.norm(np.diff(ca, axis=0), axis=-1)
    rg = float(np.sqrt(((ca - ca.mean(0)) ** 2).sum(1).mean()))
    return float(d.mean()), rg, rg / len(ca) ** 0.38


# Overnight additions, all on a3_samples.npz, generated at the canonical
# footing (same L, nsteps and n-per-seed as the canonical bank). `stage`
# distinguishes them so no arm's proteins are ever pooled across stages.
EXTRA = {
    "eta0.5":    (0.5, "bb0.1_lat0.5_FINAL",  "final"),
    "eta1.5_old":(1.5, "bb0.1_lat1.5_FINAL",  "final"),
    "B1_scaled": (1.0, "bb0.1_lat1_SCALED",   "final_scaled"),
    "B0_scaled": (0.1, "bb0.1_lat0.1_SCALED",  "final_scaled"),
    # The bit-identity probes. Same spec/seed/n/threads as the canonical seed-0
    # cells, so every protein is a bit-exact duplicate of one and is marked
    # `duplicate_of`. They are evidence, never parents -- stage says so.
    "B1_eqtest": (1.0, "bb0.1_lat1_EQ8",      "equivalence_test"),
    "B0_eqtest": (0.1, "bb0.1_lat0.1_EQ8",    "equivalence_test"),
    "eta2.0_pilot_only": (2.0, "bb0.1_lat2_PILOT", "pilot"),
    # NOTE: eta1.5_pilot is a BIT-EXACT DUPLICATE of eta1.5_old seed 0 -- same
    # spec, same seed, same n=10, so all 10 SHA-256 hashes match. Kept only as
    # a reproducibility record and marked `duplicate_of` so it can never be
    # pooled with eta1.5_old and double-count those 10 proteins.
    "eta1.5_pilot": (1.5, "bb0.1_lat1.5_PILOT", "pilot"),
}
A3 = RES / "a3_samples.npz"


def a3_rows():
    """Parents stored in this agent's own bank, keyed arm|L<len>|s<seed>."""
    if not A3.exists():
        return
    z = np.load(A3, allow_pickle=True)
    for arm, (eta, key, stage) in EXTRA.items():
        for f in sorted(k for k in z.files
                        if k.startswith(f"{key}|") and k.endswith("|X")):
            base = f[:-2]
            _, Lk, sk = base.split("|")
            X, A = z[f"{base}|X"], z[f"{base}|aa"]
            yield arm, eta, stage, int(Lk[1:]), int(sk[1:]), key, X, A


def main() -> None:
    z = np.load(BANK, allow_pickle=True)
    rows = []
    for arm, (eta, keys, a2arm) in PARENTS.items():
        for seed, k in keys.items():
            X, A = z[f"{k}_X"], z[f"{k}_aa"]
            for i in range(len(A)):
                cam, rg, rgn = geom(X[i])
                h = hashlib.sha256(
                    np.ascontiguousarray(X[i], dtype=np.float32).tobytes()
                    + np.ascontiguousarray(A[i], dtype=np.int64).tobytes()
                ).hexdigest()[:16]
                rows.append(dict(
                    arm=arm, eta_z=eta, eta_x=0.1, seed=seed, index=i,
                    bank="results/correction_samples.npz", stage="canonical",
                    npz_key_note=("'noise_global_1.0' = local_latents only, "
                                  "bb_ca at 0.1; 'global' means all timesteps, "
                                  "not both knobs")
                    if "noise_global" in k else "",
                    L=int(X[i].shape[0]), npz_key_X=f"{k}_X",
                    npz_key_aa=f"{k}_aa", a2_arm=a2arm,
                    protein=f"{arm}_s{seed}_{i:02d}",
                    ca_ca_mean=cam, rg=rg, rg_norm=rgn, sha256_16=h))
    for arm, eta, stage, Lv, seed, key, X, A in a3_rows():
        for i in range(len(A)):
            cam, rg, rgn = geom(X[i])
            h = hashlib.sha256(
                np.ascontiguousarray(X[i], dtype=np.float32).tobytes()
                + np.ascontiguousarray(A[i], dtype=np.int64).tobytes()
            ).hexdigest()[:16]
            rows.append(dict(
                arm=arm, eta_z=eta, eta_x=0.1, seed=seed, index=i,
                bank="results/a3_samples.npz", stage=stage, L=Lv,
                npz_key_note="",
                npz_key_X=f"{key}|L{Lv}|s{seed}|X",
                npz_key_aa=f"{key}|L{Lv}|s{seed}|aa", a2_arm="",
                protein=f"{arm}_s{seed}_{i:02d}",
                ca_ca_mean=cam, rg=rg, rg_norm=rgn, sha256_16=h))
    df = pd.DataFrame(rows)
    # alias the coordinator's name for this bank, and flag exact duplicates so
    # no pooled analysis counts the same protein twice
    df["alias"] = df.arm.map({"eta1.5_old": "etaz1.5_a3bank",
                              "B1_scaled": "etaz1.0_scaled",
                              "eta1.5_scaled": "etaz1.5_scaled"}).fillna("")
    seen = {}
    dup = []
    for h, arm, sd, ix in zip(df.sha256_16, df.arm, df.seed, df.index):
        prev = seen.get(h)
        dup.append("" if prev is None else prev)
        if prev is None:
            seen[h] = arm
    df["duplicate_of"] = dup

    # ---- verify the new generator reproduces the canonical banks ---------
    # The coordinator's question: do samples from a3_gen.py pool with the 30
    # per arm that Agent 2 has already refolded? Answered by regenerating
    # canonical seed 0 at a MATCHED batch (n=10) and thread count (OMP=8) and
    # differencing the coordinates. Recorded here so nobody has to re-ask.
    eqrep, eqcol = [], {}
    if A3.exists():
        za = np.load(A3, allow_pickle=True)
        for canon, eqkey, lbl in (
                ("noise_global_1.0", "bb0.1_lat1_EQ8|L128|s0", "eta_z=1.0"),
                ("baseline", "bb0.1_lat0.1_EQ8|L128|s0", "eta_z=0.1")):
            if f"{eqkey}|X" not in za.files:
                eqrep.append(f"  {lbl}: equivalence test not yet generated")
                continue
            cX, aX = z[f"{canon}_X"], za[f"{eqkey}|X"]
            cA, aA = z[f"{canon}_aa"], za[f"{eqkey}|aa"]
            n = min(len(cX), len(aX))
            mx = float(np.abs(cX[:n] - aX[:n]).max())
            aaok = bool((cA[:n] == aA[:n]).all())
            eqrep.append(
                f"  {lbl}: n={n} matched batch, max|bank-new| = {mx:.6g}, "
                f"aatype identical = {aaok}  -> "
                f"{'BIT-EXACT, SAFE TO POOL' if mx == 0.0 and aaok else 'DIFFERS'}")
            eqcol[round(float(0.1 if canon == 'baseline' else 1.0), 2)] = mx
    # stamp the measured difference on every row of the arms it licenses
    df["max_abs_diff_vs_canonical"] = [
        eqcol.get(round(float(e), 2), np.nan) if st in ("final_scaled", "canonical")
        else np.nan for e, st in zip(df.eta_z, df.stage)]

    # ---- verify against what Agent 2 actually refolded --------------------
    a2p = RES / "a2_designability.parquet"
    report = []
    if a2p.exists():
        a2 = pd.read_parquet(a2p)
        for arm, (eta, keys, a2arm) in PARENTS.items():
            g2 = a2[a2.arm == a2arm]
            mine = df[df.arm == arm]
            if not len(g2):
                report.append(f"  {arm}: NOT FOUND in Agent 2's parquet as {a2arm!r}")
                continue
            m = mine.merge(g2[["seed", "index", "gen_rg", "gen_ca_ca_mean",
                               "scTM_indexed", "plddt_mean"]],
                           on=["seed", "index"], how="inner")
            drg = np.abs(m.rg - m.gen_rg).max()
            dca = np.abs(m.ca_ca_mean - m.gen_ca_ca_mean).max()
            ok = (len(m) == len(mine)) and drg < 1e-3 and dca < 1e-3
            report.append(
                f"  {arm} (eta_z={eta}) vs a2 arm {a2arm!r}: matched {len(m)}/"
                f"{len(mine)}, max|dRg|={drg:.2e}, max|dCA-CA|={dca:.2e}  "
                f"-> {'IDENTICAL POPULATION' if ok else 'MISMATCH'}")
            if ok:
                report.append(f"      a2 scTM_indexed mean {m.scTM_indexed.mean():.3f},"
                              f" pLDDT {m.plddt_mean.mean():.1f}")
    df.to_parquet(OUT, index=False)
    print(f"wrote {OUT}: {len(df)} parents\n")
    print(df.groupby(["arm", "eta_z", "stage", "L"]).size().to_string())
    d = df[df.duplicate_of != ""]
    if len(d):
        print(f"\n  {len(d)} rows are bit-exact duplicates of an earlier arm "
              f"(marked `duplicate_of`); exclude them from pooled counts:")
        print("   " + d.groupby(["arm", "duplicate_of"]).size().to_string()
              .replace("\n", "\n   "))
    uniq = df[df.duplicate_of == ""]
    print(f"\n  UNIQUE parents by eta_z: "
          f"{uniq.groupby('eta_z').size().to_dict()}")
    print("\n=== EQUIVALENCE: does a3_gen.py reproduce the canonical banks? ===")
    print("\n".join(eqrep) or "  (no test present)")
    print("\n=== POOLED PARENT COUNTS (canonical + final_scaled, "
          "duplicates excluded) ===")
    pool = uniq[uniq.stage.isin(["canonical", "final_scaled"])]
    pc = pool.groupby("eta_z").size()
    for eta, n in pc.items():
        flag = "" if n >= 113 else f"  ({113 - n} short of 113)"
        print(f"  eta_z={eta}: n={n}{flag}")
    # The two headline arms must be compared at EQUAL n: an unequal split
    # reintroduces the count confound the night was spent removing. Whatever
    # the banks hold when we stop, the usable paired analysis is the smaller
    # of the two, so publish that number rather than leave it to be inferred.
    pair = [pc.get(0.1, 0), pc.get(1.0, 0)]
    print(f"\n  MATCHED PAIRED n (use this, = min of the two arms): "
          f"{min(pair)}  [eta_z=0.1: {pair[0]}, eta_z=1.0: {pair[1]}]")
    if pair[0] != pair[1]:
        print(f"  -> arms are UNEQUAL by {abs(pair[0]-pair[1])}; truncate the "
              f"longer arm to {min(pair)} per arm, dropping the highest seeds, "
              f"rather than comparing {pair[0]} against {pair[1]}.")

    print("\n=== VERIFICATION against results/a2_designability.parquet ===")
    print("\n".join(report))
    print("\n=== NAMING HAZARD ===")
    print("  a2 arm 'B1_tuned_noise' is the RETIRED B1 (eta_z=1.5, a3_samples).")
    print("  The CURRENT B1 (eta_z=1.0) is a2 arm 'highnoise_global_1.0'.")
    print("  Join on this manifest's (arm, seed, index) or a2_arm, never on 'B1'.")
    print("\n=== how to load a parent ===")
    print("  z = np.load('results/correction_samples.npz', allow_pickle=True)")
    print("  X = z[row.npz_key_X][row.index]   # (L, 37, 3) Angstrom")
    print("  aa = z[row.npz_key_aa][row.index] # (L,) aatype, LD1's OWN sequence")


if __name__ == "__main__":
    main()
