"""Recompute the anchor comparison on ESMFold structures, repacked with FASPR.

Pairs each folded structure with its OWN generated backbone (same sample), so
the delta is attributable to the backbone rather than to sample selection.
"""
from __future__ import annotations
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import a5_sap as SAP
from a4_sulfur import MASKS, apolar_areas, BB
from laprot.constants import AA3, THREE_TO_ONE, AA_INDEX
RES = HERE.parent / "results"

zc = np.load(RES / "correction_samples.npz")
za = np.load(RES / "a3_samples.npz", allow_pickle=True)
mp = pd.read_parquet(RES / "a2_mpnn_seqs.parquet")
rep = pd.read_parquet(RES / "a4_repair.parquet")

# (arm, pred file, key->(seed,index,seqfn, genfn))
def seq_rep(seed, i):
    r = rep[(rep.arm == "rep_hyd6") & (rep.rep == 0) & (rep.seed == seed)
            & (rep["index"] == i)]
    return None if not len(r) else r.iloc[0].seq
def seq_mpnnhigh(seed, i):
    t = f"mpnn_highnoise_s{seed}_{i:02d}"
    r = mp[(mp.arm == "mpnn_highnoise") & (mp.tag == t) & (mp.mpnn_i == 0)]
    return None if not len(r) else r.iloc[0].seq
HB = {0: "noise_global_1.0", 1: "noise_global_1.0_s1", 2: "noise_global_1.0_s2"}
B0 = {0: "baseline", 1: "baseline_s1", 2: "baseline_s2"}
def gen_high(seed, i):
    return zc[f"{HB[seed]}_X"][i], zc[f"{HB[seed]}_aa"][i].astype(int)
def gen_b0(seed, i):
    return zc[f"{B0[seed]}_X"][i], zc[f"{B0[seed]}_aa"][i].astype(int)
SC = "bb0.1_lat1_SCALED|L128|s3"
def gen_knob3(seed, i):
    return za[f"{SC}|X"][i], za[f"{SC}|aa"][i].astype(int)
def seq_from_aa(aa):
    return "".join(THREE_TO_ONE[AA3[int(x)]] for x in aa)

ARMS = [
    ("rep_hyd6",  "a2_pred_rep_hyd6",             seq_rep,       gen_high),
    ("mpnn_high", "a2_pred_mpnn_highnoise",       seq_mpnnhigh,  gen_high),
    ("ld1_b0",    "a2_pred_B0_default",           None,          gen_b0),
    ("ld1_high",  "a2_pred_highnoise_global_1_0", None,          gen_knob3),
]
rows = []
for arm, pf, seqfn, genfn in ARMS:
    z = np.load(RES / f"{pf}.npz", allow_pickle=True)
    keys = sorted({k.split("|")[0] for k in z.files})
    for key in keys:
        parts = key.split("_")
        seed = int(parts[0][1:]); i = int(parts[1])
        Xp = np.asarray(z[f"{key}|atom37"], dtype=np.float64)
        Mp = np.asarray(z[f"{key}|mask"], dtype=bool)
        pl = float(np.asarray(z[f"{key}|plddt"]).mean())
        try:
            Xg, aag = genfn(seed, i)
        except Exception:
            continue
        Xg = np.asarray(Xg, dtype=np.float64)
        seq = seqfn(seed, i) if seqfn is not None else seq_from_aa(aag)
        if seq is None:
            continue
        aa = np.array([AA_INDEX.get(AA3[int(x)], 20) for x in
                       [list(THREE_TO_ONE.keys()) and 0]]) if False else None
        r = dict(arm=arm, seed=seed, index=i, plddt=pl, L=len(seq))
        # (1) ESMFold's own side chains, as predicted
        try:
            ar, _ = apolar_areas(Xp, Mp, np.array(
                [list(AA3).index(k) if False else 0 for k in [0]]) if False
                else np.array([AA_INDEX.get(AA3[j], 20) for j in range(1)]) if False
                else np.array([0]), "x")
        except Exception:
            pass
        # build aa index array from seq
        from laprot.encoder import _add_paths; _add_paths()
        from openfold.np import residue_constants as rc
        aai = np.array([rc.restype_order.get(c, 20) for c in seq])
        ar_raw, _ = apolar_areas(Xp, Mp, aai, f"a4fa_raw_{arm}_{seed}_{i}")
        for k, v in ar_raw.items():
            r[f"raw_{k}"] = v / len(seq)
        # (2) FASPR repack of the PREDICTED backbone, same sequence
        ambb = np.zeros((Xp.shape[0], 37), dtype=bool); ambb[:, BB] = True
        Yp, Myp, aayp = SAP.faspr_with_seq(Xp, ambb, aai, seq,
                                           f"a4fa_fold_{arm}_{seed}_{i}")
        if Yp is None:
            continue
        assert seq_from_aa(aayp) == seq
        ar_f, _ = apolar_areas(Yp, Myp, aayp, f"a4fa_f_{arm}_{seed}_{i}")
        for k, v in ar_f.items():
            r[f"fold_{k}"] = v / len(seq)
        # (3) FASPR repack of the GENERATED backbone, same sequence
        amg = np.zeros((Xg.shape[0], 37), dtype=bool); amg[:, BB] = True
        Yg, Myg, aayg = SAP.faspr_with_seq(Xg, amg, aai, seq,
                                           f"a4fa_gen_{arm}_{seed}_{i}")
        if Yg is None:
            continue
        ar_g, _ = apolar_areas(Yg, Myg, aayg, f"a4fa_g_{arm}_{seed}_{i}")
        for k, v in ar_g.items():
            r[f"gen_{k}"] = v / len(seq)
        rows.append(r)
        if len(rows) % 10 == 0:
            print(f"  {len(rows)}", flush=True)

d = pd.DataFrame(rows)
d.to_parquet(RES / "a4_folded_area.parquet", index=False)
print(f"\nwrote a4_folded_area.parquet n={len(d)}")
print(d.groupby("arm").agg(n=("index", "size"), plddt=("plddt", "mean"),
                           gen=("gen_area_C+S", "mean"),
                           fold=("fold_area_C+S", "mean"),
                           raw=("raw_area_C+S", "mean")).round(3).to_string())
