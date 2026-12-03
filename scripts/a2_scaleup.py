"""Scale-up refolds driven by Agent 3's parent manifest.

The parents do NOT all live in correction_samples.npz. `results/a3_parents.parquet`
carries, per row, the bank to open (`bank`) and the key within it (`npz_key_X`,
`npz_key_aa`). The addressing contract is:

    (row.bank, row.npz_key_X, row["index"])

so this generalises the parent loader the same way run_b4 was generalised to a
per-arm sequence file. Banks are opened once and cached by path.

Pooling canonical and final_scaled rows into one arm is safe because Agent 3
verified bit-identity on BOTH arms (max|bank - new| = 0.0, aatype identical,
10/10 sha256 match, matched batch). This script ASSERTS that per row from
`max_abs_diff_vs_canonical` rather than trusting a relay.

Joins are on (eta_z, stage, seed) via `a2_arm`, never on `arm` name: Agent 3
found the canonical noise_global_1.0 cell maps onto the arm name `bb0.1_lat1`,
which already holds an unrelated n=8 exploratory cell. The name collides across
stages; the stage does not.

Equal n is taken from the manifest, not computed: the longer arm is truncated to
min(n) by dropping the highest seeds, so a lopsided comparison cannot happen by
omission.
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd

from scripts.a2_refold import (ESMFOLD_SLOTS, acquire_lock, compare, load_model,
                               refold, release_lock, ref_atom37_mask, allatom_rmsd,
                               PLDDT_CONFIDENT)
from scripts.a2_designability import (AA1, KIND_CODESIGN, OUT, U1_SCTM_INDEXED,
                                      U2_PLDDT, decode_seq, gen_geometry,
                                      _save_preds)

MANIFEST = "results/a3_parents.parquet"
ARMS = {"B0": "B0_default", "B0_scaled": "B0_default",
        "B1": "highnoise_global_1.0", "B1_scaled": "highnoise_global_1.0"}
STAGES = ("canonical", "final_scaled")
DRY = "--dry" in sys.argv
# --prefold refolds the LONGER arm's surplus rows too. Agent 3 delivers the arms
# unevenly, and I am the serial bottleneck, so folding the surplus now converts
# future slot time into idle time spent. ANALYSIS still uses the matched n -- the
# surplus simply sits in the parquet until its partner lands.
PREFOLD = "--prefold" in sys.argv
_BANKS = {}


def bank(path):
    if path not in _BANKS:
        _BANKS[path] = np.load(path)
        print(f"[a2-su] opened bank {path}", flush=True)
    return _BANKS[path]


def jobs():
    m = pd.read_parquet(MANIFEST)
    m = m[m.arm.isin(ARMS) & m.stage.isin(STAGES)].copy()
    m["a2"] = m.arm.map(ARMS)
    # provenance gate: never pool a row Agent 3 could not prove bit-identical
    bad = m[m.max_abs_diff_vs_canonical.notna()
            & (m.max_abs_diff_vs_canonical != 0.0)]
    if len(bad):
        raise RuntimeError(f"{len(bad)} rows are not bit-identical to canonical; "
                           "refusing to pool them")
    # Only `duplicate_of` marks a duplicate. `alias` is an alternative NAME
    # (B1_scaled carries alias "etaz1.0_scaled"); filtering on it silently
    # deleted the entire B1 scaled arm, and the matched-n guard below then HID
    # that by truncating B0 back to 30 instead of complaining. Guards that
    # equalise must not be able to mask a missing arm.
    m = m[m.duplicate_of.fillna("") == ""]
    # equal n, enforced by truncating the longer arm's highest seeds
    counts = m.groupby("a2").size()
    per_stage = m.groupby(["a2", "stage"]).size().unstack(fill_value=0)
    if counts.nunique() != 1:
        print("[a2-su] WARNING: arms are NOT equal before truncation -- "
              "check for a stage missing from one arm:", flush=True)
        print(per_stage.to_string(), flush=True)
    n_match = int(counts.min())
    keep = []
    for a2, g in m.groupby("a2"):
        g = g.sort_values(["seed", "index"])
        keep.append(g if PREFOLD else g.head(n_match))
        if len(g) > n_match:
            print(f"[a2-su] {a2}: {len(g)} rows vs matched {n_match} -- "
                  + ("PREFOLDING the surplus; analysis still uses the matched n"
                     if PREFOLD else
                     "truncating (dropping highest seeds) to keep it matched"))
    m = pd.concat(keep)
    print(f"[a2-su] MATCHED PAIRED n = {n_match} per arm; "
          f"{len(m)} rows across {m.a2.nunique()} arms")
    print(m.groupby(["a2", "stage"]).size().to_string())
    return m, n_match


def main():
    m, n_match = jobs()
    rows = pd.read_parquet(OUT).to_dict("records") if os.path.exists(OUT) else []
    done = {(r["arm"], r["seed"], r["index"]) for r in rows}
    todo = [r for _, r in m.iterrows() if (r["a2"], r["seed"], r["index"]) not in done]
    print(f"[a2-su] {len(m) - len(todo)} already scored, {len(todo)} to refold")
    # verify addressing for EVERY job before taking the lock
    for r in todo:
        z = bank(r["bank"])
        X, aa = z[r["npz_key_X"]], z[r["npz_key_aa"]]
        i = int(r["index"])
        assert i < X.shape[0], f"index {i} out of range for {r['npz_key_X']}"
        assert X.shape[1] == int(r["L"]) and aa.shape[1] == int(r["L"])
    print(f"[a2-su] addressing verified: {len(todo)}/{len(todo)} rows resolve")
    if DRY:
        r = todo[0] if todo else None
        if r is not None:
            z = bank(r["bank"]); X = z[r["npz_key_X"]]
            ca = X[int(r["index"])][:, 1, :]
            print(f"[a2-su] sample {r['a2']} s{r['seed']} #{r['index']}: "
                  f"{r['npz_key_X']} shape {X.shape}, CA span "
                  f"{float(np.ptp(ca, axis=0).max()):.1f} (Angstrom if ~20-60)")
            print(f"[a2-su] seq[:40] {decode_seq(z[r['npz_key_aa']][int(r['index'])])[:40]}")
        print("[a2-su] DRY RUN ok"); return
    # interleave arms by seed so a crash leaves the comparison matched, not lopsided
    todo.sort(key=lambda r: (int(r["seed"]), int(r["index"]), r["a2"]))
    stores = {}
    slot = acquire_lock("a2-scaleup", slots=ESMFOLD_SLOTS)
    try:
        load_model()
        for n, r in enumerate(todo, 1):
            z = bank(r["bank"]); i = int(r["index"])
            X = np.asarray(z[r["npz_key_X"]][i], dtype=np.float64)
            seq = decode_seq(z[r["npz_key_aa"]][i])
            t = time.time()
            p = refold(seq)
            c = compare(p["ca"], X[:, 1, :], pred_seq=seq, ref_seq=seq)
            aa_r, aa_n = allatom_rmsd(
                p["atom_coords"], p["atom_mask"], X,
                ref_atom37_mask([AA1.index(x) if x in AA1 else 20 for x in seq]))
            row = {"arm": r["a2"], "seed": int(r["seed"]), "index": i,
                   "L": len(seq), "scTM": c["tm"], "scRMSD": c["rmsd_full"],
                   "plddt_mean": p["plddt_mean"], "seconds": time.time() - t,
                   "scTM_indexed": c["tm_indexed"],
                   "scRMSD_aligned": c["rmsd_aligned"], "ptm": p.get("ptm"),
                   "confident": bool(p["plddt_mean"] >= PLDDT_CONFIDENT),
                   "src_key": r["npz_key_X"], "bank": r["bank"],
                   "stage": r["stage"], "sha256_16": r["sha256_16"],
                   "eta_z": r["eta_z"], "eta_x": r["eta_x"],
                   "metric_kind": KIND_CODESIGN,
                   "scRMSD_allatom_codesign": aa_r, "allatom_n": aa_n,
                   "codesign_laproteina": (aa_r is not None and aa_r < 2.0),
                   "U1": bool(c["tm_indexed"] is not None
                              and c["tm_indexed"] >= U1_SCTM_INDEXED),
                   "U2": bool(p["plddt_mean"] >= U2_PLDDT),
                   **gen_geometry(X)}
            rows.append(row)
            tag = f"s{row['seed']}_{i:02d}"
            st = stores.setdefault(row["arm"], {})
            st[f"{tag}|atom37"] = p["atom_coords"].astype(np.float32)
            st[f"{tag}|mask"] = p["atom_mask"]
            st[f"{tag}|plddt"] = p["plddt"].astype(np.float32)
            print(f"[a2-su] {row['arm']} s{row['seed']} #{i} [{row['stage']}] "
                  f"scTM={row['scTM']:.3f} (idx {row['scTM_indexed']:.3f}) "
                  f"pLDDT={row['plddt_mean']:.1f} U1={row['U1']} U2={row['U2']} "
                  f"{row['seconds']:.1f}s  [{n}/{len(todo)}]", flush=True)
            pd.DataFrame(rows).to_parquet(OUT)
            if len(st) % 30 == 0:
                _save_preds(row["arm"], st, quiet=True)
    finally:
        for a, st in stores.items():
            _save_preds(a, st)
        release_lock(slot)
    d = pd.DataFrame(rows)
    d = d[d.arm.isin(set(ARMS.values()))]
    print("\n=== scaled arms ===")
    print(d.groupby("arm").agg(n=("scTM", "size"), scTM=("scTM", "mean"),
                               idx=("scTM_indexed", "mean"),
                               U1=("U1", "mean"), U2=("U2", "mean")).round(4).to_string())


if __name__ == "__main__":
    main()
