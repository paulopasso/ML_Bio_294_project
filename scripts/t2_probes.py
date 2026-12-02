#!/usr/bin/env python
"""T2: fit probes on per-residue latents and construct the edit directions.

Writes `results/probes/metrics.json`, `results/probes/directions.json`, and
`reports/T2_probes.md`.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from latentrot import probes as P
from latentrot.io import git_sha

FRAMES = ("global", "canonical")


def chain_split(chains, fit_fraction: float, seed: int) -> dict:
    """Deterministic chain-level fit/test split.

    Directions are fitted on the fit chains only, so T3's headline number is
    already an out-of-domain transfer result rather than an in-sample one.
    T6 step 1 then compares the two directly by steering both splits. The
    assignment is a hash of the chain name with the seed, so it is stable
    across reruns and independent of row order.
    """
    import hashlib
    out = {}
    for c in sorted(set(chains)):
        h = hashlib.sha256(f"{seed}:{c}".encode()).digest()
        v = int.from_bytes(h[:8], "big") / 2 ** 64
        out[c] = "fit" if v < fit_fraction else "test"
    return out


def load_cache(cache_dir: str, types) -> pd.DataFrame:
    """One row per cached target residue, with both framings of its latent."""
    rows = []
    for f in sorted(Path(cache_dir).glob("*.npz")):
        d = np.load(f, allow_pickle=True)
        tgt = np.flatnonzero(d["target"])
        resname = d["resname"].astype(str)
        for i in tgt:
            if resname[i] not in types:
                continue
            rows.append(dict(
                chain=f.stem, resi=int(i), aa3=resname[i],
                rsa=float(d["rsa"][i]), ss3=str(d["ss3"][i]),
                z=d["z"][i], z_canon=d["z_canon"][i],
                z_sample=d["z_sample"][i], z_canon_sample=d["z_canon_sample"][i],
            ))
    return pd.DataFrame(rows)


def stratum_labels(df: pd.DataFrame) -> np.ndarray:
    """burial x secondary structure, the strata T2 step 5 and T6 step 2 use."""
    burial = np.where(df.rsa < 0.1, "buried",
                      np.where(df.rsa < 0.35, "intermediate", "exposed"))
    return np.array([f"{b}:{s}" for b, s in zip(burial, df.ss3)]), burial


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default="cache/latents")
    p.add_argument("--ceiling", default="results/ceiling.parquet")
    p.add_argument("--identity-canon", default="cache/identity_canon.npz")
    p.add_argument("--aa", default="LEU")
    p.add_argument("--types", nargs="*", default=["LEU", "VAL", "MET"])
    p.add_argument("--penalties", nargs="*", type=float,
                   default=[0.1, 1.0, 10.0, 100.0])
    p.add_argument("--fit-fraction", type=float, default=0.6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/probes")
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ceil = pd.read_parquet(a.ceiling)
    cache = load_cache(a.cache, set(a.types))

    # attach native rotamer labels from the ceiling table (one source of truth)
    key = ceil.assign(chain=ceil.pdb_id + "_" + ceil.chain)[
        ["chain", "resi", "native_rotamer", "native_bin", "chi1_native",
         "chi2_native", "native_aa"]]
    cache = cache.merge(key, on=["chain", "resi"], how="inner")
    cache = cache[cache.native_rotamer != ""].reset_index(drop=True)
    strata, burial = stratum_labels(cache)
    cache["stratum"] = strata
    cache["burial"] = burial
    split = chain_split(cache.chain, a.fit_fraction, a.seed)
    cache["split"] = cache.chain.map(split)
    fit = cache[cache.split == "fit"].reset_index(drop=True)

    report: dict = dict(seed=a.seed, git_sha=git_sha(), args=vars(a),
                        z_source="mean  (encoder posterior mean; "
                                 "upstream predict_step uses the sample, see "
                                 "docs/API_NOTES.md section 3)",
                        n_residues=int(len(cache)),
                        n_chains=int(cache.chain.nunique()),
                        split=dict(
                            fit_fraction=a.fit_fraction,
                            n_chains_fit=int((cache.split == "fit").sum() > 0)
                            and int(cache[cache.split == "fit"].chain.nunique()),
                            n_chains_test=int(cache[cache.split == "test"].chain.nunique()),
                            n_residues_fit=int((cache.split == "fit").sum()),
                            n_residues_test=int((cache.split == "test").sum()),
                            note="directions are fitted on the fit chains only; "
                                 "T3 steers test chains, so its headline rate is "
                                 "out-of-domain"))

    # ------------------------------------------------------------ 2. rotamer
    report["rotamer_probe"] = {}
    sub = fit[fit.aa3 == a.aa].reset_index(drop=True)
    y = sub.native_rotamer.to_numpy()
    g = sub.chain.to_numpy()
    labels = sorted(set(y))
    report["rotamer_probe"]["classes"] = labels
    report["rotamer_probe"]["class_counts"] = {
        k: int((y == k).sum()) for k in labels}
    report["rotamer_probe"]["majority_baseline"] = P.majority_baseline(y)

    for frame, col in (("global", "z"), ("canonical", "z_canon")):
        X = np.stack(sub[col].to_numpy())
        ok = np.isfinite(X).all(1)
        pred, _ = P.grouped_fit_predict(X[ok], y[ok], g[ok], P.linear_probe(a.seed))
        lin = P.probe_report(y[ok], pred, labels)
        predm, _ = P.grouped_fit_predict(X[ok], y[ok], g[ok], P.mlp_probe(a.seed))
        mlp = P.probe_report(y[ok], predm, labels)
        shuf = P.shuffled_baseline(X[ok], y[ok], g[ok], a.seed, n_perm=10)
        report["rotamer_probe"][frame] = dict(
            n_used=int(ok.sum()), linear=lin, mlp=mlp, shuffled=shuf,
            linear_minus_mlp_balacc=lin["balanced_accuracy"] - mlp["balanced_accuracy"])
        print(f"  rotamer {frame:9s}: linear bal-acc {lin['balanced_accuracy']:.3f}  "
              f"MLP {mlp['balanced_accuracy']:.3f}  "
              f"shuffled {shuf['balanced_accuracy_mean']:.3f}")

    # ----------------------------------------------------------- 3. identity
    report["identity_probe"] = {}
    W = {}
    # global frame: every residue in every cached chain
    Zg, aag, gg = [], [], []
    for f in sorted(Path(a.cache).glob("*.npz")):
        if split.get(f.stem) != "fit":
            continue
        d = np.load(f, allow_pickle=True)
        Zg.append(d["z"])
        aag.append(d["resname"].astype(str))
        gg.append(np.full(len(d["z"]), f.stem))
    Zg = np.concatenate(Zg)
    aag = np.concatenate(aag)
    gg = np.concatenate(gg)
    rep, Wg, bg, scg, clsg = P.fit_identity_probe(Zg, aag, gg, a.seed)
    report["identity_probe"]["global"] = dict(
        n=int(len(aag)), accuracy=rep["accuracy"],
        balanced_accuracy=rep["balanced_accuracy"],
        per_class_recall=rep["per_class_recall"])
    # weights in RAW latent units, so a direction built from them is a
    # direction in the space the edit actually happens in
    W["global"] = (Wg / scg.scale_, clsg)
    print(f"  identity global:    acc {rep['accuracy']:.4f}")

    if Path(a.identity_canon).exists():
        d = np.load(a.identity_canon, allow_pickle=True)
        ch_ic = d["chain"].astype(str)
        keep_ic = np.array([split.get(c, "test") == "fit" for c in ch_ic])
        if keep_ic.sum() < 200:          # too few fit-split rows to fit 20 classes
            keep_ic = np.ones(len(ch_ic), bool)
            report["identity_probe"] = dict(
                note="canonical identity probe used all sampled chains: the "
                     "fit-split subset held under 200 rows",
                **report["identity_probe"])
        rep2, Wc, bc, scc, clsc = P.fit_identity_probe(
            d["z_canon"][keep_ic], d["aa3"].astype(str)[keep_ic],
            ch_ic[keep_ic], a.seed)
        report["identity_probe"]["canonical"] = dict(
            n=int(len(d["aa3"])), accuracy=rep2["accuracy"],
            balanced_accuracy=rep2["balanced_accuracy"],
            per_class_recall=rep2["per_class_recall"])
        W["canonical"] = (Wc / scc.scale_, clsc)
        print(f"  identity canonical: acc {rep2['accuracy']:.4f}")
    else:
        print(f"  !! {a.identity_canon} missing: canonical-frame orthogonalisation "
              "cannot be built; run scripts/t2_identity_canon.py")

    # ------------------------------------------------- 4. null space + directions
    report["null_space"] = {}
    directions = []
    for frame, col in (("global", "z"), ("canonical", "z_canon")):
        if frame not in W:
            continue
        Wf, clsf = W[frame]
        ns = P.null_space_report(Wf, clsf, a.aa)
        report["null_space"][frame] = {k: v for k, v in ns.items()
                                       if k != "null_basis"}
        report["null_space"][frame]["null_basis_shape"] = list(
            np.array(ns["null_basis"]).shape)
        print(f"  null space {frame}: dim {ns['null_dim']} of {ns['latent_dim']} "
              f"(identity contrast rank {ns['rank']})")

        X = np.stack(sub[col].to_numpy())
        ok = np.isfinite(X).all(1)
        Xf, yf = X[ok], y[ok]
        counts = {k: int((yf == k).sum()) for k in set(yf)}
        pairs = [(s, t) for s in counts for t in counts
                 if s != t and counts[s] >= 25 and counts[t] >= 25]

        for src, dst in pairs:
            base = dict(aa=a.aa, frame=frame, source_rotamer=src,
                        target_rotamer=dst)
            d_mean, meta = P.mean_diff_direction(Xf, yf, src, dst)
            if d_mean is None:
                continue
            std_norm = P.direction_norm_in_std(d_mean, Xf)
            dose = P.dose_scale(Xf)
            directions.append(dict(
                direction_id=f"d_raw_mean:{src}->{dst}", kind="d_raw_mean",
                direction=d_mean.tolist(), norm_in_std=std_norm,
                latent_scale=dose, std_along=float(np.std(Xf @ d_mean)),
                n_fit=int(len(Xf)), **base, **meta))

            d_log, meta2 = P.logit_diff_direction(Xf, yf, src, dst, a.seed)
            if d_log is not None:
                directions.append(dict(
                    direction_id=f"d_raw_logit:{src}->{dst}", kind="d_raw_logit",
                    direction=d_log.tolist(),
                    norm_in_std=P.direction_norm_in_std(d_log, Xf),
                    latent_scale=dose, std_along=float(np.std(Xf @ d_log)),
                    n_fit=int(len(Xf)), **base, raw_norm=meta2["raw_norm"]))

            d_orth, meta3 = P.orth_direction(d_mean, ns["null_basis"])
            if d_orth is not None:
                directions.append(dict(
                    direction_id=f"d_orth:{src}->{dst}", kind="d_orth",
                    direction=d_orth.tolist(),
                    norm_in_std=P.direction_norm_in_std(d_orth, Xf),
                    latent_scale=dose, std_along=float(np.std(Xf @ d_orth)),
                    n_fit=int(len(Xf)), **base, **meta3))
            else:
                base.setdefault("notes", meta3.get("reason"))

            for w in a.penalties:
                d_soft, meta4 = P.soft_direction(Xf, yf, src, dst, Wf, clsf,
                                                 a.aa, w, a.seed)
                if d_soft is None:
                    continue
                directions.append(dict(
                    direction_id=f"d_soft_{w:g}:{src}->{dst}", kind="d_soft",
                    direction=d_soft.tolist(),
                    norm_in_std=P.direction_norm_in_std(d_soft, Xf),
                    latent_scale=dose, std_along=float(np.std(Xf @ d_soft)),
                    n_fit=int(len(Xf)), **base, **meta4))

    # --------------------------------------------------------- 5. locality
    report["locality"] = {}
    for frame, col in (("global", "z"), ("canonical", "z_canon")):
        X = np.stack(sub[col].to_numpy())
        ok = np.isfinite(X).all(1)
        counts = {k: int((y[ok] == k).sum()) for k in set(y[ok])}
        top = sorted(counts, key=counts.get, reverse=True)[:2]
        if len(top) < 2:
            continue
        st = P.stratum_directions(X[ok], y[ok], sub.stratum.to_numpy()[ok],
                                  top[0], top[1])
        st2 = P.stratum_directions(X[ok], y[ok], sub.burial.to_numpy()[ok],
                                   top[0], top[1])
        report["locality"][frame] = dict(
            pair=f"{top[0]}->{top[1]}",
            by_burial_x_ss={k: dict(n=v["n"], cos_with_global=v["cos_with_global"])
                            for k, v in st["strata"].items()},
            pairwise_cosine_burial_x_ss=st["pairwise_cosine"],
            by_burial={k: dict(n=v["n"], cos_with_global=v["cos_with_global"])
                       for k, v in st2["strata"].items()},
            pairwise_cosine_burial=st2["pairwise_cosine"])
        (out / f"stratum_directions_{frame}.json").write_text(
            json.dumps({"burial_x_ss": st, "burial": st2}, indent=1))

    # also fit directions for the other residue types T6 needs
    report["other_types"] = {}
    for t in a.types:
        if t == a.aa:
            continue
        s2 = fit[fit.aa3 == t].reset_index(drop=True)
        if not len(s2):
            continue
        y2 = s2.native_rotamer.to_numpy()
        counts = {k: int((y2 == k).sum()) for k in set(y2)}
        report["other_types"][t] = dict(n=int(len(s2)), class_counts=counts)
        for frame, col in (("global", "z"), ("canonical", "z_canon")):
            if frame not in W:
                continue
            Wf, clsf = W[frame]
            X2 = np.stack(s2[col].to_numpy())
            ok2 = np.isfinite(X2).all(1)
            pred2, _ = P.grouped_fit_predict(X2[ok2], y2[ok2],
                                             s2.chain.to_numpy()[ok2],
                                             P.linear_probe(a.seed))
            report["other_types"][t][f"probe_{frame}"] = P.probe_report(
                y2[ok2], pred2, sorted(set(y2)))
            ns2 = P.null_space_report(Wf, clsf, t)
            for src, dst in [(s, d_) for s in counts for d_ in counts
                             if s != d_ and counts[s] >= 25 and counts[d_] >= 25]:
                dm, mt = P.mean_diff_direction(X2[ok2], y2[ok2], src, dst)
                if dm is None:
                    continue
                directions.append(dict(
                    direction_id=f"d_raw_mean:{src}->{dst}", kind="d_raw_mean",
                    direction=dm.tolist(),
                    norm_in_std=P.direction_norm_in_std(dm, X2[ok2]),
                    latent_scale=P.dose_scale(X2[ok2]),
                    std_along=float(np.std(X2[ok2] @ dm)), n_fit=int(ok2.sum()),
                    aa=t, frame=frame, source_rotamer=src, target_rotamer=dst,
                    **mt))
                for w in a.penalties:
                    ds, mt4 = P.soft_direction(X2[ok2], y2[ok2], src, dst, Wf,
                                               clsf, t, w, a.seed)
                    if ds is None:
                        continue
                    directions.append(dict(
                        direction_id=f"d_soft_{w:g}:{src}->{dst}", kind="d_soft",
                        direction=ds.tolist(),
                        norm_in_std=P.direction_norm_in_std(ds, X2[ok2]),
                        latent_scale=P.dose_scale(X2[ok2]),
                        std_along=float(np.std(X2[ok2] @ ds)),
                        n_fit=int(ok2.sum()),
                        aa=t, frame=frame, source_rotamer=src,
                        target_rotamer=dst, **mt4))

    (out / "metrics.json").write_text(json.dumps(report, indent=1, default=str))
    (out / "directions.json").write_text(json.dumps(directions, indent=1, default=str))
    cache.drop(columns=["z", "z_canon", "z_sample", "z_canon_sample"]).to_parquet(
        out / "probe_rows.parquet", index=False)
    (out / "chain_split.json").write_text(json.dumps(split, indent=1))
    print(f"\nwrote {out}/metrics.json, directions.json ({len(directions)} directions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
