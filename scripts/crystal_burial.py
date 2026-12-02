#!/usr/bin/env python
"""Is the burial null a property of `z`, or of AlphaFold?

Sections 3a and 3b report the one clean negative in this project: `z` adds
+0.019 over the Ca trace for solvent burial, and burial within a residue type
clusters at a lift of 1.01 -- indistinguishable from random. Section 4b
explains it mechanically (spatial context reaches the encoder at ~0.5% of the
amplitude of the residue's own atoms).

But every one of those numbers comes from AFDB predictions filtered to mean
pLDDT >= 80, which is the population La-Proteina was trained on and also an
idealised one: no solvent, no crystal contacts, no observed alternate
conformations, and side chains placed by a model rather than seen. Solvent
exposure is exactly the property a predicted structure has the least direct
evidence for, so the null could be an artefact of the labels rather than a
fact about the code. This repeats the measurement on X-ray structures below
2.0 Angstrom, where RSA is computed from observed density.

Secondary structure and rotamer are measured alongside, as positive controls:
they should reproduce their AFDB values, which is what tells us a difference
in the burial number means something.

    python scripts/crystal_burial.py --n 300
"""
from __future__ import annotations

import argparse
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import requests

from laprot.constants import AA_INDEX, ROTAMER_RESIDUES
from laprot.encoder import LATENT_DIM, Autoencoder
from laprot.features import ca_trace_features, load_atom37, residue_table
from laprot.geometry import neighbourhood_purity
from laprot.labels import defined
from laprot.probes import probe_classify
from laprot.rcsb import search_ids, write_clean

MIN_LEN, MAX_LEN = 32, 512


def build(paths, ae) -> pd.DataFrame:
    rows, skipped = [], {"length": 0, "error": 0}
    for i, path in enumerate(paths, 1):
        try:
            df = residue_table(path, path.stem)
            st = load_atom37(path)
        except Exception:
            skipped["error"] += 1
            continue
        if not MIN_LEN <= len(df) <= MAX_LEN or len(df) != len(st["resname"]):
            skipped["length"] += 1
            continue
        aatype = np.array([AA_INDEX[r] for r in st["resname"]])
        enc = ae.encode(st["coords"], st["mask"], aatype, st["resseq"])
        caf, canames = ca_trace_features(st["coords"][:, 1, :], st["resseq"])
        rows.append(df.assign(
            **{f"z{k}": enc["mean"][:, k] for k in range(LATENT_DIM)},
            **{n: caf[:, j] for j, n in enumerate(canames)}))
        if i % 50 == 0:
            print(f"  encoded {i}/{len(paths)}")
    print(f"skipped: {skipped}")
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="entries to attempt")
    ap.add_argument("--max-resolution", type=float, default=2.0)
    ap.add_argument("--ckpt", type=Path, default=Path("checkpoints/AE1_ucond_512.ckpt"))
    ap.add_argument("--dir", type=Path, default=Path("data/crystal"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reuse", action="store_true",
                    help="load crystal_residues.parquet instead of querying "
                         "the RCSB again. The search is seeded but the index "
                         "is not: re-running can return a different sample of "
                         "structures, which would silently change the "
                         "population under comparison.")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.reuse:
        df = pd.read_parquet(args.out / "crystal_residues.parquet")
        print(f"reusing {args.out / 'crystal_residues.parquet'}")
    else:
        ids = search_ids(n=args.n, max_resolution=args.max_resolution,
                         min_len=MIN_LEN, max_len=MAX_LEN, seed=args.seed)
        print(f"{len(ids)} X-ray entries below {args.max_resolution} A")

        sess = requests.Session()
        with ThreadPoolExecutor(args.workers) as pool:
            got = list(pool.map(
                lambda i: write_clean(i, args.dir / f"{i}.pdb", sess), ids))
        paths = [p for p in got if p is not None]
        print(f"cleaned {len(paths)}/{len(ids)}")

        ae = Autoencoder(str(args.ckpt))
        df = build(paths, ae)
        df.to_parquet(args.out / "crystal_residues.parquet", index=False)
    print(f"\n{df.pid.nunique()} structures, {len(df):,} residues")
    print(f"mean RSA {df.rsa.mean():.3f} | buried (RSA<0.25) {df.buried.mean():.1%}")
    print(f"SS3 {df.ss3.value_counts(normalize=True).round(3).to_dict()}")

    # ---- the ladder rungs that matter for the comparison ---------------
    rung = [("local Ca trace", "ca", "linear"),
            ("z, linear", "z", "linear"),
            ("z, nonlinear", "z", "gbm"),
            ("z + local Ca, nonlinear", "z+ca", "gbm")]
    out = []
    # the rotamer target uses the project's standard population: the 17 types
    # with a free chi1 (so no ALA/GLY "" class, and no PRO, whose chi1 the ring
    # locks near the p/m boundary) -- same as part_a.py and burial_control.py
    rot = df[defined(df.rotamer) & df.aa3.isin(ROTAMER_RESIDUES)]
    for target, data in (("buried", df), ("ss3", df), ("rotamer", rot)):
        print(f"\n--- {target}  [{len(data):,} residues]")
        for label, spec, model in rung:
            # Two nulls: the global shuffle (selectivity) and the shuffle
            # stratified within residue type (a propensity baseline with a
            # construction floor). See laprot.probes.permutation_floor for why
            # the second one cannot be read as a selectivity.
            t = probe_classify(data, target, [spec], permute=True, model=model,
                               permute_within="aa3")
            r = t[t.spec == spec].iloc[0]
            maj = data[target].value_counts(normalize=True).max()
            out.append(dict(target=target, readout=label, spec=spec, model=model,
                            n_rows=len(data), accuracy=float(r.accuracy),
                            macro_f1=float(r.macro_f1), majority=float(maj),
                            null_accuracy=float(r.null_accuracy),
                            null_floor=float(r.null_floor),
                            selectivity=float(r.accuracy - r.null_accuracy),
                            null_accuracy_within=float(r.null_accuracy_within),
                            null_within_floor=float(r.null_within_floor),
                            over_propensity=float(r.accuracy
                                                  - r.null_accuracy_within)))
            print(f"  {label:28s} acc {r.accuracy:.4f}  null {r.null_accuracy:.4f}"
                  f"  selectivity {r.accuracy - r.null_accuracy:+.4f}"
                  f" | within-type {r.null_accuracy_within:.4f}"
                  f" (floor {r.null_within_floor:.3f})"
                  f" -> {r.accuracy - r.null_accuracy_within:+.4f}")

    res = pd.DataFrame(out)
    res.to_csv(args.out / "crystal_ladder.csv", index=False)

    # ---- and the clustering question, the other half of 3b -------------
    print("\n--- neighbourhood purity (k=50)")
    pur = []
    for label, within in (("buried", False), ("buried", True),
                          ("ss3", False), ("ss3", True), ("aa3", False)):
        t = neighbourhood_purity(df, label, within_type=within)
        if t.empty:
            continue
        # within_type returns one row PER residue type; section 3b's single
        # figure is the n-weighted pool across them, not the first row.
        w = t.n.to_numpy(float)
        purity = float((t.purity * w).sum() / w.sum())
        chance = float((t.chance * w).sum() / w.sum())
        pur.append(dict(label=label, within_type=within, n_groups=len(t),
                        n=int(w.sum()), purity=purity, chance=chance,
                        lift=purity / chance))
        print(f"  {label:7s} within_type={str(within):5s} "
              f"purity {purity:.3f} chance {chance:.3f} "
              f"lift {purity/chance:.2f}x  ({len(t)} group(s))")
    pd.DataFrame(pur).to_csv(args.out / "crystal_purity.csv", index=False)

    b = res[res.target == "buried"]
    ca = float(b[b.spec == "ca"].accuracy.iloc[0])
    best = float(b.accuracy.max())
    print(f"\n== verdict (UNMATCHED -- see below) ==")
    print(f"burial, best without z (LINEAR Ca trace) : {ca:.4f}")
    print(f"burial, best using z (BOOSTED)           : {best:.4f}")
    print(f"apparent gain                            : {best - ca:+.4f}")
    print("\nThat subtraction is the mistake section 3a was corrected for: it")
    print("takes a LINEAR baseline from a BOOSTED model, so part of the gap is")
    print("the model class rather than the latent. It is printed only so the")
    print("two populations can be compared on the same (flawed) footing.")
    print("For the number to quote, run scripts/burial_control.py, which fits")
    print("every rung on one identical row set with the model class held fixed.")
    print(f"\nwrote {args.out/'crystal_ladder.csv'}, {args.out/'crystal_purity.csv'}")


if __name__ == "__main__":
    main()
