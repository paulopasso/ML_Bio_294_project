#!/usr/bin/env python
"""Does canonicalisation matter for STEERING, or only for READING?

scripts/part_b.py showed that an edit along a difference-of-class-means
direction in the *canonicalised* latent moves a residue's chi1 rotamer. It
never ran the obvious control: the same experiment with no canonicalisation at
all. This script does, on exactly the same cases, in one loop, so the ONLY
difference between the arms is whether the structure is rotated into the
residue's own backbone frame before encoding and before direction fitting.

Four arms per case:
  can_direction  direction fitted on can0..can7, applied to a latent read in
                 the residue's backbone frame, decoded in that frame
  can_random     matched-norm random vector, canonical frame
  raw_direction  direction fitted on raw0..raw7, applied to a latent read in
                 the protein's arbitrary global frame, decoded in that frame
  raw_random     matched-norm random vector, global frame

Case selection, the dose grid, the posterior convention, the clash metric and
the backbone-shift metric are all byte-identical to part_b.py, and the script
ASSERTS that the resulting (pid, resi, transition) set equals the one in
results/steering.parquet.

PROVENANCE. part_b.py's default --test-proteins is 60, but the published
results/steering.parquet holds 80 proteins spanning indices 161-298 of
sorted(data/structures/*.pdb). The run that produced it used
--test-proteins 140, i.e. paths[160:300]. That is this script's default, and
it is what makes the case sets match. (The first ~1079 entries of the listing
are stable; see scripts/canonicalise.py for the directory-growth story.)

    python scripts/part_b_frames.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "figs"))
warnings.filterwarnings("ignore")

from laprot.canonical import backbone_frame
from laprot.constants import AA_INDEX
from laprot.encoder import Autoencoder
from laprot.features import chi_angles, load_atom37, rotamer_state
from laprot.steering import backbone_shift, clash_count, state_direction

import style as S

CAN = [f"can{k}" for k in range(8)]
RAW = [f"raw{k}" for k in range(8)]
DOSES = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0])
TRANSITIONS = (("m", "t"), ("t", "m"), ("m", "p"), ("p", "m"))


def fit_directions(train: pd.DataFrame, cols, min_per_state: int = 40) -> dict:
    """part_b.fit_directions, with the feature block as an argument.

    Identical arithmetic: per residue type, per rotamer transition, the unit
    difference of class means, with the dose unit set by the spread of the
    SOURCE cloud along that direction.
    """
    out = {}
    for aa, g in train.groupby("aa3"):
        Z, st = g[cols].to_numpy(float), g.rotamer.to_numpy()
        for src, dst in TRANSITIONS:
            if (st == src).sum() < min_per_state or (st == dst).sum() < min_per_state:
                continue
            d, sd = state_direction(Z, st, src, dst)
            if d is not None and sd > 0:
                out[(aa, src, dst)] = (d, sd)
    return out


def measure(dec, t, i, st, aa, chi0, key, pid, arm, dose) -> dict:
    c = dec["coords_ang"][t]
    am = dec["atom_mask"][t]
    chi_new = chi_angles(c, am, st["resname"])[i, 0]
    return dict(
        pid=pid, resi=int(i), aa3=st["resname"][i],
        transition=f"{key[1]}->{key[2]}", arm=arm, dose=float(dose),
        chi1_true=chi0[i, 0], chi1_new=chi_new,
        new_state=rotamer_state(np.array([chi_new]))[0],
        target=key[2],
        identity_ok=bool(dec["aatype"][t][i] == aa[i]),
        clashes=clash_count(c, am, i),
        bb_shift=backbone_shift(dec["coords_ang"][0], c, i),
    )


def run(args) -> pd.DataFrame:
    train = pd.read_parquet(args.train)

    dirs_can = fit_directions(train, CAN)
    dirs_raw = fit_directions(train, RAW)

    # --- assertion 1: dirs_can reproduces part_b.py's bank exactly ----------
    sys.path.insert(0, str(ROOT / "scripts"))
    import part_b
    ref = part_b.fit_directions(train)
    assert set(ref) == set(dirs_can), "direction keys differ from part_b.py"
    for k in ref:
        assert np.allclose(ref[k][0], dirs_can[k][0], atol=0, rtol=0), k
        assert ref[k][1] == dirs_can[k][1], k
    # --- assertion 2: availability depends only on per-state counts --------
    assert set(dirs_can) == set(dirs_raw), (
        f"key sets differ: can-only {set(dirs_can) - set(dirs_raw)}, "
        f"raw-only {set(dirs_raw) - set(dirs_can)}")
    print(f"fitted {len(dirs_can)} directions in each space on "
          f"{train.pid.nunique()} proteins, {len(train)} residues")

    ae = Autoencoder(str(args.ckpt))
    paths = sorted(args.structures.glob("*.pdb"))[args.skip: args.skip + args.test_proteins]
    train_pids = set(train.pid)

    # the case stream must stay byte-identical to part_b.py, which draws the
    # random control from the SAME generator as the candidate permutation. So
    # rng is consumed in exactly part_b's order (its normals become the
    # canonical arm's control, identical to the published run) and the raw
    # arm's control comes from a separate generator.
    rng = np.random.default_rng(0)
    rng_raw = np.random.default_rng(20250001)

    rows, eval_pids, t0 = [], [], time.time()
    for n, path in enumerate(paths, 1):
        if path.stem in train_pids:
            continue
        st = load_atom37(path)
        if not 40 <= len(st["resname"]) <= 320:
            continue
        aa = np.array([AA_INDEX[r] for r in st["resname"]])
        X, M = np.nan_to_num(st["coords"]), st["mask"]
        chi0 = chi_angles(X, M, st["resname"])
        rot0 = rotamer_state(chi0[:, 0])

        cand = [i for i in range(len(aa))
                if M[i, :3].all() and st["plddt"][i] >= 70
                and any((st["resname"][i], rot0[i], d) in dirs_can for d in "mtp")]
        if not cand:
            continue
        eval_pids.append(path.stem)

        # the RAW latent does not depend on which residue we are editing: one
        # encode in the protein's own global frame serves every case.
        z_raw = ae.encode(X, M, aa, st["resseq"])["mean"]
        ca_raw = X[:, 1, :] * 0.1
        ca_raw = ca_raw - ca_raw.mean(0)

        for i in rng.permutation(cand)[: args.per_protein]:
            aa3, src = st["resname"][i], rot0[i]
            targets = [k for k in dirs_can if k[0] == aa3 and k[1] == src]

            # canonical: rotate so residue i's N-CA-C frame is the identity
            R = backbone_frame(X[i, 0], X[i, 1], X[i, 2])
            Xc = (X - X[i, 1]) @ R.T
            z_can = ae.encode(Xc, M, aa, st["resseq"])["mean"]
            ca_can = Xc[:, 1, :] * 0.1
            ca_can = ca_can - ca_can.mean(0)

            for key in targets:
                rnd_can = rng.normal(size=8)
                rnd_can /= np.linalg.norm(rnd_can)
                rnd_raw = rng_raw.normal(size=8)
                rnd_raw /= np.linalg.norm(rnd_raw)
                d_can, sd_can = dirs_can[key]
                d_raw, sd_raw = dirs_raw[key]

                plan = (
                    ("can_direction", z_can, ca_can, d_can, sd_can),
                    ("can_random",    z_can, ca_can, rnd_can, sd_can),
                    ("raw_direction", z_raw, ca_raw, d_raw, sd_raw),
                    ("raw_random",    z_raw, ca_raw, rnd_raw, sd_raw),
                )
                for arm, z, ca_nm, vec, sd in plan:
                    Zb = np.repeat(z[None], len(DOSES), axis=0)
                    Zb[:, i, :] += DOSES[:, None] * sd * vec
                    dec = ae.decode(Zb, ca_nm)
                    for t, dose in enumerate(DOSES):
                        rows.append(measure(dec, t, i, st, aa, chi0, key,
                                            path.stem, arm, dose))
        if n % 10 == 0:
            print(f"  {n}/{len(paths)} paths, {len(eval_pids)} eval proteins, "
                  f"{len(rows)} measurements, {time.time() - t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    meta = dict(
        n_fit_proteins=int(train.pid.nunique()),
        n_fit_residues=int(len(train)),
        n_eval_proteins=len(eval_pids),
        fit_eval_overlap=len(set(train.pid) & set(eval_pids)),
        path_slice=[args.skip, args.skip + args.test_proteins],
        per_protein=args.per_protein,
        doses=DOSES.tolist(),
        min_per_state=40,
        posterior="mean",
        directions={
            f"{a}:{s}->{d}": dict(
                sd_can=float(dirs_can[(a, s, d)][1]),
                sd_raw=float(dirs_raw[(a, s, d)][1]),
                cos_can_raw=float(dirs_can[(a, s, d)][0] @ dirs_raw[(a, s, d)][0]),
                d_can=dirs_can[(a, s, d)][0].tolist(),
                d_raw=dirs_raw[(a, s, d)][0].tolist(),
            ) for (a, s, d) in sorted(dirs_can)
        },
    )
    return df, meta


# ---------------------------------------------------------------- analysis
def add_flags(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["s1"] = (df.new_state == df.target).astype(float)        # target reached
    df["ident"] = df.identity_ok.astype(float)                  # identity kept
    df["s2"] = df.s1 * df.ident
    df["s3"] = df.s2 * (df.clashes == 0).astype(float)
    df["noclash"] = (df.clashes == 0).astype(float)
    return df


METRICS = ["s1", "ident", "s2", "s3", "noclash", "bb_shift"]


def summarise(df: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    out = []
    for (arm, dose), g in df.groupby(["arm", "dose"]):
        rec = dict(arm=arm, dose=dose, n_cases=len(g), n_proteins=g.pid.nunique())
        for m in METRICS:
            pt, lo, hi = S.cluster_boot(g[m].to_numpy(float), g.pid.to_numpy(),
                                        n=n_boot)
            rec[m] = pt
            rec[f"{m}_lo"], rec[f"{m}_hi"] = lo, hi
            # protein as the unit: mean of per-protein means
            rec[f"{m}_pmean"] = float(g.groupby("pid")[m].mean().mean())
        out.append(rec)
    return pd.DataFrame(out).sort_values(["arm", "dose"]).reset_index(drop=True)


def paired(df: pd.DataFrame, a: str, b: str, n_boot: int) -> pd.DataFrame:
    """Per-protein mean(a) - mean(b) at each dose, bootstrapped over proteins."""
    out = []
    for dose, g in df.groupby("dose"):
        per = g.pivot_table(index="pid", columns="arm", values=METRICS,
                            aggfunc="mean")
        rec = dict(dose=dose, n_proteins=len(per))
        for m in METRICS:
            diff = (per[(m, a)] - per[(m, b)]).dropna()
            pt, lo, hi = S.cluster_boot(diff.to_numpy(float),
                                        diff.index.to_numpy(), n=n_boot)
            rec[f"d_{m}"], rec[f"d_{m}_lo"], rec[f"d_{m}_hi"] = pt, lo, hi
        out.append(rec)
    return pd.DataFrame(out).sort_values("dose").reset_index(drop=True)


def dose_zero_check(df: pd.DataFrame) -> dict:
    """At dose 0 the edit is zero, so arms must agree WITHIN a representation."""
    z = df[df.dose == 0]
    key = ["pid", "resi", "transition"]
    rep = {}
    for pre in ("can", "raw"):
        a = z[z.arm == f"{pre}_direction"].set_index(key).sort_index()
        b = z[z.arm == f"{pre}_random"].set_index(key).sort_index()
        assert (a.index == b.index).all()
        rep[f"{pre}_direction_vs_random"] = dict(
            n=len(a),
            max_abs_chi1_diff=float(np.nanmax(np.abs(a.chi1_new - b.chi1_new))),
            identical_state=float((a.new_state.to_numpy() == b.new_state.to_numpy()).mean()),
            identical_identity=float((a.identity_ok.to_numpy() == b.identity_ok.to_numpy()).mean()),
            max_abs_clash_diff=int(np.abs(a.clashes - b.clashes).max()),
        )
    a = z[z.arm == "can_direction"].set_index(key).sort_index()
    b = z[z.arm == "raw_direction"].set_index(key).sort_index()
    assert (a.index == b.index).all()
    d = np.abs(((a.chi1_new - b.chi1_new) + 180.0) % 360.0 - 180.0)
    rep["can_vs_raw_dose0"] = dict(
        n=len(a),
        mean_abs_chi1_diff_deg=float(np.nanmean(d)),
        median_abs_chi1_diff_deg=float(np.nanmedian(d)),
        p90_abs_chi1_diff_deg=float(np.nanpercentile(d, 90)),
        max_abs_chi1_diff_deg=float(np.nanmax(d)),
        frac_within_1deg=float(np.nanmean(d < 1.0)),
        frac_within_10deg=float(np.nanmean(d < 10.0)),
        same_rotamer_state=float((a.new_state.to_numpy() == b.new_state.to_numpy()).mean()),
        same_identity=float((a.identity_ok.to_numpy() == b.identity_ok.to_numpy()).mean()),
        can_identity_kept=float(a.identity_ok.mean()),
        raw_identity_kept=float(b.identity_ok.mean()),
        can_clashfree=float((a.clashes == 0).mean()),
        raw_clashfree=float((b.clashes == 0).mean()),
        can_mean_clashes=float(a.clashes.mean()),
        raw_mean_clashes=float(b.clashes.mean()),
    )
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--structures", type=Path, default=ROOT / "data/structures")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints/AE1_ucond_512.ckpt")
    ap.add_argument("--train", type=Path, default=ROOT / "results/canonicalised.parquet")
    ap.add_argument("--reference", type=Path, default=ROOT / "results/steering.parquet")
    ap.add_argument("--skip", type=int, default=160)
    ap.add_argument("--test-proteins", type=int, default=140)
    ap.add_argument("--per-protein", type=int, default=6)
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--reuse", action="store_true",
                    help="re-analyse results/steering_frames.parquet, no encoder")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pq = args.out / "steering_frames.parquet"
    mj = args.out / "steering_frames_meta.json"

    if args.reuse:
        df = pd.read_parquet(pq)
        meta = json.loads(mj.read_text())
    else:
        df, meta = run(args)
        df.to_parquet(pq, index=False)

    # --- assertion 3: the same cases as the published experiment -----------
    cases = set(map(tuple, df[["pid", "resi", "transition"]].drop_duplicates().to_numpy()))
    ref = pd.read_parquet(args.reference)
    refcases = set(map(tuple, ref[["pid", "resi", "transition"]].drop_duplicates().to_numpy()))
    meta["n_cases"] = len(cases)
    meta["n_cases_reference"] = len(refcases)
    meta["cases_shared"] = len(cases & refcases)
    meta["cases_only_here"] = len(cases - refcases)
    meta["cases_only_reference"] = len(refcases - cases)
    meta["n_residues"] = int(df.groupby(["pid", "resi"]).ngroups)
    print(f"\ncases: {len(cases)} here, {len(refcases)} in {args.reference.name}, "
          f"shared {len(cases & refcases)}")
    assert cases == refcases, "case set differs from the published experiment"
    assert meta["fit_eval_overlap"] == 0, "fitting and eval proteins overlap"

    # the canonical arms must reproduce the published run exactly
    key = ["pid", "resi", "transition", "dose"]
    for arm, refarm in (("can_direction", "direction"), ("can_random", "random")):
        a = df[df.arm == arm].set_index(key).sort_index()
        b = ref[ref.arm == refarm].set_index(key).sort_index()
        na, nb = a.chi1_new.isna().to_numpy(), b.chi1_new.isna().to_numpy()
        # chi1 is NaN where the decoded side chain lost an atom chi1 needs;
        # NaN == NaN must count as agreement, not as a mismatch.
        close = np.where(na | nb, na == nb,
                         np.abs(a.chi1_new.to_numpy() - b.chi1_new.to_numpy()) < 1e-6)
        same = float(close.mean())
        meta[f"reproduces_published_{arm}"] = dict(
            chi1_agree=same, n_rows=int(len(a)), n_nan=int(na.sum()),
            new_state_agree=float((a.new_state.to_numpy() == b.new_state.to_numpy()).mean()),
            identity_agree=float((a.identity_ok.to_numpy() == b.identity_ok.to_numpy()).mean()),
            clashes_agree=float((a.clashes.to_numpy() == b.clashes.to_numpy()).mean()),
            max_bb_shift_diff=float(np.abs(a.bb_shift - b.bb_shift).max()))
        print(f"  {arm} vs published '{refarm}': chi1 identical on {same:.4%} of rows")

    dz = dose_zero_check(df)
    meta["dose_zero"] = dz
    print("\n=== dose-zero verification ===")
    print(json.dumps(dz, indent=2))

    dff = add_flags(df)
    summ = summarise(dff, args.boot)
    summ.to_csv(args.out / "steering_frames_summary.csv", index=False)

    con = paired(dff, "can_direction", "raw_direction", args.boot)
    con.to_csv(args.out / "steering_frames_paired.csv", index=False)
    meta["paired_can_minus_raw"] = con.to_dict(orient="records")
    # each representation against its OWN matched-norm random control
    for a, b, tag in (("can_direction", "can_random", "can_vs_random"),
                      ("raw_direction", "raw_random", "raw_vs_random")):
        c = paired(dff, a, b, args.boot)
        c.to_csv(args.out / f"steering_frames_paired_{tag}.csv", index=False)
        meta[f"paired_{tag}"] = c.to_dict(orient="records")
        print(f"\n=== paired {a} - {b} (per-protein means, 95% CI) ===")
        print(c[["dose", "d_s1", "d_s1_lo", "d_s1_hi", "d_ident",
                 "d_ident_lo", "d_ident_hi"]].round(4).to_string(index=False))

    mj.write_text(json.dumps(meta, indent=2))

    show = ["arm", "dose", "n_cases", "s1", "s1_lo", "s1_hi", "ident",
            "s2", "s3", "noclash", "bb_shift"]
    print("\n=== S1/S2/S3 by arm and dose (case-level rate, protein-clustered 95% CI) ===")
    print(summ[show].round(4).to_string(index=False))
    print("\n=== paired canonical - raw (per-protein means, 95% CI over proteins) ===")
    print(con[["dose", "n_proteins", "d_s1", "d_s1_lo", "d_s1_hi",
               "d_s2", "d_s2_lo", "d_s2_hi", "d_s3", "d_s3_lo", "d_s3_hi"]]
          .round(4).to_string(index=False))
    print("\nwrote", pq, mj,
          args.out / "steering_frames_summary.csv",
          args.out / "steering_frames_paired.csv")


if __name__ == "__main__":
    main()
