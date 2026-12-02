"""Frame-conditioned chi1 steering: the raw-frame rescue.

The canonical-frame chi1 result (0.98) is real but it is not what it was
described as. `Knob.canonical_view` re-encodes the DECODED structure, so
LD1's own latent is never an argument -- zero it out and the edited latent is
bit-identical. That result is about LD1-generated STRUCTURES via an AE
re-encode, and it cannot be applied to many residues at once, because the
decoder takes one (z, ca) pair and therefore one global frame: N edits in N
residue frames need N sequential decodes.

What was read as "chi1 needs the canonical frame" is really "a single
direction shared across a residue type fails in the raw frame". Condition the
direction on the residue's own backbone frame -- free from its N/CA/C, no
encoder -- and raw-frame steering works on LD1's own latent in one decode.

Arms, all on the SAME residues so every comparison is paired:
  raw       a type-wide raw direction            (the reported failure)
  frameJT   J(R)^T d_can, normalised             (the rescue)
  frameJp   pinv(J) d_can, normalised            (the textbook pullback)
  canon     d_can in the canonical frame         (costs an AE encode)
each against a matched-norm random direction at every dose, so "it moved" is
never mistaken for "it moved the right way".

--multi runs the test the canonical frame cannot: many chi1 edits applied
simultaneously in a single decode, with collateral measured at every
non-edited residue.
"""
from __future__ import annotations

import argparse
import os
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from laprot import knob
from laprot.constants import AA3, AA_INDEX, ATOM37_INDEX
from laprot.encoder import Autoencoder
from laprot.features import chi_angles, load_atom37, rotamer_state

warnings.filterwarnings("ignore")
RC = [f"R{a}{b}" for a in range(3) for b in range(3)]
iN, iCA, iC, iCB = (ATOM37_INDEX[a] for a in ("N", "CA", "C", "CB"))


def source_spread(train, key, u, cols=knob.RAW) -> float:
    """Spread of the source cell along a direction, in the raw frame.

    The dose unit has to be measured in the frame the edit is applied in, or
    doses are not comparable across arms. A frame-conditioned direction is
    per-residue, so this is the spread of the source (type, rotamer) cell
    projected onto that residue's own direction.
    """
    a = train[(train.aa3 == key[0]) & (train.rotamer == key[1])]
    if len(a) <= 3:
        return np.nan
    return float(np.std(a[cols].to_numpy(float) @ u))


def steer_residue(kb, fm, train, dirs_can, dirs_raw, rng, arms, doses,
                  z_raw, ca_nm, X, mask, aa, i, resnames, rot0, tags,
                  resseq=None, sh_dirs=None) -> list[dict]:
    """Every arm x transition x dose for one residue."""
    rows: list[dict] = []
    res = resnames[i]
    keys = [k for k in dirs_can if k[0] == res and k[1] == rot0[i]]
    if not keys:
        return rows
    r_flat = knob.residue_frame_flat(X, i)
    zc = cac = Xr = None
    if "canon" in arms:
        zc, cac, Xr = kb.canonical_view(X, mask, aa, i, resseq)

    for key in keys:
        d_can, sd_can = dirs_can[key]
        plan = []
        if "raw" in arms and key in dirs_raw:
            d_raw, sd_raw = dirs_raw[key]
            plan.append(("raw", z_raw, ca_nm, d_raw, sd_raw))
        for arm, mode in (("frameJT", "adjoint"), ("frameJp", "inverse")):
            if arm in arms:
                u = fm.pull_back(d_can, r_flat, mode)
                sd = source_spread(train, key, u)
                if np.isfinite(sd) and sd > 0:
                    plan.append((arm, z_raw, ca_nm, u, sd))
        if "canon" in arms:
            plan.append(("canon", zc, cac, d_can, sd_can))

        for arm, z0, ca, u, sd in plan:
            # Four nulls, not one. The isotropic random direction is the
            # weakest of them and performs BELOW trivial rotamer resampling,
            # because a large random latent edit destroys the side chain
            # instead of reassigning its rotamer -- so it lands in no bin and
            # is scored a miss. The informative nulls are:
            #   shuffled  the identical estimator on within-type permuted
            #             rotamer labels: carries no rotamer signal in
            #             expectation but inherits the pooled covariance, so
            #             it is ~2.6x the step along a direction twice as
            #             aligned with the truth. This is the real floor.
            #   reversed  the fitted direction, negated. Nothing about
            #             magnitude, anisotropy or decoder priors predicts
            #             what this does, and measured it is EXACTLY zero at
            #             every dose while identity survives -- which is much
            #             harder evidence of directional content than any
            #             random contrast.
            nulls = [("direction", u), ("random", knob.rand_unit(rng)),
                     ("reversed", -u)]
            if sh_dirs is not None and key in sh_dirs:
                nulls.append(("shuffled", sh_dirs[key][0]))
            for sub, vec in nulls:
                dec, _ = kb.decode_doses(z0, ca, i, vec, sd, doses)
                for k, dose in enumerate(doses):
                    c, am = dec["coords_ang"][k], dec["atom_mask"][k]
                    # Both scorings; see knob.score_chi1 for why measuring on
                    # the original type alone auto-fails identity-changing
                    # edits and so flatters the fitted arm.
                    sc = knob.score_chi1(c, am, dec["aatype"][k], resnames,
                                         i, key[2])
                    rows.append(dict(
                        **tags, resi=int(i), aa3=res,
                        transition=f"{key[1]}->{key[2]}", target=key[2],
                        arm=arm, sarm=sub, dose=float(dose), sd=sd, **sc,
                        src_state=rot0[i],
                        well_dist=knob.rotamer_well_distance(sc["chi1_dec"]),
                        cacb=knob.cacb_length(c, am, int(i)),
                        clashes=knob.adjacent_clashes(c, am, int(i))))
    return rows


def steer_many(kb, fm, train, dirs_can, rng, doses, z_raw, ca_nm, X, mask,
               aa, resnames, rot0, tags, n_edit: int) -> list[dict]:
    """Many chi1 edits at once, one latent update, ONE decode.

    This is the test the canonical frame cannot run at all. Collateral is
    measured at every residue that was NOT edited, so interference between
    edits -- which is the thing that ought to break here -- is visible.
    """
    L = len(aa)
    cand = [i for i in range(L)
            if mask[i, [iN, iCA, iC]].all()
            and any((resnames[i], rot0[i], t) in dirs_can for t in "mtp")]
    if len(cand) < 4:
        return []
    picked = rng.permutation(cand)[:n_edit]
    edits, targets = [], {}
    for i in picked:
        i = int(i)
        opts = [k for k in dirs_can if k[0] == resnames[i] and k[1] == rot0[i]]
        key = opts[rng.integers(len(opts))]
        d_can, _ = dirs_can[key]
        u = fm.pull_back(d_can, knob.residue_frame_flat(X, i))
        sd = source_spread(train, key, u)
        if not (np.isfinite(sd) and sd > 0):
            continue
        edits.append((i, u, sd))
        targets[i] = key[2]
    if not edits:
        return []

    others = np.array([i for i in range(L) if i not in targets])
    rows = []
    for sub in ("direction", "random"):
        use = (edits if sub == "direction"
               else [(i, knob.rand_unit(rng), sd) for i, _, sd in edits])
        dec, _ = kb.decode_multi(z_raw, ca_nm, use, doses)
        for k, dose in enumerate(doses):
            c, am = dec["coords_ang"][k], dec["atom_mask"][k]
            chi = chi_angles(c, am, resnames)[:, 0]
            st = rotamer_state(chi)
            aan = dec["aatype"][k]
            base = rot0[others]
            moved = (st[others] != base) & (base != "") & (st[others] != "")
            # The honest number requires BOTH: reaching the intended rotamer
            # while STILL BEING THE SAME RESIDUE. At large doses the edit
            # pushes a residue clean out of its own type island, and a
            # "rotamer hit" on a residue that is no longer that type is not a
            # rotamer hit at all. Reported alongside the bare rate, because
            # the gap between them IS the dose ceiling.
            ok_id = [aan[i] == int(aa[i]) for i, _, _ in edits]
            reach = [st[i] == targets[i] for i, _, _ in edits]
            rows.append(dict(
                **tags, arm="frameJT_multi", sarm=sub, dose=float(dose),
                n_edit=len(edits),
                hit=float(np.mean(reach)),
                hit_and_identity=float(np.mean(
                    [r and q for r, q in zip(reach, ok_id)])),
                identity_edited=float(np.mean(ok_id)),
                collateral_rotamer=float(moved.mean()) if len(others) else 0.0,
                collateral_identity=float(
                    np.mean(aan[others] != aa[others])) if len(others) else 0.0,
                clash_edited=float(np.mean(
                    [knob.adjacent_clashes(c, am, i) > 0 for i, _, _ in edits]))))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired", default="results/canon_frames.parquet")
    ap.add_argument("--bank", default="results/knob_samples.npz")
    ap.add_argument("--ckpt", default="checkpoints/AE1_ucond_512.ckpt")
    ap.add_argument("--out", default="results")
    ap.add_argument("--arms", nargs="+",
                    default=["raw", "frameJT", "frameJp", "canon"])
    ap.add_argument("--doses", nargs="+", type=float,
                    default=[0, 1, 2, 3, 4, 6, 8])
    ap.add_argument("--n-trans", type=int, default=120)
    ap.add_argument("--per-sample", type=int, default=3)
    ap.add_argument("--multi", type=int, default=0,
                    help="residues to edit simultaneously (0 = skip)")
    ap.add_argument("--lengths", nargs="+", type=int, default=[64, 100])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--shuffled-null", action="store_true", default=True)
    ap.add_argument("--no-shuffled-null", dest="shuffled_null",
                    action="store_false")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train = pd.read_parquet(args.paired)
    print(f"{len(train)} paired residues, {train.pid.nunique()} proteins")
    fm = knob.fit_frame_map(train, report=True)
    dirs_can = knob.fit_chi1_directions(train, knob.CAN)
    dirs_raw = knob.fit_chi1_directions(train, knob.RAW)
    sh_dirs = (knob.shuffled_directions(train, knob.CAN, seed=args.seed)
               if args.shuffled_null else None)
    floor = knob.rotamer_prior_floor(
        train, [(k[0], k[2]) for k in dirs_can])
    print(f"{len(dirs_can)} chi1 directions; "
          f"prior-resample floor P(target | type) = {floor:.3f}")
    print("  that floor, not the random-direction null, is what a result has "
          "to clear to be interesting: resampling a rotamer from its own "
          "type's natural distribution already reaches the target that often.")

    kb = knob.Knob(Autoencoder(args.ckpt))
    rng = np.random.default_rng(args.seed)
    doses = np.array(args.doses, float)
    rows: list[dict] = []
    multi: list[dict] = []
    t0 = time.time()
    ntr = 0

    from openfold.np import residue_constants as rc
    bank = [s for s in knob.load_bank(args.bank) if s["L"] in args.lengths]
    print(f"{len(bank)} generated samples")
    for n, s in enumerate(bank, 1):
        if ntr >= args.n_trans and not args.multi:
            break
        aa, L = s["aa"], s["L"]
        resnames = np.array([AA3[int(x)] for x in aa], dtype=object)
        mask = rc.restype_atom37_mask[np.clip(aa, 0, 20)].astype(bool)
        X = s["X"]
        rot0 = rotamer_state(chi_angles(X, mask, resnames)[:, 0])
        # LD1's OWN latent, not an AE re-encode. This is the whole point.
        z_ld1 = s["z"]
        ca_nm = s["ca"] - s["ca"].mean(0)
        tags = dict(population="gen", sample=s["tag"], L=L)

        if ntr < args.n_trans:
            cand = [i for i in range(L)
                    if mask[i, [iN, iCA, iC]].all()
                    and any((resnames[i], rot0[i], t) in dirs_can
                            for t in "mtp")]
            for i in rng.permutation(cand)[:args.per_sample]:
                if ntr >= args.n_trans:
                    break
                rows += steer_residue(
                    kb, fm, train, dirs_can, dirs_raw, rng, args.arms, doses,
                    z_ld1, ca_nm, X, mask, aa, int(i), resnames, rot0, tags,
                    sh_dirs=sh_dirs)
                ntr += 1
        if args.multi:
            multi += steer_many(kb, fm, train, dirs_can, rng, doses, z_ld1,
                                ca_nm, X, mask, aa, resnames, rot0, tags,
                                args.multi)
        print(f"  {n}/{len(bank)} {s['tag']}: {ntr} transitions, "
              f"{len(rows)} rows, {time.time() - t0:.0f}s", flush=True)
        if n % 4 == 0:
            if rows:
                pd.DataFrame(rows).to_parquet(
                    out / f"knob_frame{args.tag}_partial.parquet", index=False)
            if multi:
                pd.DataFrame(multi).to_parquet(
                    out / f"knob_frame_multi{args.tag}.parquet", index=False)

    if rows:
        df = pd.DataFrame(rows)
        # hit_strict = reached the intended rotamer AND still the same
        # residue. That conjunction is the number to lead with; the two
        # looser readings travel in the parquet for anyone who wants them.
        df["hit"] = df.hit_strict
        df.to_parquet(out / f"knob_frame{args.tag}.parquet", index=False)
        print(f"\n{len(df)} rows, {ntr} residue-transitions, "
              f"{time.time() - t0:.0f}s")
        print(df.groupby(["arm", "sarm", "dose"]).agg(
            n=("hit", "size"), hit=("hit", "mean"),
            ident=("identity_ok", "mean"), cacb=("cacb", "mean"),
            clash=("clashes", "mean")).round(4).to_string())
        print("\n=== direction vs EVERY null, per arm and dose ===")
        print(f"  (prior-resample floor for these cells: {floor:.3f})")
        for arm in df.arm.unique():
            for dose in sorted(df[df.arm == arm].dose.unique()):
                g = df[(df.arm == arm) & (df.dose == dose)]
                A = g[g.sarm == "direction"].hit
                if not len(A) or not dose:
                    continue
                lo, hi = knob.boot_ci(A.to_numpy(float))
                parts = []
                for nm in ("shuffled", "random", "reversed"):
                    B = g[g.sarm == nm].hit
                    if len(B):
                        z = knob.two_prop_z(A.sum(), len(A), B.sum(), len(B))
                        parts.append(f"{nm} {B.mean():.3f} (z={z:+.1f})")
                print(f"  {arm:8s} dose {dose:.0f}: {A.mean():.3f} "
                      f"[{lo:.3f}, {hi:.3f}]  vs  " + "  ".join(parts))
        # Nestedness: do the nulls ever succeed where the fitted direction
        # fails? If every null's hits are a subset of the fitted arm's, the
        # nulls are not finding a different route to the same place.
        unit = ["sample", "resi", "transition", "dose", "arm"]
        d0 = df[df.sarm == "direction"].set_index(unit).hit
        print("\n=== does any null succeed where the direction fails? ===")
        for nm in ("shuffled", "random", "reversed"):
            dn = df[df.sarm == nm].set_index(unit).hit
            j = d0.align(dn, join="inner")
            if len(j[0]):
                only = float((j[1] & ~j[0]).mean())
                print(f"  {nm:9s}: hits where direction missed = {only:.4f} "
                      f"(n={len(j[0])})")
    if multi:
        dm = pd.DataFrame(multi)
        dm.to_parquet(out / f"knob_frame_multi{args.tag}.parquet", index=False)
        print(f"\n=== {args.multi} SIMULTANEOUS chi1 edits, one decode, "
              f"LD1's own raw latent ===")
        print(dm.groupby(["sarm", "dose"]).agg(
            n=("hit", "size"), n_edit=("n_edit", "mean"), hit=("hit", "mean"),
            joint=("hit_and_identity", "mean"),
            ident=("identity_edited", "mean"),
            coll_rot=("collateral_rotamer", "mean"),
            coll_id=("collateral_identity", "mean"),
            clash=("clash_edited", "mean")).round(4).to_string())


if __name__ == "__main__":
    main()
