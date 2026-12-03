#!/usr/bin/env python
"""AGENT 6 / attack A2: the MPNN comparison arm's burial is mis-measured.

`scripts/exp_correction_noise.py::measure(X, aa, seq=...)` builds the atom
mask and WRITES THE PDB from `aa` (LD1's own identities) but takes the
MAX_ASA denominator and the hydrophobic labels from `seq` (ProteinMPNN's
identities). So for the `mpnn_redesign` arm:

    numerator   = SASA of LD1's side chain at that position
    denominator = MAX_ASA of MPNN's residue at that position
    label       = MPNN's residue

RSA is therefore a ratio of two different sequences. Where MPNN assigns a
large residue (TRP 285 A^2) on top of a small LD1 one (GLY 104 A^2) the RSA is
deflated by up to 2.7x and the position is scored buried; where it assigns a
small residue on top of a large one it is inflated. Since the large residues
are disproportionately the hydrophobic ones, the bias has a direction.

`mpnn_redesign` is the project's EXISTING-METHOD comparison arm, so a bias
against it flatters the proposed noise arm.

THREE measurements, on the same 30 cached baseline backbones and the same
MPNN sequences:
  (1) as implemented upstream                  (mismatched numerator/denom)
  (2) consistent: backbone-only SASA / 129 A^2  (identity-free for both arms)
  (3) consistent: CB-neighbour tercile          (identity-free, no SASA)

Needs a compute-lock slot while ProteinMPNN runs.

    .venv/bin/python scripts/a6_mpnn_burial.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import a6_lib as L  # noqa: E402

RES = Path("results")
SC = Path(os.environ.get("A6SCRATCH", "/tmp")) / "a6_mpnn"
MPNN = Path("vendor/proteinmpnn/repo/protein_mpnn_run.py")
ALA_MAX = 129.0
CACHE = RES / "correction_samples.npz"
BB4 = ("N", "CA", "C", "O")


def write_bb_pdb(path, st):
    """Backbone-only (N, CA, C, O) PDB, written by me, GLY everywhere so the
    file carries no identity information at all."""
    lines, ser = [], 1
    for i, at in enumerate(st["atoms"]):
        for nm in BB4:
            if nm not in at:
                continue
            x, y, z = at[nm]
            # PDB fixed columns: 1-6 record, 7-11 serial, 13-16 atom name
            # (short names left-padded one space), 17 altloc, 18-20 resName,
            # 22 chain, 23-26 resSeq, 31-54 xyz, 77-78 element. My first
            # version put resName in 17-19 and the chain in 21, which shifted
            # every field by one and made ProteinMPNN's parser see an empty
            # chain A -- it failed on all 30 inputs. Keep this layout.
            an = f" {nm:<3s}"
            lines.append(f"ATOM  {ser:5d} {an} GLY A{i + 1:4d}    "
                         f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00"
                         f"          {nm[0]:>2s}")
            ser += 1
    Path(path).write_text("\n".join(lines) + "\nTER\nEND\n")


def run_mpnn(pdb, outdir, temp="0.3", seed=0):
    fa = outdir / "seqs" / f"{Path(pdb).stem}.fa"
    if fa.exists():
        return fa
    subprocess.run([".venv/bin/python", str(MPNN), "--pdb_path", str(pdb),
                    "--out_folder", str(outdir), "--num_seq_per_target", "1",
                    "--sampling_temp", temp, "--seed", str(seed),
                    "--batch_size", "1"], capture_output=True)
    return fa if fa.exists() else None


def main() -> None:
    (SC / "in").mkdir(parents=True, exist_ok=True)
    cache = dict(np.load(CACHE, allow_pickle=True))
    srcs = ["baseline", "baseline_s1", "baseline_s2"]
    items = []
    for s in srcs:
        X, A = cache[f"{s}_X"], cache[f"{s}_aa"]
        for i in range(len(A)):
            items.append((f"{s}_{i}", X[i], np.asarray(A[i])))
    print(f"{len(items)} cached baseline backbones")

    rows = []
    for k, (tag, X, aa) in enumerate(items):
        st_ld = L.from_atom37(X, aa)                       # LD1 full structure
        write_bb_pdb(SC / "in" / f"{tag}.pdb", st_ld)
        fa = run_mpnn(SC / "in" / f"{tag}.pdb", SC / "out" / tag)
        if fa is None:
            print(f"  MPNN failed on {tag}")
            continue
        ls = fa.read_text().strip().split("\n")
        seq = next((s.strip() for h, s in zip(ls[::2], ls[1::2])
                    if "T=" in h and len(s.strip()) == len(aa)), None)
        if seq is None:
            continue
        mpnn_names = np.array([L.ONE[c] for c in seq], dtype=object)
        ld_names = st_ld["names"]

        sasa_ld = L.sasa_biopython(st_ld)
        bb = L.sasa_biopython(st_ld, subset={"N", "CA", "C", "O", "CB"})
        bbrsa = bb / ALA_MAX
        nbr = L.nbr_count(st_ld)
        cb = L.cb_points(st_ld)

        def pack(prefix, names, rsa, ex_full, ex_patch):
            h = np.isin(names, list(L.HYD9))
            ps = L.patch_sizes(cb, h & ex_patch)
            return {
                f"{prefix}_sr": (float(h[ex_full].mean() / h.mean())
                                 if ex_full.sum() >= 10 and h.mean() > 0
                                 else np.nan),
                f"{prefix}_largest": ps[0] if ps else 0,
                f"{prefix}_nge3": int(sum(1 for v in ps if v >= 3)),
            }

        r = dict(tag=tag)
        # (1) UPSTREAM: SASA from LD1 atoms, denominator+label from MPNN
        rsa_mix = sasa_ld / np.array([L.MAXASA_TIEN[n] for n in mpnn_names])
        r.update(pack("mix_mpnn", mpnn_names, rsa_mix, rsa_mix > 0.5,
                      rsa_mix >= 0.25))
        # LD1's own arm, self-consistent (what upstream does for baseline)
        rsa_ld = sasa_ld / np.array([L.MAXASA_TIEN[n] for n in ld_names])
        r.update(pack("self_ld", ld_names, rsa_ld, rsa_ld > 0.5, rsa_ld >= 0.25))
        # (2) identity-free backbone-only burial, SAME for both arms
        r.update(pack("bb_mpnn", mpnn_names, bbrsa, bbrsa > 0.5, bbrsa >=
                      np.quantile(bbrsa, 0.5)))
        r.update(pack("bb_ld", ld_names, bbrsa, bbrsa > 0.5, bbrsa >=
                      np.quantile(bbrsa, 0.5)))
        # (3) identity-free CB-neighbour tercile
        te = nbr <= np.quantile(nbr, 1 / 3)
        r.update(pack("nbr_mpnn", mpnn_names, nbr, te, te))
        r.update(pack("nbr_ld", ld_names, nbr, te, te))
        # how far apart are the two denominators?
        r["denom_ld"] = float(np.mean([L.MAXASA_TIEN[n] for n in ld_names]))
        r["denom_mpnn"] = float(np.mean([L.MAXASA_TIEN[n] for n in mpnn_names]))
        r["rsa_mix_mean"] = float(rsa_mix.mean())
        r["rsa_ld_mean"] = float(rsa_ld.mean())
        r["identity_changed"] = float((mpnn_names != ld_names).mean())
        rows.append(r)
        if (k + 1) % 5 == 0:
            print(f"  {k + 1}/{len(items)}", flush=True)

    df = pd.DataFrame(rows)
    if not len(df):
        raise SystemExit("no proteins measured: MPNN produced nothing")
    df.to_parquet(RES / "a6_mpnn_burial.parquet", index=False)
    print(f"\nwrote results/a6_mpnn_burial.parquet: {len(df)} proteins\n")

    print(f"mean MAX_ASA denominator: LD1 {df.denom_ld.mean():.1f} vs "
          f"MPNN {df.denom_mpnn.mean():.1f}  (ratio "
          f"{df.denom_mpnn.mean()/df.denom_ld.mean():.3f})")
    print(f"mean RSA: self-consistent {df.rsa_ld_mean.mean():.4f} vs "
          f"MISMATCHED {df.rsa_mix_mean.mean():.4f}")
    print(f"identity changed at {100*df.identity_changed.mean():.1f}% of "
          f"positions\n")

    print(f"{'burial definition':34s} {'arm':6s} {'surf_ratio':>22s} "
          f"{'P(>=6)':>8s} {'k/n':>7s} {'patch>=3':>9s}")
    blocks = [("UPSTREAM (mismatched num/denom)", "mix_mpnn", "MPNN"),
              ("self-consistent LD1 RSA", "self_ld", "LD1"),
              ("backbone-only SASA (id-free)", "bb_mpnn", "MPNN"),
              ("backbone-only SASA (id-free)", "bb_ld", "LD1"),
              ("CB-neighbour tercile (id-free)", "nbr_mpnn", "MPNN"),
              ("CB-neighbour tercile (id-free)", "nbr_ld", "LD1")]
    store = {}
    for lab, pre, arm in blocks:
        m, lo, hi = L.boot_mean(df[f"{pre}_sr"].to_numpy(float))
        k = int((df[f"{pre}_largest"] >= 6).sum())
        store[pre] = (k, len(df), m)
        print(f"  {lab:32s} {arm:6s} {m:7.4f} [{lo:.4f}, {hi:.4f}] "
              f"{k/len(df):8.3f} {k:3d}/{len(df):<3d} "
              f"{df[f'{pre}_nge3'].mean():9.3f}")

    print("\n=== does the mismatch change the MPNN-vs-noise ordering? ===")
    pw = pd.read_parquet(RES / "correction_power.parquet")
    noise = pw[pw.arm == "noise_global_1.0"]
    kn = int((noise.largest_patch >= 6).sum())
    for pre, lab in (("mix_mpnn", "MPNN as upstream measures it"),
                     ("bb_mpnn", "MPNN on identity-free backbone burial"),
                     ("nbr_mpnn", "MPNN on CB-neighbour burial")):
        k, n, _ = store[pre]
        kb, nb, _ = store["self_ld" if pre == "mix_mpnn" else
                          ("bb_ld" if pre == "bb_mpnn" else "nbr_ld")]
        od, p = fisher_exact([[k, n - k], [kb, nb - kb]])
        print(f"  {lab:42s} {k}/{n} vs LD1 {kb}/{nb}  Fisher p = {p:.4f}")
    print(f"\n  (noise_global_1.0 upstream: {kn}/{len(noise)}; its RSA is "
          f"self-consistent, so it is not affected by this bug)")

    print("\n=== PAIRED test: mpnn_redesign IS built from baseline backbones ===")
    print("  upstream uses Fisher's exact (unpaired). McNemar/exact binomial")
    print("  on discordant pairs is the matched test:")
    for pre, ld in (("mix_mpnn", "self_ld"), ("bb_mpnn", "bb_ld"),
                    ("nbr_mpnn", "nbr_ld")):
        a = (df[f"{pre}_largest"] >= 6).to_numpy()
        b = (df[f"{ld}_largest"] >= 6).to_numpy()
        n01 = int((~b & a).sum()); n10 = int((b & ~a).sum())
        from scipy.stats import binomtest
        p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
        print(f"  {pre:10s} discordant MPNN-only {n01}, LD1-only {n10} "
              f"-> exact binomial p = {p:.4f}")


if __name__ == "__main__":
    main()
