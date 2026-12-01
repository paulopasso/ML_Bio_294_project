#!/usr/bin/env python
"""Part A: what the La-Proteina latent encodes, and how it is arranged.

Framing. The autoencoder reconstructs all-atom structure at ~0.1 A with perfect
sequence recovery from (Ca, z) alone. So z *must* contain residue identity and
side-chain conformation -- showing a probe can read them out is a consistency
check, not a discovery. The questions worth asking are about the geometry of
the code:

  Q1  How many of the 8 dimensions are actually used, and at what precision?
  Q2  How much of the code is spent on residue identity vs everything else?
  Q3  How ACCESSIBLE is what z contains? Decoding gives the information content
      (chi1 to ~2 degrees); a ladder of readouts -- linear, conditional,
      nonlinear, with and without local backbone and neighbour latents -- says
      how that information is arranged. The decoder is the ceiling, the
      identity-only baseline the floor.
  Q4  Is conformation written in a shared, residue-type-independent direction,
      or is the code conditional on identity?

See also scripts/equivariance.py: z turns out to be FRAME-ENTANGLED -- it
holds geometry in the global frame -- which is why rotation-invariant targets
such as chi1 are not linear functions of it while residue identity is. Note
this is NOT equivariance: scripts/irreps.py shows z is not a linear SO(3)
representation (best 8x8 rho(R) reaches only R^2 = 0.614, with no vector
block), and scripts/harmonics.py measures why.

    python scripts/part_a.py --data data/residues.parquet
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from laprot import figures
from laprot.circular import circ_mean, circ_std
from laprot.constants import ROTAMER_RESIDUES
from laprot.geometry import (LATENT_COLS, dimension_importance, direction_alignment,
                             latent_capacity, neighbourhood_purity, rotamer_transfer,
                             variance_decomposition)
from laprot.probes import (_common_rows, add_neighbour_latents, probe_angle,
                           probe_classify, probe_per_residue_type)

PLDDT_SIDECHAIN = 70.0   # below this AlphaFold side chains are not trustworthy
pd.set_option("display.width", 200, "display.max_columns", 50)


def header(txt: str) -> None:
    print(f"\n{'=' * 78}\n{txt}\n{'=' * 78}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/residues.parquet"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--figures", type=Path, default=Path("figures"))
    ap.add_argument("--tsne", action="store_true", help="also run t-SNE (slow)")
    args = ap.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.data)
    save = lambda t, name: (t.to_csv(args.results / f"{name}.csv", index=False), t)[1]

    header("0. Dataset")
    print(f"{df.pid.nunique()} proteins, {len(df):,} residues "
          f"(AFDB, sampled from La-Proteina's published ID list)")
    print(f"length  median {int(df.groupby('pid').size().median())}, "
          f"range {df.groupby('pid').size().min()}-{df.groupby('pid').size().max()}")
    print(f"mean pLDDT  {df.plddt.mean():.1f}; residues >= {PLDDT_SIDECHAIN:.0f}: "
          f"{(df.plddt >= PLDDT_SIDECHAIN).mean():.1%}")
    print("DSSP 3-state:", df.ss3.value_counts(normalize=True).round(3).to_dict())
    print("DSSP 8-state:", df.ss8.value_counts(normalize=True).round(3).to_dict())

    # ---------------------------------------------------------------- biology
    header("1. Biology sanity checks (do our labels mean what they should?)")
    bb = df.groupby("ss3").agg(
        n=("phi", "size"),
        phi=("phi", circ_mean), phi_sd=("phi", circ_std),
        psi=("psi", circ_mean), psi_sd=("psi", circ_std)).round(1)
    print(bb.to_string())
    print("\nreference: alpha-helix (-63, -42); antiparallel beta-sheet (-120, +130)")

    rot = (df[df.aa3.isin(ROTAMER_RESIDUES) & (df.plddt >= PLDDT_SIDECHAIN)]
           .rotamer.value_counts(normalize=True).round(3))
    print(f"\nchi1 rotamer frequencies (pLDDT >= {PLDDT_SIDECHAIN:.0f}): {rot.to_dict()}")
    print("reference: m (~-60) is the most populated for most residue types, then t, then p")
    save(bb.reset_index(), "biology_sanity")

    # ------------------------------------------------------- Q1: capacity
    header("Q1. How many of the 8 dimensions are used?")
    cap = latent_capacity(df)
    cap["status"] = np.where(cap.kl_nats < 0.1, "collapsed",
                     np.where(cap.snr < 1.5, "low-SNR",
                      np.where(cap.snr > 6, "high-precision", "active")))
    print(cap.round(3).to_string(index=False))
    print(f"\ntotal rate {cap.kl_nats.sum():.2f} nats = {cap.bits.sum():.1f} bits/residue")
    print(f"identity alone needs log2(20) = {np.log2(20):.1f} bits")
    save(cap, "latent_capacity")

    # --------------------------------------------- Q2: what the code spends on
    header("Q2. Identity vs everything else")
    vd = variance_decomposition(df, "aa3")
    print(vd.round(3).to_string(index=False))
    mu = df[LATENT_COLS].to_numpy(float)
    tot_between = sum(
        (df.aa3 == a).sum() * ((mu[(df.aa3 == a).to_numpy()].mean(0) - mu.mean(0)) ** 2).sum()
        for a in df.aa3.unique())
    print(f"\npooled over all 8 dims: {tot_between / ((mu - mu.mean(0))**2).sum():.1%} "
          "of latent variance lies BETWEEN residue types")
    save(vd, "variance_decomposition")

    print("\nwhich dimensions a nonlinear readout actually uses "
          "(permutation importance, held-out proteins):")
    imp_id = dimension_importance(df, "aa3").rename(columns={"importance": "imp_identity"})
    rot_src = df[(df.plddt >= PLDDT_SIDECHAIN) & df.aa3.isin(ROTAMER_RESIDUES)]
    imp_rot = dimension_importance(rot_src, "rotamer").rename(columns={"importance": "imp_rotamer"})
    comb = (vd[["dim", "eta2_between"]]
            .merge(imp_id[["dim", "imp_identity"]], on="dim")
            .merge(imp_rot[["dim", "imp_rotamer"]], on="dim"))
    print(comb.round(4).to_string(index=False))
    print(f"  (held-out accuracy: identity {imp_id.held_out_accuracy.iloc[0]:.3f}, "
          f"rotamer {imp_rot.held_out_accuracy.iloc[0]:.3f})")
    save(comb, "dimension_importance")

    # ------------------------------------------------------- Q3: accessibility
    header("Q3. The accessibility ladder")
    print("Decoding z recovers chi1 to ~2 deg (scripts/reconstruction.py), so the")
    print("information is certainly there. These rows ask how it is arranged.\n")

    df = add_neighbour_latents(df)
    hi = df[df.plddt >= PLDDT_SIDECHAIN]
    rot = hi[hi.aa3.isin(ROTAMER_RESIDUES)]

    LADDER = [
        ("trivial (residue identity)", "aa", "linear"),
        ("local Ca trace", "ca", "linear"),
        ("z, linear", "z", "linear"),
        ("z + quadratic invariants, linear", "zz", "linear"),
        ("z per residue type, linear", "aaXz", "linear"),
        ("z, nonlinear", "z", "gbm"),
        ("z + local Ca, nonlinear", "z+ca", "gbm"),
        ("z + neighbour latents, nonlinear", "z+znb", "gbm"),
    ]

    GBM_MAX_ROWS = 40000   # boosted rungs subsample; linear rungs use everything

    def ladder(data, target, kind, period=360.0):
        """One rung per readout, all of them on the same rows.

        Two row traps here, both of which make rungs incomparable. The Ca-trace
        block is undefined near chain ends and numbering gaps (4.5% of rows)
        while `z` is finite everywhere, so each rung has to be restricted to the
        rows EVERY rung can use before any of them is fitted. And the boosted
        rungs subsample, so that subsample is drawn from the same common set.
        The reported n_rows is what was actually fitted, not what was passed in.
        """
        common = _common_rows(data, [spec for _, spec, _ in LADDER], target)
        data = data.loc[common]
        sub = data
        if len(data) > GBM_MAX_ROWS:
            idx = np.random.default_rng(0).choice(len(data), GBM_MAX_ROWS,
                                                  replace=False)
            sub = data.iloc[np.sort(idx)]
        rows = []
        for label, spec, model in LADDER:
            d = sub if model == "gbm" else data
            if kind == "class":
                t = probe_classify(d, target, [spec], permute=False, model=model)
                r = t[t.spec == spec].iloc[0]
                score = dict(accuracy=r.accuracy, macro_f1=r.macro_f1)
            else:
                t = probe_angle(d, target, [spec], model=model, period=period)
                r = t[t.spec == spec].iloc[0]
                score = dict(mae=r.mae, within_30=r.within_30)
            rows.append(dict(readout=label, n_features=int(r.n_features),
                             n_rows=int(t.attrs["n_rows"]), **score))
        return pd.DataFrame(rows)

    for name, target, kind, data in [
        ("residue identity (positive control)", "aa3", "class", df),
        ("chi1 rotamer, 3-way", "rotamer", "class", rot),
        ("secondary structure Q3", "ss3", "class", df),
        ("burial (RSA < 0.25)", "buried", "class", df),
    ]:
        sub = [l for l in LADDER
               if not (target == "aa3" and ("aa" in l[1] or l[2] == "gbm"))]
        saved, LADDER[:] = list(LADDER), sub
        t = ladder(data, target, "class")
        LADDER[:] = saved
        print(f"\n--- {name}   [{len(data):,} residues]")
        print(t.round(4).to_string(index=False))
        save(t, f"ladder_{target}")

    for name, target, data in [("chi1", "chi1", rot), ("phi", "phi", df), ("psi", "psi", df)]:
        t = ladder(data, target, "angle")
        print(f"\n--- {name} (circular MAE, degrees)   [{len(data):,} residues]")
        print(t.round(2).to_string(index=False))
        save(t, f"ladder_angle_{target}")

    rp = args.results / "reconstruction_by_type.csv"
    if rp.exists():
        rt = pd.read_csv(rp)
        # each quantity is weighted by the residues that HAVE it. Using the
        # plain residue count for chi1 divides by the 14.8% of residues (ALA,
        # GLY) that have no chi1 at all, which reports 2.15 deg as 1.85 deg.
        def pooled(col, w):
            m = rt[col].notna() & (rt[w] > 0)
            return (rt.loc[m, col] * rt.loc[m, w]).sum() / rt.loc[m, w].sum()
        print(f"\nDECODER CEILING (round-trip through the full model):")
        print(f"  chi1 MAE {pooled('chi1_mae', 'n_chi1'):.2f} deg "
              f"[over {int(rt.n_chi1.sum()):,} residues with a chi1] | "
              f"phi {pooled('phi_mae', 'n_phi'):.2f} deg | "
              f"psi {pooled('psi_mae', 'n_psi'):.2f} deg | "
              f"sequence recovery {pooled('seq_recovery', 'n'):.4f}")
        print("  -> run scripts/reconstruction.py to regenerate")
    else:
        print("\n(run scripts/reconstruction.py for the decoder ceiling)")

    # ------------------------------------- Q4: is the code identity-conditional?
    header("Q4. Is conformation written in a shared direction, or per residue type?")
    rotdf = rot[rot.rotamer.isin(["m", "t", "p"])]
    per = probe_per_residue_type(rotdf, "rotamer", ["z"])
    pooled = probe_classify(rotdf, "rotamer", ["z"])
    pooled_acc = float(pooled.loc[pooled.spec == "z", "accuracy"].iloc[0])
    pz = per[per.spec == "z"]
    print(f"pooled probe over all residue types : accuracy {pooled_acc:.3f}")
    print(f"mean of per-residue-type probes     : accuracy {pz.accuracy.mean():.3f} "
          f"(n={len(pz)} types)")
    print("\nper residue type:")
    print(pz[["aa3", "n", "accuracy", "macro_f1"]].round(3).to_string(index=False))
    save(per, "rotamer_per_residue_type")

    print("\nDoes the space CLUSTER by biophysical property, or only by identity?")
    print("(k=50 nearest latent neighbours; lift = purity / chance)")
    glob = []
    for lab, data in [("aa3", df), ("ss3", df), ("ss8", df), ("buried", df),
                      ("rotamer", rot)]:
        r = neighbourhood_purity(data, lab).iloc[0]
        glob.append(dict(property=lab, scope="global", n=int(r.n), purity=r.purity,
                         chance=r.chance, lift=r.lift))
    for lab, data in [("ss3", df), ("buried", df), ("rotamer", rot)]:
        r = neighbourhood_purity(data, lab, within_type=True)
        w = r.n.sum()
        glob.append(dict(property=lab, scope="within residue type", n=int(w),
                         purity=(r.purity * r.n).sum() / w,
                         chance=(r.chance * r.n).sum() / w,
                         lift=(r.lift * r.n).sum() / w))
    pur = pd.DataFrame(glob)
    print(pur.round(3).to_string(index=False))
    save(pur, "neighbourhood_purity")

    M = rotamer_transfer(rotdf)
    print(f"\nchi1 t-vs-m direction transfer (AUROC), {len(M)} residue types:")
    print(M.round(2).to_string())
    diag = np.diag(M.to_numpy(float))
    off = M.to_numpy(float)[~np.eye(len(M), dtype=bool)]
    print(f"\nown type (diagonal)   : mean AUROC {diag.mean():.3f}")
    print(f"transferred (off-diag): mean AUROC {off.mean():.3f}")
    print("-> near-diagonal means the latent code for rotamer is conditional on identity")
    M.to_csv(args.results / "rotamer_transfer_auroc.csv")

    A = direction_alignment(rotdf)
    offa = A.to_numpy(float)[~np.eye(len(A), dtype=bool)]
    print(f"\ncosine between per-type rotamer directions: mean {offa.mean():+.3f}, "
          f"|cos| mean {np.abs(offa).mean():.3f}")
    A.to_csv(args.results / "rotamer_direction_cosine.csv")

    # ------------------------------------------------------------- figures
    header("Figures")
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    Z = StandardScaler().fit_transform(df[LATENT_COLS].to_numpy(float))
    sub = np.random.default_rng(0).choice(len(df), min(25000, len(df)), replace=False)
    emb = PCA(n_components=2, random_state=0).fit_transform(Z)

    outs = [
        figures.ramachandran(df, args.figures / "ramachandran.png"),
        figures.capacity(cap, args.figures / "latent_capacity.png"),
        figures.variance_split(vd, args.figures / "variance_split.png"),
        figures.latent_facets(emb[sub], df.aa3.to_numpy()[sub],
                              args.figures / "latent_pca_by_residue.png",
                              "Latent PCA, one panel per residue type"),
        figures.embedding_by_property(emb[sub], df.iloc[sub],
                                      args.figures / "latent_pca_by_property.png",
                                      "Latent PCA coloured by biophysical property "
                                      "(compare: residue identity separates cleanly)"),
        figures.transfer_heatmap(M, args.figures / "rotamer_transfer.png",
                                 "chi1 rotamer direction: fitted on one residue type, tested on another"),
    ]

    def local_pca(d):
        return PCA(n_components=2, random_state=0).fit_transform(
            StandardScaler().fit_transform(d[LATENT_COLS].to_numpy(float)))

    outs.append(figures.within_type_rotamer(
        rotdf, local_pca, args.figures / "within_type_rotamer.png",
        ["LEU", "ILE", "VAL", "THR", "SER"],
        "Within one residue type, latent PCA coloured by chi1 rotamer"))

    if args.tsne:
        from sklearn.manifold import TSNE
        ts = TSNE(n_components=2, init="pca", perplexity=30, random_state=0)
        emb_t = ts.fit_transform(Z[sub])
        outs.append(figures.latent_facets(
            emb_t, df.aa3.to_numpy()[sub],
            args.figures / "latent_tsne_by_residue.png",
            "Latent t-SNE, one panel per residue type"))

    for p in outs:
        print(" ", p)
    print(f"\ntables -> {args.results}/")


if __name__ == "__main__":
    main()
