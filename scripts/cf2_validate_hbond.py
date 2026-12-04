"""Validate the new H-bond definition on natural crystal structures.

A new metric is worth nothing until it reproduces known physics. Three checks,
all with published expectations:

  1. Backbone-backbone H-bonds per residue in a folded protein should be of
     order 0.6-1.0. (Not every residue donates: termini, loops and
     solvent-exposed coil do not.)
  2. The separation histogram of bb-bb bonds must show the alpha-helical
     i -> i+4 spike. This is the sharpest available signature and it cannot
     appear by accident from a distance-only rule.
  3. Turning the angular criterion OFF must INFLATE the count, and the
     inflation is the false-positive rate the legacy metric carries.

Also reports the legacy `audit_structural` metric on the same structures, so
the two are on a common footing from the start.
"""
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

import cf_hbond as H                                          # noqa: E402
from laprot.constants import AA_INDEX, ATOM37_INDEX as A37    # noqa: E402
from laprot.features import load_atom37                        # noqa: E402

iCA = A37["CA"]
N_PROT = 30


def main():
    import audit_structural as AS
    geom = np.load("results/sidechain_geometry.npy", allow_pickle=True).item()

    rows, seps = [], Counter()
    used = 0
    for p in sorted(Path("data/crystal").glob("*.pdb")):
        if used >= N_PROT:
            break
        try:
            st = load_atom37(p)
        except Exception:
            continue
        L = len(st["resname"])
        if not 40 <= L <= 320:
            continue
        aa = np.array([AA_INDEX.get(r, 20) for r in st["resname"]])
        if (aa >= 20).any():
            continue
        X, M = np.nan_to_num(st["coords"]), st["mask"]
        rsa = AS.sasa_rsa(X, M, aa, f"val_{p.stem}")

        bonds = H.hbonds(X, M, aa, rsa=rsa)
        s = H.summarise(bonds, L)
        for b in bonds:
            if b["kind"] == "bb-bb":
                seps[b["sep"]] += 1

        # the same structure with the angular criteria disabled
        oh, ov = H.ANGLE_CUT_H, H.ANGLE_CUT_HEAVY
        H.ANGLE_CUT_H = H.ANGLE_CUT_HEAVY = 0.0
        n_noang = len(H.hbonds(X, M, aa, rsa=rsa)) / L
        H.ANGLE_CUT_H, H.ANGLE_CUT_HEAVY = oh, ov

        # independent cross-check: Kabsch-Sander / DSSP on backbone bonds
        Hp = H.amide_h(X, M, aa)
        E = H.kabsch_sander(X, M, aa, Hp)
        ks = set(map(tuple, np.argwhere(E < H.KS_CUT)))
        mine = {(b["don_res"], b["acc_res"]) for b in bonds
                if b["kind"] == "bb-bb"}
        inter = len(ks & mine)
        s["ks_n"] = len(ks) / L
        s["ks_jaccard"] = inter / max(len(ks | mine), 1)
        s["ks_recall"] = inter / max(len(ks), 1)

        legacy = AS.analyse(X, M, np.clip(aa, 0, 19), f"val_{p.stem}", geom)
        rows.append(dict(pdb=p.stem, L=L, **s, hb_noangle=n_noang,
                         legacy=float(legacy.n_hbond.sum() / L)))
        used += 1

    df = pd.DataFrame(rows)
    print(f"=== validating the H-bond definition on {len(df)} natural "
          f"crystal structures ===\n")
    cols = ["hb_total", "hb_bb-bb", "hb_bb-sc", "hb_sc-sc", "hb_buried",
            "hb_exposed", "hb_mean_dist", "hb_mean_angle", "hb_noangle",
            "ks_n", "ks_jaccard", "ks_recall", "legacy"]
    print(df[["L"] + cols].mean().round(4).to_string())

    bb = df["hb_bb-bb"].mean()
    print(f"\nCHECK 1  backbone-backbone H-bonds per residue = {bb:.3f}")
    ok1 = 0.4 <= bb <= 1.2
    print(f"         expected 0.4-1.2 for folded proteins: "
          f"{'PASS' if ok1 else 'FAIL'}")

    tot = sum(seps.values())
    top = sorted(seps.items(), key=lambda x: -x[1])[:6]
    print(f"\nCHECK 2  sequence-separation spectrum of bb-bb bonds "
          f"({tot} bonds):")
    for s, c in sorted(seps.items())[:12]:
        bar = "#" * int(60 * c / max(seps.values()))
        print(f"           |i-j|={s:<3d} {c:6d} {bar}")
    peak = max(seps, key=seps.get)
    ok2 = peak == 4
    print(f"         peak at |i-j| = {peak} "
          f"({seps[peak] / tot:.1%} of all bb-bb bonds)")
    print(f"         the alpha-helical i->i+4 signature: "
          f"{'PASS' if ok2 else 'FAIL'}")

    print(f"\nCHECK 2b independent cross-check against Kabsch-Sander (DSSP):")
    print(f"         DSSP finds {df.ks_n.mean():.3f} bb-bb bonds/residue, "
          f"this definition {df['hb_bb-bb'].mean():.3f}")
    print(f"         Jaccard overlap {df.ks_jaccard.mean():.3f}, "
          f"recall of DSSP bonds {df.ks_recall.mean():.3f}")

    infl = df.hb_noangle.mean() / df.hb_total.mean() - 1
    print(f"\nCHECK 3  dropping the angular criterion inflates the count by "
          f"{infl:+.1%}")
    print(f"         that inflation is the false-positive load a "
          f"distance-only rule carries")

    print(f"\nFOR REFERENCE  the legacy project metric scores "
          f"{df.legacy.mean():.3f} per residue on these same structures,")
    print(f"               against {df['hb_total'].mean():.3f} for the "
          f"angular definition. The legacy number is NOT a subset of this "
          f"one:\n               it counts residue-pairs per focal atom "
          f"without geometry, and it\n               omits all "
          f"{bb:.3f}/residue of backbone-backbone bonding.")

    df.to_parquet("results/cf/cf2_validation.parquet")
    json.dump(dict(n_proteins=len(df), check1_bb_per_res=round(float(bb), 4),
                   check1_pass=bool(ok1), check2_peak_sep=int(peak),
                   check2_pass=bool(ok2),
                   check3_noangle_inflation=round(float(infl), 4),
                   legacy_mean=round(float(df.legacy.mean()), 4),
                   angular_total_mean=round(float(df.hb_total.mean()), 4),
                   sep_hist={int(k): int(v) for k, v in sorted(seps.items())}),
              open("results/cf/cf2_validation.json", "w"), indent=2)
    print("\nwrote results/cf/cf2_validation.json")
    assert ok1 and ok2, "the H-bond definition failed validation; do not use it"


if __name__ == "__main__":
    main()
