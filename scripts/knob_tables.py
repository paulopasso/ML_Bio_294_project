"""Emit the exact tables the README quotes, so every number has an artifact.

Reads the full-scale frame-conditioned steering run and writes one CSV per
README table.  Nothing here re-measures anything: it only aggregates
results/knob_frame*.parquet, which scripts/knob_frame.py produced.

    .venv/bin/python scripts/knob_tables.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from laprot import knob  # noqa: E402

RES = Path("results")
ARMS = ["raw", "frameJT", "frameJp", "canon"]
NULLS = ["shuffled", "random", "reversed"]


def rate(d: pd.DataFrame, col: str = "hit") -> tuple[int, int, float]:
    k = int(d[col].sum())
    n = len(d)
    return k, n, (k / n if n else np.nan)


def arm_table(df: pd.DataFrame) -> pd.DataFrame:
    """arm x sarm x dose: hit, strict hit, identity retention, clash."""
    rows = []
    for (arm, sarm, dose), g in df.groupby(["arm", "sarm", "dose"]):
        k, n, p = rate(g, "hit")
        lo, hi = knob.boot_ci(g["hit"].to_numpy(dtype=float))
        rows.append(dict(
            arm=arm, sarm=sarm, dose=float(dose), n=n,
            hit=p, hit_lo=lo, hit_hi=hi,
            hit_strict=g["hit_strict"].mean(),
            identity=g["identity_ok"].mean(),
            clash=g["clashes"].mean(),
            cacb=g["cacb"].mean(),
        ))
    out = pd.DataFrame(rows).sort_values(["arm", "sarm", "dose"])
    return out


def contrast_table(df: pd.DataFrame) -> pd.DataFrame:
    """Fitted direction against EVERY null, per arm and dose."""
    rows = []
    for arm in ARMS:
        a = df[df["arm"] == arm]
        if a.empty:
            continue
        for dose in sorted(a["dose"].unique()):
            if dose == 0:
                continue
            d = a[(a["dose"] == dose) & (a["sarm"] == "direction")]
            k1, n1, p1 = rate(d)
            lo, hi = knob.boot_ci(d["hit"].to_numpy(dtype=float))
            row = dict(arm=arm, dose=float(dose), n=n1, hit=p1,
                       hit_lo=lo, hit_hi=hi)
            for nl in NULLS:
                e = a[(a["dose"] == dose) & (a["sarm"] == nl)]
                k2, n2, p2 = rate(e)
                row[f"{nl}"] = p2
                row[f"z_{nl}"] = knob.two_prop_z(k1, n1, k2, n2)
            rows.append(row)
    return pd.DataFrame(rows)


def conditional_table(df: pd.DataFrame) -> pd.DataFrame:
    """P(target | the residue actually left its source well).

    The unconditional null mostly measures "a random direction does not move
    chi1 at all", which is not the interesting comparison.  This one asks:
    given that the side chain moved, did it move where it was aimed?
    """
    rows = []
    for (arm, sarm), g in df.groupby(["arm", "sarm"]):
        g = g[g["dose"] > 0]
        hits, moved = knob.conditional_hit(
            g["state_dec"].to_numpy(), g["target"].to_numpy(),
            g["src_state"].to_numpy())
        rows.append(dict(arm=arm, sarm=sarm, moved=moved, hits=hits,
                         p_target_given_moved=(hits / moved if moved else np.nan)))
    out = pd.DataFrame(rows)
    # the headline contrast, direction vs each null, pooled over arms that work
    return out.sort_values(["arm", "sarm"])


def nested_table(df: pd.DataFrame) -> pd.DataFrame:
    """Does any null ever succeed where the fitted direction failed?"""
    key = ["population", "sample", "resi", "transition", "arm", "dose"]
    dirn = df[df["sarm"] == "direction"].set_index(key)["hit"]
    rows = []
    for nl in NULLS:
        e = df[df["sarm"] == nl].set_index(key)
        j = e.join(dirn.rename("dir_hit"), how="inner")
        miss = j[~j["dir_hit"].astype(bool)]
        rows.append(dict(null=nl, n_direction_missed=len(miss),
                         null_hit_rate_there=miss["hit"].mean()))
    return pd.DataFrame(rows)


def bytype_table(df: pd.DataFrame, arm: str, dose: float) -> pd.DataFrame:
    """Per residue type at one operating point, with its null."""
    a = df[(df["arm"] == arm) & (df["dose"] == dose)]
    rows = []
    for aa, g in a.groupby("aa3"):
        d = g[g["sarm"] == "direction"]
        s = g[g["sarm"] == "shuffled"]
        k1, n1, p1 = rate(d)
        k2, n2, p2 = rate(s)
        rows.append(dict(aa3=aa, n=n1, hit=p1, hit_strict=d["hit_strict"].mean(),
                         identity=d["identity_ok"].mean(), shuffled=p2,
                         z=knob.two_prop_z(k1, n1, k2, n2)))
    return pd.DataFrame(rows).sort_values("hit", ascending=False)


def main() -> None:
    df = pd.read_parquet(RES / "knob_frame.parquet")
    multi = pd.read_parquet(RES / "knob_frame_multi.parquet")

    writes = {
        "knob_frame_arms.csv": arm_table(df),
        "knob_frame_contrast.csv": contrast_table(df),
        "knob_frame_conditional.csv": conditional_table(df),
        "knob_frame_nested.csv": nested_table(df),
        "knob_frame_bytype.csv": bytype_table(df, "canon", 6.0),
        "knob_frame_bytype_raw.csv": bytype_table(df, "frameJT", 2.0),
        "knob_frame_multi.csv": multi.groupby(["sarm", "dose"]).mean(
            numeric_only=True).reset_index(),
    }
    for name, t in writes.items():
        t.to_csv(RES / name, index=False, float_format="%.4f")
        print(f"wrote results/{name}  ({len(t)} rows)")

    print("\n=== headline: best dose per arm, direction vs shuffled-label null ===")
    c = writes["knob_frame_contrast.csv"]
    for arm in ARMS:
        a = c[c["arm"] == arm]
        if a.empty:
            continue
        b = a.loc[a["hit"].idxmax()]
        print(f"  {arm:8s} dose {b['dose']:.0f}  hit {b['hit']:.3f} "
              f"[{b['hit_lo']:.3f},{b['hit_hi']:.3f}]  "
              f"shuffled {b['shuffled']:.3f}  z={b['z_shuffled']:+.1f}  "
              f"reversed {b['reversed']:.3f}  z={b['z_reversed']:+.1f}")

    print("\n=== conditional P(target | moved), fitted vs nulls ===")
    cd = writes["knob_frame_conditional.csv"]
    for arm in ARMS:
        a = cd[cd["arm"] == arm]
        if a.empty:
            continue
        d = a[a["sarm"] == "direction"].iloc[0]
        s = a[a["sarm"] == "shuffled"]
        sv = s.iloc[0] if len(s) else None
        z = (knob.two_prop_z(d["hits"], d["moved"], sv["hits"], sv["moved"])
             if sv is not None else np.nan)
        print(f"  {arm:8s} direction {d['p_target_given_moved']:.3f} "
              f"(n_moved={int(d['moved'])})"
              + (f"  shuffled {sv['p_target_given_moved']:.3f} z={z:+.1f}"
                 if sv is not None else ""))

    print("\n=== nestedness ===")
    print(writes["knob_frame_nested.csv"].to_string(index=False))


if __name__ == "__main__":
    main()
