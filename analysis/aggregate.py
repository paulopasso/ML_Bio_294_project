#!/usr/bin/env python
"""T7: load every Parquet output, validate the schema, aggregate, and plot.

Bootstrap resampling is at the **chain** level throughout. Residues within a
chain share an orientation, a fold and a crystallisation condition, so a
residue-level bootstrap would understate every interval -- by a factor that
grows with how many residues each chain contributes.

Writes `results/tidy.parquet`, `results/summary/*.csv`, and
`figures/F1..F6_{light,dark}.{pdf,png}`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from latentrot import plots as V          # sets the Agg backend
from latentrot.io import CANONICAL, read_table, write_table

import matplotlib.pyplot as plt


# --------------------------------------------------------------------------
# bootstrap
# --------------------------------------------------------------------------
def boot_ci(df, value, group_col="chain_key", n_boot=2000, seed=0,
            stat="mean", alpha=0.05):
    """Chain-level bootstrap CI for a mean. Returns (point, lo, hi, n_chains, n_rows).

    Resamples CHAINS with replacement and recomputes the statistic over all
    residues of the drawn chains, so a chain contributing 20 residues can
    enter or leave the sample as a block. A residue-level bootstrap would
    treat those 20 as independent and understate the interval.

    For the mean this is done in closed form: the mean over a multiset of
    chains is `sum(per-chain sums) / sum(per-chain counts)`, so one
    (n_boot x n_chains) index draw produces every replicate at once. The
    naive loop re-concatenates arrays per replicate and is ~1000x slower,
    which matters because this is called a few thousand times.
    """
    d = df[[group_col, value]].dropna()
    if not len(d):
        return (np.nan, np.nan, np.nan, 0, 0)
    # bool sums as int in pandas, so a boolean rate needs no conversion here
    g = d.groupby(group_col)[value]
    sums = g.sum().to_numpy(dtype=float)
    cnts = g.count().to_numpy(dtype=float)
    n_chains, n_rows = len(sums), int(len(d))
    point = float(sums.sum() / cnts.sum())
    if n_chains < 2:
        return point, np.nan, np.nan, n_chains, n_rows
    if stat != "mean":
        raise ValueError("only the mean has the closed-form path")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_chains, size=(n_boot, n_chains))
    draws = sums[idx].sum(1) / np.maximum(cnts[idx].sum(1), 1e-12)
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return point, float(lo), float(hi), n_chains, n_rows


def curve(df, value, by="alpha", **kw):
    """Point estimate and chain-level CI at every level of `by`."""
    rows = []
    for v, g in df.groupby(by):
        p, lo, hi, nc, nr = boot_ci(g, value, **kw)
        rows.append(dict(**{by: v}, point=p, lo=lo, hi=hi,
                         n_chains=nc, n_rows=nr))
    return pd.DataFrame(rows).sort_values(by).reset_index(drop=True)


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def load_all(paths: dict) -> dict:
    out = {}
    for k, p in paths.items():
        p = Path(p)
        if not p.exists():
            print(f"  (missing) {k}: {p}")
            continue
        df = read_table(p)
        extra = set(df.columns) - CANONICAL
        if extra:
            raise SystemExit(f"{p} has non-canonical columns {sorted(extra)}")
        if "pdb_id" in df and "chain" in df:
            df["chain_key"] = df.pdb_id + "_" + df.chain
        out[k] = df
        print(f"  {k}: {len(df):,} rows, {df.get('chain_key', pd.Series()).nunique()} chains")
    return out


def ceiling_rates(ceil: pd.DataFrame, aa: str) -> pd.DataFrame:
    """Per-native-class round-trip rate: the denominator for every T3 rate."""
    c = ceil[ceil.native_aa == aa].copy()
    c["class_match"] = c.native_rotamer == c.decoded_rotamer
    rows = []
    for cl, g in c.groupby("native_rotamer"):
        p, lo, hi, nc, nr = boot_ci(g, "class_match")
        pi, loi, hii, _, _ = boot_ci(g, "identity_kept")
        rows.append(dict(native_rotamer=cl, n=len(g), n_chains=nc,
                         class_match=p, class_match_lo=lo, class_match_hi=hi,
                         identity_kept=pi, identity_lo=loi, identity_hi=hii,
                         chi1_mae=g.chi1_err.mean(), chi2_mae=g.chi2_err.mean(),
                         sc_rmsd=g.sc_rmsd.mean()))
    return pd.DataFrame(rows).sort_values("n", ascending=False)


def target_ceiling(ceil: pd.DataFrame, aa: str, target: str) -> float:
    """Fraction of residues NATIVELY in `target` that round-trip into it.

    This is the right denominator for "did the edit reach `target`": it is the
    rate at which the autoencoder can represent that class at all.
    """
    c = ceil[(ceil.native_aa == aa) & (ceil.native_rotamer == target)]
    if not len(c):
        return np.nan
    return float((c.native_rotamer == c.decoded_rotamer).mean())


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
def KIND(s):
    """direction_id -> direction family.

    `d_soft` carries its penalty weight in the id (`d_soft_10:mt->tp`), so a
    plain split on ':' yields `d_soft_10` and a filter written against the
    family name `d_soft` silently matches nothing. That is exactly what
    happened the first time these figures were rendered: the soft directions
    were computed, swept and written, and then dropped from every plot
    without an error. The weight is kept in `KIND_W`.
    """
    return s.str.split(":").str[0].str.replace(r"_[0-9.]+$", "", regex=True)


def KIND_W(s):
    """direction_id -> penalty weight for d_soft, else None."""
    return s.str.extract(r"^d_soft_([0-9.]+):")[0]


def f1_dose_response(d, out_dir, ceil_line, mode):
    """Joint success vs dose, per condition, with the random band and ceiling.

    Three panels rather than two: the two frames, plus the soft-penalty sweep,
    which needs its own axes because four penalty weights alongside the two
    raw families would be six series and the categorical palette stops at
    four. Both signs of the dose are shown -- a negative dose moves away from
    the target class and is the cheapest internal check that the direction is
    signed the way it claims.
    """
    t = V.style(mode)
    s = d["sweep"]
    s = s.assign(kind=KIND(s.direction_id), w=KIND_W(s.direction_id))
    frames = [f for f in ("global", "canonical") if f in set(s.frame)]
    npan = len(frames) + 1
    fig, axes = plt.subplots(1, npan, figsize=(5.0 * npan, 4.0), sharey=True,
                             squeeze=False)
    for ax, frame in zip(axes[0], frames):
        ss = s[(s.frame == frame) & (s.condition == "edit")]
        kinds = [k for k in ("d_raw_mean", "d_raw_logit", "d_orth")
                 if k in set(ss.kind)]
        series = [(k, ss[ss.kind == k]) for k in kinds]
        soft = ss[ss.kind == "d_soft"]
        if len(soft):
            # one representative weight here; the full sweep is the 3rd panel
            w = sorted(set(soft.w.dropna()), key=float)[len(set(soft.w.dropna())) // 2]
            series.append((f"d_soft (w={w})", soft[soft.w == w]))
        for ci, (lab, g) in enumerate(series[:4]):
            c = curve(g, "joint_success")
            ax.plot(c.alpha, c.point, color=V.CAT[ci], label=lab, zorder=3)
            ax.fill_between(c.alpha, c.lo, c.hi, color=V.CAT[ci], alpha=0.16,
                            linewidth=0, zorder=2)
            V.label_end(ax, c.alpha.to_numpy(), c.point.to_numpy(), lab,
                        V.CAT[ci], t)
        if "controls" in d:
            r = d["controls"]
            r = r[(r.condition == "random") & (r.frame == frame)]
            if len(r):
                c = curve(r, "joint_success")
                V.band(ax, c.alpha, c.lo, c.hi, t,
                       label="random, norm-matched (95% CI)")
                ax.plot(c.alpha, c.point, color=t["muted"], linewidth=1.4,
                        linestyle=(0, (2, 2)), zorder=2)
        if np.isfinite(ceil_line):
            V.rule(ax, ceil_line, t, f"T1 ceiling {ceil_line:.0%}", left=True)
        V.tidy(ax, t, "dose α  (latent std units)",
               "joint success" if frame == frames[0] else None,
               f"{frame} frame", pct=True)
        ax.set_xscale("symlog", linthresh=0.1)
        ax.legend(loc="upper left", fontsize=8)

    ax = axes[0][-1]
    frame = "canonical" if "canonical" in frames else frames[0]
    soft = s[(s.frame == frame) & (s.condition == "edit") & (s.kind == "d_soft")]
    ws = sorted(set(soft.w.dropna()), key=float)
    for ci, w in enumerate(ws[:4]):
        c = curve(soft[soft.w == w], "joint_success")
        ax.plot(c.alpha, c.point, color=V.CAT[ci], label=f"w = {w}", zorder=3)
        ax.fill_between(c.alpha, c.lo, c.hi, color=V.CAT[ci], alpha=0.16,
                        linewidth=0, zorder=2)
        V.label_end(ax, c.alpha.to_numpy(), c.point.to_numpy(), f"w={w}",
                    V.CAT[ci], t)
    if np.isfinite(ceil_line):
        V.rule(ax, ceil_line, t, f"T1 ceiling {ceil_line:.0%}", left=True)
    V.tidy(ax, t, "dose α  (latent std units)", None,
           f"d_soft penalty sweep ({frame})", pct=True)
    ax.set_xscale("symlog", linthresh=0.1)
    ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("F1 — rotamer reached AND identity kept, vs dose", x=0.01,
                 ha="left")
    fig.tight_layout()
    return V.save(fig, out_dir, "F1_dose_response", mode)


def f2_tradeoff(d, out_dir, mode):
    """The tradeoff curve: rotamer change on x, identity preservation on y."""
    t = V.style(mode)
    s = d["sweep"]
    frames = [f for f in ("global", "canonical") if f in set(s.frame)]
    fig, axes = plt.subplots(1, len(frames), figsize=(5.2 * len(frames), 4.2),
                             sharey=True, squeeze=False)
    for ax, frame in zip(axes[0], frames):
        # non-negative doses only: the trace is meant to be read as a path
        # swept by increasing alpha, and folding the negative half back in
        # makes it double back on itself. F1 shows both signs.
        ss = s[(s.frame == frame) & (s.condition == "edit") & (s.alpha >= 0)]
        ss = ss.assign(kind=KIND(ss.direction_id), w=KIND_W(ss.direction_id))
        # one soft weight, as in F1: the tradeoff plane gets unreadable past
        # four traces, and the penalty sweep has its own panel there
        soft_w = sorted(set(ss[ss.kind == "d_soft"].w.dropna()), key=float)
        keep_soft = soft_w[len(soft_w) // 2] if soft_w else None
        kinds = [k for k in ("d_raw_mean", "d_raw_logit", "d_soft", "d_orth")
                 if k in set(ss.kind)]
        for ci, k in enumerate(kinds[:4]):
            g = ss[ss.kind == k]
            if k == "d_soft" and keep_soft is not None:
                g = g[g.w == keep_soft]
            x = curve(g, "reached_target")
            y = curve(g, "identity_kept")
            ax.plot(x.point, y.point, color=V.CAT[ci], marker="o",
                    markersize=4, label=k, zorder=3)
            for al, xv, yv in zip(x.alpha, x.point, y.point):
                if al in (0.0,) or np.isclose(al, x.alpha.max()):
                    ax.annotate(f"α={al:g}", (xv, yv), fontsize=7,
                                color=t["ink2"], textcoords="offset points",
                                xytext=(4, -9))
            V.label_end(ax, x.point.to_numpy(), y.point.to_numpy(), k,
                        V.CAT[ci], t)
        V.tidy(ax, t, "reached the target rotamer class",
               "identity still leucine" if frame == frames[0] else None,
               f"{frame} frame  (α from 0 to 8)")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(loc="lower left", fontsize=8)
    fig.suptitle("F2 — the tradeoff, parameterised by dose", x=0.01, ha="left")
    return V.save(fig, out_dir, "F2_tradeoff", mode)


def f3_chi_density(d, out_dir, mode, frame="canonical", kind="d_raw_mean"):
    """chi1/chi2 density across dose, with native and reconstruction panels.

    Two things this has to get right or it misleads. The doses shown must
    span the transition -- an evenly spaced pick lands on 0.26 and 1.86 and
    skips the 3.0-4.9 window where everything happens. And the native and
    reconstruction reference panels must show the SAME residues that were
    steered, not the whole leucine population: otherwise the reference
    densities include classes that were never edit targets and the reader
    compares two different samples.
    """
    t = V.style(mode)
    s = d["sweep"]
    s = s[(s.frame == frame) & (s.condition == "edit")
          & (KIND(s.direction_id) == kind) & (s.alpha >= 0)]
    if not len(s):
        return []
    aa = s.native_aa.iloc[0]
    doses = sorted(set(s.alpha))
    # the dose closest to each landmark fraction of the transition
    want = [0.0, 1.9, 3.0, 4.9, 8.0]
    pick, seen = [], set()
    for w in want:
        k = min(doses, key=lambda x: abs(x - w))
        if k not in seen:
            seen.add(k)
            pick.append(k)

    ceil = d["ceiling"]
    steered = set(zip(s.pdb_id, s.chain, s.resi))
    cc = ceil[[(a_, b_, c_) in steered
               for a_, b_, c_ in zip(ceil.pdb_id, ceil.chain, ceil.resi)]]
    if not len(cc):
        cc = ceil[ceil.native_aa == aa]

    panels = [("native", None), ("reconstruction", None)] + \
             [("dose", p_) for p_ in pick if p_ > 0]
    cols = min(len(panels), 3)
    rowsn = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rowsn, cols, figsize=(3.3 * cols, 3.2 * rowsn),
                             squeeze=False)
    cm = V.seq_cmap(mode)
    bins = [np.linspace(-180, 180, 37), np.linspace(-180, 180, 37)]
    for ax, (what, p_) in zip(axes.ravel(), panels):
        if what == "native":
            x, y = cc.chi1_native, cc.chi2_native
            title = f"native  (n={len(cc)})"
        elif what == "reconstruction":
            x, y = cc.chi1, cc.chi2
            title = f"reconstruction, α = 0  (n={len(cc)})"
        else:
            g = s[s.alpha == p_]
            x, y = g.chi1, g.chi2
            title = f"α = {p_:.2f}  (n={len(g)})"
        m = np.isfinite(x) & np.isfinite(y)
        ax.hist2d(np.asarray(x)[m], np.asarray(y)[m], bins=bins, cmap=cm,
                  cmin=1)
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xticks([-180, -90, 0, 90, 180])
        ax.set_yticks([-180, -90, 0, 90, 180])
        ax.set_xlabel("χ1 (°)")
        ax.set_ylabel("χ2 (°)")
        ax.set_facecolor(t["surface"])
        # mark the two wells the sweep moves between
        for cx, cy, lab in ((-65, 175, "mt"), (-177, 65, "tp")):
            ax.plot(cx, cy, marker="o", ms=9, mfc="none", mew=1.4,
                    color=t["ink2"], zorder=5)
            ax.annotate(lab, (cx, cy), textcoords="offset points",
                        xytext=(9, -11), fontsize=7.5, color=t["ink2"])
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    fig.suptitle(f"F3 — χ1/χ2 density across dose ({aa}, {frame} frame, "
                 f"{kind}): flip or smear?", x=0.01, ha="left")
    fig.tight_layout()
    return V.save(fig, out_dir, "F3_chi_density", mode)


def f4_geometry(d, out_dir, mode, frame="canonical"):
    """Geometry validity and clash rate vs dose, against both baselines."""
    t = V.style(mode)
    s = d["sweep"]
    s = s[(s.frame == frame) & (s.condition == "edit") & (s.alpha >= 0)]
    s = s.assign(kind=KIND(s.direction_id), w=KIND_W(s.direction_id))
    soft_w = sorted(set(s[s.kind == "d_soft"].w.dropna()), key=float)
    if soft_w:
        keep = soft_w[len(soft_w) // 2]
        s = s[(s.kind != "d_soft") | (s.w == keep)]
    ceil = d["ceiling"]
    aa = s.native_aa.iloc[0] if len(s) else "LEU"
    cc = ceil[ceil.native_aa == aa]
    specs = [("bond_z_max", "max |z|, bond lengths (Engh–Huber)"),
             ("angle_z_max", "max |z|, bond angles"),
             ("n_clashes", "clashes per residue (overlap > 0.4 Å)"),
             ("max_vdw_overlap", "max vdW overlap (Å)")]
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.2))
    for ax, (col, lab) in zip(axes.ravel(), specs):
        kinds = [k for k in ("d_raw_mean", "d_raw_logit", "d_soft", "d_orth")
                 if k in set(s.kind)]
        for ci, k in enumerate(kinds[:4]):
            c = curve(s[s.kind == k], col)
            ax.plot(c.alpha, c.point, color=V.CAT[ci], label=k, zorder=3)
            ax.fill_between(c.alpha, c.lo, c.hi, color=V.CAT[ci], alpha=0.16,
                            linewidth=0, zorder=2)
            V.label_end(ax, c.alpha.to_numpy(), c.point.to_numpy(), k,
                        V.CAT[ci], t)
        nat_col = {"n_clashes": "n_clashes_native",
                   "max_vdw_overlap": "max_vdw_overlap_native"}.get(col)
        # the two reference levels sit at almost the same height for the
        # clash metrics, so they are labelled on opposite sides
        if nat_col and nat_col in cc:
            V.rule(ax, float(cc[nat_col].mean()), t, "native", left=True)
        if col in cc:
            V.rule(ax, float(cc[col].mean()), t, "reconstruction",
                   ls=(0, (1, 2)))
        V.tidy(ax, t, "dose α  (latent std units)", lab)
        ax.set_xscale("symlog", linthresh=0.1)
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle(f"F4 — what the edit costs geometrically ({frame} frame)",
                 x=0.01, ha="left")
    fig.tight_layout()
    return V.save(fig, out_dir, "F4_geometry", mode)


def f5_specificity(d, out_dir, mode):
    """On-target vs collateral change, and the specificity ratio."""
    t = V.style(mode)
    if "controls" not in d:
        return []
    c = d["controls"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
    ax = axes[0]
    on = c[c.condition.str.startswith("collateral")]
    if len(on):
        cu = curve(on.drop_duplicates(["chain_key", "resi", "alpha"]), "sc_rmsd")
        ax.plot(cu.alpha, cu.point, color=V.CAT[0], label="on-target", zorder=3)
        ax.fill_between(cu.alpha, cu.lo, cu.hi, color=V.CAT[0], alpha=0.16,
                        linewidth=0)
        V.label_end(ax, cu.alpha.to_numpy(), cu.point.to_numpy(), "on-target",
                    V.CAT[0], t)
        for ci, scope in enumerate(("seq", "space"), start=1):
            g = on[on.condition == f"collateral_{scope}"]
            if not len(g):
                continue
            cu2 = curve(g, "collateral_sc_rmsd")
            lab = {"seq": "neighbours ±1..4", "space": "within 8 Å Cα"}[scope]
            ax.plot(cu2.alpha, cu2.point, color=V.CAT[ci], label=lab, zorder=3)
            ax.fill_between(cu2.alpha, cu2.lo, cu2.hi, color=V.CAT[ci],
                            alpha=0.16, linewidth=0)
            V.label_end(ax, cu2.alpha.to_numpy(), cu2.point.to_numpy(), lab,
                        V.CAT[ci], t)
    V.tidy(ax, t, "dose α  (latent std units)",
           "side-chain RMSD vs native (Å)", "displacement")
    ax.set_xscale("symlog", linthresh=0.1)
    ax.legend(loc="upper left", fontsize=8)

    ax = axes[1]
    for ci, scope in enumerate(("seq", "space")):
        g = c[c.condition == f"collateral_{scope}"]
        if not len(g):
            continue
        cu = curve(g, "specificity_ratio")
        lab = {"seq": "vs neighbours ±1..4", "space": "vs within 8 Å Cα"}[scope]
        ax.plot(cu.alpha, cu.point, color=V.CAT[ci], label=lab, zorder=3)
        ax.fill_between(cu.alpha, cu.lo, cu.hi, color=V.CAT[ci], alpha=0.16,
                        linewidth=0)
        V.label_end(ax, cu.alpha.to_numpy(), cu.point.to_numpy(), lab,
                    V.CAT[ci], t)
    V.rule(ax, 1.0, t, "no specificity")
    V.tidy(ax, t, "dose α  (latent std units)",
           "on-target ÷ collateral RMSD", "specificity")
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_yscale("log")
    ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("F5 — is the edit addressed to the residue it was applied to?",
                 x=0.01, ha="left")
    fig.tight_layout()
    return V.save(fig, out_dir, "F5_specificity", mode)


def f6_transfer(d, out_dir, mode):
    """fit-stratum x test-stratum joint success, at two informative doses.

    Dose choice matters more here than anywhere else. Taking the middle of
    the grid lands below the transition, where every cell is 0.00 and the
    heatmap says nothing; taking the top lands at saturation, where every
    cell is 1.00 and it says nothing again (though *that* is itself the
    result). So two panels are drawn: the dose whose overall rate is nearest
    half-maximum, where the matrix has the most power to show off-diagonal
    structure, and the operating dose, where the question is whether
    saturation is uniform.
    """
    t = V.style(mode)
    if "transfer" not in d:
        return []
    tr = d["transfer"]
    per = tr[tr.alpha > 0].groupby("alpha").joint_success.mean()
    if per.empty:
        return []
    a_half = float((per - 0.5).abs().idxmin())
    a_op = float(per.idxmax())
    doses = [a_half] + ([a_op] if a_op != a_half else [])
    titles = ["nearest half-maximum", "operating dose"]

    fits = [x for x in sorted(set(tr.fit_stratum)) if x != "ALL"] + \
           (["ALL"] if "ALL" in set(tr.fit_stratum) else [])
    tests = sorted(set(tr.test_stratum))
    fig, axes = plt.subplots(
        1, len(doses),
        figsize=(1.2 + (1.3 + 1.15 * len(tests)) * len(doses),
                 1.7 + 0.8 * len(fits)),
        squeeze=False)
    im = None
    for ax, op, lab in zip(axes[0], doses, titles):
        g = tr[tr.alpha == op]
        Mx = np.full((len(fits), len(tests)), np.nan)
        N = np.zeros_like(Mx)
        for i, f in enumerate(fits):
            for j, s_ in enumerate(tests):
                sub = g[(g.fit_stratum == f) & (g.test_stratum == s_)]
                if len(sub):
                    Mx[i, j] = sub.joint_success.mean()
                    N[i, j] = len(sub)
        im = ax.imshow(Mx, cmap=V.seq_cmap(mode), vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(tests)), tests)
        ax.set_yticks(range(len(fits)), fits)
        ax.set_xlabel("tested on")
        if ax is axes[0][0]:
            ax.set_ylabel("direction fitted on")
        for i in range(len(fits)):
            for j in range(len(tests)):
                if not np.isfinite(Mx[i, j]):
                    continue
                # label ink picked for contrast against the cell, not from
                # the series palette
                dark_bg = (Mx[i, j] > 0.55) if mode == "light" else (Mx[i, j] < 0.55)
                ink = "#ffffff" if dark_bg else t["ink"]
                ax.text(j, i, f"{Mx[i, j]:.2f}\nn={int(N[i, j])}", ha="center",
                        va="center", fontsize=7.5, color=ink)
        ax.set_title(f"{lab}: α = {op:.2f}", loc="left", fontsize=9.5)
    cb = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.03, pad=0.02)
    cb.set_label("joint success", color=t["ink2"])
    cb.outline.set_edgecolor(t["axis"])
    fig.suptitle("F6 — stratified transfer: does a direction fitted on one "
                 "burial class work on another?", x=0.01, ha="left")
    return V.save(fig, out_dir, "F6_transfer", mode)


# --------------------------------------------------------------------------
def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--figures", default="figures")
    p.add_argument("--aa", default="LEU")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    R = Path(a.results)

    print("loading")
    d = load_all({"ceiling": R / "ceiling.parquet",
                  "sweep": R / "sweep.parquet",
                  "sweep_fit": R / "sweep_fit.parquet",
                  "controls": R / "controls.parquet",
                  "controls_fitted": R / "controls_fitted.parquet",
                  "transfer": R / "transfer.parquet"})
    # The fitted arm is run as a separate invocation so that it lands on the
    # control grid rather than the sweep grid; merging it here is what makes
    # every control comparison paired on the same residues and doses.
    if "controls" in d and "controls_fitted" in d:
        d["controls"] = pd.concat([d["controls"], d.pop("controls_fitted")],
                                  ignore_index=True)
        # `chain_key` is a convenience column load_all adds, not part of the
        # canonical vocabulary, so it is dropped before writing
        write_table(d["controls"].drop(columns=["chain_key"]),
                    R / "controls_all.parquet",
                    dict(note="controls.parquet + controls_fitted.parquet"))
        print(f"  controls+fitted: {len(d['controls']):,} rows")
    if "ceiling" not in d or "sweep" not in d:
        raise SystemExit("need results/ceiling.parquet and results/sweep.parquet")

    out = R / "summary"
    out.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------- ceiling
    ce = ceiling_rates(d["ceiling"], a.aa)
    ce.to_csv(out / f"ceiling_{a.aa}.csv", index=False)
    print(f"\nT1 ceiling for {a.aa}, per native rotamer class:")
    print(ce.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # --------------------------------------------------------- dose curves
    s = d["sweep"]
    s = s.assign(kind=KIND(s.direction_id))
    tgt = sorted(set(s.target_rotamer))
    ceil_for_target = {g: target_ceiling(d["ceiling"], a.aa, g) for g in tgt}
    print(f"\ntarget-class ceilings: "
          f"{ {k: (round(v, 4) if np.isfinite(v) else None) for k, v in ceil_for_target.items()} }")

    rows = []
    for (frame, kind, cond), g in s.groupby(["frame", "kind", "condition"]):
        for metric in ("reached_target", "identity_kept", "joint_success",
                       "n_clashes", "max_vdw_overlap", "bond_z_max",
                       "angle_z_max", "bb_rmsd_NCO", "cb_dev", "sc_rmsd",
                       # the two smearing statistics: `rotamer_outlier` is the
                       # fraction of decoded side chains sitting in no well at
                       # all, and `decoded_mode_dist` is how far from the
                       # nearest well they sit. A direction that transfers
                       # mass between wells leaves both flat; one that smears
                       # pushes both up in the middle of the dose range.
                       "rotamer_outlier", "decoded_mode_dist",
                       "chi1_err", "chi2_err", "phi_shift", "psi_shift"):
            c = curve(g, metric, n_boot=a.n_boot, seed=a.seed)
            for _, r in c.iterrows():
                rows.append(dict(frame=frame, kind=kind, condition=cond,
                                 metric=metric, **r.to_dict()))
    dose = pd.DataFrame(rows)
    dose.to_csv(out / "dose_curves.csv", index=False)

    # smearing, stated as its own table so it cannot be overlooked: at each
    # dose, how much of the population is between wells rather than in one
    sm = dose[(dose.condition == "edit")
              & dose.metric.isin(["rotamer_outlier", "decoded_mode_dist",
                                  "reached_target"])]
    sm.pivot_table(index=["frame", "kind", "alpha"], columns="metric",
                   values="point").reset_index().to_csv(
        out / "smearing.csv", index=False)
    pv = sm[(sm.frame == ("canonical" if "canonical" in set(sm.frame)
                          else sm.frame.iloc[0]))
            & (sm.kind == "d_raw_mean") & (sm.alpha >= 0)]
    pv = pv.pivot_table(index="alpha", columns="metric", values="point")
    print("\nsmearing (canonical, d_raw_mean): is mass transferring between "
          "wells, or piling up between them?")
    print("  " + pv.round(3).to_string().replace("\n", "\n  "))

    # headline: joint success as a raw rate and as a ratio to the ceiling
    head = []
    for (frame, kind), g in s[s.condition == "edit"].groupby(["frame", "kind"]):
        for al, gg in g.groupby("alpha"):
            if al < 0:
                continue
            pj, lo, hi, nc, nr = boot_ci(gg, "joint_success",
                                         n_boot=a.n_boot, seed=a.seed)
            pr, *_ = boot_ci(gg, "reached_target", n_boot=a.n_boot, seed=a.seed)
            pi, *_ = boot_ci(gg, "identity_kept", n_boot=a.n_boot, seed=a.seed)
            cl = np.nanmean([ceil_for_target.get(x, np.nan)
                             for x in set(gg.target_rotamer)])
            head.append(dict(frame=frame, kind=kind, alpha=al, n_rows=nr,
                             n_chains=nc, joint=pj, joint_lo=lo, joint_hi=hi,
                             reached=pr, identity=pi, ceiling=cl,
                             joint_over_ceiling=pj / cl if cl else np.nan))
    headline = pd.DataFrame(head)
    headline.to_csv(out / "headline.csv", index=False)
    print("\nheadline (joint success, and as a fraction of the T1 ceiling):")
    for frame in sorted(set(headline.frame)):
        h = headline[(headline.frame == frame) & (headline.kind == "d_raw_mean")]
        print(f"  {frame}:")
        for _, r in h.iterrows():
            print(f"    α={r.alpha:5.2f}  reached {r.reached:.3f}  "
                  f"identity {r.identity:.3f}  joint {r.joint:.3f} "
                  f"[{r.joint_lo:.3f},{r.joint_hi:.3f}]  "
                  f"ratio-to-ceiling {r.joint_over_ceiling:.3f}  "
                  f"(n={int(r.n_rows)}, {int(r.n_chains)} chains)")

    # controls restated beside the headline
    if "controls" in d:
        crows = []
        for (cond,), g in d["controls"].groupby(["condition"]):
            for al, gg in g.groupby("alpha"):
                pj, lo, hi, nc, nr = boot_ci(gg, "joint_success",
                                             n_boot=a.n_boot, seed=a.seed)
                pr, *_ = boot_ci(gg, "reached_target", n_boot=a.n_boot, seed=a.seed)
                pi, *_ = boot_ci(gg, "identity_kept", n_boot=a.n_boot, seed=a.seed)
                crows.append(dict(condition=cond, alpha=al, n_rows=nr,
                                  n_chains=nc, joint=pj, joint_lo=lo,
                                  joint_hi=hi, reached=pr, identity=pi))
        cdf = pd.DataFrame(crows)
        cdf.to_csv(out / "controls.csv", index=False)
        print("\ncontrols, restated beside the fitted arm at matched dose:")
        piv = cdf.pivot_table(index="alpha", columns="condition",
                              values=["reached", "identity"])
        print("  " + piv.round(3).to_string().replace("\n", "\n  "))

    # ------------------------------------- T6 step 4: length and novelty
    op = sorted(x for x in set(s.alpha) if x > 0)
    op = op[int(len(op) * 0.7)] if op else None
    g = s[(s.condition == "edit") & (s.alpha == op)
          & (KIND(s.direction_id) == "d_raw_mean") & (s.frame == "canonical")]
    if len(g):
        bins = [0, 100, 150, 200, 300, 10000]
        g = g.assign(len_bin=pd.cut(g.chain_len, bins))
        rows = []
        for b, gg in g.groupby("len_bin", observed=True):
            pj, lo, hi, nc, nr = boot_ci(gg, "joint_success", n_boot=a.n_boot,
                                         seed=a.seed)
            rows.append(dict(chain_len=str(b), alpha=op, n_rows=nr,
                             n_chains=nc, joint=pj, lo=lo, hi=hi))
        pd.DataFrame(rows).to_csv(out / "by_chain_length.csv", index=False)
        print(f"\njoint success vs chain length at alpha = {op:g}:")
        for r in rows:
            print(f"  {r['chain_len']:>14s}  {r['joint']:.3f} "
                  f"[{r['lo']:.3f},{r['hi']:.3f}]  n={r['n_rows']} "
                  f"({r['n_chains']} chains)")

        nov_path = R / "novelty.json"
        if nov_path.exists():
            nov = pd.DataFrame(json.loads(nov_path.read_text()))
            nov["chain_key"] = nov.pdb_id + "_" + nov.chain
            # `n_in_training` counts members of this chain's UniRef50 cluster
            # that appear in the published training ID list. Accession-exact
            # overlap was already excluded in T1, so any nonzero value here is
            # a HOMOLOG, which is the memorisation risk worth testing.
            gg = g.merge(nov[["chain_key", "n_in_training", "n_members"]],
                         on="chain_key", how="left")
            gg["has_training_homolog"] = gg.n_in_training.fillna(0) > 0
            rows = []
            for hh, s2 in gg.groupby("has_training_homolog"):
                pj, lo, hi, nc, nr = boot_ci(s2, "joint_success",
                                             n_boot=a.n_boot, seed=a.seed)
                rows.append(dict(has_training_homolog=bool(hh), n_rows=nr,
                                 n_chains=nc, joint=pj, lo=lo, hi=hi))
            pd.DataFrame(rows).to_csv(out / "by_novelty.csv", index=False)
            print(f"\njoint success vs UniRef50 homology to the training set "
                  f"(alpha = {op:g}):")
            for r in rows:
                print(f"  homolog in training = {str(r['has_training_homolog']):5s}  "
                      f"{r['joint']:.3f} [{r['lo']:.3f},{r['hi']:.3f}]  "
                      f"n={r['n_rows']} ({r['n_chains']} chains)")

    # ------------------------------------- in-domain vs out-of-domain (T6.1)
    if "sweep_fit" in d:
        rows = []
        for name, df_ in (("test (out-of-domain)", s), ("fit (in-domain)", d["sweep_fit"])):
            gg = df_[(df_.condition == "edit") & (df_.frame == "canonical")
                     & (KIND(df_.direction_id) == "d_raw_mean")]
            for al, g2 in gg.groupby("alpha"):
                if al < 0:
                    continue
                pj, lo, hi, nc, nr = boot_ci(g2, "joint_success",
                                             n_boot=a.n_boot, seed=a.seed)
                rows.append(dict(split=name, alpha=al, joint=pj, lo=lo, hi=hi,
                                 n_rows=nr, n_chains=nc))
        pd.DataFrame(rows).to_csv(out / "in_vs_out_domain.csv", index=False)
        print("\nin-domain vs out-of-domain (canonical, d_raw_mean):")
        for al in sorted({r["alpha"] for r in rows}):
            cells = {r["split"]: r for r in rows if r["alpha"] == al}
            if len(cells) == 2:
                a_, b_ = cells["fit (in-domain)"], cells["test (out-of-domain)"]
                print(f"  α={al:5.2f}  in {a_['joint']:.3f} "
                      f"[{a_['lo']:.3f},{a_['hi']:.3f}]   "
                      f"out {b_['joint']:.3f} [{b_['lo']:.3f},{b_['hi']:.3f}]")

    # per-residue-type generalisation (T6 step 3)
    extra = {}
    for aa2 in ("VAL", "MET"):
        pth = R / f"sweep_{aa2}.parquet"
        if pth.exists():
            df_ = read_table(pth)
            df_["chain_key"] = df_.pdb_id + "_" + df_.chain
            extra[aa2] = df_
    if extra:
        rows = []
        for aa2, df_ in extra.items():
            gg = df_[df_.condition == "edit"]
            for al, g2 in gg.groupby("alpha"):
                if al < 0:
                    continue
                pj, lo, hi, nc, nr = boot_ci(g2, "joint_success",
                                             n_boot=a.n_boot, seed=a.seed)
                pr, *_ = boot_ci(g2, "reached_target", n_boot=a.n_boot, seed=a.seed)
                pi, *_ = boot_ci(g2, "identity_kept", n_boot=a.n_boot, seed=a.seed)
                cl = np.nanmean([target_ceiling(d["ceiling"], aa2, x)
                                 for x in set(g2.target_rotamer)])
                rows.append(dict(aa=aa2, alpha=al, joint=pj, lo=lo, hi=hi,
                                 reached=pr, identity=pi, ceiling=cl,
                                 joint_over_ceiling=pj / cl if cl else np.nan,
                                 n_rows=nr, n_chains=nc))
        pd.DataFrame(rows).to_csv(out / "residue_generalisation.csv", index=False)
        print("\nresidue generalisation (canonical, d_raw_mean):")
        for aa2 in extra:
            print(f"  {aa2}:")
            for r in [x for x in rows if x["aa"] == aa2]:
                print(f"    α={r['alpha']:5.2f}  reached {r['reached']:.3f}  "
                      f"identity {r['identity']:.3f}  joint {r['joint']:.3f} "
                      f"[{r['lo']:.3f},{r['hi']:.3f}]  "
                      f"ratio-to-ceiling {r['joint_over_ceiling']:.3f}")

    # tidy table
    keep = [c for c in s.columns if c in CANONICAL]
    write_table(s[keep], R / "tidy.parquet",
                dict(note="all sweep rows, schema-validated", aa=a.aa))

    # ------------------------------------------------------------- figures
    print("\nfigures")
    best_target = max(tgt, key=lambda g: (s.target_rotamer == g).sum()) if tgt else None
    cl = ceil_for_target.get(best_target, np.nan)
    for mode in ("light", "dark"):
        for fn in (lambda: f1_dose_response(d, a.figures, cl, mode),
                   lambda: f2_tradeoff(d, a.figures, mode),
                   lambda: f3_chi_density(d, a.figures, mode),
                   lambda: f4_geometry(d, a.figures, mode),
                   lambda: f5_specificity(d, a.figures, mode),
                   lambda: f6_transfer(d, a.figures, mode)):
            try:
                ps = fn()
                for x in ps:
                    print(f"  {x}")
            except Exception as exc:
                print(f"  !! {fn} failed: {exc!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
