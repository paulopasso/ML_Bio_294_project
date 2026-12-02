#!/usr/bin/env python
"""T13: Part B aggregation and figures G1-G6.

Light and dark variants, PDF and PNG, from the palette `latentrot.plots`
validated for Part A --- four categorical hues passing the lightness band,
chroma floor, adjacent-pair CVD separation (worst pair dE 12.6 deutan against a
target of 8), normal-vision floor (28.1) and contrast checks on both the light
surface (#ffffff) and the dark one (#15171a).

Form follows the job in each case, decided before any colour:

  G1  a distribution of one continuous quantity against a decision line and a
      null -> densities, two series, both directly labelled
  G2  one point per residue type against an integer predictor -> scatter with
      a fitted line and per-point text labels; PRO is drawn in the neutral ink
      because it is excluded from the fit, not a third category
  G3  two spectra in the same units -> both on ONE axis, never a second y-scale
  G4  predicted against observed -> scatter on a 1:1 line, with the
      out-of-sample points marked by shape as well as hue
  G5  two matrices in different units -> two panels, two colourbars, each
      labelled; a sequential ramp, since both are magnitudes
  G6  a share by category -> bars, one series, value labels, no legend

Every figure that reports a Part B rate carries its Part A control or ceiling
in the same panel, which the plan requires and which is why G1 has the null
drawn in and G4 has the 1:1 line rather than a refitted one.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
from latentrot import plots as PL
from latentrot.constants import N_CHI_TOTAL

FIG = "figures"


def boot_median(x, groups, n_boot: int = 2000, seed: int = 0):
    """Chain-level bootstrap CI of a median."""
    x = np.asarray(x, dtype=float)
    g = np.asarray(groups)
    keys = np.unique(g)
    idx = {k: np.flatnonzero(g == k) for k in keys}
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        sel = np.concatenate([idx[keys[j]] for j in pick])
        out[b] = np.nanmedian(x[sel])
    return float(np.nanmedian(x)), float(np.percentile(out, 2.5)), \
        float(np.percentile(out, 97.5))


# --------------------------------------------------------------------------
def g1_shadow(mode: str, out_dir: str) -> bool:
    """G1: shadow chi1 agreement across slots, with the 15 deg decision line."""
    pq, mj = Path("results/shadow.parquet"), Path("results/shadow_meta.json")
    if not (pq.exists() and mj.exists()):
        print("  G1 skipped: results/shadow.parquet missing")
        return False
    d = pd.read_parquet(pq)
    meta = json.loads(mj.read_text())
    per = d[d.condition == "reconstruction"].drop_duplicates(
        ["pdb_id", "chain", "resi"])
    ag = meta["agreement"]

    t = PL.style(mode)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    bins = np.linspace(0, 90, 46)
    obs = per.shadow_circ_sd.to_numpy()
    ax.hist(obs, bins=bins, density=True, color=PL.CAT[0], alpha=0.85,
            linewidth=0, label="observed")
    # the null as a single summary line with its spread, not a fake histogram:
    # the permutation null is a distribution of MEDIANS, not of residues
    nm, nsd = ag["null_median_circ_sd"], ag["null_sd"]
    ax.axvspan(nm - 3 * nsd, nm + 3 * nsd, color=PL.CAT[1], alpha=0.30,
               linewidth=0, label="permutation null (median ± 3 SD)")
    ax.axvline(nm, color=PL.CAT[1], linewidth=2)
    med, lo, hi = boot_median(obs, (per.pdb_id + "_" + per.chain).to_numpy())
    ax.axvline(med, color=t["ink"], linewidth=2, linestyle=(0, (1, 1)))
    ax.axvline(ag["line"], color=t["muted"], linewidth=1.4,
               linestyle=(0, (4, 3)))
    # The pre-registered line and the observed median coincide to within
    # 0.05 deg, which IS the finding, so the two labels are stacked rather
    # than dodged apart: separating them would hide that they sit on top of
    # one another.
    ax.annotate(f"pre-registered line {ag['line']:.0f}°\n"
                f"observed median {med:.2f}°\n"
                f"95% CI [{lo:.2f}, {hi:.2f}]  —  straddles the line",
                (ag["line"], ax.get_ylim()[1] * 0.97), xytext=(9, 0),
                textcoords="offset points", fontsize=8, color=t["ink"],
                va="top")
    ax.annotate(f"null {nm:.1f}°\nz = {ag['z_vs_null']:.0f}",
                (nm, ax.get_ylim()[1] * 0.5), xytext=(-8, 0),
                textcoords="offset points", fontsize=8, color=t["ink"],
                va="center", ha="right")
    ax.set_xlim(0, 65)
    PL.tidy(ax, t, "across-slot circular SD of shadow χ1 (degrees)",
            "density",
            f"G1  Shadow χ1 agreement across atom37 γ slots  (n = {len(per):,} "
            f"leucines, {per.pdb_id.nunique()} chains)")
    ax.legend(loc="center right", fontsize=8)
    PL.save(fig, out_dir, "G1_shadow_agreement", mode)
    return True


def g2_fiber(mode: str, out_dir: str) -> bool:
    """G2: fiber dimension vs chi count, one point per type.

    Types whose terminal chi is pi-periodic are drawn in a second hue. That is
    not decoration: PHE and TYR fall below the chi-less floor and the natural
    explanation is their degenerate chi2, but ASP and GLU are periodic too and
    sit near the top. The figure has to show the refutation, not just the
    outliers, so the periodic set is encoded rather than described.
    """
    from latentrot.constants import SWAP_PERIODIC_CHI
    mj = Path("results/budget_meta.json")
    if not mj.exists():
        print("  G2 skipped: results/budget_meta.json missing")
        return False
    meta = json.loads(mj.read_text())
    fib = meta["fiber"]
    reg = meta["chi_count_regression"]
    pts = [(aa, v) for aa, v in fib.items() if "fiber_dim" in v]
    if not pts:
        return False
    t = PL.style(mode)
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    excl = set(reg.get("excluded", [])) | {"PRO"}
    per = set(SWAP_PERIODIC_CHI)

    # Place points within each chi group so that similar y never land on
    # adjacent x: sort by y, then deal the x slots alternately from the two
    # ends. ASN/ASP differ by 0.015 and must not collide.
    groups = {}
    for aa, v in pts:
        groups.setdefault(v["n_chi"], []).append((aa, v))
    placed = {}
    for nchi, g in groups.items():
        g = sorted(g, key=lambda kv: kv[1]["fiber_dim"])
        n = len(g)
        span = 0.0 if n == 1 else 0.30
        slots = np.linspace(-span, span, n) if n > 1 else np.array([0.0])
        order = []
        lo, hi = 0, n - 1
        for i in range(n):
            order.append(lo if i % 2 == 0 else hi)
            if i % 2 == 0:
                lo += 1
            else:
                hi -= 1
        for (aa, v), slot in zip(g, [slots[k] for k in order]):
            placed[aa] = (nchi + slot, v["fiber_dim"])

    xs, ys, done = [], [], []
    for aa, v in sorted(pts, key=lambda kv: placed[kv[0]][1]):
        x, y = placed[aa]
        is_excl, is_per = aa in excl, aa in per
        ax.scatter([x], [y], s=52,
                   color=(t["muted"] if is_excl
                          else PL.CAT[1] if is_per else PL.CAT[0]),
                   marker=("s" if is_excl else "D" if is_per else "o"),
                   edgecolor=t["surface"], linewidth=1.4, zorder=3)
        # a label sits above unless an already-placed label is close enough in
        # both axes to overlap it, in which case this one goes below
        clash = any(abs(y - py) < 0.16 and abs(x - px) < 0.40 and pu
                    for px, py, pu in done)
        # a displaced label gets a leader line, so it can never be read as
        # belonging to the neighbouring point it was displaced around
        ax.annotate(aa + (" (excl.)" if is_excl else ""), (x, y),
                    xytext=(0, 9 if not clash else -15),
                    textcoords="offset points", fontsize=7.5,
                    ha="center", color=t["ink2"], zorder=4,
                    arrowprops=(dict(arrowstyle="-", color=t["muted"],
                                     linewidth=0.7, shrinkA=1, shrinkB=3)
                                if clash else None))
        done.append((x, y, not clash))
        if not is_excl:
            xs.append(v["n_chi"])
            ys.append(y)

    gx = np.array([min(xs) - 0.45, max(xs) + 0.45])
    ax.plot(gx, reg["slope"] * gx + reg["intercept"], color=t["ink2"],
            linewidth=2, zorder=2, label="fitted slope")

    floor = np.mean([v["fiber_dim"] for aa, v in pts
                     if v["n_chi"] == 0 and aa not in excl])
    ax.axhline(floor, color=t["muted"], linewidth=1, linestyle=(0, (4, 3)),
               zorder=1)
    ax.annotate(f"χ-less floor {floor:.2f}", (gx[1], floor),
                xytext=(-2, 5), textcoords="offset points", fontsize=7.5,
                color=t["ink2"], ha="right")

    ax.annotate(f"slope {reg['slope']:+.3f}   $R^2$ {reg['r2']:.3f}\n"
                f"ρ {reg['spearman']:+.3f}   permutation p "
                f"{reg['perm_p']:.4f}",
                (0.015, 0.975), xycoords="axes fraction",
                xytext=(0, 0), textcoords="offset points", fontsize=8,
                color=t["ink"], ha="left", va="top")

    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([], [], marker="o", linestyle="none", color=PL.CAT[0],
               markersize=7, label="ordinary χ"),
        Line2D([], [], marker="D", linestyle="none", color=PL.CAT[1],
               markersize=7, label="terminal χ is π-periodic"),
        Line2D([], [], marker="s", linestyle="none", color=t["muted"],
               markersize=7, label="PRO (excluded from fit)"),
    ], loc="lower right", fontsize=7.5)

    ax.set_xticks(sorted(set(xs)))
    ax.set_ylim(min(ys) - 0.42, max(ys) + 0.42)
    PL.tidy(ax, t, "number of χ angles the residue type possesses",
            "fiber dimension (participation ratio of within-type covariance)",
            "G2  Fiber dimension tracks χ count  —  the central test of fibering")
    PL.save(fig, out_dir, "G2_fiber_vs_chi", mode)
    return True

def g3_spectra(mode: str, out_dir: str) -> bool:
    """G3: between- and within-class eigenspectra on ONE axis."""
    mj = Path("results/budget_meta.json")
    if not mj.exists():
        print("  G3 skipped: results/budget_meta.json missing")
        return False
    meta = json.loads(mj.read_text())
    sc = meta["scatter_canonical"]
    b = np.array(sc["spectrum_between"]["eigenvalues"], dtype=float)
    w = np.array(sc["spectrum_within"]["eigenvalues"], dtype=float)
    k = np.arange(1, len(b) + 1)
    t = PL.style(mode)
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.plot(k, b, marker="o", color=PL.CAT[0], linewidth=2)
    ax.plot(k, w, marker="o", color=PL.CAT[1], linewidth=2)
    # Direct labels go beside the curves at their left end, where the two are
    # well separated. label_end would put them past the right edge, where the
    # spectra converge and the text collides with the caption.
    ax.annotate("between-class $S_b$ (identity)", (k[1], b[1]),
                xytext=(6, 7), textcoords="offset points", fontsize=8,
                color=PL.CAT[0], ha="left", va="bottom")
    ax.annotate("within-class $S_w$ (everything else)", (k[1], w[1]),
                xytext=(6, -9), textcoords="offset points", fontsize=8,
                color=PL.CAT[1], ha="left", va="top")
    ax.set_yscale("log")
    ax.set_xticks(k)
    ax.annotate(
        f"$S_b$: PR {sc['spectrum_between']['participation_ratio']:.2f}, "
        f"{sc['spectrum_between']['n_components_95']} comps to 95%, "
        f"{sc['frac_between']:.1%} of trace\n"
        f"$S_w$: PR {sc['spectrum_within']['participation_ratio']:.2f}, "
        f"{sc['spectrum_within']['n_components_95']} comps to 95%, "
        f"{sc['frac_within']:.1%} of trace\n"
        f"smallest principal angle between leading subspaces: "
        f"{min(sc['principal_angles_deg']):.1f}°  →  shares are a heuristic, "
        f"not a partition",
        (0.02, 0.03), xycoords="axes fraction", fontsize=7.5, color=t["ink2"],
        va="bottom")
    PL.tidy(ax, t, "eigenvalue index", "eigenvalue (log scale)",
            f"G3  Scatter eigenspectra, canonical frame  "
            f"(n = {sc['n']:,} residues, {sc['n_classes']} types)")
    ax.set_xlim(0.65, len(b) + 0.35)
    ax.legend(["between-class $S_b$", "within-class $S_w$"], loc="upper right",
              fontsize=8)
    PL.save(fig, out_dir, "G3_eigenspectra", mode)
    return True


def g4_law(mode: str, out_dir: str) -> bool:
    """G4: predicted vs observed identity-break dose, out-of-sample marked."""
    mj = Path("results/steerability_meta.json")
    if not mj.exists():
        print("  G4 skipped: results/steerability_meta.json missing")
        return False
    meta = json.loads(mj.read_text())
    sc = meta["scoring"]["secant"]
    pts = [p for p in sc["points"]
           if np.isfinite(p["alpha_break_pred"])
           and np.isfinite(p["alpha_break_obs"])]
    cal_type = meta["config"]["calibration_type"]
    if not pts:
        print("  G4 skipped: no finite predicted/observed pairs")
        return False
    cal = sc.get("calibration") or {}
    n_dropped = len(sc["points"]) - len(pts)
    t = PL.style(mode)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    xs = np.array([p["alpha_break_pred"] for p in pts])
    ys = np.array([p["alpha_break_obs"] for p in pts])
    # When the predicted doses span orders of magnitude more than the observed
    # ones, a linear axis crushes every observation onto the x-axis and the
    # disagreement reads as a tidy line near zero. Log-log keeps the failure
    # legible, which is the point of the figure.
    rng_ratio = float(max(xs.max(), ys.max())
                      / max(min(xs.min(), ys.min()), 1e-9))
    logscale = rng_ratio > 12
    if logscale:
        lo = float(min(xs.min(), ys.min())) / 1.8
        hi = float(max(xs.max(), ys.max())) * 1.8
        lim = [lo, hi]
        ax.set_xscale("log")
        ax.set_yscale("log")
    else:
        lim = [0, float(max(xs.max(), ys.max())) * 1.15 + 0.5]
    ax.plot(lim, lim, color=t["muted"], linestyle=(0, (4, 3)), linewidth=1.3,
            zorder=1)
    ax.annotate("1:1", (lim[1], lim[1]), xytext=(-14, 4),
                textcoords="offset points", fontsize=7.5, color=t["ink2"])
    if cal.get("slope") is not None:
        gx = np.array(lim)
        ax.plot(gx, cal["slope"] * gx + cal["intercept"], color=PL.CAT[2],
                linewidth=1.8, zorder=2)
        ax.annotate(f"{cal_type}-calibrated\n({cal.get('kind','')})",
                    (gx[1], cal["slope"] * gx[1] + cal["intercept"]),
                    xytext=(-8, 10), textcoords="offset points", fontsize=7.5,
                    color=PL.CAT[2], ha="right")
    placed = []
    for p in sorted(pts, key=lambda q: q["alpha_break_pred"]):
        oos = p["native_aa"] != cal_type
        px, py = p["alpha_break_pred"], p["alpha_break_obs"]
        ax.scatter([px], [py], s=70,
                   color=(PL.CAT[1] if oos else PL.CAT[0]),
                   marker=("^" if oos else "o"),
                   edgecolor=t["surface"], linewidth=1.3, zorder=4)
        # SER, GLN and LYS sit almost on top of one another on a log axis;
        # stagger the labels instead of overprinting them
        # Take the lowest offset no close neighbour is already using, rather
        # than counting neighbours -- two points equally close to a third
        # would otherwise be assigned the same offset and still collide.
        used = {off for qx, qy, off in placed
                if abs(np.log10(max(px, 1e-9)) - np.log10(max(qx, 1e-9))) < 0.13
                and abs(np.log10(max(py, 1e-9)) - np.log10(max(qy, 1e-9))) < 0.13}
        slot = next(k for k in range(len(pts) + 1) if k not in used)
        ax.annotate(p["native_aa"], (px, py),
                    xytext=(0, 10 + 12 * slot), textcoords="offset points",
                    fontsize=8, ha="center", color=t["ink"], zorder=5,
                    arrowprops=(dict(arrowstyle="-", color=t["muted"],
                                     linewidth=0.7, shrinkA=1, shrinkB=4)
                                if slot else None))
        placed.append((px, py, slot))
    o = sc["out_of_sample"]
    shown = {p["native_aa"] for p in pts}
    gone = [p["native_aa"] for p in sc["points"] if p["native_aa"] not in shown]
    note = (f"\nomitted ({len(gone)}): {', '.join(gone)} — break is infinite,\n"
            f"i.e. identity never falls below 50% on the dose grid"
            if n_dropped else "")
    ax.annotate(
        f"out-of-sample (n = {o.get('n', 0)}):\n"
        f"$R^2$ about 1:1  {o.get('r2_about_identity', float('nan')):+.3f}\n"
        f"Spearman ρ  {o.get('spearman', float('nan')):+.3f}\n"
        f"RMSE  {o.get('rmse', float('nan')):.2f} dose units{note}",
        (0.03, 0.97), xycoords="axes fraction", fontsize=8, color=t["ink"],
        va="top")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal", adjustable="box")
    # The title states the verdict rather than a neutral label. A figure whose
    # points miss the 1:1 line by an order of magnitude should not be headed
    # with a caption that reads like a confirmation.
    r2o = o.get("r2_about_identity")
    verdict = ("fails out of sample" if r2o is not None and r2o < 0
               else "out of sample")
    PL.tidy(ax, t, "predicted identity-break dose  α = margin / |slope|",
            "observed identity-break dose  (50% retention)",
            f"G4  The steerability law {verdict}")
    # Only advertise the calibration marker if the calibration type survived
    # the finite filter. LEU's observed break is infinite, so it is omitted
    # from the plot, and a legend entry for an absent marker is a lie.
    # With the calibration type omitted there is only one series on the axes,
    # and a one-series legend is noise -- the annotation already says which
    # types are missing and why.
    if any(p["native_aa"] == cal_type for p in pts):
        ax.legend(handles=[
            plt.Line2D([], [], marker="o", color=PL.CAT[0], linestyle="",
                       markersize=8, label=f"{cal_type} (calibration)"),
            plt.Line2D([], [], marker="^", color=PL.CAT[1], linestyle="",
                       markersize=8, label="out of sample")],
            loc="lower right", fontsize=8)
    PL.save(fig, out_dir, "G4_steerability_law", mode)
    return True


def g5_confusion(mode: str, out_dir: str) -> bool:
    """G5: latent centroid distances beside the observed decay matrix."""
    mj = Path("results/budget_meta.json")
    if not mj.exists():
        print("  G5 skipped: results/budget_meta.json missing")
        return False
    meta = json.loads(mj.read_text())
    cd = meta["centroid_distances"]
    conf = meta.get("confusion_observed", {})
    names = cd["types"]
    D = np.array(cd["distance"], dtype=float)
    src = [s for s in conf if s in names]
    if not src:
        print("  G5 skipped: no observed confusion data")
        return False
    t = PL.style(mode)
    cmap = PL.seq_cmap(mode)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6),
                             gridspec_kw=dict(width_ratios=[1.35, 1]))

    ax = axes[0]
    im = ax.imshow(D, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=90, fontsize=6.5)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=6.5)
    ax.set_title("latent centroid distance (Mahalanobis, pooled $S_w$)",
                 loc="left", fontsize=9)
    cb = fig.colorbar(im, ax=ax, fraction=0.045)
    cb.set_label("distance", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    ax = axes[1]
    M = np.zeros((len(src), len(names)))
    for i, s in enumerate(src):
        tot = sum(conf[s].values()) or 1
        for j, n in enumerate(names):
            if n != s:
                M[i, j] = conf[s].get(n, 0) / tot
    im2 = ax.imshow(M, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=90, fontsize=6.5)
    ax.set_yticks(range(len(src)))
    ax.set_yticklabels(src, fontsize=8)
    # mark the nearest centroid for each measured source
    for i, s in enumerate(src):
        k = int(np.argsort(D[names.index(s)])[1])
        ax.add_patch(plt.Rectangle((k - .5, i - .5), 1, 1, fill=False,
                                   edgecolor=PL.CAT[1], linewidth=2.0))
    ax.set_title("observed decay: what a broken edit decodes as", loc="left",
                 fontsize=9)
    cb2 = fig.colorbar(im2, ax=ax, fraction=0.045)
    cb2.set_label("fraction of identity failures", fontsize=8)
    cb2.ax.tick_params(labelsize=7)
    agr = meta.get("confusion_agreement", {})
    fig.suptitle(
        f"G5  Does latent geometry predict which type a broken edit becomes?   "
        f"top-1 {agr.get('top1_agreement', float('nan')):.2f} "
        f"(chance {agr.get('chance_top1', float('nan')):.2f}), "
        f"top-3 {agr.get('topk_agreement', float('nan')):.2f} "
        f"(chance {agr.get('chance_topk', float('nan')):.2f}), over "
        f"{agr.get('n_types_with_confusion_data', 0)} types with data",
        fontsize=10, x=0.01, ha="left")
    fig.text(0.01, -0.02, "orange box = nearest latent centroid for that source "
                          "type", fontsize=7.5, color=t["ink2"])
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    PL.save(fig, out_dir, "G5_confusion_geometry", mode)
    return True


def g6_backbone(mode: str, out_dir: str) -> bool:
    """G6: backbone share of the latent by secondary-structure class."""
    mj = Path("results/payload_meta.json")
    if not mj.exists():
        print("  G6 skipped: results/payload_meta.json missing")
        return False
    meta = json.loads(mj.read_text())
    ss = meta.get("by_secondary_structure", {})
    if not ss:
        return False
    label = {"H": "helix (H)", "E": "strand (E)", "C": "coil / loop (C)"}
    order = [k for k in ("H", "E", "C") if k in ss] + \
            [k for k in ss if k not in ("H", "E", "C")]
    t = PL.style(mode)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))

    ax = axes[0]
    x = np.arange(len(order))
    vals = [ss[k]["latent_gain"] for k in order]
    # the same three entities appear in both panels, so they keep the same
    # hue across them: colour follows the secondary-structure class, not the
    # panel or the rank
    ax.bar(x, vals, width=0.58, linewidth=0,
           color=[PL.CAT[j % len(PL.CAT)] for j in range(len(order))])
    for xi, v, k in zip(x, vals, order):
        ax.annotate(f"{v:.3f} Å", (xi, v), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=8,
                    color=t["ink"])
        ax.annotate(f"n = {ss[k]['n']:,}", (xi, 0), xytext=(0, 5),
                    textcoords="offset points", ha="center", fontsize=7,
                    color=t["ink2"])
    ax.set_xticks(x)
    ax.set_xticklabels([label.get(k, k) for k in order])
    PL.tidy(ax, t, None, "N/C/O RMSD penalty when the latent is zeroed (Å)",
            "what the latent contributes to backbone placement")

    ax = axes[1]
    for j, k in enumerate(order):
        v = ss[k]
        ys = [v["full"], v["class_mean"], v["zero"]]
        ax.plot([0, 1, 2], ys, marker="o", color=PL.CAT[j % len(PL.CAT)],
                linewidth=2)
        PL.label_end(ax, [0, 1, 2], ys, label.get(k, k),
                     PL.CAT[j % len(PL.CAT)], t)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["full z", "class-conditional\nmean", "z = 0"],
                       fontsize=8)
    ax.set_xlim(-0.15, 2.65)
    PL.tidy(ax, t, None, "N/C/O RMSD (Å)", "the ablation ladder")
    bs = meta.get("backbone_share", {})
    fig.suptitle(
        "G6  The latent spends more of its backbone budget where the Cα trace "
        f"determines less   (overall residue-specific share "
        f"{bs.get('nco', float('nan')):.2f})",
        fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    PL.save(fig, out_dir, "G6_backbone_share", mode)
    return True



def g7_symmetry(mode: str, out_dir: str) -> bool:
    """G7: the cost of a label with no physical content.

    Beyond the plan's fixed G1-G6 list, added because T12's result is the
    sharpest in Part B and the plan gave it no figure. Left panel: a swap that
    changes nothing moves the latent as far as one that changes the molecule,
    against controls that are flat zero. Right panel: the mechanism behind
    T9's PHE/TYR anomaly, with the bound that makes it more than a correlation.
    """
    mj = Path("results/symmetry_meta.json")
    if not mj.exists():
        print("  G7 skipped: results/symmetry_meta.json missing")
        return False
    meta = json.loads(mj.read_text())
    bk = meta.get("by_kind", {})
    pax = meta.get("ordering_principal_axis", {})
    if not bk:
        return False
    t = PL.style(mode)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))

    # ---- left: displacement by kind, with both controls
    nice = {"symmetric": "symmetric\n(no chemical change)",
            "asymmetric_heteroatom": "heteroatom\n(real change)",
            "asymmetric_prochiral": "prochiral\n(real change)",
            "noop": "no-op control\n(nothing to swap)"}
    order = [k for k in ("symmetric", "asymmetric_heteroatom",
                         "asymmetric_prochiral", "noop") if k in bk]
    ax = axes[0]
    for j, k in enumerate(order):
        v = bk[k]
        col = PL.CAT[0] if k == "symmetric" else (
            t["muted"] if k == "noop" else PL.CAT[1])
        ax.errorbar([v["median"]], [j],
                    xerr=[[v["median"] - v["lo"]], [v["hi"] - v["median"]]],
                    fmt="o", markersize=9, color=col, linewidth=2,
                    capsize=4, zorder=3)
        ax.annotate(f"{v['median']:.3f}", (v["median"], j), xytext=(0, 11),
                    textcoords="offset points", ha="center", fontsize=8,
                    color=t["ink"])
        ax.annotate(f"n = {v['n']:,}", (v["median"], j), xytext=(0, -16),
                    textcoords="offset points", ha="center", fontsize=7,
                    color=t["ink2"])
    off = meta.get("swap_offtarget_CONTROL", {})
    if off:
        om = max(x["median"] for x in off.values())
        ax.axvline(om, color=t["muted"], linestyle=(0, (4, 3)), linewidth=1,
                   zorder=1)
        ax.annotate(f"off-target control ≤ {om:.5f}\n(swap a different "
                    f"residue, read this one)", (om, len(order) - 0.52),
                    xytext=(7, 0), textcoords="offset points", fontsize=7.5,
                    color=t["ink2"], va="center", ha="left")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([nice.get(k, k) for k in order], fontsize=8)
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.invert_yaxis()   # so the rows read top-to-bottom in the listed order
    ax.set_xlim(-0.04, 1.08)
    PL.tidy(ax, t, "‖z_swapped − z‖ / ‖z‖   (canonical frame)", None,
            "a meaningless relabel costs as much as a real change")

    # ---- right: PC1 share vs fiber dimension, with the PR <= 1/f^2 bound
    ax = axes[1]
    if pax:
        f = np.linspace(0.12, 0.95, 200)
        ax.plot(f, np.minimum(1.0 / f ** 2, 8.0), color=t["muted"],
                linewidth=1.5, linestyle=(0, (4, 3)), zorder=1,
                label="bound  PR ≤ 1/f₁²")
        done_pts = []
        for aa, v in sorted(pax.items(), key=lambda kv: -kv[1]["pc1_share"]):
            if v.get("fiber_dim") is None:
                continue
            x, y = v["pc1_share"], v["fiber_dim"]
            ax.scatter([x], [y], s=64, color=PL.CAT[0],
                       edgecolor=t["surface"], linewidth=1.4, zorder=3)
            # PHE and TYR sit almost on top of each other; nudge the second
            # of any close pair below instead of letting the labels overlap
            clash = any(abs(x - px) < 0.07 and abs(y - py) < 0.55
                        for px, py in done_pts)
            ax.annotate(aa, (x, y), xytext=(9, -13 if clash else 1),
                        textcoords="offset points", fontsize=8.5,
                        color=t["ink2"], va="center")
            done_pts.append((x, y))
        floor = 2.25
        ax.axhline(floor, color=PL.CAT[1], linewidth=1.2,
                   linestyle=(0, (2, 2)), zorder=1)
        ax.annotate("χ-less floor (T9)", (0.125, floor), xytext=(2, 4),
                    textcoords="offset points", fontsize=7.5, color=PL.CAT[1])
        ax.axvline(0.125, color=t["muted"], linewidth=1, zorder=1)
        ax.annotate("isotropic\nexpectation", (0.125, 7.4), xytext=(5, 0),
                    textcoords="offset points", fontsize=7.5, color=t["ink2"],
                    va="top")
        ax.set_xlim(0.08, 0.92)
        ax.set_ylim(0, 8.4)
        ax.legend(loc="upper right", fontsize=8)
    PL.tidy(ax, t,
            "f₁ — share of within-type variance on PC1\n"
            "(PC1 ≈ the atom-ordering direction, |cos| 0.85–0.98)",
            "fiber dimension (T9)",
            "why PHE and TYR fall below the floor")
    fig.suptitle("G7  The latent spends real capacity on atom-ordering "
                 "bookkeeping", fontsize=10.5, color=t["ink"], x=0.012,
                 ha="left", y=0.995)
    PL.save(fig, out_dir, "G7_symmetry_cost", mode)
    return True


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=FIG)
    p.add_argument("--only", nargs="*", default=None)
    a = p.parse_args()
    figs = dict(G1=g1_shadow, G2=g2_fiber, G3=g3_spectra, G4=g4_law,
                G5=g5_confusion, G6=g6_backbone, G7=g7_symmetry)
    if a.only:
        figs = {k: v for k, v in figs.items() if k in a.only}
    done = []
    for name, fn in figs.items():
        print(f"{name}:")
        ok = True
        for mode in ("light", "dark"):
            try:
                ok = fn(mode, a.out) and ok
            except Exception as exc:
                print(f"  {mode} FAILED: {exc!r}")
                ok = False
        if ok:
            done.append(name)
            print(f"  wrote {name} (light + dark, pdf + png)")
    print(f"\n{len(done)}/{len(figs)} figures written: {', '.join(done)}")
    return 0 if len(done) == len(figs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
