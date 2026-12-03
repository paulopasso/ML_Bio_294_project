"""fig7: the inflation was the failure tail, not an arm property.

The night's subtlest result, and the one that exonerated the latent-noise knob.

Measured on GENERATED structures, every arm appeared to have its own surface
chemistry. Measured on what ESMFold returns, three arms were stable and the
knob's hydrophobic exposure INFLATED by +3.6 A^2/res -- which read as "the
knob's chemistry is an artifact of scoring a structure that does not fold".

It is not an arm property. The inflation tracks how often an arm FAILS to
fold: proteins that fail return a structure that is not the one scored, so
their chemistry differs from the design. Order the arms by usable yield and the
inflation falls monotonically to zero. Condition on proteins that actually
fold and it vanishes in every arm, the knob included.

Two consequences, both in the write-up:
  - The knob's deficiency is YIELD, not fidelity. Among proteins that fold,
    its chemistry survives folding as well as any redesigned arm's.
  - The knob's low scTM and its patch inflation are ONE failure counted twice.
    Reporting them as independent evidence overstated the case against it,
    exactly as the retracted headline overstated the case for it.

Numbers recomputed here from results/a5_canonical.parquet joined to
results/a2_designability.parquet, not copied from any report.
"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd, re

c = pd.read_parquet("results/a5_canonical.parquet")[
    ["arm", "protein", "refiner", "apolar_pr"]].drop_duplicates()
d = pd.read_parquet("results/a2_designability.parquet")
d["usable"] = ((d.scTM_indexed >= 0.8) & (d.plddt_mean >= 70)).astype(int)
c[["sd", "ix"]] = c.protein.apply(
    lambda p: pd.Series(map(int, re.search(r"s(\d+)_(\d+)", p).groups())))
piv = c.pivot_table(index=["arm", "protein", "sd", "ix"],
                    columns="refiner", values="apolar_pr").reset_index()
piv = piv.dropna(subset=["design", "refold"])
piv["infl"] = piv.refold - piv.design
m = piv.merge(d[["arm", "seed", "index", "usable"]],
              left_on=["arm", "sd", "ix"], right_on=["arm", "seed", "index"],
              how="left")

rng = np.random.default_rng(0)
def ci(v):
    v = np.asarray(v, float)
    bs = [rng.choice(v, len(v), True).mean() for _ in range(4000)]
    return v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)

# dx/dy: hand-placed label offsets. The 98.3% and 100% arms sit almost on top
# of each other, so they are pushed apart horizontally rather than relying on
# the automatic placement, which overlapped them illegibly.
ARMS = [("highnoise_global_1.0", "B1  latent noise $\\eta_z$=1.0", "#d1495b", 0, 1),
        ("B0_default",           "B0  default La-Proteina",        "#5a5a5a", 0, 1),
        ("mpnn_highnoise",       "redesign of high-noise",         "#8a8a8a", -62, -1),
        ("rep_hyd6",             "selective repair",               "#7b559c", 40, 1)]

fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.0), sharey=True)
for ax, (cond, title) in zip(axes, [
        (False, "ALL refolded proteins\n(what we first reported)"),
        (True,  "Conditioned on proteins that FOLD\n(U1 & U2)")]):
    for arm, lbl, col, dx, dyd in ARMS:
        g = m[m.arm == arm].dropna(subset=["usable"])
        pct = 100 * g.usable.mean()
        v = g[g.usable == 1] if cond else g
        a, lo, hi = ci(v.infl.values)
        ax.errorbar(pct, a, yerr=[[a - lo], [hi - a]], fmt="o", ms=11,
                    color=col, capsize=5, lw=2.1, mec="white", mew=1.4, zorder=3)
        # "borderline" rather than SIG when an endpoint sits within 0.05 of
        # zero: B0's raw interval is [-0.00, +2.24] on one bootstrap draw and
        # marginally positive on another, so calling it significant would be
        # an artifact of the seed.
        sig = (lo > 0 or hi < 0)
        edge = min(abs(lo), abs(hi)) < 0.05
        tag = "  borderline" if (sig and edge) else ("  SIG" if sig else "  n.s.")
        ax.annotate(f"{lbl}\n{a:+.2f}{tag}",
                    (pct, a), textcoords="offset points",
                    xytext=(dx, 20 if dyd > 0 else -36), ha="center",
                    fontsize=8.6, color=col,
                    fontweight="bold" if (sig and not edge) else "normal")
    ax.axhline(0, color="#333", lw=1.3, zorder=1)
    ax.grid(alpha=.2, zorder=0)
    ax.set_title(title, fontsize=10.5)
    ax.set_xlabel("usable yield of the arm  (%)")
    ax.set_xlim(36, 118)
    ax.set_ylim(-2.0, 6.1)   # headroom so the below-placed label is not clipped
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel("exposed apolar area, folded $-$ designed  (Å$^2$/res)")
fig.suptitle("The inflation was the failure tail, not an arm property — "
             "so the knob is exonerated on fidelity.", fontsize=12.6)
fig.text(0.5, 0.015,
         "Left: ordered by yield, the apparent inflation falls monotonically — "
         "47.8% → +3.58,  88.2% → +0.94 (borderline),  98.3% → −0.36,  100% → −0.19.\n"
         "Right: among proteins that actually fold it is gone everywhere, the "
         "knob included. Proteins that FAIL return a structure that is not the "
         "one scored.\nThe knob's low scTM and its patch inflation are ONE "
         "failure counted twice. Its deficiency is YIELD (39.0 points), not fidelity.",
         ha="center", fontsize=8.3, color="#444", style="italic")
fig.subplots_adjust(left=.075, right=.985, top=.84, bottom=.275, wspace=.07)
fig.savefig("figures/fig7_exoneration.png", dpi=200)
print("wrote figures/fig7_exoneration.png")
