"""Figure 5 (talk v2): "Why modify sampling temperature?"

CONCEPTUAL figure. The two densities on the left are illustrative drawings,
not measurements. The equation on the right is the sampler's actual Euler step,
read off the code, not paraphrased:

  vendor/la-proteina/proteinfoundation/flow_matching/rdn_flow_matcher.py
    line 307  sc_scale_noise = simulation_step_params["sc_scale_noise"]
    line 367-371  (sampling_mode == "sc", t_lim_ode_below <= t <= t_lim_ode)
        score   = vf_to_score(x_t, v, t)
        eps     = randn_like(x_t)
        std_eps = torch.sqrt(2 * gt * sc_scale_noise * dt)
        delta_x = (v + gt * score) * dt + std_eps * eps

  configs/inference_base.yaml: nsteps 400; both channels sampling_mode "sc";
  local_latents gt mode "tan"; sc_scale_noise 0.1 on BOTH bb_ca and
  local_latents by default; t_lim_ode 0.98.

Two things worth knowing that the plain equation hides, both stated on the
figure:
  * in "sc" mode the score in the drift is NOT multiplied by sc_scale_score —
    that parameter is dead in this branch — so the drift is exactly v + g_t s;
  * for t > t_lim_ode = 0.98 the sampler leaves the SDE and takes a
    low-temperature ODE step with the score scaled by 1.5, so eta acts on the
    steps with t <= 0.98.

HARD CONSTRAINT honoured here: this figure is the mathematical motivation for
the intervention only. It does NOT claim we established empirically that
eta = 1 recovers the true latent distribution.

Usage:  python figs2/fig5_why_temperature.py [outdir]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "figs"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import style as S  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures_talk/v2"
TINT = "#FAF7F2"

ETA_DEFAULT = 0.1
ETA_INTERVENTION = 1.0
NSTEPS = 400


def gauss(x, mu, sd):
    return np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))


def density_panel(ax, sampled, colour, title, caption, note=None, note_xy=None):
    x = np.linspace(-4.6, 4.6, 900)
    target = 0.5 * gauss(x, -1.7, 0.58) + 0.5 * gauss(x, 1.7, 0.58)
    ax.set_facecolor("none")
    ax.set_axis_off()
    ax.fill_between(x, 0, target, color="#E3DFD6", zorder=1)
    ax.plot(x, target, "-", color=S.GRAY_L, lw=2.0, zorder=2)
    y = sampled(x)
    ax.fill_between(x, 0, y, color=colour, alpha=0.30, zorder=3)
    ax.plot(x, y, "-", color=colour, lw=3.4, zorder=4)
    ax.plot([-4.7, 4.7], [0, 0], "-", color=S.GRAY_D, lw=1.4, zorder=5)
    ax.set_xlim(-5.0, 5.0)
    ax.set_ylim(-0.42, 0.90)
    ax.text(-4.9, -0.07, title, ha="left", va="top", fontsize=17,
            color=colour, fontweight="bold")
    ax.text(-4.9, -0.22, caption, ha="left", va="top", fontsize=14.5,
            color=S.GRAY_D)
    if note:
        ax.annotate(note, xy=note_xy, xytext=(3.4, 0.56),
                    ha="center", va="bottom", fontsize=14.5, color=S.GRAY_D,
                    arrowprops=dict(arrowstyle="-|>,head_width=0.26,head_length=0.6",
                                    color=S.GRAY_D, lw=1.8,
                                    connectionstyle="arc3,rad=0.25"))
    return target


def main():
    S.init()
    fig = plt.figure(figsize=(15.6, 8.0))
    fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transFigure,
                             facecolor=TINT, edgecolor="none", zorder=-10))
    gs = fig.add_gridspec(2, 2, left=0.035, right=0.985, top=0.855,
                          bottom=0.135, wspace=0.08, hspace=0.30,
                          width_ratios=[1.0, 1.12])
    ax_lo = fig.add_subplot(gs[0, 0])
    ax_hi = fig.add_subplot(gs[1, 0])
    ax_tx = fig.add_subplot(gs[:, 1])

    density_panel(
        ax_lo, lambda x: 0.75 * gauss(x, -1.7, 0.40), S.GRAY_D,
        f"$\\eta$ = {ETA_DEFAULT}   (shipped default)",
        "low noise: the sampler collapses onto one mode",
        note="this mode is\nnever reached", note_xy=(1.7, 0.35))
    density_panel(
        ax_hi, lambda x: 0.48 * gauss(x, -1.7, 0.64) + 0.48 * gauss(x, 1.7, 0.64),
        S.GREEN, f"$\\eta$ = {ETA_INTERVENTION:.0f}   (the intervention)",
        "the Langevin-consistent amount of noise: it explores")
    ax_hi.text(4.9, 0.88, "gray: the target latent density",
               ha="right", va="top", fontsize=13.5, color=S.GRAY)

    # ------------------------------------------------------------ the maths
    ax_tx.set_facecolor("none")
    ax_tx.set_axis_off()
    ax_tx.set_xlim(0, 1)
    ax_tx.set_ylim(0, 1)

    ax_tx.text(0.0, 1.0, "The sampler's Euler step", ha="left", va="top",
               fontsize=17.5, color=S.BLACK, fontweight="bold")
    ax_tx.text(0.0, 0.905,
               r"$dx_t \;=\; \left[\, v(x_t,t) \,+\, g_t\, s(x_t,t) \,\right] dt"
               r"\;+\; \sqrt{2\, g_t\, \eta\, dt}\;\; \varepsilon$",
               ha="left", va="top", fontsize=23, color=S.BLACK)
    ax_tx.text(0.0, 0.775,
               "$v$  flow-matching velocity (the network)        "
               "$s$  score, recovered from $v$ in closed form\n"
               "$g_t$  noise-injection schedule                        "
               "$\\varepsilon \\sim \\mathcal{N}(0, I)$,   "
               f"{NSTEPS} Euler steps",
               ha="left", va="top", fontsize=14.5, color=S.GRAY_D,
               linespacing=1.6)

    ax_tx.add_patch(Rectangle((-0.012, 0.455), 1.012, 0.185,
                              facecolor="#EFF4EA", edgecolor=S.GREEN,
                              linewidth=1.6, zorder=1))
    ax_tx.text(0.012, 0.615,
               "The knob:  $\\eta$ on the LATENT channel only",
               ha="left", va="top", fontsize=16.5, color=S.GREEN_D,
               fontweight="bold", zorder=2)
    ax_tx.text(0.012, 0.552,
               "model.local_latents.simulation_step_params.sc_scale_noise\n"
               f"    {ETA_DEFAULT}  $\\rightarrow$  {ETA_INTERVENTION:.1f}"
               "        (model.bb_ca...sc_scale_noise stays at 0.1)",
               ha="left", va="top", fontsize=12.5, color=S.GRAY_D,
               family="monospace", zorder=2, linespacing=1.5)

    ax_tx.text(0.0, 0.395,
               "$\\eta = 1$ is the setting theoretically consistent with the "
               "score\ncorrection in the drift, given an exact score and "
               "continuous-time\nintegration. $\\eta = 0.1$ injects one tenth "
               "of that noise variance\n(0.32$\\times$ the standard deviation) "
               "— a low-temperature sampler that\nunder-explores the latent "
               "distribution.",
               ha="left", va="top", fontsize=15.5, color=S.BLACK,
               linespacing=1.35)

    ax_tx.text(0.0, 0.105,
               "Read off the code, not paraphrased: rdn_flow_matcher.py, "
               "sampling mode “sc”.\nIn that branch the score in the drift is "
               "unscaled; for $t > 0.98$ the sampler\nswitches to a "
               "low-temperature ODE step, so $\\eta$ acts on the steps "
               "with $t \\leq 0.98$.",
               ha="left", va="top", fontsize=12, color=S.GRAY,
               linespacing=1.5)

    fig.text(0.5, 0.955,
             "Low sampling noise under-explores. That is the whole argument "
             "for turning $\\eta$ up.",
             ha="center", va="top", fontsize=19, color=S.BLACK)
    fig.text(0.012, 0.014, "SCHEMATIC", ha="left", va="bottom",
             fontsize=11, color=S.GRAY, fontweight="bold")
    fig.text(0.985, 0.014,
             "Densities illustrative, not measured. Mathematical motivation "
             "for the intervention only: we have NOT established empirically "
             "that $\\eta = 1$ recovers the true latent distribution.",
             ha="right", va="bottom", fontsize=12, color=S.GRAY)

    paths = S.save(fig, OUT, "fig5_why_temperature")
    meta = dict(
        kind="schematic (densities) + verbatim equation from source",
        sde_step="dx = (v + g_t * s) dt + sqrt(2 * g_t * eta * dt) * eps",
        source_file=("vendor/la-proteina/proteinfoundation/flow_matching/"
                     "rdn_flow_matcher.py, sampling_mode 'sc', line ~370"),
        nsteps=NSTEPS, eta_default=ETA_DEFAULT, eta_intervention=ETA_INTERVENTION,
        knob="model.local_latents.simulation_step_params.sc_scale_noise",
        backbone_knob_untouched="model.bb_ca.simulation_step_params.sc_scale_noise = 0.1",
        notes=[
            "in sampling_mode 'sc' the drift score is NOT multiplied by "
            "sc_scale_score; that parameter is unused in this branch",
            "for t > t_lim_ode = 0.98 the step is a low-temperature ODE step "
            "with the score scaled by sc_scale_score_def = 1.5",
            "t_lim_ode_below / sc_scale_noise_def = 0.3 apply to the vf_ss "
            "modes, not to 'sc'",
            "no empirical claim of latent-distribution recovery is made",
        ])
    (OUT / "fig5_why_temperature.json").write_text(json.dumps(meta, indent=2))
    for p in paths:
        print("wrote", p)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
