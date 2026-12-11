# fig5 — "Why modify sampling temperature?"

Script: `figs2/fig5_why_temperature.py`
Outputs: `figures_talk/v2/fig5_why_temperature.{png,pdf,json}`

## Classification: SCHEMATIC

The whole figure is tinted `#FAF7F2`, has no axes, and carries the gray caps
mark `SCHEMATIC`. The two densities are illustrative drawings. The **equation
and the configuration keys are not** — they are read off the source.

## Source files

- `vendor/la-proteina/proteinfoundation/flow_matching/rdn_flow_matcher.py`
  — `simulation_step`, branch `sampling_mode == "sc"`.
- `vendor/la-proteina/proteinfoundation/flow_matching/product_space_flow_matcher.py`
  — `g(t)` schedules (`get_gt`), including the `tan` mode used on the latent
  channel.
- `vendor/la-proteina/configs/inference_base.yaml` — shipped defaults.
- `results/a3_arm_config.json` — the realised sampler config of our own runs,
  confirming the fields actually written at inference.

No new data is read and nothing is computed from results tables.

## What was verified in the code, and what the code actually does

Grepping `sc_scale_noise` and reading `simulation_step`:

```
sc_scale_noise = simulation_step_params["sc_scale_noise"]          # line 307
...
elif sampling_mode == "sc":                      # SDE with noise scaling
    if t_element > t_lim_ode:                    # t > 0.98
        score      = vf_to_score(x_t, v, t)
        v_scaled   = score_to_vf(x_t, score * sc_scale_score_def, t)   # 1.5
        delta_x    = v_scaled * dt
    else:
        score   = vf_to_score(x_t, v, t)
        eps     = torch.randn(x_t.shape, ...)
        std_eps = torch.sqrt(2 * gt * sc_scale_noise * dt)             # line 370
        delta_x = (v + gt * score) * dt + std_eps * eps
```

So the form given in the project's own notes is **confirmed exactly**:

    dx = (v + g_t * s) dt + sqrt(2 * g_t * eta * dt) * eps,   eta = sc_scale_noise

with `nsteps: 400` (`inference_base.yaml`), `sampling_mode: sc` on both
channels, `gt.mode: tan` on `local_latents`, `gt.mode: 1/t` on `bb_ca`, and
`sc_scale_noise: 0.1` as the shipped default on **both** channels. The
docstring of the same method states the base SDE as
`dx_t = [v + g(t) s] dt + sqrt(2 g(t)) dw_t`, i.e. eta multiplies the noise
**variance**, so eta = 1 is the Langevin-consistent setting and eta = 0.1
gives 0.1x the variance, 0.32x the standard deviation. That is what the figure
says.

Three code details the bare equation hides; the first two are printed on the
figure, all three are in the sidecar JSON:

1. **In `sc` mode the drift score is NOT multiplied by `sc_scale_score`.**
   That parameter is read but unused in this branch (it only appears via
   `sc_scale_score_def = 1.5` in the near-t=1 escape). So the drift is exactly
   `v + g_t * s`, and our `sc_scale_score: 1.0` is a no-op.
2. **Endpoint handling.** For `t > t_lim_ode = 0.98` the sampler leaves the
   SDE and takes a low-temperature ODE step with the score scaled by 1.5.
   eta therefore acts only on steps with t <= 0.98.
3. **Discrepancy with repo prose.** `AUDIT-methodology.md:320-322` and
   `AUDIT-methodology-II.md:212-214` state that below
   `t_lim_ode_below = 0.02` the sampler substitutes
   `sc_scale_noise_def = 0.3` for eta. In the code that substitution exists
   only in the `vf_ss` and `vf_ss_sc_sn` branches. **The `sc` branch we
   actually run has no lower escape**, so eta applies all the way down to
   t = 0. The figure states the t > 0.98 escape only, which is the one that
   applies to our runs.

## The knob

`model.local_latents.simulation_step_params.sc_scale_noise`, 0.1 -> 1.0.
This is the Langevin noise scale on the **latent channel only**;
`model.bb_ca.simulation_step_params.sc_scale_noise` is a separate field and
stays at its default 0.1. Both the realised config in
`results/a3_arm_config.json` and `AGENT-3-sampling.md:25-26` name the two
fields this way.

## Dataset origin, sample sizes, experimental unit, controls, statistics

None, and deliberately so: this figure contains no measurement. The densities
are invented for illustration; the equation and the config path are code.
Anything a reviewer would want an n for is simply not on this figure.

## One-sentence takeaway

The sampler's Langevin correction comes with a noise-scale knob eta; the
shipped eta = 0.1 injects a tenth of the theoretically consistent noise
variance, which is a low-temperature sampler that under-explores — so turning
eta up to 1 is the motivated intervention.

## HARD CONSTRAINT honoured

The figure does **not** claim we empirically established recovery of the true
latent distribution. It says so in words, in the bottom-right footnote:
"Mathematical motivation for the intervention only: we have NOT established
empirically that eta = 1 recovers the true latent distribution."

## Limitations a reviewer could raise

- **"Theoretically consistent" is conditional.** eta = 1 reproduces the
  Langevin-corrected SDE only under an exact score and exact continuous-time
  integration. The learned v is not exact and the integration is 400 Euler
  steps, so eta = 1 is not guaranteed optimal in practice; it is the
  principled reference point.
- **The bimodal cartoon is not our latent.** The real latent is 8-dimensional
  per residue and we have not shown it is multimodal in this way; the drawing
  illustrates "low noise under-explores", nothing more.
- **eta also controls more than mode coverage** — raising it changes sample
  quality too; that trade-off lives in the fig6 pair, not here.
- The 0.32x figure is `sqrt(0.1)`, a statement about the injected noise only,
  not about the width of the resulting sample distribution, which also depends
  on the drift.
- A reviewer may note that a time-dependent score/temperature rescaling
  (`AGENT-1-literature.md`, Temporal Score Rescaling) is the principled
  version of this knob and that a flat scalar eta is its weak form.
