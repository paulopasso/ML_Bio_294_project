# Figure 1 — steering chi1 in the latent, and why the frame is the whole trick

Files
- `figures_talk/v2/fig1a_dose_response.png` / `.pdf` — script `figs2/fig1a_dose_response.py`
- `figures_talk/v2/fig1b_criteria_at_dose6.png` / `.pdf` — script `figs2/fig1b_criteria_dose6.py`
- JSON of every plotted number: `figures_talk/v2/docs/fig1a_dose_response.json`,
  `figures_talk/v2/docs/fig1b_criteria_at_dose6.json`

Data
- `results/steering_frames.parquet` (14,252 rows) from `scripts/part_b_frames.py`.
- Methods, arm-by-arm implementation and every assertion:
  [`experiment_canon_vs_raw.md`](experiment_canon_vs_raw.md).

## Takeaway (one sentence)

Editing a residue's 8-d latent along a difference-of-class-means direction sets
its chi1 rotamer 92.7% of the time **when the latent is read in that residue's
own backbone frame**, and does nothing at all (14.2%, indistinguishable from a
matched random vector) when it is not.

## Dataset, unit, sample size

| | |
|---|---|
| structures | AFDB predicted models (natural proteins), `data/structures/*.pdb`. Not generated, not refolded. |
| direction fitting | 375 proteins, 5625 residues (`results/canonicalised.parquet`) |
| evaluation | 80 proteins, 480 residues, **509 residue x transition cases**, disjoint from the fitting set (overlap asserted = 0) |
| filters | length 40–320; per-residue pLDDT >= 70; N/CA/C present; the residue's (type, current rotamer) must have a fitted transition; <= 6 residues per protein |
| experimental unit | the **protein** (80). Cases are nested inside proteins. |
| statistics | pooled case-level rate; 95% CI by protein-clustered bootstrap, 4000 draws (`S.cluster_boot`, clustering on `pid`). Contrasts are paired within protein. |

## Arms

All four arms run on the **same** 509 cases in one loop. The only intended
difference between `can_*` and `raw_*` is whether the structure is rotated so
the residue's N–CA–C frame is the identity before encoding — and the direction
bank was fitted in the matching feature block (`can0..can7` vs `raw0..raw7`) of
the same 5625 rows.

- `can_direction` — canonicalised, fitted direction
- `raw_direction` — global frame, direction fitted in the global frame
- `can_random`, `raw_random` — unit-norm random vector scaled by **that arm's
  own** `sd`, so the latent displacement magnitude is matched within arm

36 directions in each space (the key sets are necessarily identical —
availability depends only on per-state counts). The two banks are not the same
vectors seen from different angles: cos(d_can, d_raw) has mean −0.045, mean
|cos| 0.479, spanning −0.868 (TRP m$\rightarrow$t) to +0.774 (ASP
m$\rightarrow$t). Per-key cosines and both `sd` values are in
`results/steering_frames_meta.json`.

## Figure 1a — dose-response

S1 = fraction of cases whose decoded chi1 lands in the target Dunbrack bin.

| dose | canonicalised | no canonicalisation | random (canon) | random (raw) |
|---|---|---|---|---|
| 0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 1 | 0.0 | 1.8 | 0.0 | 1.4 |
| 2 | 10.2 | 8.6 | 0.8 | 10.0 |
| 3 | 37.3 | 13.4 | 2.4 | 12.6 |
| 4 | 68.4 | 15.1 | 3.5 | 12.8 |
| **6** | **92.7** [90.6, 94.8] | **14.2** [11.2, 17.3] | 7.7 [5.4, 10.2] | 14.3 [11.4, 17.4] |
| 8 | 90.6 | 15.1 | 9.8 | 14.0 |

Both random controls are drawn, in the same gray, because the point of the
panel is that the orange curve lies **on top of** the raw-frame random control.
Hiding `raw_random` would have made non-canonicalised steering look like a weak
positive.

## Figure 1b — the nested criteria at dose 6

**Dose 6 was selected after inspecting the dose-response.** This is stated on
the figure. It is the knee of the canonical curve; dose 8 is where identity
starts to break.

| criterion at dose 6 | canonicalised | no canonicalisation | matched random (canon) |
|---|---|---|---|
| target rotamer reached | 92.7 [90.6, 94.8] | 14.2 [11.2, 17.3] | 7.7 [5.4, 10.2] |
| identity preserved | 96.5 [95.0, 97.9] | 32.4 [28.8, 36.3] | 52.8 [48.3, 57.4] |
| target AND identity | 91.4 [88.9, 93.7] | 9.4 [7.2, 12.0] | 4.3 [2.6, 6.2] |
| + no clash at all | 61.5 [57.5, 65.7] | 6.3 [4.3, 8.4] | 3.5 [2.1, 5.2] |

The raw arm fails on every criterion, and it fails the way its own random
control fails: at dose 6 `raw_random` gives target 14.3%, identity 30.3%,
S2 7.3%, S3 5.3% — within the raw direction's interval everywhere.

**Do not read the identity row across representations.** The raw arm keeps
identity 32.4% against the canonical random control's 52.8%, but dose is
measured in each arm's own source-cloud sd and `sd_raw` is ~2.3x `sd_can`, so
the raw arm is taking a longer absolute step. The clean statement is the
within-representation one: the raw direction is no better than the raw random
control on identity either (paired Δ +0.028, 95% CI −0.027 to +0.084).

## Controls and verification

- **Dose-zero, within a representation.** The edit is zero, so `*_direction`
  and `*_random` must be identical. They are: max |Δchi1| = 0.0 across all 509
  cases in both representations, identical rotamer state, identity and clash
  count.
- **Dose-zero, across representations.** Not assumed — measured. The two arms
  decode the *same* structure in different frames, and the encoder is not
  equivariant, so they need not agree. They nearly do: mean |Δchi1| 0.95°,
  median 0.72°, p90 2.04°, max 5.29°, **100% within 10°**, identical rotamer
  state and identical decoded identity on 509/509 cases. Clash-free 98.8%
  (canonical) vs 98.0% (raw). So the frame change itself costs ~1° of chi1 and
  nothing categorical; everything in figure 1 is the *edit*, not the rotation.
- **Reproduction.** `can_direction` and `can_random` reproduce the published
  `results/steering.parquet` bit-for-bit (chi1, rotamer state, identity, clash
  count and backbone shift all identical on 3563/3563 rows per arm), and the
  509 (pid, resi, transition) cases are asserted equal.
- **Backbone.** Displacement of the edited residue's N, C, O stays at 0.124 Å
  from dose 3 to dose 6 in the canonical arm (CA is exact by construction).
  The raw arm reaches 0.338 Å at dose 6 — though part of that is step size,
  not frame (see the confound note below).
- **Dose units differ between representations.** `sd_raw` is ~2.3x `sd_can`
  (median 0.694 vs 0.288), because the raw latent also encodes the arbitrary
  global orientation and its clouds are wider. Dose 6 is therefore a longer
  absolute step in the raw arm. This is the normalisation the original
  experiment used and the right one for the question, but it makes
  cross-representation comparisons of *collateral damage* (identity, backbone,
  clashes) confounded. Each arm's comparison against its own matched-norm
  random control is not.

## Limitations a reviewer could raise

1. **Clash cost.** At dose 6 only 66.0% of canonically steered cases are
   clash-free, against 98.8% for the unedited reconstruction. The decoder
   optimises local geometry, not packing. S3 = 61.5% is the honest headline if
   you demand sterics; 92.7% is the headline for "did chi1 move where we aimed".
   Never say the intervention introduces no clashes — it introduces almost all
   the clashes it has.
2. **Population.** Natural AFDB structures only. The canonical-vs-raw
   comparison on *generated* structures is a separate, smaller result
   (`knob_frame`, 96 cases, 32 LD1 samples) and is not superseded by this.
3. **Canonicalisation costs an encoder pass per residue**, so this protocol
   cannot edit many residues in one decode. That limitation, and the learned
   pullback that works around it, are exploratory (`EXPLORATORY-knob.md`).
4. **Per-cell sample sizes.** 36 (residue type x transition) cells, median 13
   cases; 14 cells have fewer than 10. The pooled 509-case number is what
   carries weight — the per-cell table in `results/steering_summary.csv` is a
   breakdown, not 36 independent results.
5. **Dose 6 is a post-hoc operating point**, chosen from the same curve it is
   read off. Stated on the figure.
6. **The target is a 120°-wide rotamer bin**, not an angle. "Reached the
   target" means the right bin, not a specific chi1.

## Repo prose this figure corrects

`README.md` §Part B asserts: *"Doing the same thing in the global frame would
have produced a confident null result."* That was an argument, not a
measurement, on this population. It is now measured, and it is right: 14.2%
vs 14.3% for the matched random control, paired difference −0.2 percentage
points per protein (95% CI −3.8 to +3.5). The claim stands; it just has data
behind it now, on the population the claim is about.

A second item, flagged by the parallel audit and relevant because figure 1
replaces it: the old `figs/fig2_dose_response.py` inset filtered
`results/knob_chi1.parquet` on `frame` but not on `latent`, pooling the `ae`
and `ld1` rows, so its raw arm was double-counted. Figure 1 does not read that
table.
