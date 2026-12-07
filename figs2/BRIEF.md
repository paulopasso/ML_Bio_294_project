# Shared brief — La-Proteina talk figures, v2

Audience: ML researchers, 12-minute oral talk, little protein biology.
Each figure must land ONE message in a few seconds.

## Repo
Working copy: /private/tmp/claude-501/s/763464698222/scratchpad/atomdep
Branch: research/atomistic-dependency-recovery  (NEVER merge, NEVER commit — the
orchestrator commits at the end. Do not run `git add`, `git commit`, `git push`.)

## Where things go
- new figure scripts  -> figs2/<name>.py
- rendered figures    -> figures_talk/v2/
- per-figure doc      -> figures_talk/v2/docs/<name>.md
- new result tables   -> results/<name>.parquet

Import the shared style module:
    import sys; from pathlib import Path
    ROOT = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/"figs"))
    sys.path.insert(0, str(ROOT/"scripts"))
    import style as S
    S.init()
    S.save(fig, OUT, "stem")     # writes 400dpi opaque PNG + vector PDF

Palette (from figs/style.py, do not invent colours):
  S.GREEN  #70AD47  primary accent / our method / the intervention
  S.GREEN_D         darker green
  S.ORANGE #B5651D  side-chain atoms, physical constraints, secondary comparison
  S.GRAY / S.GRAY_D / S.GRAY_L   baselines, controls, nulls, axes, text
  S.PLUM / S.SAND   extra categorical slots
  NO BLUE ANYWHERE.

## Design requirements (hard)
- White background, opaque PNG (S.save already does this).
- Large type for a projector. Minimum tick/label 13pt; panel titles 15-17pt.
  Prefer FEWER words and BIGGER type over completeness.
- Minimal gridlines (S.yonly(ax)), horizontal only. No decorative boxes, no
  outer frames, no unnecessary titles or subtitles.
- Minimal legends and annotations. If a label can sit next to the thing it
  labels, do that instead of a legend.
- CHECK FOR OVERLAP. Render the PNG, then actually `Read` the PNG image back and
  look at it. Fix any collision between text, legends, points and footnotes.
  Iterate until clean. This is required, not optional.
- Conceptual illustrations must be VISUALLY DISTINCT from measured data:
  put conceptual panels on a very light warm tint (#FAF7F2) with no axes,
  and mark them with the word "schematic" in small gray caps. Measured panels
  stay pure white with real axes. Never mix a schematic and real data in the
  same panel without a visible divider.
- Every figure is a SEPARATE file. Do not build multi-figure composites unless
  the figure spec says the panels belong together.
- Use `$\rightarrow$` mathtext, never a literal Unicode arrow (renders as tofu).

## Scientific rigor (hard)
- Never invent, interpolate or approximate a measurement. If something needed
  is missing, say so in the doc and leave it off the figure.
- Distinguish results from the La-Proteina paper (arxiv 2507.09466) from our own.
- Distinguish measurements on GENERATED structures from REFOLDED (ESMFold)
  structures, and from natural structures (crystal / AFDB).
- Never mix different RSA exposure thresholds in one panel.
- Resolve any number against the ORIGINAL CODE AND SAVED DATA, never against a
  prose summary in the repo. Several prose summaries are known to be wrong.
- `surf_ratio` / `surf_ratio_free` / `wsurf_ratio` are NON-MONOTONE:
  random placement drives them to 1.0, natural proteins sit at 0.59 (crystal)
  and 0.65 (AFDB), and the default model sits LOW (~0.16-0.19). So the model
  UNDER-exposes hydrophobics, and the interventions push exposure UP toward
  nature. Several repo write-ups state this backwards. Get the direction right.
- Report selection rules. If an example or operating point was chosen after
  seeing results, say so on the figure.

## Per-figure doc (figures_talk/v2/docs/<name>.md), short, must cover
source files and scripts; dataset origin (PDB / AFDB / generated / refolded);
sample sizes; filtering criteria; the experimental unit; metric definitions;
controls; statistical method; the one-sentence takeaway; limitations a reviewer
could raise in the talk.

## Deliverable from you
At the end, report: files written, the headline numbers you plotted, anything
missing you refused to fabricate, and any discrepancy you found with repo prose.
