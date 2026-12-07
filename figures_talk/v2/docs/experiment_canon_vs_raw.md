# Canonicalised vs raw latent steering — methods

Script: `scripts/part_b_frames.py`
Outputs: `results/steering_frames.parquet` (14,252 rows),
`results/steering_frames_summary.csv`,
`results/steering_frames_paired.csv` (canonical − raw),
`results/steering_frames_paired_can_vs_random.csv`,
`results/steering_frames_paired_raw_vs_random.csv`,
`results/steering_frames_meta.json`

Re-run the analysis without the encoder: `python scripts/part_b_frames.py --reuse`

## The question

`scripts/part_b.py` established that editing one residue's 8-d latent along a
difference-of-class-means direction moves that residue's chi1 into the target
rotamer bin. Every direction there was fitted and applied in the residue's own
backbone frame (canonicalised). The control that was never run is the same
experiment with **no canonicalisation at all**: directions fitted on the raw
latent, applied to the raw latent, decoded in the protein's arbitrary global
frame.

This script runs both in one loop over the same cases, so the only intended
difference between the arms is canonicalisation.

## Model and data

- Autoencoder: La-Proteina `AE1_ucond_512.ckpt`, CPU, posterior **mean**
  (`encode(...)["mean"]`), deterministic.
- The decoder consumes `(z, Ca)` only and passes the Ca trace through exactly,
  so the alpha-carbon trace is held fixed by construction in every arm.
- Structures: AFDB models in `data/structures/*.pdb` (natural proteins,
  predicted; per-residue pLDDT in the B-factor column).

### Fitting set (directions)

`results/canonicalised.parquet` — 375 proteins, 5625 residues, built by
`scripts/canonicalise.py` with length 40–320 and per-residue pLDDT >= 70. Each
row carries **both** feature blocks for the same residue:

- `raw0..raw7` — that residue's latent from one encoder pass over the protein
  in its deposited global frame.
- `can0..can7` — that residue's latent from a second encoder pass over the
  same structure rigidly rotated so that the residue's N–CA–C backbone frame
  is the identity (`laprot.canonical.canonical_latents`).

Both blocks are the same residues, the same proteins, the same rows. Nothing
is re-sampled between the two direction banks.

### Evaluation set (cases)

`sorted(data/structures/*.pdb)[160:300]`, then: any pid appearing in
`canonicalised.parquet` dropped, length 40–320, per-residue pLDDT >= 70,
N/CA/C present, and the residue's `(aa3, current rotamer)` must have at least
one fitted transition. Up to 6 candidate residues per protein,
`np.random.default_rng(0).permutation(cand)[:6]`.

Result: **80 proteins, 480 residues, 509 residue x transition cases.** Fitting
and evaluation protein sets are disjoint (asserted; overlap = 0).

> Provenance note. `part_b.py`'s *default* is `--test-proteins 60`, which
> would be the slice `[160:220]` and does **not** reproduce the published
> `results/steering.parquet` — it yields only 30 of its 80 proteins. The
> published run's 80 proteins span indices 161–298 of the current listing,
> i.e. `--test-proteins 140`, which is what `README.md:1706` records. This
> script defaults to 140 and **asserts** that its 509
> `(pid, resi, transition)` cases equal the published set exactly. (The first
> ~1079 entries of `sorted(data/structures/*.pdb)` are stable across the
> directory's growth, so the indices still line up; see
> `scripts/canonicalise.py`'s docstring for that story.)

## Direction fitting (identical arithmetic in both spaces)

`fit_directions(train, cols)` is `part_b.fit_directions` with the feature block
as an argument. For each residue type and each transition in
`{m->t, t->m, m->p, p->m}`, requiring >= 40 rows in **each** of the source and
target rotamer classes:

```
d  = mean(Z[target]) - mean(Z[source]);  d /= ||d||
sd = std(Z[source] @ d)                  # the dose unit
```

`dirs_can` is asserted bit-identical to `part_b.fit_directions(train)`.
`dirs_raw` is the same computation on `raw0..raw7`. Availability depends only
on per-state counts, which are a property of the rows, not of the feature
block, so the two key sets are identical — asserted. **36 directions in each
space.**

## The four arms

| arm | direction bank | structure encoded | Ca given to decoder |
|---|---|---|---|
| `can_direction` | `dirs_can` | `Xc = (X - X[i,CA]) @ R_i.T` | `Xc[:,CA]*0.1`, centred |
| `can_random` | matched-norm random | same `Xc` | same |
| `raw_direction` | `dirs_raw` | `X` as deposited | `X[:,CA]*0.1`, centred |
| `raw_random` | matched-norm random | same `X` | same |

`R_i = backbone_frame(X[i,N], X[i,CA], X[i,C])`.

In both representations:

- the full latent matrix comes from **one** encoder pass over the structure in
  that arm's frame; only row `i` is modified,
- the edit is `z[i] += dose * sd * v` for `dose` in `{0,1,2,3,4,6,8}`, batched
  as a single decode of 7,
- the explicit Ca coordinates are passed unchanged and all non-target latent
  rows are untouched,
- the random control is a unit-norm Gaussian vector scaled by **that arm's
  own** `sd`, so the raw and canonical random controls carry the same latent
  displacement magnitude as their respective direction arms.

The raw latent does not depend on which residue is being edited, so the raw
arm encodes once per protein; the canonical arm must encode once per residue.
That is a cost difference, not a protocol difference: the latents are the same
ones either way.

### What is *not* different between the arms

Case list, dose grid, posterior convention, batch construction, decoder call,
chi1 definition (`laprot.features.chi_angles`, IUPAC, pi-periodic folding),
rotamer binning (`rotamer_state`, Dunbrack p/t/m), identity check
(`decoder aatype == input aatype`), `clash_count`, `backbone_shift`.

### Random-number discipline

`part_b.py` draws the candidate permutation **and** the random control from
one generator, so consuming randomness in a different order would shift the
case list. This script consumes `np.random.default_rng(0)` in exactly
`part_b.py`'s order — the normals it yields become the **canonical** arm's
random control, so `can_random` reproduces the published `random` arm
exactly — and draws the raw arm's control from a separate generator
(`default_rng(20250001)`). The case stream is therefore untouched, which is
what lets the case-set assertion pass.

## Metrics

Per row (one case, one arm, one dose):

- `s1` target rotamer reached — `rotamer_state(chi1_decoded) == target`
- `ident` identity preserved — decoder's predicted residue type unchanged
- `s2` = `s1 AND ident`
- `s3` = `s2 AND clashes == 0`
- `bb_shift` mean displacement of residue `i`'s N, C, O between the dose-0 and
  the dosed decode of the **same** arm (CA is excluded because the decoder
  reproduces it exactly, so including it would dilute the mean by 4/3)

`clash_count` returns an absolute count of **atom pairs**, not residues and
not a delta: residue `i`'s side-chain heavy atoms (every atom37 slot that is
not N/CA/C/O) against **all** heavy atoms of every residue except `i-1, i,
i+1`, at < 2.5 A. So `clashes == 0` ("no clash **at all**", not "no *new*
clash") is an absolute standard that the unedited reconstruction must also
meet. Its baseline is near zero — **0.0118 pairs per case, 6 of 509 cases
affected, 98.82% clash-free** at dose 0 — so almost all of the count at a
working dose is genuinely newly introduced. Do not describe the intervention
as introducing no clashes; it introduces most of the clashes it has.

## Statistics

The experimental unit is the **protein** (80 of them). The 509 cases are
nested inside proteins and residues within a protein are not independent.

- Rates in the summary table and on the figures are the pooled case-level
  rates with a 95% **protein-clustered** bootstrap CI (`S.cluster_boot`,
  clustering on `pid`, 4000 draws). The `*_pmean` columns give the mean of the
  per-protein means for comparison.
- The canonical-minus-raw contrast is **paired**: for each protein, the mean
  of each arm, differenced within protein, then the 80 per-protein differences
  bootstrapped. Same for canonical-minus-random.

## What this supersedes, and what it does not

The repo already held four canonicalised-vs-raw pilots. This run settles the
comparison **on natural, held-out AFDB structures** and supersedes the ones
measured on that population; it does **not** speak for generated proteins.

| prior result | population | n | status |
|---|---|---|---|
| `results/knob_chi1.parquet`, `population == "real"` | AFDB | 12 cases, 3 proteins | superseded here |
| `knob_chi1_real` | AFDB | 1193 cases | superseded here |
| `results/knob_chi1.parquet`, `population == "gen"` | LD1-generated | 9 cases, 2 samples | superseded by the 96-case version below |
| `results/knob_frame_contrast.csv` / `scripts/knob_frame.py` | **LD1-generated**, 32 samples | 96 cases | **not superseded** — the only canon-vs-raw comparison on generated structures (canon 0.958 vs raw 0.167) |

So the talk should say: on held-out natural structures the comparison is this
experiment's; on generated structures it is `knob_frame`'s, which is smaller
and exploratory.

### Why the old figure's raw arm had an odd n

`figs/fig2_dose_response.py` draws its raw/canonical inset from
`results/knob_chi1.parquet` filtering on `frame` but **not** on `latent`, so
the `ae` and `ld1` rows are pooled and the raw arm is double-counted (18 rows
where there are fewer distinct cases). Figure 1 replaces that inset with the
present experiment and does not read `knob_chi1.parquet` at all.

## Verification built into the script

1. `dirs_can` == `part_b.fit_directions(train)`, keys and vectors.
2. `set(dirs_can) == set(dirs_raw)`.
3. The 509 `(pid, resi, transition)` cases equal those in
   `results/steering.parquet`, exactly.
4. Fitting/eval protein overlap == 0.
5. `can_direction` and `can_random` reproduce the published `direction` and
   `random` arms' chi1 to 1e-6.
6. Dose-zero controls: within a representation the two arms must be identical
   (the edit is zero); across representations the two decodes are of the same
   structure in different frames, and their chi1 agreement is **measured, not
   assumed**.

All six passed. Run: 509 cases x 4 arms x 7 doses = 14,252 rows, ~25 min CPU.

## Results

### The two direction banks are genuinely different objects

36 keys in each space, as required. Dose units are ~2.3x larger in the raw
space (median `sd` 0.694 vs 0.288), which is expected: the raw latent carries
the arbitrary global orientation, so the source cloud is wider along almost
any direction. The two banks point in largely unrelated directions —
cos(d_can, d_raw) has mean −0.045, mean |cos| 0.479, range −0.868 (TRP) to
+0.774 (ASP). So this is not "the same direction applied in a different
frame"; it is the best direction each representation admits.

### Dose-zero verification

| check | result |
|---|---|
| `can_direction` vs `can_random` at dose 0 | max |Δchi1| = **0.0**, identical state / identity / clash count, 509/509 |
| `raw_direction` vs `raw_random` at dose 0 | max |Δchi1| = **0.0**, identical state / identity / clash count, 509/509 |
| canonical vs raw at dose 0 | mean |Δchi1| **0.95°**, median 0.72°, p90 2.04°, max **5.29°**, 62.1% within 1°, **100% within 10°** |
| | identical rotamer state 509/509, identical decoded identity 509/509 |
| | clash-free 98.82% (can) vs 98.04% (raw); mean clashes 0.0118 vs 0.0196 |

The cross-representation agreement is not guaranteed — the encoder is not
equivariant, so rotating the structure changes every latent row, not just the
target residue's. Measured, the frame change costs about a degree of chi1 and
nothing categorical. Everything in figure 1 is therefore attributable to the
edit, not to the rotation.

### Reproduction of the published experiment

`can_direction` and `can_random` are bit-identical to the `direction` and
`random` arms of `results/steering.parquet`: chi1 (NaN patterns included),
`new_state`, `identity_ok`, `clashes` and `bb_shift` all agree on 3563/3563
rows per arm.

### S1 / S2 / S3 by arm and dose

Case-level rate (%), 509 cases, protein-clustered bootstrap CI on S1.

| dose | arm | S1 target | identity | S2 | S3 | clash-free | bb shift (Å) |
|---|---|---|---|---|---|---|---|
| 0 | can_direction | 0.0 | 100.0 | 0.0 | 0.0 | 98.8 | 0.000 |
| 1 | can_direction | 0.0 | 100.0 | 0.0 | 0.0 | 94.1 | 0.058 |
| 2 | can_direction | 10.2 | 100.0 | 10.2 | 8.5 | 88.4 | 0.101 |
| 3 | can_direction | 37.3 | 99.6 | 36.9 | 27.9 | 82.7 | 0.123 |
| 4 | can_direction | 68.4 | 99.2 | 67.6 | 48.9 | 74.7 | 0.123 |
| **6** | **can_direction** | **92.7** [90.6, 94.8] | **96.5** | **91.4** | **61.5** | 66.0 | 0.124 |
| 8 | can_direction | 90.6 | 86.8 | 86.6 | 53.8 | 62.1 | 0.175 |
| 0 | raw_direction | 0.0 | 100.0 | 0.0 | 0.0 | 98.0 | 0.000 |
| 1 | raw_direction | 1.8 | 99.2 | 1.6 | 1.2 | 88.6 | 0.091 |
| 2 | raw_direction | 8.6 | 89.6 | 7.5 | 5.5 | 82.9 | 0.152 |
| 3 | raw_direction | 13.4 | 74.9 | 10.0 | 7.1 | 78.8 | 0.199 |
| 4 | raw_direction | 15.1 | 58.0 | 10.8 | 7.3 | 75.4 | 0.237 |
| **6** | **raw_direction** | **14.2** [11.1, 17.2] | **32.4** | **9.4** | **6.3** | 73.9 | 0.338 |
| 8 | raw_direction | 15.1 | 25.7 | 8.6 | 4.9 | 72.7 | 0.462 |
| 6 | can_random | 7.7 | 52.8 | 4.3 | 3.5 | 77.6 | 0.180 |
| 8 | can_random | 9.8 | 39.7 | 5.1 | 3.9 | 74.1 | 0.215 |
| 6 | raw_random | 14.3 | 30.3 | 7.3 | 5.3 | 75.1 | 0.291 |
| 8 | raw_random | 14.0 | 23.6 | 6.9 | 5.1 | 73.5 | 0.405 |

Full table: `results/steering_frames_summary.csv`.

### Paired contrasts (per-protein means, 80 proteins, 95% CI)

**canonical − raw**, fitted directions:

| dose | ΔS1 | ΔS2 | ΔS3 |
|---|---|---|---|
| 0 | 0.000 | 0.000 | 0.000 |
| 1 | −0.018 [−0.031, −0.006] | −0.015 [−0.026, −0.006] | −0.012 [−0.021, −0.004] |
| 2 | +0.016 [−0.027, +0.058] | +0.027 [−0.013, +0.068] | +0.030 [−0.003, +0.063] |
| 3 | +0.235 [+0.181, +0.289] | +0.264 [+0.210, +0.316] | +0.202 [+0.157, +0.246] |
| 4 | +0.522 [+0.469, +0.569] | +0.558 [+0.504, +0.607] | +0.408 [+0.360, +0.453] |
| **6** | **+0.781 [+0.745, +0.817]** | **+0.815 [+0.779, +0.849]** | **+0.550 [+0.507, +0.594]** |
| 8 | +0.750 [+0.710, +0.789] | +0.776 [+0.743, +0.808] | +0.487 [+0.447, +0.530] |

**Each representation against its own matched random control** — this is the
decisive comparison:

| dose | canonical: Δ(direction − random) S1 | raw: Δ(direction − random) S1 |
|---|---|---|
| 2 | +0.096 [+0.069, +0.124] | −0.013 [−0.048, +0.022] |
| 3 | +0.347 [+0.305, +0.387] | +0.010 [−0.027, +0.049] |
| 4 | +0.640 [+0.599, +0.680] | +0.025 [−0.014, +0.066] |
| **6** | **+0.847 [+0.814, +0.880]** | **−0.002 [−0.038, +0.035]** |
| 8 | +0.806 [+0.769, +0.842] | +0.013 [−0.026, +0.053] |

The raw-frame direction's interval contains zero at **every** dose. It is not
a weak effect; there is no effect.

### Verdict

Canonicalisation is not a refinement of this experiment — it is the whole
experiment. Without it, a difference-of-class-means direction fitted in the
global latent carries **no** rotamer-specific signal on this population: at
every dose it performs exactly as well as a random vector of the same norm in
the same frame, and it preserves identity no better than that random vector
either (32.4% vs 30.3% at dose 6, paired Δ +0.028 [−0.027, +0.084]). The raw
edit perturbs the code; it does not steer it.

Secondary observations worth one line each in the talk:

- Backbone displacement tracks the same split: canonical steering holds N/C/O
  at 0.124 Å from dose 3 through dose 6, while the raw arm climbs
  monotonically to 0.462 Å at dose 8 — consistent with a perturbation the
  decoder has to absorb somewhere.
- The clash cost is real and belongs to the canonical arm too: S3 at dose 6 is
  61.5%, against a 98.8% clash-free baseline. Steering sets the torsion; it
  does not repack the neighbourhood.

### One confound, stated explicitly

Dose is measured in units of each arm's **own** source-cloud sd, and
`sd_raw` is ~2.3x `sd_can` (median 0.694 vs 0.288). So at nominal dose 6 the
raw arm takes a step roughly 2.3x longer in absolute latent distance than the
canonical arm. This is the right normalisation for the question asked — "move
the latent by the spread of the cloud you are starting from" — and it is the
normalisation the original experiment used. But it means **cross-representation
comparisons of collateral damage are not clean**: raw arms lose more identity
and move the backbone further than `can_random` partly because their steps are
longer. The clean comparison, and the one the verdict rests on, is each
direction against its **own** matched-norm random control, where the raw
direction shows no effect at any dose.
