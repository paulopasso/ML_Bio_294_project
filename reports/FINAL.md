# Latent-space rotamer steering in La-Proteina — final report

**What was asked.** Whether La-Proteina's 8-dimensional per-residue latent
encodes side-chain rotamer state in a linearly steerable way, independently of
amino-acid identity and backbone.

**What was found, in one paragraph.** It does, but only once the latent is
read in the residue's own backbone frame, and "independently of identity" has
to be stated carefully. Editing a single residue's latent along the difference
of class-conditional means flips a leucine's joint (χ1, χ2) rotamer class
**98.3%** of the time (95% CI 0.955–1.000, chain-level bootstrap, 174
leucines in 67 held-out chains) while the decoded amino acid stays leucine in
**100%** of cases — against **5.2%** for the identical edit applied in the
global frame, and against the matched random-direction control reported in
§5. There is provably **no** direction that leaves identity exactly invariant:
the 19 identity logit contrasts have rank 8 in an 8-dimensional latent, so the
null space is empty. Identity survives anyway because the native-identity
margin (mean 16.5 logits) is large enough to absorb the disturbance at the
working dose. The real cost is steric, not identity: at the operating point
the edited residue carries **2.3 serious clashes** against a native baseline
of 0.124.

Reports for each stage: [T1 dataset](T1_dataset.md),
[T1 ceiling](T1_ceiling.md), [T2 probes](T2_probes.md),
[T3 sweep](T3_sweep.md), [T4 metrics](T4_metrics.md),
[T5 controls](T5_controls.md), [T6 transfer](T6_transfer.md).
API facts and citations: [docs/API_NOTES.md](../docs/API_NOTES.md).

## Methods

### Model

La-Proteina's partial autoencoder, checkpoint `AE1_ucond_512.ckpt`
(SHA256 `898da170…`), CPU, float32. 128 M encoder + 128 M decoder parameters.
Upstream source is vendored unmodified at `vendor/la-proteina`; everything
here wraps it. The architectural facts the design depends on are each
confirmed in source and numerically, in
[docs/API_NOTES.md](../docs/API_NOTES.md):

- per-residue latent `z ∈ R^{L×8}`, `normalize_latent: false`;
- VAE trained with β = 1e-4 against `N(0, I)`, no annealing;
- decoder consumes `(z, Cα)` and nothing else, and **copies Cα exactly**
  (measured residual ≤ 1.8 × 10⁻⁷ nm);
- the atom head is a factorized unit-variance Gaussian (squared-L2 loss over
  existing atoms, no learned variance), so the decoder emits a conditional
  **mean**;
- coordinates and identity are two independent linear heads off one trunk, so
  the decoded sequence selects atom37 slots but **does not enter the
  coordinates** — which is what makes the forced-sequence ablation exact
  rather than approximate.

Latents are the encoder posterior **mean**. Upstream's own AE inference path
uses the *sample* (`autoencoder.py:807-815`), so a reduced sweep is repeated
on the sample as well.

### Data

200 X-ray chains, ≤ 2.0 Å, one protein entity and one deposited chain, no
non-polymer entities, 60–400 residues, deduplicated to one chain per RCSB
30%-identity cluster, 126 organisms.

The autoencoder was trained on **AFDB predictions** (`afdb_rep_v4`, 32–512
residues, mean pLDDT ≥ 80), not on the PDB. Every candidate chain whose
UniProt accession appears in either published training ID list was dropped:
424 of 2,804 accessions, removing 1,077 of 5,397 candidate entities. Homology
beyond exact accession identity is tested separately with UniRef50 clusters.

These chains are therefore out of distribution twice over — experimental
rather than predicted coordinates, and real disorder rather than pLDDT ≥ 80.
That cost is measured, not assumed: see the ceiling below.

### Rotamer labelling

χ1 = N-CA-CB-CG, χ2 = CA-CB-CG-CD1 for leucine. The implementation agrees
with an independent dihedral to 2.8 × 10⁻¹⁴ ° and with mdtraj to
5.7 × 10⁻⁴ °.

Two labels per residue, both carried everywhere:

- `rotamer` — nearest penultimate-library well, accepted only if **every** χ
  is within ±40°, else `outlier`;
- `bin` — the staggered p/t/m partition, which never fails.

The library modes are validated against the data: every class mode is within
5.5° in χ1 and 9.0° in χ2 of the circular mean of that class in the native
structures, and the class frequencies reproduce the published populations
(LEU mt 61.1%, tp 29.3%).

`outlier` is never dropped — it is the smearing signal — and it is never used
as a steering *target*, because it is the absence of a state rather than a
state, and T1 shows the decoder round-trips it at only 0.68.

### Directions

Probes are fitted on 121 **fit** chains and every steering number is reported
on the 79 disjoint **test** chains, so the headline is an out-of-domain
transfer result by construction. Splits are a hash of the chain id.

Four families, each a separate `direction_id`: `d_raw_mean` (difference of
class-conditional means), `d_raw_logit` (difference of logistic weight rows),
`d_orth` (projection onto the identity null space), and `d_soft_w`
(maximises rotamer-logit gain under an L2 penalty `w` on predicted
identity-logit change; closed form `(wAᵀA + I)⁻¹g`, swept over four weights).

**`d_orth` does not exist.** The 19 identity logit contrasts have rank 8 in
an 8-dimensional latent, so the null space is empty and no orthogonality is
claimed anywhere in this work.

### Two framings

Every measurement is made twice. In the **global** frame the latent is used
as the encoder produced it. In the **canonical** frame the protein is
re-encoded rotated so the edited residue has the identity backbone frame.
Part A of this project established that this latent is frame-entangled —
a global rotation moves `z` by ~87% of its norm — so a direction fitted in
one orientation need not mean anything in another. Running both is what turns
that into a measurement rather than an assumption.

### Editing and metrics

`z' = z + α·s·d` at one residue only, with `d` a unit vector and `s` the mean
per-dimension latent std of the fitting cloud, so every direction takes the
same Euclidean step at the same α and the random control is norm-matched by
construction. The grid is geometric from 0.1 to 8 in both signs plus zero,
21 points. α = 0 is the unedited reconstruction and is present for every
residue, so each sweep is tied to the ceiling residue by residue.

Metrics are in [T4_metrics.md](T4_metrics.md): rotamer class and χ, N/C/O
RMSD and Cβ deviation (Cα invariance asserted, not assumed), Engh–Huber bond
and angle z-scores, MolProbity-style vdW overlaps with per-pair covalent
exclusion, and φ/ψ shifts. Everything is reported against two reference
columns — the native crystal structure and the unedited reconstruction.

### Statistics

All intervals are 95% bootstrap CIs resampled at the **chain** level, 2,000
replicates. Residues within a chain share an orientation, a fold and a
crystallisation condition; on correlated synthetic data the chain-level
interval is 1.8× wider than the residue-level one, which is the size of the
error a residue-level bootstrap would make here.

## Results

### 1. The reconstruction ceiling is high, and `outlier` is the exception

Encode a native structure, decode with the latent untouched, 6,632 residues in
200 chains. Per native rotamer class, leucine:

| class | n | round-trips to its own class | identity kept |
|---|---|---|---|
| mt | 2,072 | 0.998 | 1.000 |
| tp | 993 | 0.997 | 1.000 |
| tt | 74 | 1.000 | 1.000 |
| mp | 107 | 0.963 | 1.000 |
| pp | 27 | 0.926 | 1.000 |
| **outlier** | 116 | **0.681** | 1.000 |

Identity round-trips at 1.000 for every class of every residue type studied,
so the identity gate in §3 is not limited by the autoencoder.

The one class below the plan's 70% flag is `outlier`, and it is informative
rather than inconvenient: **32% of leucines that natively sit between wells
come back inside one.** The decoder regularises toward canonical rotamers,
which is the conditional-mean behaviour predicted from a factorized
unit-variance Gaussian atom head — visible before any editing. `outlier` is
consequently never used as a steering *target*, only recorded as an outcome.

### 2. The latent is linearly readable only in the local frame

Multinomial logistic probe on 8 numbers → 6-class joint (χ1, χ2) rotamer,
chain-grouped CV:

| | balanced accuracy |
|---|---|
| majority baseline | 0.167 |
| shuffled labels (10 perms) | 0.167 ± 0.000 |
| **global frame, linear** | **0.183** |
| global frame, MLP | 0.286 |
| **canonical frame, linear** | **0.909** |
| canonical frame, MLP | 0.942 |

In the global frame the probe has learned the class prior and nothing else
(per-class recall: mt 0.982, tp 0.081, tt and pp exactly 0). In the canonical
frame the linear–MLP gap is 0.033, so the information is arranged linearly,
not merely present. Identity, being frame-independent, reads at 0.994 either
way.

Direction stability across burial × secondary-structure strata tells the same
story: pairwise cosines range from **−0.49** to 0.88 in the global frame and
from **0.95** to 1.00 in the canonical one. The local-linearity worry that
β = 1e-4 invites is, in this latent, mostly an artefact of the arbitrary
global orientation.

### 3. Steering works, and the frame is the whole story

LEU, `d_raw_mean`, 174 leucines in 67 held-out chains, directions fitted on
121 disjoint chains:

| α | canonical: reached / identity / **joint** | global: joint |
|---|---|---|
| 1.86 | 0.218 / 1.000 / 0.218 | 0.000 |
| 3.02 | 0.724 / 1.000 / 0.724 | 0.017 |
| **4.92** | **0.983 / 1.000 / 0.983** [0.955-1.000] | **0.052** [0.020–0.090] |
| 8.00 | 0.563 / 0.736 / 0.563 | 0.109 |

Ratio to the T1 ceiling at the operating point: **0.985**.

The curve is non-monotonic — past α ≈ 5 the edit overshoots the target well
and identity starts to fail — which is why no single α is quoted as the
result.

**The difference of class means beats every alternative.** `d_raw_logit`
reaches 0.339 and takes identity down with it; `d_soft` gets monotonically
worse as the identity penalty grows (0.672 → 0.420 → 0.247 → 0.224), while
protecting an identity that was never at risk. `d_orth` does not exist. The
plan's contingency pointed at `d_soft` as the substitute for the impossible
`d_orth`; the substitute turns out to be unnecessary.

**Smearing is real but transient.** Mid-transition (α ≈ 1.9–3.0) about 9% of
side chains sit in no well at all and the mean distance to the nearest well
doubles from 7.8° to 17.1°; by α = 4.9 that is back to 1.7% and 10.5°.
Covalent geometry is worst in the same window (bond |z| max 5.8 at α = 3.0
against 2.6 at α = 4.9). The intermediate states are not merely ambiguous,
they are strained.

**The edit moves the side chain, not the identity.** The forced-sequence
ablation is exact here rather than approximate — the decoder's coordinate and
identity heads are independent linear maps off one trunk — and over 3,654
paired rows the free and forced decodes give χ1 agreeing to 0.00 × 10⁰
degrees. Below α = 8 the two conditions are identical in every metric,
because no identity flipped.

### 4. What it costs

At α = 4.92, against both reference columns:

| | native | reconstruction | edit |
|---|---|---|---|
| clashes per residue | 0.124 | 0.089 | **2.310** |
| residues with ≥1 clash | 0.117 | 0.079 | **0.764** |
| bond \|z\| max | — | 1.21 | 2.56 |
| backbone N/C/O RMSD (Å) | 0 | 0.090 | 0.128 |
| Cβ deviation (Å) | 0 | 0.073 | 0.125 |
| Cβ chirality correct | 1.000 | 1.000 | 1.000 |

The decoder places a side chain in the target well without regard for what
already occupies that space — a per-residue conditional mean with no packing
term. And note the reconstruction baseline: the unedited round trip clashes
*less* than the deposited crystal structure (0.089 vs 0.124), so a low clash
count is not by itself evidence of physical plausibility.

The backbone is not fixed; only Cα is. N/C/O move 0.128 Å and Cβ 0.125 Å,
about 1.4× the reconstruction's own displacement.

### 5. Controls — what licenses the claim

80 leucines, 44 held-out chains, tp→mt, every arm on the same residues at the
same doses. At the matched operating point (α = 5.00):

| | reached target | identity kept |
|---|---|---|
| **fitted direction** | **1.000** | **1.000** |
| norm-matched random (20/residue) | 0.066 | 0.464 |
| shuffled rotamer labels (10 perms) | 0.346 | 0.632 |
| off-target residue edit | **0.000** | 1.000 |
| sampled z instead of the mean | 1.000 | 1.000 |
| same edit, global frame | 0.052 | 0.983 |

- **Random** directions of identical norm reach the target 6.6% of the time
  and destroy identity in 54% of cases. The latent is not simply fragile;
  there is one direction that moves conformation while leaving identity
  alone, and the typical direction does the reverse. A second contrast was
  not anticipated: at this dose the fitted direction's mean bond |z| max is
  **0.77** — better than the unedited reconstruction — while random
  directions give **13.46**, which is covalently impossible. The fitted
  direction stays on the data manifold.
- **Shuffled labels** reach 0.346, well above random, because a shuffled
  direction is still a difference of means of real leucine latents and so
  points somewhere the data lives. It is the stricter control, and the fitted
  direction still beats it 2.9× on reach with 1.000 against 0.632 identity.
- **Off-target**: applying the direction to a different residue changes the
  target's rotamer **0.000 of the time, at every dose**.
- **Sampled z** reproduces the result exactly, so nothing depends on the
  choice of the posterior mean — and that is the configuration upstream ships.

**Specificity.** Neighbour side-chain RMSD is 0.132 Å at α = 0 and 0.132 Å at
α = 5.00, while the edited residue moves 2.32 Å: the collateral conformational
change does not grow with dose at all, and equals the reconstruction error.
The specificity ratio is **19.6×** against sequence neighbours and **19.3×**
against spatial ones. The one collateral quantity that does grow is *new
clashes at spatial neighbours* (0.41 → 1.36) — the edited side chain swings
into space its neighbours occupy. Collateral damage here is steric, not
conformational.

### 6. Transfer and generalisation

**Across proteins:** out-of-domain is not worse than in-domain (0.983 vs
0.966 at the operating point, overlapping intervals).

**Across burial strata:** the fit-stratum × test-stratum matrix is **uniform**
— every cell 1.00 at the operating dose, 0.981–1.000 at α = 2.86 — and
stratum-specific directions have pairwise cosine ≥ 0.996. A direction fitted
on 296 exposed leucines works perfectly on buried ones. The confound the plan
warned about ("the probe learned that exposed leucines tend to be tp") is not
present.

**Across residue types, the plan's expectation inverts.** MET — five classes,
three χ angles, nominated as the hard case — reaches 0.948 with identity
1.000. VAL — three states, one χ, nominated as the clean positive control —
reaches only 0.515 and is the one type where identity fails. Broken out by
transition the reason is visible: **steering into a dominant rotamer is easy,
steering out of one is hard.** Both VAL transitions starting from its
75%-dominant `t` state struggle; both ending in `t` are perfect at α = 1.86.
And the failure mode is size-specific — a broken VAL edit decodes as ALA or
GLY, because a residue with only CB/CG1/CG2 has little room between "another
rotamer" and "a smaller residue". The T2 probe had already ordered them
correctly (LEU 0.909, MET 0.923, VAL 0.750).

**Novelty:** 3 of 79 held-out chains have any UniRef50 cluster-mate in the
training lists, and those three do not score higher (0.667 vs 0.727). Success
shows no trend with chain length.

## Limitations

**The 8-dimensional bottleneck makes exact identity-invariance impossible.**
This is not a fitting artefact but a counting fact: 19 identity logit
contrasts span R⁸, so the null space is empty and no linear projection
separates identity from conformation. Everything reported here about identity
preservation is about a *margin* being large enough, not about invariance.
That margin is a property of this checkpoint and these residues; it is not
guaranteed, and it visibly fails for VAL and at α = 8.

**β = 1e-4 leaves the latent near-unregularised**, so directions could only be
expected to be locally linear. In practice they are strikingly global — the
stratum directions agree to cosine 0.996 and transfer is flat — but that is
an empirical finding in the canonical frame, not something the training
objective guarantees. In the *global* frame the same measurement gives
cosines as low as −0.49, which is what weak regularisation plus an arbitrary
orientation looks like.

**The decoder emits a conditional mean over a factorized unit-variance
Gaussian.** Three consequences are visible in the data rather than argued
from the architecture: it regularises toward canonical rotamers even with no
edit (32% of natively-outlier leucines round-trip into a well); it produces
genuinely smeared intermediates mid-transition (9% in no well, bond |z| max
5.8); and it optimises local geometry without any packing term, which is why
the headline cost is 2.3 clashes per residue rather than a geometric one.
A sampled decoder, or one with a packing term, would be a different
experiment.

**The decoder is pair-biased, so edits are not strictly local.** Measured:
19× more on-target than collateral displacement, with collateral
conformational change flat in dose, but *new clashes at spatial neighbours
do grow*. "Local" here means the atoms of other residues do not move, not
that the structure elsewhere is unaffected.

**Further limits specific to this study.** Only Cα is held fixed by
construction; N/C/O move 0.128 Å. Clash counting is MolProbity-style but no
MolProbity or Phenix binary was available, so the independent clashscore the
plan asks for as a second measure is absent. No structure is relaxed or
force-field scored, so "2.3 clashes" is a property of the raw decode, not of
a refined model. The control suite covers one transition in one frame. The
main sweep covers mt↔tp (90.4% of leucines) at full resolution and the minor
transitions at reduced resolution; mt→mp in particular fails badly (best
joint 0.229, identity 0.514) and is reported rather than omitted. Residue
counts for the rarest classes (pp, n = 27) are too small to carry weight.
Finally, all held-out chains are X-ray structures while the autoencoder
trained only on AFDB models at pLDDT ≥ 80, so every number here includes an
out-of-distribution cost — measured at χ1 MAE 2.88° against 2.15° on AFDB.

## What the latent does and does not support

**Supported.** A single fixed direction in the 8-dimensional per-residue
latent, fitted once on 121 proteins as a difference of class means, flips a
leucine's joint (χ1, χ2) rotamer class in held-out proteins at 0.983
[0.955-1.000], with the decoded amino acid unchanged in 100% of cases, 19×
more motion on-target than off, and 15–34× the rate of a norm-matched random
direction. It transfers across proteins, across burial strata and across
secondary structure without measurable loss, and it works for methionine too.

**Not supported.** That identity and conformation are linearly separable in
this latent — they provably are not. That the result holds in the global
frame — it does not, by a factor of 19. That the edited structures are
physically reasonable — they carry 2.3 serious steric clashes per edited
residue against a native baseline of 0.124, and a quarter of the
intermediate-dose structures contain a bond more than 4σ from ideal. That it
works for any residue in any direction — valine loses its identity when
steered out of its dominant rotamer, and the one leucine transition toward a
rare class (mt→mp) fails outright.

**The honest summary.** Rotamer state is written in this latent as a clean,
global, linear direction — but only in the residue's own backbone frame, and
only in the sense that the *conformation* moves where it is asked to. Identity
survives on margin, not by construction. And the decoder will happily place a
side chain exactly where the latent says, straight through whatever happens
to be sitting there. Steering the latent is solved; steering it into a
physically valid structure is not, and that is a packing problem rather than a
representation problem.

## Figures

All six, PDF and PNG, light and dark, in `figures/`:

| | |
|---|---|
| F1 | joint success vs dose, per direction family, with the random control band and the T1 ceiling |
| F2 | the tradeoff plane: rotamer change against identity preservation, swept by α |
| F3 | χ1/χ2 density across dose against native and reconstruction references — flip vs smear |
| F4 | geometry and clashes vs dose against both baselines |
| F5 | on-target vs collateral displacement, and the specificity ratio |
| F6 | fit-stratum × test-stratum transfer, at half-maximum and at the operating dose |

## Reproducing

```bash
scripts/smoke_encode_decode.py    # T0 gate: six architectural checks
scripts/test_metrics.py           # T4 unit tests, 23 assertions
scripts/t1_validate_chi.py        # chi cross-validation, two independent implementations
scripts/t1_dataset.py             # held-out set + training-set exclusion
scripts/t1_ceiling.py             # the ceiling, and the latent cache everything else reads
scripts/run_all.sh                # T2 -> T7
```
