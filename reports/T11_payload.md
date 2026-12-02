# T11 — GLY and ALA as the non-conformational null probe

**Inputs** `results/payload.parquet` (224,140 rows, 20 ablation variants),
`results/payload_meta.json`.
**Set** probes on all 35,842 canonical-frame residues from 200 chains;
GLY/ALA pooled n = 5,599, LEU/MET pooled n = 3,979. Ablation ladder on 60
chains, 11,207 residues, **global frame** (the decoder is the instrument, so
the ablation has to run where the decoder reads).
**Controls** every probe carries a shuffled-label control (10 permutations);
every ablation carries the Cα-shift check.
**Seed** 0. **Checkpoint** `AE1_ucond_512.ckpt`, SHA-256 `898da17022cd…`.

---

## The question

GLY and ALA have no rotatable side chain. Whatever their latent carries, it is
not conformation in the χ sense. If the eight dimensions are a fixed budget,
the types that spend nothing on χ should spend more on something else — and
the types that spend heavily on χ should have less left for the backbone.
That is a prediction about *competition*, and it is testable by running the
same probes on both populations.

**It holds, and the effect is large.**

---

## Step 1 — What the χ-less types carry

Grouped-CV probes, canonical frame. Circular targets report MAE and skill
against a circular-mean baseline; categorical report balanced accuracy against
the majority rate; continuous report r².

| target | GLY+ALA (n=5,599) | LEU+MET (n=3,979) | ratio | shuffled |
|---|---|---|---|---|
| φ | **skill +0.378** (MAE 34.9°) | skill +0.060 (MAE 21.2°) | **6.3×** | −0.001 |
| ψ | skill +0.557 (MAE 31.8°) | skill +0.343 (MAE 49.6°) | 1.6× | −0.000 |
| Cα-trace dihedral | skill +0.313 (MAE 49.8°) | skill +0.115 (MAE 66.4°) | 2.7× | −0.000 |
| Cα-trace curvature τ | r² **+0.461** | r² +0.187 | 2.5× | −0.002 |
| DSSP (3-class) | bal-acc **0.597** | bal-acc 0.400 | — | 0.333 |
| relative SASA | r² +0.049 | r² +0.017 | — | −0.002 |
| B-factor | r² +0.003 | r² −0.014 | — | −0.002 |
| neighbour i−1 identity | bal-acc 0.060 | bal-acc 0.060 | — | 0.049 |
| neighbour i+1 identity | bal-acc 0.075 | bal-acc 0.080 | — | 0.050 |

Every shuffled control sits at its chance level (±0.008), so none of the skill
above is probe overfitting.

### Read it in four parts

**1. The competition is real, and φ is where it shows.** The χ-less types'
φ probe is six times as skilful as the χ-bearing types'. Note that the *raw*
MAE runs the other way (34.9° vs 21.2°): leucine and methionine have tighter
φ distributions, because they are helix-formers and their φ is nearly fixed by
the secondary structure. The skill measure divides that out, which is why it
is the one quoted. **A latent that was simply "better at backbone for small
residues" would improve both MAE and skill; this improves skill while losing
MAE, which is what reallocated capacity looks like.**

**2. Glycine alone is the extreme case, as it should be.** Separating the two
χ-less types:

| target | GLY (n=2,560) | ALA (n=3,039) | LEU (n=3,392) | MET (n=587) |
|---|---|---|---|---|
| φ skill | **+0.532** | +0.209 | +0.072 | +0.093 |
| ψ skill | **+0.795** | +0.686 | +0.314 | +0.565 |
| Cα τ r² | **+0.767** | +0.456 | +0.161 | +0.418 |
| DSSP bal-acc | **0.710** | 0.627 | 0.422 | 0.449 |
| SASA r² | +0.193 | +0.092 | +0.038 | −0.001 |

Glycine has no Cβ at all, has the widest Ramachandran freedom of any residue,
and is the single type whose backbone conformation is least predictable from
its identity. It is also the type whose latent says the most about its
backbone — ψ to within 16.4° and curvature at r² 0.767. **The ordering
GLY > ALA > MET ≈ LEU is monotone in how much backbone freedom the type has**,
on four of five measures.

**3. Two clean negatives.** B-factor is unreadable everywhere (|r²| ≤ 0.013,
the largest value smaller than several of the shuffled controls' magnitudes):
crystallographic disorder is not in this latent. Neighbour identity is
readable at **at most 4 percentage points above chance** (GLY i+1, 0.092 vs
0.047 shuffled), and i+1 beats i−1 in every population. There is a whisper of
directional neighbour information and nothing more, consistent with Part A's
receptive-field measurement.

**4. Burial is weak but not zero, and only for glycine.** SASA r² +0.193 for
GLY against +0.038 for LEU. Glycine's solvent exposure is nearly a function of
its backbone, which the latent does carry, so this is plausibly the backbone
signal reappearing rather than independent burial information.

---

## Step 2 — The capacity ablation ladder

Replace `z` and decode. Global frame, 11,207 residues, Cα trace held fixed.

| rung | N/C/O RMSD (Å) | Cβ dev (Å) | φ err | ψ err | χ1 err | identity kept |
|---|---|---|---|---|---|---|
| full `z` | **0.095** | 0.083 | 4.1° | 3.7° | 4.5° | **0.998** |
| class-conditional mean | 0.293 | 0.213 | 13.3° | 13.1° | **60.0°** | **0.970** |
| zero | 0.492 | 0.332 | 30.4° | 27.7° | 76.4° | 0.057 |
| prior sample | 0.520 | 0.383 | 26.3° | 26.6° | 81.4° | 0.057 |

`ca_shift_max = 3.2e-6 Å` on every rung, so the Cα trace is genuinely held
fixed and every RMSD change above is N/C/O placement around a fixed Cα, not
global motion.

**The middle rung is the whole fibered picture in one line.** Replacing a
residue's latent with its *type's mean* latent keeps identity at 0.970 — the
decoder still emits the right amino acid — while χ1 collapses to a 60.0° error
and backbone placement degrades threefold. The class mean carries identity;
the deviation from the class mean carries conformation. Zeroing instead
destroys identity outright (0.057, against 0.05 chance for 20 classes), so the
information is in the position, not merely in the magnitude.

**Backbone share: 0.499 of what the latent contributes to backbone placement
is residue-specific rather than type-generic** — defined as
`(class_mean − full) / (zero − full)` on N/C/O RMSD, which is 0.499 for N/C/O
and 0.524 for Cβ. Half of the latent's backbone contribution is information
that the residue type alone cannot supply.

A note on the two destructive rungs: the prior sample is *worse* than zero on
RMSD (0.520 vs 0.492) but *better* on φ/ψ (26.3° vs 30.4°). Zero is not a
neutral point in a VAE latent — it is the prior mean, a specific and
unusually "confident" location — so neither rung is a clean null, and the
ladder's interpretable rungs are the first two. The report rests on those.

---

## Step 3 — The 8×3 attribution table

One dimension removed at a time; effect measured on backbone (N/C/O RMSD and
φ/ψ), side chain (χ1), and identity. Reported as normalised degradation.

| dim | zero: bb / sc / id | resample: bb / sc / id |
|---|---|---|
| 0 | +0.092 / +0.025 / +0.087 | +0.130 / +0.027 / +0.125 |
| 1 | +0.061 / +0.031 / +0.008 | +0.093 / +0.048 / +0.013 |
| 2 | +0.071 / +0.047 / +0.029 | +0.096 / +0.060 / +0.040 |
| **3** | +0.288 / **+0.519** / +0.342 | +0.382 / **+0.578** / +0.469 |
| 4 | +0.222 / +0.240 / +0.063 | +0.300 / +0.314 / +0.099 |
| 5 | +0.092 / +0.136 / +0.138 | +0.130 / +0.169 / +0.190 |
| 6 | +0.225 / +0.339 / +0.181 | +0.286 / +0.434 / +0.291 |
| **7** | +0.191 / +0.472 / **+0.477** | +0.286 / +0.513 / **+0.555** |

**No dimension is specialised.** Every dimension that matters for one column
matters for all three. Dims 3 and 7 dominate; dims 1 and 2 are nearly inert on
all three. The side-chain and identity columns are not separable — exactly the
0.0° principal angles T9 measured on the scatter subspaces.

### Cross-check against T9 step 5

The plan asks for this table to be checked against T9's per-dimension mutual
information, and the agreement is the strongest single result in Part B:

| comparison | Spearman | Pearson |
|---|---|---|
| identity attribution vs MI(identity) | **+1.000** | +0.953 (zero), +0.975 (resample) |
| side-chain attribution vs MI(rotamer) | +0.881 | +0.956 (zero), +0.951 (resample) |

The identity ranking is **identical**: both methods order the eight dimensions
7 > 3 > 6 > 5 > 0 > 4 > 2 > 1. These are not two views of one computation.
T9's MI is *observational*, computed on binned coordinates in the **canonical**
frame with no decoder involved. T11's attribution is *causal*, computed by
ablating a coordinate and decoding in the **global** frame. Different measure,
different frame, different instrument, same rank order on all eight.

That mutual agreement also tightens Part A §4's standing caveat without
removing it. The caveat is that latent coordinates are not privileged, because
the space is rotation-invariant up to the prior, so per-dimension attributions
are basis-dependent. That remains true: nothing here says dim 7 is a
meaningful axis of the model. What the +1.000 rank agreement does establish is
that **in this basis, two independent methods recover the same structure**, so
the attribution is at least measuring a property of the basis rather than an
artefact of either method.

---

## Step 4 — Adaptive capacity: loop vs helix

If the latent is spending its backbone budget where the backbone is hard to
guess, the share should be highest where the conformation is least determined.

| DSSP | n | full | class mean | zero | backbone share | latent gain (Å) |
|---|---|---|---|---|---|---|
| coil (C) | 4,188 | 0.117 | 0.410 | 0.618 | **0.586** | 0.501 |
| strand (E) | 2,870 | 0.089 | 0.321 | 0.530 | 0.525 | 0.441 |
| helix (H) | 4,149 | 0.076 | 0.156 | 0.339 | **0.301** | 0.263 |

**The ordering is coil > strand > helix on every column**, and the backbone
share nearly doubles from helix to coil (0.301 → 0.586). In a helix the
backbone is nearly determined by the secondary structure, so the type mean
already gets it almost right (class-mean RMSD 0.156 Å) and the residue's own
latent adds little. In a loop the type mean is badly wrong (0.410 Å) and the
residue's own latent is doing most of the work.

The latent is not allocating a fixed per-residue backbone budget. **It spends
on the backbone in proportion to how unpredictable that backbone is.**

---

## What this does and does not establish

**Established.** The χ-less types read their own backbone far better than the
χ-bearing types do — 6.3× on φ skill, 2.5× on curvature, with every shuffled
control at chance, and with a monotone GLY > ALA > MET ≈ LEU ordering in
backbone freedom. Replacing the latent by its class mean preserves identity
(0.970) and destroys χ1 (60°), which separates the two roles cleanly. Half of
the latent's backbone contribution is residue-specific. Capacity is allocated
adaptively by local predictability (0.586 coil vs 0.301 helix). The
per-dimension attribution agrees with T9's MI at Spearman +1.000 on identity
across two methods and two frames.

**Not established.** That any dimension is a backbone channel or a side-chain
channel — none is, on either measure. That B-factor or neighbour identity is
encoded — neither is, beyond 4 points above chance for i+1. That burial is
encoded independently of the backbone — the only non-trivial SASA r² is
glycine's, where backbone and exposure are confounded.

**A caveat specific to this task.** The probe comparison is between *types*,
so a type effect and a capacity effect are not fully separable: GLY and ALA
differ from LEU and MET in more than χ count. The φ skill-vs-MAE inversion is
the strongest available evidence that this is reallocation rather than a
difficulty artefact, and the monotone ordering across four measures supports
it, but a within-type manipulation of χ count is not possible and so this
remains an association.
