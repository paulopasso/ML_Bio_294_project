# Interpreting the latent space of La-Proteina

La-Proteina generates all-atom protein structures by flow matching in a
*partially latent* space: alpha-carbon positions stay explicit, while the
sequence and every other heavy atom are compressed into an **8-dimensional
per-residue latent `z`**. The paper shows a t-SNE of `z` clustering by amino-acid
identity and a single-residue perturbation experiment, then stops. This project
asks what else is in there, and — more importantly — *how it is arranged*.

- Paper: [arXiv:2507.09466](https://arxiv.org/abs/2507.09466) (Geffner et al., NVIDIA)
- Code: [NVIDIA-BioNeMo/la-proteina](https://github.com/NVIDIA-BioNeMo/la-proteina) (Apache 2.0; weights under NVIDIA Open Model License)

## The framing that matters

The autoencoder reconstructs all-atom structure at **~0.1 Å with perfect
sequence recovery** from `(Ca, z)` alone. We reproduced this independently:
**0.064 Å all-atom RMSD and 1.0000 sequence recovery** on a pLDDT-98 protein.

That has a consequence which reshapes the project: `z` **must** contain residue
identity and side-chain conformation. Demonstrating that a probe can read them
out is an information-theoretic certainty, not a finding. So the questions here
are about the *geometry* of the code:

| | Question | Why it is not trivial |
|---|---|---|
| **Q1** | How many of the 8 dimensions are used, at what precision? | The KL weight is 1e-4, so dimensions can collapse silently. |
| **Q2** | How much of the code is spent on identity vs everything else? | Measured mutual information is 20.7 bits/residue; identity alone needs log2(20) = 4.3. |
| **Q3** | How *accessible* is what `z` contains? | Decoding settles content (chi1 at 2.15°). A ladder of readouts — linear, quadratic, per-type, boosted, with and without the Ca trace — measures arrangement, against the identity-only floor and the decoder ceiling. |
| **Q4** | Is conformation written in a shared direction, or conditionally per residue type? | Decides whether Part B steering can use one direction or needs 20. |

Q4 is the crux. If a chi1 direction fitted on leucine transfers to isoleucine,
the code is disentangled and steering is easy; if the transfer matrix is
near-diagonal, the same geometric move means different things inside different
residue-type islands, and Part B must be per-type.

## A correction to the proposal

The proposal says SLAE's latent space was shown to reflect "backbone angles that
match the Ramachandran plots." That is **not** in the SLAE paper
(Chen, Lu, Zhao, Wayment-Steele & Huang, ICML 2026, PMLR v306 pp. 15919-15944;
bioRxiv 10.1101/2025.10.03.680398). "Ramachandran" does not appear in it, and
`torsion` appears once — stating the method works *without* torsion angles.

What SLAE actually did: UMAP of kNN centroids coloured by solvent accessibility
and secondary structure; native-vs-decoy PCA; a leave-one-protein-out logistic
probe (AUROC 0.659); latent displacement vs environment change (R^2 = 0.55); and
linear interpolation between experimental conformers. Notably, SLAE used
Frechet Protein Distance to audit generative models and **found La-Proteina
biased in its sampling of Ser/Thr/Val** — side-chain-rich small residues, which
is exactly where this project looks.

This is good news for novelty: probing phi/psi and chi1 rotamer states in a
latent structure code appears to be an actual gap rather than a replication. The
proposal sentence should be fixed before submission.

## Method notes that are easy to get wrong

- **Units and centring.** The encoder consumes coordinates in **nanometres**,
  centred on the Ca centroid. The Angstrom `coords` entry feeds only the
  rotation-invariant torsion features and is deliberately left uncentred, as in
  the training transforms. Feeding Angstrom throughout puts you 10x off.
- **Atom37 ordering** follows OpenFold's `restype_order`; `laprot.constants` is
  verified equal to the vendored `openfold.np.residue_constants` at import time.
- **Latents are not normalised** (`normalize_latent: false`, `ln_z = Identity`),
  so everything standardises `z` before PCA, t-SNE or probing.
- **Deterministic latents** use the posterior `mean`; the flow model trains on
  the sampled `z_latent`. Per-dimension `log_scale` is kept so the rate of each
  channel can be measured.
- **Angles need circular statistics.** The arithmetic mean of omega over a
  protein is ~94 degrees, which is meaningless; the circular mean is 177.9.
  Angles are regressed as sin/cos pairs and scored with wrapped error.
- **Side chains below pLDDT 70 are not trustworthy**, so chi-based analyses
  filter on per-residue pLDDT.
- **Rotamer bins** are Dunbrack's: `p` = [0,120), `t` = [120,240), `m` = [240,360)
  (equivalently g+ / t / g-). Proline is excluded — its chi1 is locked near
  +/-30 by the ring pucker, so the staggered partition is meaningless.
  Pi-periodic chi angles (ASP chi2, GLU chi3, PHE chi2, TYR chi2) are folded to
  180 degrees.
- **The honest baseline is the Ca trace.** `laprot.features.ca_trace_features`
  builds the classical Ca-only descriptors (i,i+2 / i,i+3 / i,i+4 distances,
  pseudo-bond angle, pseudo-dihedral, local density) in the spirit of P-SEA.
  `aa` one-hot with a linear model *is* the trivial baseline: for classification
  it reduces to per-residue-type propensity, for angles to the per-type
  circular mean.
- **25% of La-Proteina's published AFDB IDs are retired accessions** — the list
  is from AFDB v4 (2022) and AFDB is now v6, which 403s old versions. Download
  URLs are resolved through the prediction API.

## Part A results

3,407 AFDB proteins, 609,906 residues. Numbers below are out-of-fold, grouped by
protein. Regenerate with the three scripts under `scripts/`.

### 0. The biology checks out first

Before trusting anything about the latent, the labels have to be right. Every
one of these is a known fact the pipeline reproduces without being told:

| check | measured | expected |
|---|---|---|
| alpha-helix phi/psi (circular mean) | −65.3°, −38.3° (sd 12.6°, 12.7°) | ≈ −63, −42 |
| beta-sheet phi/psi (circular mean) | −111.5°, +133.9° | ≈ −120, +130 |
| Pro phi (ring-locked) | −62.9° ± 8.9° | tight, ≈ −63 |
| left-handed alpha region (phi > 0, −20° < psi < 110°) | Gly enriched **8.3×**, Asn 2.6× | Gly has no C-beta, so phi>0 is allowed |
| cis peptide bond at Pro (abs(omega) < 90°) | **3.72%** vs 0.029% elsewhere (**129×**) | ~5% vs ~0.03% |
| Val chi1 trans | **83.5%** | beta-branched; trans is the staggered optimum |
| Leu chi1 g+ (`p`) | **0.48%** | sterically forbidden |
| Ser/Thr chi1 g+ (`p`) | 49.9% / 48.3% | OG hydrogen-bonds the backbone |
| Pro chi1 trans | **0.00%** | ring pucker permits only ±30° |
| mean RSA, hydrophobic vs polar (AVLIFMWYC) | 0.248 vs 0.393 | hydrophobics bury |

The Ser/Thr/Val trio is worth noting: SLAE independently found La-Proteina
biased in exactly those three residues, and they are the ones with the most
unusual chi1 distributions.

### 1. The latent is frame-entangled — this explains everything else

`scripts/equivariance.py`. Re-encoding the same protein after a random global
rotation moves `z` by **85.8% of its own magnitude**; a random translation moves
it by **0.4%** (we centre on the Ca centroid, as training does).

**That number needs its ceiling, and for a long time this report quoted it
without one.** 85.8% reads as erasure. It is not. Swapping each residue's code
for another residue's — actual destruction — moves `z` by **138.9%** of its
magnitude (√2 = 141.4% is what independent zero-mean codes would give). So a
rotation travels **61.7% of the way to scrambled**, and the mean cosine
between `z` and its rotated re-encoding is still **+0.615**. A rotation costs
most of the code's alignment; it does not erase the code. Nothing below needs
the stronger reading — rotation-*dependence* is all the argument uses, and
0.615 ≠ 1 settles that — but the bare 85.8% invites the stronger reading, so
the ceiling belongs next to it.

The encoder consumes *absolute* atom37 coordinates, so there is no
architectural reason for `z` to be rotation-invariant, and it is not. `z` holds
geometry **in the global frame**. The consequence is the organising fact of this
whole analysis:

> A rotation-invariant property (chi1, secondary structure) cannot be a linear
> function of a frame-dependent code. A frame-independent property (residue
> identity) can be.

**But "equivariant" would be the wrong word, and we checked rather than
assumed** (`scripts/irreps.py`). Equivariance in the group-theoretic sense
means `z` transforms as a *representation*: rotating the structure by R should
send `z` to `rho(R) z` for some 8x8 matrix. Two tests say it does not.

*The best* ***affine*** *map explains only 66% of it.* Fitting the optimal 8x8
`rho(R)` for each of 48 random rotations gives **R² = 0.655** (range
0.527–0.966). The design matrix is `[z, 1]`, so what is fitted is the best
*affine* map, not the best linear one. That is deliberate and it makes the
negative result stronger — an affine map is strictly more expressive, so
failing at 0.655 rules out a linear representation a fortiori — but the figure
should not be quoted as "the best linear map's R²", which is what it said here
before.

*And there is no vector block — given one premise, which is now stated rather
than assumed.* The pullback metric is a **metric**, so it transforms by the
inverse transpose, `M -> rho(R)^-T M rho(R)^-1`. That equals the conjugation
`rho M rho^T` **only when `rho` is orthogonal**, and nothing here forces it to
be: a representation similar to an orthogonal one through a non-orthogonal
change of basis is still a representation, and it would break the eigenvalue
degeneracy while remaining perfectly equivariant. *If* `rho` is orthogonal,
the orientation-averaged metric commutes with it, and by Schur's lemma that
average is scalar on each irrep block — an `l=1` (vector) block would show up
as **three equal eigenvalues**. Averaging over 48 orientations, the spectrum
is

`5.631, 3.050, 2.048, 0.454, 0.165, 0.0049, 0.0020, 0.0017`

with consecutive gaps of 46%, 33%, 78%, 64%, 97%, 60%, 14%. The best
within-triplet spread is **42%** for 5 scalars + 1 vector and **51%** for 2
scalars + 2 vectors, against the ~0% a real vector block requires. (The only
near-tie, k=6 vs k=7, is between two directions 3,300× smaller than the
leading one — that is the noise floor, not an irrep.) An earlier
character-trace test of ours suggested "5 scalars + 1 vector"; it was
over-reading a noisy statistic on a map that explains only 66% of the
variance, and this supersedes it.

The orthogonality premise costs the conclusion nothing, because the first test
does not need it: an R² of 0.655 rules out **any** affine `rho`, orthogonal or
otherwise, and that alone answers the question this section asks. The spectrum
is corroboration, conditional on the premise.

**So the accurate statement is: `z` is rotation-*entangled*, not equivariant.**
It is a non-equivariant transformer trained with rotation augmentation, so it
learned to be approximately rotation-*robust in outcome* without its internal
code transforming linearly. Nothing downstream depends on the stronger claim —
every consequence in this report (invariants are not linear in `z`; quadratic
terms help geometry; canonicalising the frame makes the code linearly
readable) follows from rotation-dependence alone.

**Whose problem is this?** Not La-Proteina's alone, and not every latent
protein model's. Reading the featurisers, the entanglement enters through two
channels in `configs/nn_ae/nn_130m.yaml`: `x1_a37coors_nm` (absolute atom37)
and `x1_a37coors_nm_rel`, which subtracts the residue's own CA but never
rotates, so it is translation-invariant and rotation-*sensitive*. Both leak.
Every other encoder feature, and the entire pair track (CA distances,
trRosetta 6-D orientations), is already invariant -- which is why content
survives at all. The same design recurs across the Proteina lineage: La-Proteina's
own flow model LD1 takes `xt_bb_ca`, global CA coordinates (`configs/nn/`
`local_latents_score_nn_160M.yaml`; "local latents" means per-residue, not
local-frame), and Proteina states the policy in print -- a "streamlined
non-equivariant transformer" with centring plus rotation augmentation, chosen
for scalability. Kanzi and ProteinAE inherit it. By contrast SLAE, ESM3's
structure tokeniser, Chroma, ProteinMPNN, ESM-IF1 and the frame-based
generators (Genie2, FrameDiff, FrameFlow, FoldFlow, RFdiffusion) are invariant
or equivariant by construction and cannot show this.

**And augmentation is why the entanglement survives rather than why it is
surprising.** AE1 *was* trained under uniform SO(3) augmentation
(`configs/training_ae.yaml` -> `pdb_train_ucond.yaml` ->
`GlobalRotationTransform`). It could not have removed pose from the code,
because the reconstruction target rotates with the input: the loss is
alignment-free L2 against global-frame coordinates
(`rmsd_no_align_a37_ang`), and the decoder emits CA-relative offsets in the
global frame with no frame construction anywhere. Augmentation makes the pose
channel *uniformly distributed*, not *absent*. So 85.8% drift is not a training
deficiency to be fixed with more augmentation; it is the cost of reusing a
deliberately non-equivariant generative trunk as an autoencoder **code**, where
the desideratum is the opposite. Equivariance is correct for a generative
vector field -- Proteina's appendix explicitly *wants* orientation-sensitivity
-- and invariance is correct for a code. That sign flip was never re-examined.

One thing does survive orientation averaging, and it matters for §4: the
averaged spectrum is still anisotropic by **3,300×**, with the top three
directions carrying **94.5%** of the total. The "three directions do the
geometric work" result is therefore a property of the decoder, not an artefact
of the orientations the structures happened to be in.

*(Do not read 3,300× as a physical anisotropy. Its denominator is the smallest
eigenvalue, which sits at the finite-difference noise floor of the Jacobian —
`scripts/jacobian.py` prints exactly this warning and the report had not been
carrying it. Over the five directions that account for more than 0.1% of the
response, the ratio is **34×**. The "top three carry 94.5%" statement is
unaffected, because it is a share rather than a ratio, and 34× is still an
anisotropy worth the name — but the four-digit figure measures our step size
as much as the decoder.)*

### 1b. What the entanglement costs: a large share of the code, and nothing else

§1 is a mechanism, not a price. `scripts/pose_cost.py` attaches two prices to
it by round-tripping 24 proteins in **24 random global orientations** each
(108,456 residue-orientation pairs). The structures are identical; only the
coordinate frame differs. Everything `roundtrip` reports is a dihedral, a
within-residue RMSD or an identity — all rotation-invariant — so any spread
across orientations is a cost of the entanglement and nothing else.

**It costs nothing at the output.** The decoder does not care how the protein
was deposited:

| | deposited frame | 24 random orientations |
|---|---|---|
| chi1 MAE | 2.21° | **2.21°** (sd across orientations **0.018°**) |
| sequence recovery | 1.0000 | **1.0000** |
| per-residue RMSD | 0.068 Å | 0.068 Å |

Per residue, the pose-induced circular SD of decoded chi1 has a median of
**0.77°** — **0.35×** the model's own 2.21° error floor. Identity is stable in
all 24 orientations for **100.0%** of residues. So §1's "rotation-robust in
outcome" is the right description, and it is now measured rather than asserted.

*(0.44% of residues do change Dunbrack bin across orientations. Those sit a
median **10.9°** from a bin edge versus **53.4°** for the stable ones, and
carry 7.02° of pose jitter against 0.77° typical — so they are a tail of
boundary-adjacent, intrinsically jittery residues, not a pose failure mode.
It is not a pure binning artefact either: both effects are present.)*

**It costs a large share of the code's capacity -- but how large depends on an
attribution choice, so we report the range.** The latent is a Gaussian channel
with a known noise level, so the bits can be split. Decompose the variance of
`z` over (residue, orientation) pairs into a between-residue part (content) and
a within-residue part (pose).

The two parts overlap, and the overlap is not small. Measured alone, pose
accounts for 7.28 bits and content for 10.04, which sum to 17.32 against a
total of 12.41 -- so **4.91 bits, 39.6% of the channel, are explained equally
well by either**. Any split must decide where that overlap goes, and the chain
rule admits two orderings:

| attribution of the 4.91-bit overlap | pose | content | pose share |
|---|---|---|---|
| all to pose (pose treated as channel noise) | **7.28** | 5.13 | **58.7%** |
| all to content | 2.37 | **10.04** | **19.1%** |
| split evenly (Shapley) | 4.83 | 7.58 | **38.9%** |

All three rows come from the same covariances; none is an arithmetic error.
`scripts/pose_cost.py` computes all three (an earlier version computed only
the first and the other two were not traceable to anything). The first is the
right answer to one specific question -- *how many bits can a reader who does
not know the orientation recover?* **5.13.** It is the wrong answer to *how
much capacity would canonicalising the frame give back*, which is the second
row: **2.37 bits, 19.1%**.

**So the claim this section can support is about accessibility, not waste.** A
pose-blind reader of `z` has 5.13 bits to work with, and §3's probe ladder
should be read against that ceiling rather than against the full 12.41. We no
longer claim that "58.7% of the code is pose" in the sense of capacity
squandered: that figure hands the entire overlap to pose, and the
canonicalisation-saving reading of the same data is 19.1%. Only 37.7% of the
*variance* is pose; variance and bits disagree because pose variance sits in
directions where the posterior is wide.

**What the 5.13 bits are spent on.** Residue-identity entropy over our 609,906
residues is **4.179 bits**, identity is orientation-stable in 100% of residues,
and the decoder recovers sequence at 1.0000 -- so at least 4.18 of the 5.13
pose-blind bits are consumed by identity, leaving **=&lt;0.95 bits for every
side-chain and backbone geometric degree of freedom combined**. That is a
derivation of §3a's deflationary result rather than a restatement of it: read
without the frame, there is barely more than identity in `z`. (Correcting the
noise floor below tightened this from =&lt;1.4 bits, so the deflationary
reading got stronger, not weaker.)

The 58.7% figure (the first row) is converged along both sampling axes, which
matters because both bias it.
Too few proteins under-samples the content covariance and inflates the pose
share; too few orientations makes the within-residue covariance noisy, and a
noisy covariance has a downward-biased determinant, which deflates it. Both
are flat well before the sizes used:

| proteins | 2 | 4 | 8 | 16 | 24 |
|---|---|---|---|---|---|
| pose share of bits | 61.0% | 60.6% | 59.1% | 59.0% | **58.7%** |

| orientations | 10 | 12 | 16 | 20 | 24 |
|---|---|---|---|---|---|
| pose share of bits | 58.9% | 58.8% | 58.8% | 58.8% | **58.7%** |

Two caveats on the bits figure, and one correction that has now been applied.
The correction first, because the numbers above are the corrected ones: the
posterior-noise floor `Sp` used to be built from per-dimension **mean sigmas**
-- an average of standard deviations where *variance* is what adds, so by
Jensen it understated the floor and overstated every bit figure, by 1.1x to
3.3x depending on the channel. `Sp` is now `diag(E[sigma^2])`, computed from
the per-residue scales in `data/residues.parquet` (`ls0..ls7` are the
encoder's `log_scale`) by `scripts/audit.py` and consumed by
`scripts/pose_cost.py`. That moved the total from **15.27 to 12.41 bits**, the
pose share from 63.7% to **58.7%** (pose-first) and from 17.3% to **19.1%**
(content-first), and the pose-blind budget from 5.55 to **5.13**. No
conclusion flipped; the earlier absolutes were inflated by about 23%.

The two caveats that remain. It is a Gaussian-channel estimate, so 12.41 total
is not the same estimator as the 20.76-bit KL rate quoted in §3d -- and §3d
explains why that rate is not a capacity either. And the fraction depends on
the attribution above; the quantity we rely on is the 5.13-bit pose-blind
budget, which is invariant to the attribution because it is one of the two
directly measured terms. The per-dimension
breakdown (pose share 8.8% on `z7` and 20.3% on `z3`, the two high-precision
channels, against 83.4% on `z1` and 64.9% on `z2`, the two low-SNR ones) says
precision tracks content rather than pose (Spearman −0.74 against per-channel
SNR, *p* = 0.04, n = 8). We still do not lean on it, for a reason the *p*-value
does not address: it is a raw-axis claim of exactly the kind §4 shows does not
survive a rotation of the latent.

**This sharpens the burial null in §4b.** The argument there was that a
0.5%-amplitude spatial-context channel cannot survive in a code already running
at ~20.7 bits/residue. It is worse than that: burial is an orientation-*invariant*
property, so it can only live in the pose-blind part of the channel -- 5.13 bits,
41.3% -- and the spatial signal is competing for that minority rather than for the
whole code. This argument uses the attribution-independent term, so it does not
depend on the 58.7%/19.1% question above.

**And it is the clearest argument for canonicalising.** §3c canonicalises the
frame to make the code linearly readable, which looked like a probing trick.
It is better than that: the global frame is consuming nearly three-fifths of
an 8-d code, and removing it is recovering capacity, not just rotating a
readout.
What it is *not* is evidence that the frame could simply be deleted -- see
§1c, which was written to test that and refutes it.

### 1c. The pose is not a frame bolted onto the content

§1b invites an obvious reading: if ~59% of the bits describe the global frame,
and the decoder already receives the Ca trace (which pins the frame, and which
`d(Ca)/dz = 0` confirms is passed through untouched), then the code is
re-encoding something it already has and those bits are simply wasted. Two
measurements say that reading is wrong, and the real picture is more specific.

**The pose is not a function of the residue's own frame.**
`scripts/redundancy.py` writes `z[i,m] = zbar[i] + delta[i,m]` over 24
orientations of 24 proteins (107,304 residue-orientation rows), splitting
content from pose deviation, then predicts `delta` from a bilinear model in
(frame, content) -- pose should be a frame acting on content, so the design is
vec(F) outer [1, zbar]. Out-of-fold, grouped by protein:

| frame supplied | degree 1 | degree 2 | degree 3 |
|---|---|---|---|
| true backbone frame (N, CA, C) | 18.9% | 18.8% | 18.4% |
| Ca-trace frame (CA i-1, i, i+1) | 13.8% | 13.6% | 13.4% |
| content only, no frame *(control)* | — | **0.000** | — |

Flat across degree, so **~19% is a ceiling, not under-fitting**. (Establishing
that required tuning the ridge penalty inside each fold: at a fixed penalty the
out-of-fold R2 *fell* with degree, which looks like a ceiling and is really
just 1,971 features overfitting.) The control at exactly
0.000 confirms the decomposition is sound. So the pose component of `z` is
**not** recoverable from the residue's local frame -- it is not "content times
a rotation".

**But the response to rotation is nevertheless almost perfectly simple.**
`scripts/harmonics.py` rotates a structure about a fixed axis through a full
turn and takes the Fourier spectrum of `z(theta)`, which assumes no functional
form at all. Of the rotation-*varying* power:

| angular frequency | f=1 | f=2 | f=3 | f>=4 |
|---|---|---|---|---|
| share of varying power | **96.40%** | 3.36% | 0.22% | 0.02% |

A single first harmonic. (74.2% of the *total* power is f=0, the invariant
part.) Taken alone this looks like a scalar-plus-vector code and appears to
contradict §1's finding that there is no vector block.

**It does not, and the resolution is the point.** f=1 dominance says each
channel traces an ellipse as the structure turns. A genuine l=1 triplet
requires more: for a fixed axis, every residue must oscillate in the *same*
2-d subspace of the latent -- the vector block's span -- differing only in
amplitude and phase. Averaging the per-residue oscillation-plane projectors
tests exactly that, since a shared plane gives two eigenvalues of 1 and six of
0. Over 144 residue-axis pairs the top-2 share is **0.520**, against a
finite-sample null of **0.298 ± 0.007** for independent planes (2,000
simulations) and **1.000** for a shared one. That is 32 sd above the null --
the planes are definitely not independent -- but only **31.7% of the way** to
a common subspace.

So the code is **first-harmonic in form, partially aligned in direction, and
residue-specific in amplitude and phase.** Every earlier number falls out of
that one sentence:

- a single shared linear `rho(R)` reaches R2 = **0.655** (§1) -- partial
  alignment, partially fit;
- the orientation-averaged metric has **no degenerate triplet** (§1) -- no
  common subspace to be degenerate over;
- a frame-times-content model caps at **19%** (above) -- the amplitude and
  phase are not a function of the content vector.

**And this is why §3c works at all.** The entanglement is per-residue, so no
global change of basis can undo it -- which is consistent with the raw axes
being nearly as good as any other basis (mean |cos| 0.980 with the decoder's
eigenvectors, §4). Canonicalisation is not a change of basis: it re-encodes
the structure in *each residue's own* frame, one forward pass per residue,
which is the only kind of operation that can remove a per-residue
entanglement. The 0.477 -> 0.739 jump in §3c is that argument's receipt.

### 2. What `z` contains: everything, to ~2 degrees

`scripts/reconstruction.py`, 250 proteins. Decoding `(Ca, z)` back to structure:

| | value |
|---|---|
| sequence recovery | **1.0000** (every residue type) |
| per-residue all-atom RMSD | 0.067 Å |
| chi1 MAE | **2.15°** (≥99.6% within 20°, every type) |
| phi / psi MAE | 2.41° / 2.19° |

ARG (2.70°) and LYS (2.55°) are reconstructed as well as everyone else, so
nothing below is an information-content limit. Even pLDDT < 50 side chains come
back at 3.19° — the autoencoder faithfully stores whatever AlphaFold produced,
which rules out noisy labels as an explanation.

### 3. The accessibility ladder

Information content is settled (chi1 at 2.15°). The ladder measures
*arrangement* — how hard a readout must work to reach it. Out-of-fold, grouped
by protein; boosted rungs subsample to 40k residues.

| readout | chi1 MAE | rotamer acc. | SS Q3 | psi MAE | identity acc. |
|---|---|---|---|---|---|
| label statistics only (no features) | 59.1° | **0.567** | 0.416 | — | 0.05 |
| residue identity only | **43.3°** | 0.563 | 0.472 | 72.0° | — |
| local Ca trace | 58.8° | 0.420 | 0.838 | 17.8° | 0.126 |
| **local Ca trace, NONLINEAR** | **49.2°** | **0.638** | **0.916** | **6.75°** | 0.203 |
| **sequence + Ca, nonlinear** | **34.9°** | **0.766** | **0.918** | **6.39°** | — |
| **z, linear** | **58.4°** | **0.476** | **0.410** | **74.1°** | **0.9998** |
| z + quadratic invariants, linear | 51.7° | 0.563 | 0.484 | 69.9° | 0.9999 |
| z per residue type, linear | 47.4° | 0.584 | 0.496 | 65.5° | — |
| z, nonlinear | 42.8° | 0.703 | 0.575 | 59.8° | — |
| z + neighbour latents, nonlinear | 44.4° | 0.691 | 0.674 | 49.8° | — |
| **z + local Ca, nonlinear** | **33.2°** | **0.798** | **0.915** | **6.59°** | — |
| **decoder (full model)** | **2.15°** | ~1.00 | — | **2.19°** | **1.0000** |

The two bold baseline rows were added after the fact and they change the
reading of this table, so they belong in it rather than in a footnote. The
first version compared `z` only against a *linear* Ca probe; a *boosted* one
is the fair comparison for the boosted `z` rungs, and it reaches Q3 0.916 and
psi 6.75° on the backbone alone — matching or beating every `z` row. Adding
sequence takes chi1 to 34.9° and rotamer to 0.766 without `z` at all. Both
rows are from `scripts/burial_control.py` on a 40,000-row subsample, the same
budget the other boosted rungs use. See §3a for what survives.

Four claims, each with its own evidence column:

- **A linear readout of `z` is not merely weak — it is below trivial.** Q3
  0.410 sits *under* the majority-class baseline (always predict helix: 0.416)
  and barely above frequency-matched chance (0.356). chi1 58.4° loses to a
  lookup table that knows only the residue type and predicts that type's modal
  rotamer (**43.3°**), and it also loses outright to the best *constant*
  predictor, **54.0°** at −68°. (The 59.1° in the top row is the global
  *circular mean*, which minimises squared chordal error rather than MAE and is
  therefore the looser bar; `scripts/audit.py` now grid-searches the
  MAE-optimal constant beside it. On the free-chi1 population every probe here
  is actually scored on, the two read 59.9° and **53.2°**.) So the linear
  readout of `z` does not "nearly lose" to the trivial predictor on chi1 — it
  loses.
  Rotamer accuracy 0.476 is likewise below majority class (**0.567**).
  So on all three geometric targets the honest reading is not "weakly linear"
  but **not linearly accessible at all**: the only thing the linear probe reads out is residue identity
  (0.9998), and the geometric numbers are what identity alone implies, or
  worse. Yet all of it decodes at ~2°. The gap is arrangement, not content.
  *(Note on the identity baseline: ridge on a one-hot gives 50.4° for chi1
  because it averages a multimodal angle; the modal-rotamer lookup at 43.3° is
  the stronger and fairer identity baseline, so we quote that.)*
- **Quadratic invariants help geometry and nothing else.** rotamer
  0.476 → 0.563, chi1 58.4° → 51.7° — while identity does not move
  (0.9998 → 0.9999) because it was already frame-independent. This is the
  predicted fingerprint of a frame-dependent code, and it is the cleanest single
  piece of evidence for the interpretation.
- **`z` only becomes legible next to the backbone frame.** Adding 12 local Ca
  features to a nonlinear readout moves psi from 59.8° to **6.59°**, phi to
  6.73°, and Q3 to **0.915**. This is a statement about `z` becoming readable,
  and *not* a claim that the pair beats either source alone — the first
  version said "far past what either source gives alone (Ca alone: 17.8°,
  0.838)", comparing against a LINEAR Ca probe. A boosted Ca probe alone
  reaches 6.75° and 0.916, so the combination adds nothing over the backbone
  for these two targets (§3a). What the move does show is the predicted
  frame-dependence: an invariant target is unreachable from `z` by itself and
  becomes reachable once a frame is supplied alongside it.
- **Locality is side-chain-specific.** Neighbour latents do *not* help chi1
  (42.8° → 44.4°, slightly worse) — independent corroboration of the locality
  the paper argues from its perturbation experiment. They *do* help backbone
  properties (Q3 0.575 → 0.674, psi 59.8° → 49.8°), which is unsurprising since
  secondary structure is inherently a multi-residue property.

Residue identity is the mirror image throughout: **0.9998** 20-way accuracy
from a linear readout of 8 numbers, against 0.126 from the Ca trace.

### 3a. Bottom line: which properties can we actually extract?

The ladder above is about *difficulty*. This is the question underneath it:
does `z` let us recover each property, and does it add anything over what is
already available without it?

**This section was wrong in its first version, in a way worth stating plainly,
because the error is the most common one in probing work.** Every "what `z`
adds" figure subtracted a *linear* Ca-trace baseline from a *gradient-boosted*
`z` + Ca model. Part of each gap was therefore the model class, not the
latent. A boosted Ca-only baseline was never run. The table also mixed two
different baselines without saying so: a sequence baseline for chi1 (the
modal-rotamer lookup, 43.3°) and a backbone baseline for psi, SS and burial.
`scripts/burial_control.py` fixes both -- every rung below is fit on one
identical 40,000-row subsample with the same grouped folds, so the only thing
varying is the feature set.

Two baselines are reported, because they answer different questions. *Backbone*
is what the decoder itself already holds, since residue identity reaches it
only through `z`. *Backbone + sequence* is what a practitioner always has, and
it is the harder bar.

| property | backbone only | backbone + sequence | best with `z` | `z` adds over bb+seq |
|---|---|---|---|---|
| **residue identity** | 0.2069 | — | **0.9994** | **+0.792** (over backbone) |
| **chi1 rotamer** | 0.6439 | 0.7704 | **0.7985** | **+0.028** |
| **chi1 MAE** | 49.2° | 34.7° | **32.8°** | **−1.8°, 5.3%** |
| psi MAE | 6.08° | **5.77°** | 5.93° | +0.16° (worse) |
| phi MAE | 6.74° | **6.07°** | 6.36° | +0.29° (worse) |
| secondary structure | **0.9185** | **0.9198** | 0.9165 | −0.003 (worse) |
| burial | 0.8493 | **0.8635** | 0.8608 | −0.003 (worse) |

Population: AFDB residues whose **own** pLDDT is >= 80, not merely residues of
structures whose *mean* pLDDT is >= 80. An earlier version of this table was
labelled "pLDDT >= 80" while `scripts/burial_control.py` applied the per-residue
floor only to the side-chain targets; the filter now applies to every target and
the numbers above are the re-measured ones. Relabelling cost less than expected
-- the headline rotamer margin moved +0.032 to +0.028 and no verdict changed.

**To a probe, `z` is almost exactly "residue identity, plus a 5% refinement of
chi1."** That is the honest summary and it is narrower than the original
claim. Three of the six properties the first version credited to `z` are
recovered *better* without it:

- **Secondary structure: `z` adds nothing.** A boosted Ca-only probe reaches
  Q3 **0.9185**, slightly *beating* `z` + Ca at 0.9165. The original +0.076
  was entirely the model class.
- **Backbone torsions: `z` adds nothing.** psi's "63% error cut" is **2.5%**
  against a fair backbone baseline (6.08° → 5.93°) and *negative* against
  backbone + sequence. The 17.8° it was compared against was a linear probe.
- **Burial: `z` adds nothing**, confirming the original conclusion while
  halving the number (+0.019 → +0.012 over backbone, −0.003 over bb+sequence).

And the two that survive, survive strongly:

- **Identity is the whole story.** 0.999 from 8 numbers, against 0.207 from the
  backbone. Nothing else in the model knows it.
- **Side-chain state is the only geometric gain, and it is mostly identity in
  disguise.** `z` + Ca reaches rotamer 0.7985 against 0.6439 from the backbone
  alone -- but *0.7704* of that is reached by sequence + backbone, which is a
  learned backbone-dependent rotamer library (the Dunbrack construction). `z`
  adds **+0.028** on top. So almost all of `z`'s apparent predictive power for
  side-chain geometry flows through the identity it encodes, not through
  independent conformational information.

This is not a contradiction of §2, where the decoder recovers chi1 to **2.15°**.
It sharpens the accessibility gap: `z` *determines* chi1 almost exactly, while
a boosted probe extracts it only to 32.8° -- about what sequence and backbone
give for free. The information is present and nearly inaccessible, which is
the finding of this report.

**The obvious deflation of this row does not work.** Our backbone block is a
12-dimensional Ca-trace window -- a *proxy* for phi/psi rather than phi/psi
themselves -- so `z`'s +0.032 might be nothing but a sharper backbone estimate
sneaking in through the latent. We ran the control (`angles`, exact phi/psi as
sin/cos; same matched rows, GroupKFold by protein, identical boosted head):

| rotamer accuracy | AFDB (n=40,000) | X-ray (n=39,968) | over type-propensity (AFDB) |
|---|---|---|---|
| backbone: Ca proxy (12 feat) | 0.6439 | 0.6324 | +0.083 |
| backbone: exact phi/psi (4 feat) | 0.6259 | 0.6029 | +0.066 |
| sequence + Ca proxy | 0.7704 | 0.7401 | +0.139 |
| sequence + exact phi/psi | 0.7680 | 0.7432 | +0.135 |
| **`z` + Ca proxy** | **0.7985** | **0.7703** | **+0.169** |
| `z` + exact phi/psi (12 feat) | **0.8140** | **0.7952** | **+0.186** |

Exact dihedrals move sequence+backbone by **−0.0024 (AFDB) and +0.0031
(X-ray)** -- noise. The Ca window is not a lossy stand-in for phi/psi; it is slightly
*better* than them, because a 12-dimensional neighbourhood carries local
curvature the two dihedrals do not. So `z` keeps its margin against the
stronger baseline too: **+0.0305** (AFDB) and **+0.0270** (X-ray) over
sequence + exact phi/psi. The +0.028 is small, but it is not a backbone
artefact. The last column settles it against the propensity null as well:
`z` + exact phi/psi beats a within-residue-type shuffle by +0.186, the largest
over-propensity of any rung here, so the margin is not the identity channel
either. Incidentally the best readout in this report is `z` + exact phi/psi at
**0.8140** on twelve features.

*(Provenance: this table used to exist only as an ad-hoc invocation quoted here.
`scripts/burial_control.py` now produces it as `results/angle_control.csv`, on
the same matched 40,000-row population as the table above -- `z` + Ca proxy
reads 0.7985 in both, which is the check that the row sets really do coincide.)*

**The selectivity control is now run, and the boosted rungs survive it.** The
rungs that carry this section are gradient-boosted, which is the probe class
Hewitt & Liang (EMNLP 2019) show can be non-selective -- their MLP probe scores
97.3 on POS against 92.8 on random labels. An earlier version of this section
admitted the control was missing. `scripts/burial_control.py` now refits every
rung twice more per fold, on shuffled labels, and reports both nulls.

**The two nulls answer different questions, and one of them is not a
selectivity at all.** A *global* label shuffle is the standard control: it
destroys all structure, so `accuracy - null` is selectivity in Hewitt & Liang's
sense. A *within-residue-type* shuffle keeps each type's label marginal and
destroys everything else, which is the control one actually wants here -- but it
has a floor nobody can shuffle away. A permutation that preserves a stratum's
marginal leaves `sum_k p_k^2` of that stratum's labels sitting on the same rows,
so for a skewed label inside a skewed stratum (ILE is ~90% buried) most labels
survive the shuffle: the within-type floor for `buried` is **0.568**, against
0.502 globally. A model fit on those labels can still learn the type-propensity
channel the shuffle deliberately preserved. So the stratified null is a
*propensity baseline with a construction floor*, not a control task, and
`accuracy - null` against it is not a selectivity. Both are reported, each with
its floor. (Neither is literally Hewitt & Liang's control task, which assigns
fixed random labels per word *type*; ours are label shuffles.)

| rung → target | global selectivity | over type-propensity |
|---|---|---|
| `z`, linear → burial / SS / rotamer | +0.110 / +0.059 / +0.174 | **+0.002 / −0.005 / +0.004** |
| `z`, boosted → burial / SS / rotamer | +0.126 / +0.132 / +0.146 | +0.001 / +0.092 / +0.078 |
| `z` + Ca, boosted → burial / SS / rotamer | +0.333 / +0.474 / +0.239 | **+0.199 / +0.428 / +0.169** |
| sequence only, boosted → burial / SS / rotamer | +0.133 / +0.053 / +0.073 | **+0.000 / +0.000 / +0.000** |

Three things to read off it. First, **the boosted rungs are selective**: `z` + Ca
beats a global shuffle by +0.24 to +0.47 and still beats the propensity floor by
+0.17 to +0.43, so Hewitt & Liang's concern does not bite here. Second, **a
linear readout of `z` carries nothing whatever beyond residue-type propensity**
-- +0.002, −0.005, +0.004 on the three targets, and −0.001, −0.003, +0.002 on the
X-ray arm. It has real *global* selectivity, because identity predicts each
label's marginal, and none at all once the type is held fixed. That is §3's
"not linearly accessible" claim measured directly against a null rather than
inferred from accuracies falling below trivial baselines, and it is the
strongest form of the claim in this report. Third, the trustworthy-linear-rung
reading above still holds: linear `z` scores rotamer **0.474** against a 0.560
majority baseline.

**Two independent checks say the implementation is right.** The `sequence only`
rung scores over-propensity **+0.0000** on burial, secondary structure *and*
rotamer -- which is what a probe given nothing but residue type must do against
a shuffle that preserves residue type, and it lands there three times on each
population. And the global nulls sit on their own construction floors (0.5034
measured against a 0.5016 floor for burial). Neither check was fitted; both
simply came out right.

> **PENDING REVISION — the whole of §3 understates what a probe can do.** Every
> Ca-trace feature used above is one of the twelve *rotation-invariant*
> summaries in `laprot/probes.py:33` (`CA_COLS`: distances, one angle, two
> pseudo-dihedrals, three neighbour counts), while `z` is lab-frame. Pairing the
> two instead — a per-residue-type linear ridge on `z` ⊗ a Gram-Schmidt frame
> built from Ca(i−1, i, i+1) — reaches **chi1 MAE 11.37°**, against the 32.8°
> that the boosted probes above plateau at, and lifts linear rotamer accuracy to
> 0.768 while leaving secondary structure (+0.002) and burial (−0.004)
> untouched. A non-parametric nearest-neighbour bound gives ≤4.4° on the
> frame-paired features against ≤20° on the invariant ones. So the "accessibility
> gap" this report is built around is **principally a featurisation error of
> ours**, not a property of the code and not a function-class limit — and §3,
> §3a and §3b need rerunning with lab-frame offsets added to `CA_COLS` before
> their geometric verdicts can stand. The identity, burial and secondary-structure
> verdicts are unaffected and were re-tested under the new features. The
> diagnosis in the next three points is right; the third one is the part that was
> under-exploited.

**Three method choices are what make the information reachable**, and all three
follow from the frame-dependence diagnosis rather than from trial and error:

1. **Canonicalise the residue's backbone frame** — the biggest win available to
   a *simple* readout: linear chi1 goes 58.8° → 37.2°, rotamer 0.477 → 0.739,
   beating gradient boosting on the raw latent (§3c).
2. **Supply the local Ca geometry** — gives the invariants a frame to be
   measured against; psi 59.8° → 6.59°, Q3 0.575 → 0.915. (Read as a statement
   about `z` becoming legible, not about beating a backbone baseline: the Ca
   trace reaches those numbers on its own.)
3. **Use quadratic terms, not just linear** — the rotation-invariant functions
   of coordinates are built from dot products, so the 36 pairwise products are
   the natural next rung: rotamer 0.476 → 0.563 with identity untouched. (This
   argument survives §1's negative result — it needs `z` to carry geometry in
   the global frame, not to be a clean representation.)

And the ceiling is the decoder: chi1 at **2.15°**, sequence recovery 1.000. No
probe result here should be read as "the information is missing." Every number
in this report measures *accessibility*, not content.

### 3b. Does the space *cluster* by biophysical property? Mostly no.

This is the proposal's original Part A question, asked directly: for each
residue, what fraction of its 50 nearest latent neighbours share its property,
against the rate expected by chance (`lift = purity / chance`)?

| property | scope | purity | chance | **lift** |
|---|---|---|---|---|
| **residue identity** | global | 0.939 | 0.059 | **15.9×** |
| chi1 rotamer | global | 0.597 | 0.429 | 1.39× |
| DSSP 8-state | global | 0.323 | 0.237 | 1.36× |
| DSSP 3-state | global | 0.448 | 0.356 | 1.26× |
| burial | global | 0.574 | 0.514 | 1.12× |
| chi1 rotamer | within residue type | 0.606 | 0.516 | 1.17× |
| DSSP 3-state | within residue type | 0.454 | 0.389 | 1.17× |
| **burial** | within residue type | 0.578 | 0.570 | **1.01×** |

**The hypothesis in the proposal is half right, and the half that fails is the
interesting one.** The latent space is organised by amino-acid identity and
almost nothing else: identity gets a 15.9× lift, every biophysical property
sits between 1.1× and 1.4×, and burial within a residue type is **1.01× —
indistinguishable from random**. `figures/latent_tsne_by_property.png` shows
this directly: the 20 islands are crisp, and inside each one the secondary
structure, rotamer and RSA colours are speckled rather than segregated.

*(A caveat this report has to apply to itself. Every structure here sits in its
own arbitrary deposited orientation, and §1 shows a rotation moves `z` by 85.8%
of its norm, coherently across all residues of a protein -- one shared affine
map, which is why averaging over residues does not cancel it. So orientation
contributes to the geometry of any embedding of raw `z`, these t-SNE and PCA
figures included. They are safe for the claim made here, because identity is
orientation-stable in 100% of residues and a 15.9× lift cannot be manufactured
by pose; they are not safe for reading distances or cluster shapes, and the
1.01-1.4× property lifts should be taken from the purity table rather than from
the pictures. The same objection applies to the t-SNE in the La-Proteina paper
itself, and the cheap fix for anyone who wants an orientation-free embedding is
to canonicalise frames first (§3c).)*

So "residues with similar biophysical properties occupy similar latent regions"
is **not** what the geometry does — while, at the same time, decoding recovers
every one of those properties to ~2°. Present, but not laid out.

**And the accessibility gap is not a context artefact.** The obvious objection
to §2 vs §3 is that the decoder sees every residue's latent and the whole Ca
trace while our probes see one residue and a 12-number window -- so the gap
might be missing *context* rather than illegibility. We gave a probe genuinely
non-local context: the latents of the **6 nearest residues in space** with
sequence separation > 2, which no rung in §3 had (`scripts/code_rank.py`, 700
proteins, 96,425 residues):

| features | dims | rotamer | chi1 MAE |
|---|---|---|---|
| `z` + local Ca (the §3a rung) | 20 | **0.7989** | **33.00°** |
| + sequence neighbour `z` (i±1, ±2) | 52 | 0.7880 | 34.31° |
| + **spatial** neighbour `z` | 74 | 0.7799 | 34.82° |
| + spatial and sequence | 106 | 0.7811 | 34.98° |
| spatial neighbour `z` alone | 54 | 0.5589 | 59.24° |
| *trivial, on these same rows* | 0 | *0.5571* | *62.16° (circular mean) / **54.63°** (best constant)* |

Non-local context adds **nothing**. A residue's spatial neighbours' latents
predict its rotamer at 0.5589 against a 0.5571 majority on the identical rows
-- chance -- and its chi1 at 59.2°, which is **worse than the best constant
angle** on those rows (54.63°). The baselines are computed on this subsample
rather than borrowed: the 61.9° this paragraph used to quote came from §3c's
375-protein set, a different population (and the circular mean, which is the
looser bar for MAE -- see §3). Adding the neighbour features to the working
rung mildly *hurts*, which is what 54 uninformative features do to a
fixed-size head. So the gap survives the objection, and §3a's "neighbour
latents hurt" generalises from sequence to space: the code really is
per-residue, which is the partially-latent design working as intended.

*(One limitation of this arm, in the direction that favours the hypothesis it
fails to support: the rows are pre-filtered to pLDDT ≥ 80, so a residue's
"spatial neighbours" are its nearest **confident** neighbours rather than its
nearest neighbours. Low-confidence neighbours are invisible rather than
present-and-noisy, which if anything makes the context features cleaner than
they would otherwise be.)*

**This is a real contrast with SLAE**, and it is explainable. SASA and
secondary structure organise SLAE's latent because SLAE encodes a residue's
local all-atom *environment*. La-Proteina's `z` encodes only the residue's own
atoms — the environment is carried by the explicit Ca trace and the decoder's
attention, so solvent exposure has no reason to be in `z` at all. The partially
latent design predicts exactly the burial result we measure.

### 3c. Canonicalise the frame and the code becomes linear

If §1 is right and `z` is frame-dependent, the arbitrary global orientation is pure
noise in every probe. Remove it: re-encode the protein rotated so the residue
of interest has the identity backbone frame, and read that residue's latent
(`scripts/canonicalise.py`, one forward pass per residue).

All rows below are **linear** probes. 5,625 residues from 375
proteins, grouped CV:

| features | rotamer acc. | chi1 MAE |
|---|---|---|
| majority / global circular mean | 0.559 | 61.9° |
| majority / **best constant** (MAE-optimal, −68.5°) | 0.559 | **54.5°** |
| z, global frame (8 features) | 0.477 | 58.8° |
| **z, local-frame canonicalised** (8) | **0.739** | **37.2°** |
| **both** (16 features) | **0.804** | **32.9°** |

**The nonlinearity was the frame, not the code.** A plain logistic regression
on canonicalised `z` (0.739) beats gradient boosting on raw `z` (0.703) using
the same 8 features. With both views, 16 linear features reach **0.804 /
32.9°** — better than *every* nonlinear readout in this report, including
boosted `z` + 12 Ca features (0.798 / 33.2°).

Note what the second baseline row does to the *first* probe row: read against
the MAE-optimal constant rather than the circular mean, raw global-frame `z`
at 58.8° is **worse than predicting one fixed angle for every residue**. That
is the same point §3 makes about the linear rung, and it is the cleanest
statement of what canonicalisation is worth — it is not improving a weak
readout, it is turning a below-trivial one into the best linear readout in the
report.

**Provenance, because this artifact was not reproducible and that is worth
saying.** `results/canonicalised.parquet` is the training set for every number
in this section, for §3b's canonicalisation comparison, and for all of Part
B's fitted directions. It holds 375 proteins, but *not* the first 420 of
`data/structures` as the run block used to claim: the directory grew between
runs, and today those 375 pids are scattered across indices 1–1078 of a
4,217-file listing. `--proteins N` is therefore not a reproducible selector,
and `canonicalise.py` now takes `--pids results/canonicalised.parquet` (reruns
the exact set) and `--reuse` (recomputes the table from the stored latents,
no GPU), and writes `results/canonicalised_manifest.csv` on every run.

One population note that follows from the same dig, and that §3b has to
respect: this section's filters are length 40–320 and per-residue pLDDT ≥ 70
over whatever is in `data/structures`, which is **not** the project's standard
population. **177 of these 375 proteins are absent from
`data/residues.parquet`**, which keeps only structures with mean pLDDT ≥ 80.
So the 0.559 and 61.9°/54.5° baselines belong to this table and must not be
borrowed by a probe scored on other rows.

Caveat worth stating: canonicalisation is not a free lunch, because rotating
the whole protein to canonicalise residue *i* also re-orients everything else.
That it works this well anyway says the encoder's per-residue latent is
dominated by local geometry — consistent with the locality result in §3.

### 3d. Why not sparse autoencoders?

Worth ruling out explicitly, since SAEs are the default tool in mechanistic
interpretability. They target **superposition**: many more features than
dimensions, sparsely active, linearly represented. This latent is the opposite
on all three counts, measured:

| SAE premise | measured here |
|---|---|
| features >> dimensions | 8 dims carrying a 20.76-bit **rate** — but see below: this is not a capacity claim |
| sparse activation | 43–67% of residues "activate" each dim **at a 0.5 sd threshold**; 21–36% at 1 sd, 2–9% at 2 sd. Excess kurtosis: pooled 0.60, per dimension **−0.64 to +2.19** |
| low effective rank | **participation ratio 7.96 of 8** on the correlation matrix (eigenvalues 1.14 → 0.91), **7.36 of 8** on the covariance — flat either way |
| features are linear directions | **no rotation-invariant linear subspace exists** (§1) |

Two of those rows have been weakened on purpose, because they were doing more
work than they could support (`scripts/audit.py`).

- **"Near capacity, nothing spare" was never measured, and is wrong.** 20.76
  bits is a *rate*, `E_x KL(q(z|x)‖p)` — what it costs to code the posterior
  against the prior, of which 4.52 bits is the `μ²` term alone. The matched
  quantity is the Gaussian channel capacity under the posterior noise,
  `Σ_k ½ log₂(1 + Var(μ_k)/E[σ_k²])` = **12.30 bits**. The rate *exceeds* it,
  so it was never evidence that the code is full. (The two differ because the
  deterministic path §2 decodes reads the posterior **mean**, which carries no
  channel noise at all; 12.30 bits bounds what a *sampled* latent — what the
  flow model generates — can resolve.) Nothing in this repo measures spare
  capacity in either direction.

  **And the gap is not inefficiency, which is the reading this row invites.**
  Decomposing the 8.45 bits analytically, **99.9% of it (8.44 bits) is the
  Jensen/heteroscedasticity term and the operating point contributes 0.01
  bits**. Aggregate variance per dimension is 0.92–1.11 against a prior of 1.0,
  so the code sits almost exactly on its prior. The gap is the signature of
  **input-dependent precision** — a fixed-noise capacity formula cannot
  represent an encoder that spends few bits on easy residues and many on hard
  ones — and the dimensions with the largest gaps (z6 2.35 bits, z4 1.94) are
  exactly the most adaptive (σ sd/mean 1.51, 1.28). Conversely dims 3 and 7,
  the two that carry residue identity categorically (η² by type 0.790 and
  0.912), have the smallest gaps: high-precision, low-adaptivity channels. So
  "high rate against low capacity" is not evidence of waste in either
  direction, and this report should not be read as implying it.
- **The activation threshold was hand-picked.** "43–67%" is reproducible only
  at `|z_k| > 0.5·sd_k`, a cut no script computed and nobody chose in advance;
  at 1 sd the same statistic reads 21–36%, which sounds *more* SAE-like, not
  less. And the pooled kurtosis of 0.60 averages over a range from −0.64
  (platykurtic — the opposite of heavy-tailed) to +2.19, so dims 0–2 genuinely
  are somewhat heavy-tailed. All three thresholds are now reported; the row is
  weak evidence at any of them, since a genuinely sparse code would be near
  zero everywhere.

The argument therefore rests on the two rows with no free parameter in them —
the participation ratio, and the frame-dependence of every direction. The last
row is the fatal one. An SAE dictionary element is a linear direction;
since every direction in `z` is frame-dependent, each biophysical concept would
be shredded across many dictionary elements by protein orientation alone. You
would see something that looks like feature splitting but is just a coordinate
system. Canonicalise first; then a dictionary method would at least be asking
a well-posed question — though with 8 dense dimensions there is little left for
it to disentangle.

### 4. What each latent direction physically does

The earlier version of this section attributed properties to individual raw
dimensions. That was not sound, and the fix turned out to be more interesting
than the original claim.

**Why the raw axes were the wrong place to look.** A VAE with an isotropic
prior is unidentified up to a rotation of its latent. Applying one arbitrary
rotation reshuffles the per-dimension eta² for identity from
`[0.72 0.11 0.33 0.79 0.35 0.65 0.63 0.91]` to
`[0.52 0.62 0.82 0.31 0.32 0.64 0.76 0.74]`, moving the top channel from dim 7
to dim 2 (`scripts/audit.py`). Any claim of the form "dimension *k* carries
property *P*" is therefore not well posed in the raw basis.

**That reads the control too harshly, though, and the refinement matters.** The
rotation test shows that a *random* rotation destroys the structure, which
establishes that a per-dimension claim is not rotation-invariant -- but it does
not establish that the raw basis is a bad one, and it is not. Each eigenvector
of the decoder's pullback metric (below) puts **91-100% of its variance on a
single raw axis**: the raw basis is **96% axis-aligned** with the basis the
decoder itself distinguishes. The raw axes are not an arbitrary frame we happen
to have been handed; they very nearly coincide with the one frame the decoder
treats as special. So per-dimension claims here are closer to well posed than
the rotation test alone suggests, for a reason `basis_dependence.csv` does not
test. The honest statement is narrower than either extreme: a per-dimension
claim is meaningful *because* this basis nearly is the decoder's basis, not
because latent axes are meaningful in general -- and the same claim about a
rotated copy of the same model would be worthless.

**The decoder supplies a basis that is not arbitrary.** At d = 8 the decoder
Jacobian `J = d(coords)/dz` is cheap to compute exactly, and the eigenbasis of
the pullback metric `M = JᵀJ` is defined by the decoder rather than by the
prior. `scripts/jacobian.py` computes it over 124 residues, then pushes along
each eigendirection to see what it changes:

| direction | share of motion | moves atoms @3sd | identity flips | **flips per Å** | backbone frac. |
|---|---|---|---|---|---|
| 0 | 47.0% | 9.22 Å | 79.0% | **0.086** | 19% |
| 1 | 26.1% | 6.70 Å | 61.2% | **0.091** | 20% |
| 2 | 18.6% | 5.53 Å | 30.4% | **0.055** | 18% |
| 3 | 6.3% | 2.65 Å | 79.9% | **0.302** | 19% |
| 4 | 1.9% | 1.54 Å | 44.6% | **0.290** | 18% |
| 5 | 0.1% | 0.29 Å | 20.5% | **0.712** | 46% |
| 6 | 0.0% | 0.20 Å | 7.6% | **0.378** | 42% |
| 7 | 0.0% | 0.17 Å | 4.5% | **0.257** | 43% |

**Identity and geometry are factorised after all — just not along the raw
axes.** The normalised column splits the eight directions into two families
with no overlap. Directions 0–2 carry **92% of all geometric motion** at
0.055–0.091 identity flips per Ångström. Directions 3–7 barely move an atom
(0.2–2.6 Å) yet flip identity at 0.26–0.71 per Ångström — up to **13× more
identity-disruptive per unit of motion**. The quiet directions are also
relatively more backbone-directed (42–46% vs 18–20%), consistent with their
job being to place N/C/O for a given residue type rather than to swing a side
chain.

This reverses what the earlier eta²-based reading of this section concluded.
That reading said identity and conformation were superposed in shared
channels; it was measured in the arbitrary basis, and `scripts/audit.py` shows
that measurement does not survive a rotation. The Jacobian answer is the one
to trust.

**The code is stored isotropically and read anisotropically.** The latent
*distribution* has participation ratio **7.96 of 8** — essentially a white
Gaussian ball, which is what the prior asks for. The decoder's *response* has
participation ratio **3.05 of 8**, with an anisotropy of 3,000×. So the eight
numbers are spread evenly, but only about three of their directions are doing
visible geometric work.

Two useful side-effects of the same computation:

- **`d(Ca)/dz` is exactly 0.00e+00.** The decoder passes the alpha-carbon
  trace through bit-exactly, which is what makes "edit the latent, hold the
  backbone fixed" an exact operation rather than an approximate one.
- **The raw axes are closer to canonical than the rotation argument implies.**
  The eigenvectors have mean |cos| of **0.980** with their nearest raw axis.
  The diagonal posterior does partially pin the basis — so the raw axes are
  not meaningless, just not trustworthy enough to carry a claim on their own.

### 4a. The decoder's geometry is low-rank; the code is not

The participation ratio above invites a reading it does not support: that about
three of the eight dimensions are useful and the rest are spare. That conflates
the rank of the decoder's **geometry** with the rank of the **code**. The
eigenbasis of `JtJ` is canonical -- set by the decoder, not by the prior -- so
unlike the raw axes it can carry a per-direction claim. Project `z` onto it and
ask what each subspace knows (`scripts/code_rank.py`, 510,230 residues at
pLDDT >= 80, 40,000-row matched subsamples, grouped folds by protein).

**The first version of this section read its own table wrong, and the controls
that catch it are the point of the table.** It concluded "no three-dimensional
subspace carries residue identity" from four subspaces it happened to test.
Four subspaces are not the space of subspaces. Two references now sit in the
same table, on identical rows and folds: three **Haar-random** 3-d subspaces
(the null for any "a 3-d subspace reaches X" claim) and an **LDA fitted inside
each fold** (the best k-d linear subspace that out-of-fold data can justify).

| subspace | dims | share of motion | identity (lin / gbm) | rotamer (lin / gbm) |
|---|---|---|---|---|
| decoder top-3 | 3 | 91.7% | 0.511 / 0.577 | 0.555 / 0.614 |
| decoder mid-2 | 2 | 8.2% | 0.576 / 0.621 | 0.553 / 0.602 |
| decoder bottom-3 | 3 | **0.1%** | 0.306 / 0.334 | 0.557 / 0.566 |
| *random 3-d (3 draws)* | 3 | — | *0.520–0.588 / 0.585–0.625* | *0.553–0.555 / 0.594–0.610* |
| **best 3-d, in-fold LDA** | 3 | — | **0.794 / 0.850** | — |
| **best 2-d, in-fold LDA** | 2 | — | — | **0.578 / 0.629** |
| **all 8** | 8 | 100% | **0.999 / 0.998** | 0.578 / **0.705** |

*(majority baselines: identity 0.1022, rotamer 0.5574. LDA returns at most
`n_classes − 1` components, so rotamer's best linear subspace is 2-d, not 3-d.)*

**Retraction: a three-dimensional subspace does carry residue identity.** The
best one reaches **0.850** against 0.998 for all eight — so three of eight
dimensions get 85% of the way, and the earlier "0.62 is the best 3-d" was a
statement about the four subspaces tested, not about three dimensions. The
basis-free version of the question agrees: the between-type centroid scatter
puts **65.6%** of its spread in 3 directions and 92.7% in 5, and the
separability spectrum `Sw⁻¹Sb` (eigenvalues 14.6, 6.4, 3.5, 3.0, 2.1, 0.33,
0.18, 0.05) puts **81.4%** in 3 and **98.1%** in 5. Identity is roughly a
five-dimensional object, concentrated in three.

**And the decoder's eigenbasis is not privileged for information — only for
geometry.** The decoder's top-3, carrying 91.7% of all atom motion, reads
identity at 0.577, which is *worse than all three random 3-d subspaces*
(0.585–0.625). For rotamer, top-3's 0.614 is indistinguishable from random
(0.594–0.610). So the basis that is canonical for the decoder's *geometry*
carries no special status for *content*, and this section's original framing —
that being canonical licenses a per-direction information claim — was wrong.
It licenses a per-direction claim about motion, which is what §4 uses it for.

The positive half of that split is now measured directly rather than left as an
inference. Choosing the best *k*-dimensional subspace for **reconstruction** and
scoring it on held-out proteins, the pullback eigenbasis matches the best
coordinate subset exactly at k = 5 (0.152 Å in both), while Haar-random
*k*-subspaces are crushed (0.605 Å). So the decoder's basis is genuinely
privileged -- for reconstruction and motion -- and genuinely not privileged for
information. Both halves are real, and the section previously reported only the
negative one.

What survives, and it is the part worth keeping:

- **The near-null directions are information-poor but not information-free.**
  The bottom three — 0.1% of the motion, a 3,000× smaller eigenvalue — read
  identity at 0.334, far below a random 3-d subspace (0.585–0.625) but still
  **3.3× chance**. Near-null for geometry is not near-null for information.
- **Rotamer, unlike identity, really is absent from them.** 0.566 against a
  0.5574 majority is nothing, while the same subspace gives identity 3.3×
  chance. That asymmetry is a genuine property of the code and does not depend
  on the eigenbasis being special: whatever the near-null directions encode,
  it is residue type rather than side-chain state.
- **All eight dimensions are still needed.** 0.850 → 0.998 means the five
  dimensions beyond the best three add a further 0.15 of identity accuracy, so
  "three useful dimensions and five spare" remains false — just for a weaker
  reason than the one given before.

**What this does to the "wasted capacity" reading of §1b.** A claim that part
of the code is spare has to name the part in a basis nobody chose to suit the
claim. Measured in the decoder's basis, against random subspaces, and against
the best subspace a fold can justify, no part is spare — the weakest of the
three statements, and the only one the data supports. The accessibility gap of
§2--§3 keeps its mechanism either way: a probe reads a low-rank view of a code
that is not low-rank, which is why eight numbers that determine chi1 to
2.15 deg yield only 0.705 to a boosted tree.

### 4b. How far does one residue's latent reach?

Three measurements, which together explain the burial null.

**The decoder writes locally.** From the same Jacobian, the displacement at
residue *j* per unit change in `z` at residue *i*:

| offset | −4 | −2 | −1 | **0** | +1 | +2 | +4 |
|---|---|---|---|---|---|---|---|
| Å per unit | 0.017 | 0.023 | 0.113 | **4.579** | 0.104 | 0.020 | 0.009 |
| relative | 0.4% | 0.5% | 2.5% | **100%** | 2.3% | 0.4% | 0.2% |

**92.8% of a latent's effect lands on its own residue**, and it is background
noise by ±3.

**The encoder reads more broadly, and asymmetrically.** Displacing residue
*j*'s side chain by 0.5 Å and measuring |Δz| elsewhere:

| offset | −4 | −2 | **−1** | **0** | **+1** | +2 | +4 |
|---|---|---|---|---|---|---|---|
| relative | 2.4% | 5.4% | **20.1%** | **100%** | **7.1%** | 2.5% | 0.6% |

Only **69.1%** of the signal is on-residue here, against 92.8% for the
decoder — so `z` is *computed* with real neighbourhood context even though it
is *spent* almost entirely locally. The N-side asymmetry (−1 at 20.1% vs +1 at
7.1%) is what peptide geometry predicts, since residue *i*'s phi and its
backbone N depend on the preceding carbonyl.

**But spatially, the encoder is almost blind.** For pairs more than 4 apart in
sequence — i.e. genuine 3D neighbours, which is what burial is made of:

| Cα–Cα distance | 0–6 Å | 6–8 Å | 8–10 Å | 12–16 Å | >16 Å |
|---|---|---|---|---|---|
| change in `z`, vs own residue | **0.58%** | 0.26% | 0.30% | 0.12% | 0.06% |

The encoder is not *blind* to spatial context — a sequence-distant residue
within 6 Å moves `z` **9.0×** more than one beyond 16 Å, so the information
does reach it. But it arrives at **about 0.5% of the amplitude** of the
residue's own atoms.

**That is the burial result, mechanically.** Solvent exposure is not missing
from `z` because the encoder cannot see a residue's surroundings; it can. It
is missing because that signal enters at 1/200th the strength of everything
else, into eight dimensions already carrying a ~20.7-bit rate — of which, by
§1b, only 41.3% (5.13 bits) is recoverable without knowing the orientation,
and burial, being orientation-invariant, has nowhere else to live. In a code
that busy, a 0.5%-amplitude channel does not survive. (§3d retracts the
stronger phrasing "a code at capacity": the 20.7 bits is a rate, not a
measured capacity. The argument here needs only that 0.5% is small against
5.13 bits shared with residue identity, which does not depend on the code
being full.) This predicts exactly
what we measure: burial gains +0.010 over the Cα trace (§3a) and clusters at
a within-type lift of 1.01 (§3b), while every property of the residue's *own*
atoms is recoverable.

### 5. The code is conditional on residue identity

A chi1 `t`-vs-`m` direction fitted inside one residue type and tested on another
gives mean AUROC **0.503** (chance), versus **0.648** on its own type, across 17
types.

**The per-type directions are *not* "near-orthogonal", and this section said
they were.** Mean cosine is +0.040 and mean |cos| is 0.363 — but in eight
dimensions random unit vectors are *already* nearly orthogonal, and the right
question is how 0.363 compares to that. Drawing 17 random directions 20,000
times (`scripts/audit.py`) gives mean |cos| = **0.291 ± 0.017**, so the
observed 0.363 is **4.2 sd above chance**: the directions are measurably
*less* orthogonal than random, not more. (The largest single pair, |cos| =
0.919, is *not* remarkable once you account for there being 272 pairs — the
null's own maximum is 0.835 ± 0.054, p = 0.058.) The honest statement is that
the directions are no more orthogonal than chance and slightly less, which
reads *better* for this section than the original claim: they are not an
orthogonal basis of unrelated axes, they are 17 differently-tilted directions
that still fail to transfer. Transfer at chance despite |cos| above chance is
the stronger version of "conditional on identity".

Own-type separability varies enormously — VAL 0.99, THR 0.84, ILE 0.83,
SER 0.78, but ARG 0.56 and TRP 0.54 — and tracks side-chain length: short rigid side
chains get a clean linear rotamer axis, long flexible ones do not. Within-type PCA
shows VAL's rotamer states arranged as a *core and shell* rather than either
side of a plane — visibly radial, not linear.

**So what organises the 20 islands?** Mostly size, and not much else. Taking
each residue type's latent centroid and correlating the 190 inter-type
distances against physicochemical differences (`scripts/code_rank.py`):
Spearman **+0.289** against |volume difference| and **+0.098** against
|Kyte-Doolittle hydropathy difference|.

**Both p-values here are now permutation p-values, and they had to be.** The
190 distances are not 190 independent observations — they are built from 20
points, so moving one point moves 19 distances, and a parametric Spearman
p-value is badly anticonservative. Permuting the type *labels* and rebuilding
the statistic (the Mantel construction, 10,000 permutations) respects that:
volume holds at **p = 0.0006** against a naive 5e-5, and hydropathy is
**p = 0.197** against a naive 0.18 — still not significant, now for a defensible
reason. The null's own |rho| averages 0.067, which is the scale these
correlations should be read against.

Twelve of the 20 types have a canonical substitution partner as their nearest
latent neighbour -- ILE<->LEU, PHE<->TYR and GLN<->GLU mutually, plus
ASN->ASP, SER->ASN, CYS->SER, LYS->ARG, VAL->ILE and ALA->GLY -- and the other
eight are arbitrary: ARG->TYR, ASP->PHE, GLY->GLN, HIS->THR, MET->ASN,
PRO->ASP, THR->HIS, TRP->ARG. (The relation is not symmetric: ASN's nearest
neighbour is ASP, but ASP's is PHE.) **That 12 needed
a null too, and it is a strong one:** permuting which centroid belongs to which
type gives **1.26 ± 1.25** hits (maximum 9 in 10,000 draws), so 12 of 20 is
*p* < 0.0001 and roughly ten times chance.

That last number moves the verdict, so the verdict moves with it. The earlier
"middling" reading was set against no null at all. With one, the
nearest-neighbour structure is emphatically not a random codebook: the types
that sit next to each other are overwhelmingly the ones substitution matrices
pair. What *is* middling is the metric structure beyond nearest neighbours —
size explains the inter-type distances at rho = 0.29 and polarity not at all.
So `z` is a reconstruction code sorted chiefly by how much space a side chain
takes up, which is what a decoder placing atoms needs; it is also, more than we
previously credited, locally chemical. Polarity -- the property a
representation-learning objective would be expected to surface -- remains
absent, which is the same conclusion as §3b from a different direction.

### 6. The burial null is about the code, not about AlphaFold

Every number above is measured on AFDB predictions -- the population
La-Proteina was trained on, and an idealised one: no solvent,
no crystal contacts, no observed alternate conformations, side chains placed by
a model. Solvent exposure is precisely the property a *predicted* structure has
least direct evidence for, so the burial null could have been an artefact of
the labels.

(Two filters are easy to conflate and were conflated here. `data/residues.parquet`
is built from structures whose **mean** pLDDT is >= 80, and only **83.7%** of
individual residues in it clear 80 on their own. §3a's ladder now applies the
**per-residue** floor to every target, so its population is the stricter one;
earlier versions of that table were labelled ">= 80" while applying the
per-residue cut to the side-chain targets alone. The X-ray arm has no pLDDT
notion at all.) `scripts/crystal_burial.py` repeats the measurement on **270
single-entity X-ray structures below 2.0 A** (54,527 residues), where RSA comes
from observed density.

One limitation of the X-ray arm, which belongs here rather than only in the
code: `scripts/crystal_burial.py` selects entries with a single protein
*entity* (so homo-oligomers pass) and then keeps the first chain of ≥32
residues, dropping the other chains, the ligands and the metals before
computing SASA. Burial is therefore measured on an **isolated chain**, so
interface and pocket residues are labelled exposed when they are not. That
mislabels the positives in the direction of *weakening* any real burial
signal, which is the unhelpful direction for a null result — so the agreement
below is evidence that survives the limitation rather than evidence produced
by it, but the control is not as clean as "observed density" suggests.

It is not an artefact. With the comparison matched (identical rows, identical
model class, §3a's method):

| | AFDB (per-residue pLDDT>=80) | X-ray (<2.0 A) |
|---|---|---|
| burial, `z` adds over backbone | +0.0115 | **+0.0140** |
| burial, `z` adds over backbone+sequence | −0.0027 | **−0.0019** |
| burial within-type clustering lift | 1.014× | **1.014×** |
| burial, `z` linear **over type-propensity** | **+0.0017** | **−0.0012** |
| burial, `z` + Ca boosted over type-propensity | +0.1991 | +0.1895 |
| *control:* identity clustering lift | 15.93× | 15.58× |
| *control:* Q3, `z` + Ca nonlinear | 0.9165 | 0.9089 |
| *control:* rotamer, `z` + Ca nonlinear | 0.7985 | 0.7703 |

The fourth row is the one added since: a *linear* readout of `z` beats a
within-residue-type label shuffle by **+0.002 on AFDB and −0.001 on X-ray** --
zero on both, to three decimals, on two populations whose labels come from
entirely different physics. That is the burial null stated as a control rather
than as a baseline comparison, and it is the cleanest form of it in this
report.

Both populations put `z`'s burial contribution within 0.014 of zero and on
opposite sides of it once sequence is in the baseline, and the positive
controls reproduce, which is what licenses reading the agreement as
meaningful.

**One warning from this exercise.** An earlier run of it reported `z` adding
**+0.038** on crystal structures against +0.019 on AFDB, and that looked like
a real difference between observed and predicted structures. It was not: the
crystal run had used every available row for the boosted rung while the AFDB
figure used a 40,000-row subsample, and both compared against a linear
baseline. Matched, the gap shrinks to +0.0098 against +0.0140 -- a 0.004
difference in the same direction on both populations, and negative on both
once sequence is in the baseline, which is a different claim from "crystal
structures carry burial information that predictions do not". The lesson is
the one in §3a -- a cross-dataset comparison is only as good as the matching
behind it.

**And the pLDDT relabel, when it was finally done, cost almost nothing.**
Re-running §3a's ladder with the per-residue floor applied to every target
moved burial's margin from +0.0098 to +0.0115 over backbone and the headline
rotamer margin from +0.032 to +0.028. No verdict in either section changed,
which is worth recording: the mislabelling was real and worth fixing, and it
was not load-bearing.

### 7. Does the flow model pay for the entanglement?

Sections 1b through 4b all interpret the **autoencoder**. The tempting
inference from §1b -- that because a large share of the code's bits describe
the frame, the generative model must spend capacity on pose -- is weaker than
it used to look in this report, for two reasons. First, the share itself is
attribution-dependent (§1b): the canonicalisation-saving reading is 2.37 bits,
19.1%, not 59%. Second, and regardless of the share, it cannot be checked on
the autoencoder at all, because the
latent distribution the AE induces is not the distribution the flow model
learns. `laprot/flow.py` samples **LD1**, the latent diffusion model that pairs
with AE1, so its latents live in the same 8-d space as everything above.
16 samples at lengths 100 and 200, 400 integration steps, 2,400 residues.

(The upstream entry point cannot be used: `generate.py`'s `setup()` hard-asserts
`torch.cuda.is_available()` because its default pipeline runs ESMFold for
designability. `flow.py` replicates the body of `Proteina.predict_step` and
returns the raw `gen_samples` dict, which carries the generated `z` directly.)

**The generated latent is narrower than the real one.**

| | generated | encoded |
|---|---|---|
| total variance | **4.971** | 6.362 |
| participation ratio | 6.444 | 7.340 |
| anisotropy | 4.263 | 2.484 |

Concentrated into fewer effective directions, and the per-dimension standard
deviations are below the encoded ones in all 8 channels.

**That "78% of the variance" used the wrong denominator, and the fix is more
interesting than the number.** The `encoded` column above is the variance of the
posterior *mean* -- but `encoder.py` sets `ln_z = Identity()` and
`proteina.py`'s `get_clean_sample` returns `z_latent = mean + eps * exp(log_scale)`,
so **LD1's training target is the sampled latent, not the posterior mean**. The
right denominator is var(mean) 6.262 plus the posterior noise 1.715 = **7.977**,
which puts the retained variance at **62.3%, not 78%**.

The deficit then splits cleanly. Of the 3.008 missing, **1.715 (57.0%) is
exactly the encoder's own posterior noise** -- variance LD1 *should* fail to
reproduce, because it is the part of its target that is unpredictable by
construction -- and 1.293 (43.0%) is genuine under-dispersion of the predictable
part. Per-dimension shortfall tracks the posterior-noise fraction at Pearson
**r = 0.947** (p = 3.5e-4), and regressing `var_gen` on `var(mean)` gives slope
1.043 ± 0.130, R² 0.915. So most of what looked like mode collapse is the model
correctly declining to model noise.

One caveat, tested rather than waved away: the latent is KL-regularised toward
N(0,I), so target variance is ≈1 in every channel and the noise fraction is
1 − var(mean) up to a constant. The two predictors correlate at **r = −0.991**
across the eight dimensions, so at n = 8 "under-disperses where the posterior is
unpredictable" and "under-disperses the low-variance channels" are the same
claim and cannot be separated. A per-*residue* analysis would break the
collinearity, since posterior scale varies across residues and that gives
thousands of points instead of eight.

**The generated latent is not the one the AE would assign -- but the error is
not a frame error, and this section claimed it was.** LD1 generates `z` and the
Ca trace *jointly*, and §1b says most of what `z` encodes is the frame, so the
natural test is whether a generated `z` agrees with the frame implied by its own
generated Ca trace. Decode the sample to all-atom, re-encode it with the AE, and
compare:

| | relative drift |
|---|---|
| **generated `z` vs re-encoded** | **0.1897** |
| AE round trip on *real* geometry | 0.0889 |
| AE round trip on *generated* geometry | **0.0357** |

The third row is the control, and it is the one that matters. "Generated drift
exceeds real drift" would also be true if the AE simply handled non-native
geometry worse, with LD1 placing `z` perfectly. So we measure the AE's *own*
round-trip drift on the very same generated structures -- and it is **lower**
than on real ones (0.0357 vs 0.0889), as one would expect for smoother model
output. Against that floor the flow model's latent is off by **5.31×**, not the
2.13× the naive comparison suggests. The confound is ruled out in the direction
that strengthens the result.

**But that gap is not a pose error, and the earlier version of this section read
it as one.** Searching SO(3) for the rotation that best reconciles a generated
latent with its own backbone -- minimise `|z_gen − encode(X Rᵀ)|`, Nelder-Mead
from the identity plus six random restarts -- returns a best rotation of
**0.71°**, improving the objective by 0.0002 ± 0.0002 out of 0.1907. The optimum
*is* the identity, while a shuffled-target control picks up 0.0140 by chance,
**70× more than the real target finds**. LD1 places `z` in its own backbone's
frame correctly, to within a degree.

What the error is instead: **residue-idiosyncratic, with no shared component at
any scale.** Fit one shared affine map to the error `E = z_gen − z_reencoded`
and cross-validate within the chain, and R² is **−0.130** at n = 100 -- a global
transform fitted on 80% of a chain makes the held-out error *worse*, exactly as
a chance fit does -- against **+0.457** for a genuine rotation. (Fitting the map
to the latents rather than the error is not a coherence test at all: the two
latents are 95% the same vector, so the identity map alone scores R² = 0.958.)
The permutation null lands exactly on the analytic chance level 8/(n−1): 0.0808
measured against 0.0808 predicted. Nothing hides in a nonlinear map either
(quadratic, 45 parameters, cross-validated: z = 0.72 for LD1 against 4.5 for a
rotation), and there is no correlation length -- within-chain cos(Eᵢ,Eⱼ) is
+0.0039 against +0.0026 between chains, with no trend over sequence separation
1–400 or Cα distance 0–30 Å, and no terminal effect (ρ = −0.0015).

**A power control is what licenses that null**, since "we found no shared map"
is otherwise indistinguishable from "our test cannot see one". A 20° rotation
produces drift 0.176 -- matching LD1's 0.190 -- and scores R²_E = 0.478 at
**z = 21.1**, where LD1 scores 0.1006 at **z = 1.03**. R²_E stays flat down to
1°, twenty times below LD1's error, so the test has full power at the magnitude
where it is applied. Removing all the coherent energy that does exist (2.1%
cross-validated, 3.7% in-sample) moves the drift from 0.1897 to 0.1843, i.e.
5.31× to 5.16×: a global frame correction buys nothing.

**And the 5.31× is itself inflated about 1.6×.** 80.1% of LD1's error energy
sits in the three pullback directions carrying 0.11% of the decoder's geometric
response -- but the AE's own floor puts 61.9% there too (enrichment only 1.29×),
so that subspace is mostly the autoencoder's non-identifiable space rather than
anything about LD1. Measured in the decoder-*visible* top-5 directions the ratio
is **3.27×** (per-sample 3.29 ± 0.49, range 2.64–4.63). That is the number to
quote, and it raises a question for the whole report: the drift metric arguably
belongs in the decoder-visible subspace from the start, which would move the AE
round-trip figures wherever they appear.

**So §1b and this section are separate findings, not a chain.** The tempting
inference -- the code spends most of its bits on pose, therefore the flow
model's latent error is a pose error -- is now measured, and false. The
entanglement is real (§1), the LD1 shortfall is real (3.27× over the AE's own
floor in the directions the decoder can feel), and they are unrelated: the
shortfall is per-residue *content* error.

**The side-chain distribution looks badly skewed, and most of that is the
sequence, not the rotamer.** This is where §3a says a shortfall should surface
first, since side-chain state is the only thing `z` contributes. Pooled over all
residues:

| chi1 rotamer | m | p | t |
|---|---|---|---|
| generated | 0.656 | **0.054** | 0.291 |
| native | 0.569 | **0.139** | 0.293 |

That reads as a 2.6× deficit in `p` (gauche+). It is mostly an artefact of
pooling, and the same mistake as §3a's: an unmatched comparison. `p` is
concentrated in a few residue types, and LD1 does not generate the native amino
acid composition -- total variation distance **0.33** between the two
compositions, which is enormous:

| | Glu | Lys | Ile | Leu | Ser | Thr | Pro | Phe | Cys | Trp |
|---|---|---|---|---|---|---|---|---|---|---|
| generated share | 0.212 | 0.140 | 0.124 | 0.157 | 0.019 | 0.031 | 0.019 | 0.018 | 0.002 | 0.001 |
| native share | 0.067 | 0.070 | 0.078 | 0.067 | 0.075 | 0.059 | 0.048 | 0.052 | 0.018 | 0.017 |
| ratio | **3.19×** | 2.00× | 1.59× | 1.32× | 0.25× | 0.52× | 0.40× | 0.34× | 0.10× | 0.05× |

Glutamate is over-produced three-fold and tryptophan is essentially absent --
and Ser, Thr and Pro, the three types that actually populate `p` (native `p`
shares 0.54, 0.45, 0.49), are produced at a quarter to a half of their native
rate. The pooled `p` deficit follows from that alone.

Re-weighting each residue type's *within-type* `p` share by the native
composition removes the confound:

| | pooled | composition-matched |
|---|---|---|
| generated `p` share | 0.054 | **0.109** |
| native `p` share | 0.139 | 0.139 |
| deficit | 2.6× | **1.27×** |

and within the `p`-rich types the two distributions nearly agree (Ser 0.500 vs
0.541, Thr 0.406 vs 0.450, Pro 0.558 vs 0.489). The matched gap is
0.029 ± 0.009 over all 18 chi1-bearing types (3.4 sd), and 0.026 ± 0.010
(2.7 sd) if types with fewer than 30 generated residues are dropped -- a real
effect, but a 1.2-1.4× one rather than 2.6×. What is *large* here is the
composition skew, and that is a sequence problem which says nothing about
the pose.

**So the §1b inference holds on the drift evidence, not the rotamer evidence.**
The flow model does measurably worse at the pose-entangled part of its job than
the autoencoder's own floor allows (5.31×, with every one of the 16 samples
between 0.171 and 0.207 against a control between 0.030 and 0.043 -- the two
ranges do not overlap) and it under-disperses the code to 78% of the real
variance. Those are the two results that carry §7. The rotamer deficit, once
matched, is a 1.3× effect at 2.7 sd and should not be leaned on. And all of it
rests on **16 samples at two lengths**, which cannot characterise how the cost
varies with length, or separate "pose is hard" from "this code is hard" in
general. A proper version would sample the paper's full 500-structure protocol
and compare canonicalised against raw latents, which needs a GPU.

## Part B results: steering the rotamer works

The proposal's Part B asks whether we can change a residue's rotamer by
editing its latent, without changing the residue's identity or its backbone.
We can.

<<<<<<< HEAD
**Setup.** Directions are the difference of class means between two rotamer
clouds, fitted per residue type on the **375 proteins** of §3c and applied to
**480 residues in 80 disjoint held-out proteins** — so this is a transfer test,
as the proposal requires. A residue with two reachable targets is steered
toward each, giving 509 residue-transition cases per dose and arm. The edit is made in the residue's own backbone frame
(§3c); the Ca trace is held fixed, which is exact because the decoder passes
Ca through unchanged (verified to 1.2e-6 A). Dose is measured in standard
deviations of the source cloud along the direction. Every dose is run twice:
once along the fitted direction, once along a **random direction of the same
norm**.

| dose | reached target | identity kept | clash | | random: reached | random: identity |
|---|---|---|---|---|---|---|
| 0 | 0.000 | 1.000 | 0.012 | | 0.000 | 1.000 |
| 1 | 0.000 | 1.000 | 0.059 | | 0.000 | 1.000 |
| 2 | 0.102 | 1.000 | 0.116 | | 0.008 | 0.969 |
| 3 | 0.373 | 0.996 | 0.173 | | 0.024 | 0.892 |
| **4** | **0.684** | **0.992** | 0.253 | | 0.035 | 0.764 |
| **6** | **0.927** | **0.965** | 0.340 | | 0.077 | 0.528 |
| 8 | 0.906 | 0.868 | 0.379 | | 0.098 | 0.397 |
=======
This section was **re-run from scratch** against a held-out evaluation set and
a full control suite; the plan it follows is `PLAN.md` and the stage-by-stage
reports are under `reports/`. The earlier version of this section used AFDB
chains from La-Proteina's own training list, chi1 only, and a flat 2.5 A clash
cutoff. What follows supersedes it on every axis: experimental structures the
autoencoder has never seen, joint (chi1, chi2) rotamer classes against a
Dunbrack-style library, MolProbity-style clashes, Engh-Huber geometry
z-scores, four controls, and chain-level bootstrap intervals.

**Setup.** 200 X-ray chains at <=2.0 A, monomeric, ligand-free, one per
RCSB 30%-identity cluster. The autoencoder trained on **AFDB predictions**,
not the PDB, and every candidate whose UniProt accession appears in either
published training ID list was dropped (424 of 2,804 accessions; 1,077 of
5,397 entities). Directions are fitted on 121 chains and applied to 79
disjoint ones, so every number below is already a transfer result.
>>>>>>> e2425fd (Implement PLAN.md: latent-space rotamer steering, T0 through T7)

### The headline

<<<<<<< HEAD
**The control is what makes this a result.** At dose 6 the fitted direction
reaches the target rotamer **92.7%** of the time while keeping identity
**96.5%** of the time. A random direction of identical magnitude reaches it
7.7% of the time — and *destroys* identity, down to 52.8%, falling to 39.7% at
dose 8. So the latent is not simply fragile under perturbation: there is a
specific direction that moves conformation while leaving identity intact, and
almost every other direction does the opposite. Backbone displacement stays at
0.12 A from dose 3 through dose 6 (0.18 A at dose 8), so these really are
side-chain-only edits.

21 of the 36 fitted transitions reach **100%** success at dose 6 with 100%
identity retention, including both directions of ARG, ASP, HIS, SER and TRP.
**That count needs its sample sizes to be read honestly:** 14 of the 36 cells
carry fewer than 10 cases (ASN t->m has 2, TRP m->t has 3), together only 72 of
the 509 cases, and the median cell is 13. Six of the 21 perfect cells are
cells with n &lt; 10, where 100% is one or two residues going the right way.
Tightening the criterion to success *and* identity *and* no clash leaves **2 of
36**. The pooled 92.7% over 509 cases is the number that carries weight; the
per-cell table is a breakdown, not 36 independent results.

**The honest cost is sterics.** Clashes rise with dose, and at dose 6 the
fitted direction actually clashes *more* than random (0.340 vs 0.224) — which
makes sense, because it is the one genuinely relocating a side chain into a
new rotamer well, while random edits mostly produce small displacements. The
cost is strongly residue-dependent: the bulky aromatics are worst (PHE t->m
and TRP m->t both clash in **100%** of cases) while several small residues are
clash-free at dose 6 (ASN t->m, GLN t->m and VAL m->t all at 0.000). The
decoder optimises local geometry, not packing against the rest of the
structure, and it shows.

**Operating point:** dose 4–6. Dose 4 gives 68% success at 25% clash; dose 6
gives 93% at 34%. At dose 8 identity starts to break (0.868) and pooled success
*falls* to 0.906.

**That fall is one cell, not an overshoot of the latent.** We previously read
the dose-8 drop as doses carrying the edit past the target well. The per-cell
data does not support that. Removing ILE m->p alone, pooled success *rises*
from 0.945 to 0.962 between dose 6 and dose 8; ILE m->p itself collapses from
0.718 to 0.231. Splitting by residue class:

| class | success @6 | success @8 | clash @6 |
|---|---|---|---|
| aromatic (F/Y/W/H) | 0.857 | **1.000** | 0.714 |
| beta-branched (V/I/T) | 0.823 | **0.685** | 0.185 |
| all others | 0.981 | 0.972 | 0.326 |

The two classes move in opposite directions, so **a single global dose is the
real limitation**. TYR t->m is *under*-dosed at 6 (0.286) and perfect at 8.
What the aromatics need is not a smaller dose but a packing term: they already
succeed, and clash in 71% of cases.

**The resistant cases are the ones steered against the rotamer prior.** On the
pLDDT>=80 probe population VAL is 82.2% *t* and ILE is 83.8% *m*; steering with
the prior succeeds perfectly (VAL m->t 1.000, ILE p->m 1.000) and against it
does not (VAL t->m 0.743, ILE m->p 0.718). THR, whose two populated wells are
near-balanced (m 50.0%, p 44.8%), shows no deficit in either direction
(0.900/1.000). This is a hypothesis with an obvious test we have not run:
refit the directions from class-balanced means and re-decode the same 509
cases. If prior alignment is the cause, the beta-branched deficit should
shrink; if it is sterics, it should not move. Note that chi2 coupling is
already excluded as the driver, because VAL has no chi2 and still resists.
=======
Leucine, direction = difference of class-conditional latent means, edit
applied to one residue's latent, Ca held fixed (exactly: the decoder copies
it). 174 leucines in 67 held-out chains, dose in units of the latent's
per-dimension std.

| dose | reached target rotamer | identity kept | **joint** | global frame |
|---|---|---|---|---|
| 1.86 | 0.218 | 1.000 | 0.218 | 0.000 |
| 3.02 | 0.724 | 1.000 | 0.724 | 0.017 |
| **4.92** | **0.983** | **1.000** | **0.983** [0.955-1.000] | **0.052** |
| 8.00 | 0.563 | 0.736 | 0.563 | 0.109 |

![steering dose-response](figures/F1_dose_response_light.png)

**The frame is the whole story.** Same residues, same latent, same direction,
same dose: **0.983 in the residue's own backbone frame, 0.052 in the global
frame.** This is Part A's frame-entanglement result (SS1, SS3c) showing up in
decoded structures. A null result in the global frame would have been easy to
obtain and easy to misread as "the latent does not encode steerable
conformation".

**Controls are what license the claim** (80 residues, 44 chains, all arms on
the same residues at the same doses):

| at matched dose | reached | identity |
|---|---|---|
| **fitted direction** | **1.000** | **1.000** |
| norm-matched random, 20 per residue | 0.066 | 0.464 |
| shuffled rotamer labels, 10 permutations | 0.346 | 0.632 |
| the direction applied to a *different* residue | **0.000** | 1.000 |
| sampled z instead of the posterior mean | 1.000 | 1.000 |

A random direction of identical length reaches the target 6.6% of the time
and destroys identity in 54% of cases, and produces covalently impossible
geometry while doing it (bond |z| max 13.5 against the fitted direction's
0.77). Editing a different residue never changes the target's rotamer.

**Specificity is 19x.** Neighbour side-chain RMSD is 0.132 A at dose 0 and
0.132 A at the operating dose, while the edited residue moves 2.32 A.
Collateral conformational change does not grow with dose at all.

### Three things that were not expected

**There is no identity-invariant direction, and it does not matter.** The 19
identity logit contrasts have rank 8 in an 8-dimensional latent, so the null
space is *empty* — no linear projection separates identity from conformation.
Identity survives anyway because the native-identity margin (mean 16.5
logits) absorbs the disturbance. The soft identity penalty built to work
around this turns out to be unnecessary and actively harmful: success falls
monotonically as the penalty grows (0.672 -> 0.420 -> 0.247 -> 0.224) while
protecting something that was never at risk.

**Smearing is real but transient.** Mid-transition about 9% of side chains sit
in no rotamer well at all and the mean distance to the nearest well doubles;
by the operating dose that is back to 1.7%. Covalent geometry is worst in the
same window, not at the endpoint. This is the predicted failure mode of a
conditional-mean decoder, and it is a feature of the path rather than the
destination.

**Valine is harder than methionine.** The plan nominated VAL as the clean
three-state positive control and MET as the hard high-entropy case; the
measurement inverts that. MET reaches 0.948 with identity 1.000; VAL reaches
0.515 and is the only type where identity fails. The reason is an asymmetry
visible in every residue type: **steering into a dominant rotamer is easy,
steering out of one is hard**, and VAL's `t` state is 75% of all valines.
When a VAL edit breaks, the decoder reads the result as ALA or GLY — a
residue with only CB/CG1/CG2 has little room between "another rotamer" and
"a smaller residue".

### The honest cost is steric

| at the operating dose | native | reconstruction | edit |
|---|---|---|---|
| clashes per residue (overlap > 0.4 A) | 0.124 | 0.089 | **2.310** |
| residues with >=1 clash | 0.117 | 0.079 | **0.764** |
| bond \|z\| max (Engh-Huber) | — | 1.21 | 2.56 |
| backbone N/C/O RMSD (A) | 0 | 0.090 | 0.128 |

The decoder places a side chain in the target well without regard for what
already occupies that space — a per-residue conditional mean with no packing
term. Note also that the unedited reconstruction clashes *less* than the
deposited crystal structure, so a low clash count is not by itself evidence
of plausibility.

**Steering the latent is solved; steering it into a physically valid
structure is not**, and that is a packing problem rather than a
representation problem.

Full write-up: [reports/FINAL.md](reports/FINAL.md). Stage reports:
[T1 dataset](reports/T1_dataset.md), [T1 ceiling](reports/T1_ceiling.md),
[T2 probes](reports/T2_probes.md), [T3 sweep](reports/T3_sweep.md),
[T4 metrics](reports/T4_metrics.md), [T5 controls](reports/T5_controls.md),
[T6 transfer](reports/T6_transfer.md). API facts with file:line citations:
[docs/API_NOTES.md](docs/API_NOTES.md).
>>>>>>> e2425fd (Implement PLAN.md: latent-space rotamer steering, T0 through T7)


## T8-T13: how identity and conformation share eight dimensions

A second half, specified in `PLAN_T8_T13.md`. Where the work above asked
whether the rotamer can be *steered*, this asks how eight dimensions are
*divided* — and reaches one result that changes how the earlier numbers
should be read.

Everything below is in the canonical frame on 35,842 residues from the same
200 held-out chains, all 20 types. Any global-frame number is labelled a
control.

### The coordinate head is type-blind (T8)

The decoder emits all 37 atom slots before any residue-type masking, verified
against the live model: coordinates are **bit-identical** under a forced
sequence differing at every position. So every residue has a readable "shadow"
χ1 in slots belonging to amino acids it is not.

Those shadow angles agree across slots to a **median 14.95°**, chain-bootstrap
CI [14.75, 15.21], against a permutation null of 54.65 ± 0.23 (z = −171.5).
The pre-registered line was 15°, and the interval **straddles it** — so the
dichotomy it was meant to settle does not resolve, and that is reported rather
than rounded to a side.

### Conformation costs about 0.62 dimensions per torsion (T9)

Within-type effective dimensionality rises with the number of side-chain
torsions: **+0.620 dimensions per χ**, 95% CI [+0.583, +0.647], r² 0.481,
permutation p = 0.0009 over 10,000 shuffles, all 2,000 bootstrap replicates
positive. The fibered picture survives its central test.

But **the budget is not a partition**: four of the six principal angles
between the leading between-class and within-class subspaces are **0.0°**.
Identity and conformation are read off the *same* coordinates. The
per-dimension mutual information says the same thing — identity beats rotamer
in seven of eight dimensions and no dimension is a conformation channel.

### Identity is the class mean; conformation is the deviation (T11)

The cleanest result in this half is one rung of an ablation ladder. Replacing
a residue's latent with **its own type's mean** keeps decoded identity at
**0.970** while χ1 collapses to a **60.0°** error:

| rung | N/C/O RMSD | χ1 error | identity kept |
|---|---|---|---|
| full `z` | 0.095 A | 4.5° | 0.998 |
| class-conditional mean | 0.293 A | **60.0°** | **0.970** |
| zero | 0.492 A | 76.4° | 0.057 |

GLY and ALA, which have no χ at all, read their own backbone **6.3× better**
than LEU and MET do (φ skill +0.378 vs +0.060), with every shuffled control at
chance — the capacity competition the task was built to test. And the latent
spends on the backbone in proportion to how unpredictable it is: the
residue-specific share is **0.586 in coil** against **0.301 in helix**.

A cross-check worth stating: T11's *causal* per-dimension attribution and T9's
*observational* mutual information rank all eight dimensions **identically**
(Spearman +1.000), despite different measures, different frames and different
instruments.

### The encoder spends real capacity on atom-naming bookkeeping (T12)

Exchanging PHE's CD1 and CD2 produces the same molecule. The encoder is not
blind to it:

| swap | median \|Δz\|/\|z\| | 95% CI |
|---|---|---|
| **symmetric** (no chemical change) | **0.743** | [0.733, 0.754] |
| heteroatom (real change, control) | 0.719 | [0.684, 0.760] |
| prochiral (real change, control) | 0.897 | [0.874, 0.920] |
| off-target (control) | 0.00003 | — |
| no-op, GLY/ALA (control) | **0.0000** | — |

A relabel that changes nothing costs as much latent motion as a real chemical
change — and nearly as much as rotating the entire protein (~0.87 in Part A).
The off-target control at 0.00003 rules out receptive-field leakage, the
alternative explanation that mattered. A probe reads the deposited ordering at
0.880 (PHE) against a shuffled control at chance, and the decoder round-trips
it at 0.996.

**This resolved an anomaly T9 could not.** T9 found PHE (1.999) and TYR
(1.931) below the χ-less floor of 2.25 despite having two torsions each. The
obvious explanation — their π-periodic χ2 — is refuted by ASP, which is also
π-periodic and sits at 4.626. The actual separator is how much within-type
variance goes on the ordering label: PC1 holds **0.70** of it for PHE and TYR
versus **0.32** for ASP, and since `PR ≤ 1/f₁²` that **bounds** the fiber
dimension at 2.11 and 2.03 against observed 2.00 and 1.93. PC1's share is
computed without reference to any label, so this is not circular.

**For PHE and TYR, the single largest axis of within-type latent variation
encodes nothing about the molecule.**

Part A needs no correction: across 4,007 rotamer changes, **zero** were
degenerate relabels, because none of LEU, MET or VAL has a torsion whose 180°
rotation leaves the molecule unchanged. That is luck rather than design — had
Part A steered PHE, a substantial share of its changes would be in question.

### The steerability law fails (T10)

This half set out to build a quantitative predictor of when steering works —
`alpha_break = margin / |margin_gradient|`, steerable iff
`alpha_reach < alpha_break` — and it does not work.

Out-of-sample r² about the 1:1 line is **−181** (tangent at the operating
dose) and **−185,581** (secant), and the secant variant's rank correlation
with observation is **−0.800**: it orders the types backwards. The binary form
predicts "steerable" for **all seven** types, agreeing 7/7 — which is exactly
what the best constant predictor scores, so the agreement rate is the base
rate rather than evidence. The plan's pre-registered test (calibrate on LEU,
predict VAL's failure at 0.515 and MET's success at 0.948) reproduces both
rates exactly and **predicts both steerable**.

The likely cause is that the identity margin is strongly non-linear in α, so a
local slope is a poor estimate of a global threshold. A second cause is that
the transition-selection rule ranks by population support, which correlates
with being easy — so the test set contains no genuine failures, and the binary
law is better described as untested than refuted.

Two things did come out of it. First, **the dominant-rotamer asymmetry has a
mechanical explanation**: steering into a dominant rotamer is easier because
the destination well is *broader* (median width ratio 1.54 into-dominant vs
0.72 into-minor; Spearman +0.857 against population ratio). The distance
between wells cannot explain it, being symmetric by construction.

Second, **Part A's VAL result needs reinterpreting**. VAL's individual
transitions peak at 1.000, 1.000, 0.909 and 0.702 — but at *different doses*
(α = 1.86, 1.86, 4.92, 3.02). The pooled 0.515 is reproduced exactly and is
not disputed; it measures **not "VAL cannot be steered" but "no single dose
steers all of VAL's transitions at once."**

Full write-up: [reports/FINAL_PART_B.md](reports/FINAL_PART_B.md). Stage
reports: [T8 shadow](reports/T8_shadow.md),
[T9 budget](reports/T9_budget.md), [T10 law](reports/T10_law.md),
[T11 payload](reports/T11_payload.md),
[T12 symmetry](reports/T12_symmetry.md).


## Layout

```
laprot/
  constants.py   Atom37 order, chi definitions, rotamer bins, max-ASA  (verified vs openfold)
  circular.py    circular statistics; sin/cos targets; wrapped error
  afdb.py        AFDB download via the prediction API, with retry
  features.py    per-residue biophysics: torsions, chi, DSSP, SASA, pLDDT, Ca-trace baseline
  encoder.py     La-Proteina autoencoder wrapper (hand-built batch, no graphein/PyG needed)
  recon.py       round-trip decoding: the ground truth for what z contains
  canonical.py   read a residue's latent in its own backbone frame
  probes.py      grouped-CV probes (linear / conditional / quadratic / boosted)
  geometry.py    latent capacity, variance decomposition, direction transfer
  steering.py    Part B: rotamer directions, clash and backbone-shift metrics
  jacobian.py    decoder Jacobian: what each latent direction does, and how far it reaches
  flow.py        LD1 latent flow sampler (CPU; bypasses the CUDA-only entry point)
  rcsb.py        fetch and clean experimental structures from the PDB
  figures.py     figures (validated palette, 3-hue scatter cap, small multiples)
latentrot/       Part B, rebuilt against PLAN.md. Wraps laprot; never edits upstream.
  constants.py   rotamer library (Lovell), Engh-Huber geometry + bond graph (from openfold), vdW radii
  rotamers.py    chi1/chi2, Dunbrack-style classes with an `outlier` class, cross-validated
  dataset.py     held-out PDB selection, training-set exclusion, UniRef50 novelty, DSSP/SASA
  model.py       autoencoder access, seq logits, forced-sequence decoding
  metrics.py     T4: rotamer state, backbone displacement, geometry z-scores, MolProbity-style clashes
  probes.py      T2: rotamer/identity probes, null-space test, four direction families
  steer.py       T3: edit-and-decode harness, dose grid, neighbour sets
  plots.py       T7: validated light/dark palette, direct labels, reference rules
  io.py          Parquet + JSON provenance sidecar, canonical column vocabulary
  shadow.py      T8: the coordinate head's gate, shadow-atom chi, slot agreement + null
  budget.py      T9: scatter, effective rank, fiber dimension, payload accounting, MI
  law.py         T10: identity margin, its gradient, alpha_break, the steerability law
  payload.py     T11: circular/categorical/continuous probes with shuffled controls
  symmetry.py    T12: equivalent-atom swaps, periodic-chi folding, ordering labels
analysis/
  aggregate.py   T7: load, schema-check, chain-level bootstrap, all six figures
  baselines.py   T4 step 6: every metric on natives and on reconstructions
  aggregate_b.py T13: figures G1-G6, light and dark, chain-level bootstrap
  budget_table.py T13: the budget table, assembled from the task outputs
scripts/
  build_dataset.py  AFDB -> one parquet of residue rows with latents attached
  reconstruction.py what z contains, measured by decoding it back
  equivariance.py   rotation/translation sensitivity of the latent
  pose_cost.py      what the entanglement costs: bits spent on pose, degrees lost
  redundancy.py     is the pose recoverable from the frame the decoder already has? (no)
  harmonics.py      angular frequency content of z(theta), and the shared-plane test
  burial_control.py matched baselines: what z adds with the model class held fixed
  crystal_burial.py the burial null, repeated on X-ray structures
  flow_latents.py   does LD1, the flow model, pay for the entanglement?
  canonicalise.py   does removing the global frame make z linearly readable?
  part_a.py         the Part A analysis end to end
  part_b.py         steer the chi1 rotamer, against a matched-norm random control
  jacobian.py       what each latent direction physically does (the decoder's own basis)
  code_rank.py      rank of the code vs rank of the decoder's geometry; the context control
  irreps.py         is z an SO(3) representation? (no) and does it have a vector block? (no)
  audit.py          baselines (incl. the MAE-optimal constant), basis dependence,
                    rate vs capacity, the SAE sparsity threshold, the orthogonality null
  selftest.py       validates constants vs openfold, torsions vs mdtraj, AE fidelity
  --- Part B (PLAN.md) ---
  smoke_encode_decode.py  T0 gate: six architectural checks, exits non-zero on failure
  test_metrics.py         T4 unit tests, 23 assertions against hand-computed cases
  t1_validate_chi.py      chi vs two independent implementations
  t1_dataset.py           held-out chains + training-set exclusion
  t1_ceiling.py           the unedited round trip, and the latent cache everything reads
  t2_identity_canon.py    canonical-frame latents for all 20 types (identity probe)
  t2_probes.py            probes, null-space test, direction construction
  t3_sweep.py             the main steering sweep
  t5_controls.py          random / shuffled / off-target / collateral / sampled-z
  t6_transfer.py          stratified transfer matrix + UniRef50 novelty
  run_all.sh              T2 -> T7 end to end
  --- Part B, T8-T13 (PLAN_T8_T13.md) ---
  test_partb.py           87 assertions for the five new modules, incl. a cross-check
                          of shadow chi against the per-type chi implementation
  tb_canon_encode.py      canonical-frame latents for every residue of all 20 types,
                          plus backbone/environment columns; shardable
  t8_shadow.py            the coordinate-head gate, then shadow chi for every gamma slot
  t9_budget.py            the budget: scatter, fiber dimension vs chi count, payload
  t10_law.py              predict steerability, then measure it (predictions first)
  t11_payload.py          GLY/ALA as the non-conformational null probe
  t12_symmetry.py         swap displacement, sharded
  t12_merge.py            pool the shards; ordering probe, decoder behaviour, the cost
  run_all_b.sh            T8 -> T13 end to end
vendor/
  la-proteina/   upstream repo (shallow clone)
  shims/         pure-torch stand-in for the torch_scatter extension
```

Features and latents live in **one parquet**, so they cannot fall out of
alignment.

## Setup

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python numpy scipy scikit-learn pandas \
  matplotlib tqdm requests biopython mdtraj torch pyarrow dm-tree \
  lightning einops jaxtyping loguru wandb ml-collections hydra-core omegaconf

git clone --depth 1 https://github.com/NVIDIA-BioNeMo/la-proteina.git vendor/la-proteina

# AE1 (pairs with the 512-residue unconditional models), 4.1 GB
curl -L -o checkpoints/AE1_ucond_512.ckpt \
  "https://api.ngc.nvidia.com/v2/resources/nvidia/clara/ae1_ucond_512.ckpt/versions/1.0/files/AE1_ucond_512.ckpt"
# verify: sha256 starts 898da17022cdeaaaea7c
shasum -a 256 checkpoints/AE1_ucond_512.ckpt

# La-Proteina's published AFDB training IDs (<=512 residues)
curl -L -o /tmp/ids.zip \
  "https://api.ngc.nvidia.com/v2/resources/nvidia/clara/la_proteina_afdb_ids.zip/versions/1.0/files/La-Proteina_AFDB_IDs.zip"
unzip -j /tmp/ids.zip AFDB_IDs-512.txt -d data/
```

CPU only is fine: no CUDA kernels are involved, and encoding runs at roughly
0.2 s for a 142-residue chain. (MPS is *not* recommended — the side-chain-angle
feature runs in float64, which MPS does not support.)

The checkpoint is a fat Lightning file carrying optimiser and EMA state; only
~128 M encoder + ~128 M decoder parameters are actually used.

## Run

```bash
.venv/bin/python scripts/build_dataset.py --n 5000 --out data/residues.parquet
.venv/bin/python scripts/selftest.py --model      # validate before trusting anything
.venv/bin/python scripts/reconstruction.py --n 250
.venv/bin/python scripts/equivariance.py --n 10
.venv/bin/python scripts/pose_cost.py --n 24 --reps 24   # what the entanglement costs
.venv/bin/python scripts/redundancy.py --n 24 --reps 24
.venv/bin/python scripts/harmonics.py --n 2 --axes 3 --steps 128
.venv/bin/python scripts/crystal_burial.py --n 300       # downloads from the RCSB
.venv/bin/python scripts/burial_control.py               # needs crystal_burial.py first
.venv/bin/python scripts/flow_latents.py --lengths 100 200 --nsamples 8
.venv/bin/python scripts/flow_latents.py --reuse   # redo the analysis, no resampling
.venv/bin/python scripts/part_a.py --data data/residues.parquet --tsne
.venv/bin/python scripts/audit.py                 # read this before the Part A tables
.venv/bin/python scripts/jacobian.py --proteins 40 --per-protein 4
.venv/bin/python scripts/code_rank.py             # needs jacobian.py's eigenbasis first
.venv/bin/python scripts/irreps.py --proteins 4 --per-protein 2 --rotations 48
.venv/bin/python scripts/canonicalise.py --pids results/canonicalised.parquet
.venv/bin/python scripts/part_b.py --test-proteins 140 --per-protein 6
```

Ordering constraints, all of them load-bearing:

- `audit.py` before `pose_cost.py`. It writes `results/channel_capacity.csv`,
  which carries the posterior noise power `sqrt(E[sigma^2])` that `pose_cost.py`
  needs for `Sp`. (`pose_cost.py` exits with a message rather than silently
  falling back to the wrong quantity — see §1b.)
- `part_a.py` before `audit.py`'s alignment null, which reads
  `results/rotamer_direction_cosine.csv` and skips that section if it is absent.
- `jacobian.py` before `code_rank.py`, for the eigenbasis.
- `crystal_burial.py` before `burial_control.py`, which compares the two
  populations.
- `canonicalise.py` before `part_b.py`: it writes the latents the steering
  directions are fitted on.

**`--pids` rather than `--proteins` for `canonicalise.py`, and this matters.**
`--proteins N` takes the first N of `sorted(data/structures/*.pdb)`, and that
directory grows as more structures are downloaded, so the same N selects a
different set after every download. The published
`results/canonicalised.parquet` was produced when the directory held about
1,079 files; `--proteins 420` against today's 4,217 cannot reproduce it, which
is why the command here reads the protein set back out of the artifact. A
fresh selection is `--proteins N`, and it writes
`results/canonicalised_manifest.csv` so the set stays recoverable. `--reuse`
recomputes the table from stored latents with no GPU.

`flow_latents.py` additionally needs the LD1 checkpoint (2.9 GB), which pairs
with AE1:

```bash
curl -L -o checkpoints/LD1_ucond_notri_512.ckpt \
  "https://api.ngc.nvidia.com/v2/resources/nvidia/clara/ld1_ucond_notri_512.ckpt/versions/1.0/files/LD1_ucond_notri_512.ckpt"
# verify: sha256 6d9ec013f73be6bc305876a02f2aa5dbf3183a938332bac9262aa30f8c963f66
```

### Part B, as specified in `PLAN.md`

```bash
.venv/bin/python scripts/smoke_encode_decode.py   # T0 gate, must pass first
.venv/bin/python scripts/test_metrics.py          # T4 unit tests
.venv/bin/python scripts/t1_validate_chi.py       # chi cross-validation
.venv/bin/python scripts/t1_dataset.py --target-chains 200
.venv/bin/python scripts/t1_ceiling.py            # ~45 min, writes cache/latents/
bash scripts/run_all.sh                           # T2 -> T7, ~5 h on CPU
```

`t1_ceiling.py` is the expensive step and everything downstream reads its
latent cache, so it runs once. Each output Parquet carries a JSON sidecar with
the git SHA, the checkpoint SHA256 and the full config.

Tables land in `results/`, figures in `figures/`.

### T8-T13, as specified in `PLAN_T8_T13.md`

```bash
.venv/bin/python scripts/test_partb.py            # 87 assertions, must pass first
.venv/bin/python scripts/t8_shadow.py --gate-only  # hard gate: stop if it fails
for k in 0 1 2 3 4 5 6 7; do                      # ~45 min sharded 8 ways
  .venv/bin/python scripts/tb_canon_encode.py --shard $k --n-shards 8 &
done; wait
bash scripts/run_all_b.sh                         # T8 -> T13
```

`t8_shadow.py --gate-only` is a **gate, not a test**: it checks that the
coordinate head emits all 37 atom slots before any residue-type masking. If it
fails, nothing downstream of it means anything and the right response is to
stop rather than work around it.

`tb_canon_encode.py` is this half's expensive step, for the same reason
`t1_ceiling.py` was: the canonical frame costs one encoder pass per residue,
and T9 through T12 all read its cache. It extends T1's cache (LEU/VAL/MET
only) to every residue of all 20 types.

`selftest.py` checks the things that fail silently: our residue constants
against the vendored openfold, our dihedrals against mdtraj (agreement is
<2e-4 degrees), and the autoencoder round trip against the paper's reported
fidelity. Run it after any change to `constants.py` or `features.py`.

## Caveats

- Proteins are sampled from La-Proteina's **training** ID list, so the
  autoencoder has seen them. Probes are still evaluated on held-out *proteins*
  (grouped CV), so probe generalisation is honest, but these numbers are not a
  statement about autoencoder generalisation.
- Linear decodability is not causal influence — probing work on structure
  models has found directions with high held-out F1 and no measurable effect
  when added to activations. That is why Part B carries its own controls
  (held-out proteins, matched-norm random directions, a dose sweep, clash and
  identity checks) rather than resting on the probe. Here the intervention did
  work, but the controls are what licence the claim, not the probe accuracy.
<<<<<<< HEAD
- **Steering is validated for chi1 only, on 16 residue types and 4 transition
  types (36 type-transition pairs).**
  Nothing here shows that chi2+, secondary structure or burial are steerable,
  and the small/polar vs bulky/aromatic split in clash rate suggests the
  aromatics would need a packing-aware objective rather than a bigger dose.
- Clashes are counted against the *decoded* structure with a flat 2.5 A
  heavy-atom cutoff. That is a crude proxy for a real packing check; a proper
  evaluation would relax the structure or score it with a force field.
=======
- **Steering is validated for the joint (chi1, chi2) class on LEU and MET, and
  for chi1 on VAL.** Nothing here shows that secondary structure or burial are
  steerable. Within those types it is validated at full resolution only for
  leucine's mt<->tp pair (90.4% of leucines); the minor transitions are run at
  reduced resolution and one of them, mt->mp, fails outright.
- **Clashes are MolProbity-style** (per-element vdW radii, overlap > 0.4 A,
  bonded and 1-3 pairs excluded on the real covalent graph) and are reported
  against both the native and the unedited-reconstruction baselines. But no
  MolProbity or Phenix binary was available, so the independent clashscore is
  absent, and nothing is relaxed or force-field scored: "2.3 clashes" is a
  property of the raw decode.
- **The Part B numbers are out-of-distribution for the autoencoder by design.**
  The held-out chains are X-ray structures and the model trained only on AFDB
  predictions at pLDDT >= 80. The cost is measured (chi1 MAE 2.88 deg against
  2.15 deg on AFDB) and every rate is reported against the reconstruction
  ceiling for the same class.
>>>>>>> e2425fd (Implement PLAN.md: latent-space rotamer steering, T0 through T7)
- Per-dimension claims (§4) are limited by latent rotation-invariance, as
  measured there. Treat the sigma and KL numbers as solid and the per-dimension
  property attribution as indicative.
- **The T8-T13 budget table is a heuristic, not a partition.** Four of the six
  principal angles between the leading between-class and within-class
  subspaces are 0.0 deg, so identity and conformation occupy *shared*
  directions. Its rows are measured in different units and pushed onto a
  common "equivalent dimensions" scale; they overlap and sum to 12.56, not 8.
  Normalising it to 8 destroys its only honest content.
- **The steerability law (T10) failed and should not be cited as working.**
  Its binary form predicts "steerable" for every type tested, so its 7/7
  agreement equals the best constant predictor's. It is better described as
  untested than refuted: the transition-selection rule ranks by population
  support, which correlates with being easy, so the test set contained no
  genuine failures.
- **T8's pre-registered 15 deg dichotomy does not resolve** — the agreement CI
  [14.75, 15.21] straddles the line. The informative comparison is against the
  54.65 deg permutation null, not the threshold.
- **T12's "wasted capacity" is an inference, not a measurement of harm.**
  Nothing here compares reconstruction quality against a
  symmetry-canonicalised baseline; the claim rests on the variance share the
  ordering direction occupies.
