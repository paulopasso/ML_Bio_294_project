# T2 — probes, the null-space question, and the edit directions

`scripts/t2_probes.py` (+ `scripts/t2_identity_canon.py`), seed 0.
Artefacts: `results/probes/metrics.json`, `results/probes/directions.json`
(420 directions), `results/probes/chain_split.json`,
`results/probes/stratum_directions_{global,canonical}.json`.

**Latent source: the encoder posterior `mean`.** Upstream's own AE inference
path uses the *sample* (`autoencoder.py:807-815`), so T5 step 5 repeats a
reduced sweep on `z_latent`; that check is a faithfulness test as much as a
robustness test. Both variants were cached in T1.

**Chain-level split, fixed before anything was fitted:** 121 fit chains
(3,968 residues) / 79 test chains (2,664). Directions are fitted on the fit
chains only, so **T3's headline rate is already an out-of-domain transfer
result**, not an in-sample one. T6 compares the two by steering both splits.

## Two framings of the same latent

Everything below is reported twice, because Part A of this project measured
that this latent is frame-entangled: re-encoding a protein after a global
rotation moves `z` by ~87% of its own norm, and no rotation-invariant linear
subspace of `z` exists. A direction fitted in one global orientation therefore
need not mean anything in another.

- **global** — the latent as the encoder produced it, in whatever orientation
  the deposited structure happens to be in. This is the literal reading of the
  plan.
- **canonical** — the protein re-encoded so the target residue has the
  identity backbone frame, and that residue's latent read there. One encoder
  pass per residue.

## 1. The rotamer probe

Multinomial logistic regression on the 8-dim latent → joint (χ1, χ2) rotamer
class, 6 classes including `outlier`, grouped 5-fold CV **split by chain**,
2,001 leucines in 121 fit chains. Class counts: mt 1,245, tp 571, mp 62,
outlier 60, tt 45, pp 18.

| | accuracy | balanced accuracy | mt | tp | tt | mp | pp | outlier |
|---|---|---|---|---|---|---|---|---|
| majority baseline | 0.622 | 0.167 | — | — | — | — | — | — |
| shuffled labels (10 perms) | — | 0.167 ± 0.000 | — | — | — | — | — | — |
| **global, linear** | 0.635 | **0.183** | 0.982 | 0.081 | 0.000 | 0.016 | 0.000 | 0.017 |
| global, MLP (64 hidden) | 0.699 | 0.286 | 0.901 | 0.447 | 0.044 | 0.226 | 0.000 | 0.100 |
| **canonical, linear** | 0.983 | **0.909** | 1.000 | 0.995 | 0.978 | 1.000 | 1.000 | 0.483 |
| canonical, MLP | 0.989 | 0.942 | 0.999 | 0.998 | 0.956 | 0.984 | 1.000 | 0.717 |

Three readings, in order of importance:

1. **In the global frame the rotamer class is not linearly accessible at all.**
   Balanced accuracy 0.183 against a majority baseline of 0.167 and shuffled
   labels at 0.167 ± 0.000. The per-class recalls say what the aggregate hides:
   the probe predicts mt (recall 0.982) and essentially nothing else — tp 0.081,
   tt and pp exactly 0. It has learned the class prior, not the latent.
2. **In the canonical frame it is almost perfectly linearly accessible**, and
   the linear–MLP gap is **0.033** — so the information is genuinely arranged
   linearly rather than merely present. In the global frame that gap is 0.104,
   i.e. three times larger on a far smaller total: there, nonlinearity is the
   only route to what little is readable.
3. The one class the canonical probe cannot read is **`outlier`** (recall
   0.483 linear, 0.717 MLP). That is the expected answer for a label defined
   as "in no well" rather than as a state, and it matches T1's finding that
   the decoder itself round-trips `outlier` at only 0.681.

The same pattern holds for the other residue types (linear probes, fit split):

| | global acc / bal | canonical acc / bal | n |
|---|---|---|---|
| VAL (3-state χ1) | 0.892 / 0.489 | **0.997 / 0.750** | 1,625 |
| MET (5-class χ1χ2) | 0.322 / 0.196 | **0.968 / 0.923** | 342 |

## 2. The identity probe

Multinomial logistic regression → 20 amino-acid classes.

| frame | n | accuracy |
|---|---|---|
| global (every residue of every fit chain) | 42,459 | **0.9943** |
| canonical (2,400 residues, 20 types, 60 chains, ≥25 per class) | 2,400 | **0.9862** |

Identity is read almost perfectly from 8 numbers in *either* frame — as Part A
found, and as expected: identity is a frame-independent property, so it does
not need the frame removed to become linear. The canonical-frame sample is
smaller because it costs one encoder pass per residue
(`scripts/t2_identity_canon.py`), which is why it was built as a separate
20-type sample rather than taken from T1's cache.

## 3. The null space is empty — the plan's degenerate case

The rows that constrain an identity-preserving edit are the 19 logit contrasts
`w_LEU − w_other`, not `W_id` itself: an edit is identity-preserving exactly
when it leaves every margin between LEU and a competitor unchanged.

| frame | latent dim | contrasts | rank | **null dim** | singular values |
|---|---|---|---|---|---|
| global | 8 | 19 | **8** | **0** | 54.9, 22.1, 16.3, 12.2, 8.7, 3.9, 2.5, 1.64 |
| canonical | 8 | 19 | **8** | **0** | 27.3, 11.6, 8.3, 7.7, 4.9, 2.8, 2.1, 0.98 |

**Stated plainly, as the plan requires: the null space has dimension 0 in both
frames.** The 19 identity contrasts span all eight latent dimensions, and not
marginally — the smallest singular value is 1.6–3% of the largest, so the rank
is 8 even at a 1% tolerance (at a 10% tolerance it is 5 global, 6 canonical).

So **identity and conformation are not separable by a linear projection in
this latent.** There exists no direction, anywhere in R⁸, that moves a side
chain while leaving every amino-acid logit margin exactly untouched. This is
not a limitation of the fitting procedure; it is a counting fact about 19
constraints in 8 dimensions, and it is the architecture's doing: the decoder
factorizes as `p(s | x_Cα, z) · p(x_¬Cα | x_Cα, z)` with *the same* 8 dims
feeding both heads.

`d_orth` therefore does not exist and **no orthogonality is claimed anywhere
in this project**. T3 proceeds with the soft-constrained variant, exactly as
the plan's contingency specifies.

It is worth being precise about what this does and does not forbid. It forbids
*exact* linear identity invariance. It says nothing about whether a direction
can keep the margin large enough that the argmax never changes — the margins
start at a mean of 16.5 logits (T1), so there is room. That is an empirical
question, and it is what T3 measures.

## 4. The directions

420 in total: for each (residue type, frame, ordered class pair) with ≥25
examples on each side, four families.

| family | definition | count |
|---|---|---|
| `d_raw_mean` | difference of class-conditional latent means | 96 |
| `d_raw_logit` | difference of multinomial-logistic weight rows | 40 |
| `d_orth` | projection onto the identity null space | **0 — the null space is empty** |
| `d_soft_w` | `(w·AᵀA + I)⁻¹ g`, normalised | 284 |

All unit L2 norm. `d_soft` has a closed form: maximising the rotamer-logit
gain `g·d` under an L2 penalty `w‖Ad‖²` on the predicted identity-logit change
gives `d ∝ (w·AᵀA + I)⁻¹g`. As `w → 0` this recovers `d_raw_logit`, and as
`w → ∞` it recovers the null-space projection — so the penalty sweep
interpolates exactly between the two alternatives the plan names, and the
whole sweep is kept.

### What the penalty buys, and what it costs (LEU, canonical, mt↔tp)

| direction | ‖A d‖ (predicted identity-logit change) | relative to raw | cos with the raw rotamer direction |
|---|---|---|---|
| `d_raw_logit` | 19.70 | 1.000 | 1.000 |
| `d_soft_0.1` | 4.20 | 0.213 | 0.628 |
| `d_soft_1` | 2.73 | 0.139 | 0.449 |
| `d_soft_10` | 2.09 | 0.106 | 0.351 |
| `d_soft_100` | 2.00 | **0.102** | 0.336 |

The penalty cuts the predicted identity disturbance by about **10×** and then
**saturates at a floor of ≈2.0** — it cannot reach zero, which is the
null-space result showing up as a number rather than a rank. Buying that
reduction costs alignment with the conformational axis: the cosine with the
raw direction falls from 1.00 to 0.34. T3's job is to find out whether that
trade is worth making in decoded structures, which the logits cannot say.

### Dose unit

α is in units of `dose_scale` = the mean per-dimension standard deviation of
the fitting cloud: 0.556 (LEU canonical), 0.578 (LEU global). One scalar per
cloud, so every direction takes the **same Euclidean step at the same α** —
which is what makes T5's random control norm-matched by construction rather
than by a separate rescaling step.

Measured from the class means, the α that carries a latent from one class mean
to the other is:

| | α needed |
|---|---|
| LEU canonical | **2.5 – 5.1** |
| LEU global | **0.4 – 1.1** |
| VAL canonical / global | 2.7 – 4.9 / 0.6 – 1.8 |
| MET canonical / global | 2.1 – 4.4 / 0.5 – 0.9 |

The global-frame figure is small for a revealing reason: in that frame the
class means are barely separated at all (‖μ_dst − μ_src‖ = 0.23–0.63 against
1.4–2.8 canonical). The clouds overlap almost completely, which is the same
fact the probe reports as chance-level accuracy. "Move to the target class
mean" is a tiny move there, and a tiny move cannot flip a rotamer. The α grid
in T3 runs to 8 so that both frames are swept well past their own transition
point.

## 5. Locality: the frame, not β, was the obstacle

β = 1e-4 leaves the latent near-unregularised, so a direction can only be
expected to be locally linear. Refitting `d_raw_mean` for mt→tp inside strata
tests that directly.

| | cos with the global fit, by burial | pairwise cos across burial×SS strata |
|---|---|---|
| **global frame** | buried 0.981, intermediate **0.771**, exposed 0.836 | min **−0.491**, median 0.456, max 0.879 |
| **canonical frame** | buried 1.000, intermediate 0.999, exposed 0.997 | min **0.952**, median 0.980, max 0.999 |

In the global frame the directions are not merely unstable, they are sometimes
**anti-aligned**: one stratum pair has cosine −0.49, and the
intermediate-burial β-sheet stratum has cosine −0.098 with the global fit.
Fitting on one stratum and applying to another would actively move side chains
the wrong way.

In the canonical frame every stratum-specific direction is within 0.95 of
every other and within 0.978–0.996 of the global fit. **The direction is one
direction**, not a family of local ones.

This answers the plan's step-5 question in the direction that simplifies T3:
stratum-local directions are *not* required in the canonical frame. It also
makes a falsifiable prediction for T6 — the fit-stratum × test-stratum matrix
should be close to uniform in the canonical frame — which T6 tests rather than
assumes.

The wider reading: the instability the plan anticipated from β = 1e-4 is
really an artefact of the arbitrary global orientation, not of weak
regularisation. Remove the frame and the local-linearity worry largely
dissolves.
