# Over-idealisation: what it actually is, and where it comes from

Branch `latent-knob`. Follows `EXPLORATORY-audit.md`, which identified
"distributional over-idealisation" as LD1's dominant deficiency. This round
audited that claim's implementation, eliminated its confounders, located its
mechanism, and measured its consequences.

**The headline changed under scrutiny.** The audit's framing -- LD1
over-segregates hydrophobic residues -- survives as an observation but is the
wrong description of the phenomenon. The real finding is narrower in mechanism
and broader in scope:

> LD1 selectively drops the **rare tail of the joint (residue type x burial)
> distribution, graded by that tail's frequency in training**
> (Spearman rho = +0.821, p = 0.0001, bootstrap [+0.501, +0.963], n = 17 types).
> Surface-exposed hydrophobic residues are the rarest and most functionally
> consequential case, so LD1-generated proteins almost entirely lack the
> surface hydrophobic patches that interfaces and ligand pockets are built
> from: **0.39 patches of >= 3 residues per protein vs 2.06 (crystal) and
> 3.09 (AFDB)**.

---

## 1. The implementation audit came first (29 checks, `scripts/verify_audit.py`)

Per the brief, nothing new was run until the existing results were
independently reproduced. The script exits non-zero on any failure.

Two checks failed on the first run. **Both were bugs in the test, not the
code**, and establishing that mattered more than the fix:

| failure | diagnosis |
|---|---|
| my hand-written chi1 disagreed with `laprot.features.chi_angles` by up to 180 deg | **my formula was wrong.** I projected onto the wrong vector, mixing two conventions. The corrected Praxeolitic form agrees to **0.000e+00 deg over 638 residues**. laprot's own six constructed-angle tests pass exactly. |
| isolated LEU gave RSA 1.422 against my bound of 1.35 | **my bound was wrong.** `MAX_ASA` is Tien et al. 2013 *theoretical*, measured in a Gly-X-Gly tripeptide, so a residue alone in vacuum legitimately exceeds 1. Added an explicit check of all 20 values against the published table: **20/20 exact**. |

I also narrated the first failure incorrectly before diagnosing it: I
predicted a constant 180 deg sign flip. The measured disagreement was
mean 90.05 deg with *zero* mass at 180 deg, so the explanation I gave was
wrong even though the conclusion (laprot correct) stood.

### Key results reproduced through independent implementations

Both came out **stronger** than originally reported, which is the direction
that cannot be explained by my wanting them to hold:

| quantity | original | independent reimplementation |
|---|---|---|
| burial OR, experimental | 4.506 (mdtraj) | **4.502** (Biopython Shrake-Rupley) |
| burial OR, generated | 29.208 | **34.215** [26.1, 44.3] |
| exposed hydrophobic, composition-matched | 0.337 / 0.135 | **0.3103 / 0.1547** |
| repack H-bond destruction | -42% (untyped N/O) | **-46.7%** (explicit donor/acceptor typing) |

### Why the earlier bugs escaped, and what changed

The mis-specified coordination score was *computed correctly* and *meant the
wrong thing*. No unit test can catch that: a null reads 0.5 either way. What
caught it was a semantic control requiring natural proteins to beat the null.

So every metric now carries a **known-sign biological control** whose
direction is fixed in advance from biology, not from construction:

- inflating a structure 1.5x must raise exposed-hydrophobic fraction:
  0.194 -> **1.000**
- shuffling the sequence onto a fixed structure must collapse the burial odds
  ratio toward 1: 11.45 -> **1.06** (1.0 is the correct no-association value)

### Confirmed limitation found by the audit

Pi-periodic chi2 (ASP/PHE/TYR) *is* folded into [-90, 90), so 180 deg is
unreachable and the chi2 well binning sits on a distorted space. Applied
identically to every arm, so comparisons stand, but **absolute chi2 well
frequencies in `EXPLORATORY-audit.md` are not meaningful.**

---

## 2. The mechanism is NOT latent concentration (refuted)

The obvious hypothesis, and the one the brief warned against assuming: LD1's
flow concentrates the latent distribution, so decoded side chains are
idealised. `scripts/diag_latent_concentration.py` tests it on within-type
covariance, with an equal-n subsample gate and a calibration control.

**The estimator is calibrated**: artificially contracting encoded latents 0.5x
about each type mean reads dlog = -1.4009 [-1.4666, -1.3342], sd ratio
**0.496**, against the predicted -1.3863 / 0.500. It would have detected real
contraction.

| arm | mean log eigenvalue | sd ratio vs crystal |
|---|---|---|
| encoded_crystal | -1.7372 | -- |
| encoded_afdb (**LD1's training distribution**) | -2.0180 | 0.869 |
| generated | -2.0533 | **0.854** |

Generated vs AFDB is dlog = -0.035, **sd ratio ~0.98**. The flow adds ~2%
contraction; essentially all the narrowing relative to crystals is already
present in AFDB.

**Pre-registered gate G1 fails** -- it required encoded AFDB and encoded
crystal to agree with each other far better than either agrees with generated.
They do not. So this comparison measures *dataset difference*, not model
behaviour, and counter-hypothesis C1 is supported. **Latent spread is not the
mechanism.**

This also shows why the metric mattered: my test measured spread *within*
residue type and could not have detected the real defect, which is a shift in
*which* type appears at *which* burial -- a conditional-distribution error, not
a variance collapse.

---

## 3. It is an assignment failure, not a backbone failure

`scripts/diag_burial_decomposition.py` splits the odds ratio into a
**backbone term** (how many buried sites the fold offers; RSA alone, no
sequence) and an **assignment term** (P(hydrophobic | RSA bin); conditions the
backbone out), then transplants one arm's curve onto the other's profile.

| burial profile | assignment curve | OR |
|---|---|---|
| experimental | experimental | 3.792 |
| experimental | **generated** | **14.235** |
| generated | **experimental** | **4.077** |
| generated | generated | 16.011 |

**Assignment carries ~89% of the effect; the backbone profile ~7%.** There is
a modest real backbone contribution (generated bimodality 2.313 vs 2.006 /
2.044; fraction at RSA < 0.05 is 0.252 vs 0.212 / 0.142), but it is not the
story.

And the assignment curve localises the defect to **the surface, not the core**:

| RSA bin | experimental | afdb | generated |
|---|---|---|---|
| 0.00-0.05 (core) | 0.708 | 0.742 | 0.787 |
| 0.25-0.35 | 0.305 | 0.341 | **0.147** |
| 0.35-0.50 | 0.254 | 0.334 | **0.091** |
| 0.50-0.70 | 0.248 | 0.279 | **0.065** |
| 0.70-1.01 | 0.276 | 0.295 | **0.100** |

The core is mildly *over*-packed. The surface is 3-4x depleted. Critically,
`ae_recon`'s curve is **normal** (0.258 at 0.35-0.50 vs experimental 0.254):
given real latents the decoder behaves correctly, so this arises in generation.

---

## 4. The general law: suppression tracks training rarity

For each residue type, how often is it surface-exposed (RSA > 0.5) in AFDB,
and what fraction of that does LD1 retain?

| rarest on surface in training | retention | commonest | retention |
|---|---|---|---|
| VAL (0.137) | **0.028** | LYS (0.529) | 0.751 |
| ILE (0.135) | **0.054** | ARG (0.424) | 0.747 |
| LEU (0.141) | **0.064** | GLU (0.397) | 0.839 |
| PHE (0.148) | **0.045** | GLY (0.296) | 0.839 |
| TYR (0.180) | **0.044** | ASN (0.341) | 0.613 |

**Spearman(training surface frequency, retention) = +0.821, p = 0.0001,
bootstrap [+0.501, +0.963], n = 17.**

This answers the brief's question directly: **rare configurations are
suppressed in proportion to their training frequency.** That is the classic
mode-dropping signature, and it reframes the finding -- over-idealisation is
not about hydrophobicity, it is about the rare tail. Hydrophobic surface
exposure is simply the rarest and most consequential instance.

### Alternative explanations tested and rejected

| alternative | test | result |
|---|---|---|
| it is a count/composition artifact | normalise by each arm's own hydrophobic fraction | surface ratio 0.190 vs 0.590 / 0.649 -- **3.1-3.4x deficit survives** |
| rarity is confounded with hydrophobicity | compute rho within each class separately | non-hydrophobic **rho = +0.697** (p = 0.025); hydrophobic **rho = +0.786** (p = 0.036) -- holds in both |
| driven by a few special types | per-type table | broad: VAL/LEU/ILE/PHE/ALA all 6-30x; PRO mild (1.4x); **MET runs the other way** (0.398 vs 0.097) |
| regression to the mean in the ratio | direction check | a constant or noisy surface rate would give **negative** rho; observed is strongly positive |
| missing atoms undercount contacts | independent completeness check | crystals **99.70%**, AFDB **100.00%** complete -- and AFDB is complete yet has *fewer* hydrophobic contacts than generated |
| wrong reference distribution / crystal interfaces | AFDB monomer control | AFDB agrees with crystals on every assignment bin; generated differs from **both** |

---

## 5. Practical significance: the patches are gone

`scripts/diag_hydrophobic_patches.py`. Patch = single-linkage cluster of
exposed (RSA >= 0.25) hydrophobic residues, CB-CB <= 8 A -- thresholds already
fixed in the pre-registration.

| metric | experimental | afdb | generated |
|---|---|---|---|
| exposed hydrophobic residues | 21.4 | 28.9 | **7.2** |
| largest patch | 5.26 | 8.68 | **2.29** |
| **patches of >= 3 residues** | 2.06 | 3.09 | **0.39** |
| **exposed hydrophobic SASA (A^2)** | 1720 | 2617 | **592** |
| largest patch / exposed-hyd residue | 0.2545 | 0.3030 | **0.3484** |

**Validity gate passes for every arm**: real beats a shuffle that preserves
exposed-hydrophobic count and burial profile while destroying clustering
(+0.547, +1.891, +0.285), so the metric sees clustering, not composition.

The last row is the mechanistic punchline: **generated's normalised ratio is
higher than natural.** The few exposed hydrophobics LD1 places cluster
perfectly well. The patch deficit is **purely a count deficit, not a placement
deficit** -- which is what makes it a tractable target rather than a diffuse
quality problem.

Most generated proteins have **no** >= 3-residue surface hydrophobic patch at
all (mean 0.39), against 2.06 and 3.09. Those patches are the structural basis
of protein-protein interfaces, ligand pockets and oligomerisation surfaces.

### Literature position

Mode collapse and diversity loss in protein generators are known concerns, and
de novo designs are documented as "more homogeneous than naturally occurring
proteins within a protein family"
([bioRxiv 2020.03.23.003913](https://www.biorxiv.org/content/10.1101/2020.03.23.003913v1.full)),
with diversity regularisers proposed at the embedding level
([ProteinZero, arXiv 2506.07459](https://arxiv.org/pdf/2506.07459)) and
diversity motivated as reaching different regions of structural space
([an all-atom protein generative model, PNAS](https://www.pnas.org/doi/10.1073/pnas.2311500121)).
A targeted search found **no prior work treating idealised protein surfaces or
surface-hydrophobic suppression as a generative failure mode**, nor the
rarity-graded form of it. That is where this sits.


---

## 5b. The mechanism: a late-trajectory phenomenon (`scripts/exp_mechanism.py`)

Three one-variable interventions. Primary metric throughout is
`surf_ratio` = P(hydrophobic | RSA > 0.5) / the arm's own overall hydrophobic
fraction, i.e. composition-normalised. **References: experimental 0.590,
AFDB 0.649, cached bank 0.190.**

**Gate G1 passes**: freshly generated 400-step samples read
0.1852 [0.1223, 0.2514] against the cached bank's 0.1900 [0.1524, 0.2319], so
the new runs are comparable to everything above.

### A. Integration step count -- and the trap in reading it

| nsteps | surf_ratio | P(hyd\|surf) | patches >= 3 | CA-CA sd | clashes/res |
|---|---|---|---|---|---|
| 25 | 1.029 [0.999, 1.050] | 0.424 | 5.63 | 6.290 | 1.64 |
| 50 | 1.255 [0.823, 1.730] | 0.232 | 1.88 | 1.458 | 5.20 |
| 100 | 0.444 [0.290, 0.608] | 0.157 | 1.63 | 1.074 | 2.33 |
| **200** | **0.183 [0.075, 0.312]** | 0.068 | 0.00 | **0.019** | **0.038** |
| **400** | **0.228 [0.141, 0.325]** | 0.087 | 0.75 | **0.042** | **0.027** |

The naive reading -- "the deficit grows with integration, so fewer steps fixes
it" -- is wrong, and the geometry columns are why. **25-step samples have
23.2 A between consecutive CA atoms.** They are unstructured noise, not
proteins; 50- and 100-step samples have 89% and 87% of CA-CA bonds off by
> 0.2 A and 5.2 / 2.3 clashes per residue. Their surf_ratio ~ 1.0 means only
that hydrophobics sit on the surface at their bulk rate, which is what
*random* assignment gives.

Only nsteps >= 200 produces valid geometry (CA-CA sd 0.019 / 0.042,
Rg/L^0.38 2.14 / 2.13 against a ~2.2 reference). **Within that valid regime
the deficit is fully present and flat: 0.183 vs 0.228, indistinguishable.**
That is the finding -- discretisation error is refuted, not confirmed, and
reducing step count is categorically not a fix.

### B. Seeds (nsteps = 400)

0.228 / 0.197 / 0.131 across seeds 0/1/2, pooled 0.185 [0.122, 0.251]. Real
between-run spread, all far below natural 0.590. The finding does not rest on
one unlucky bank.

### C. When it emerges, via the integration hook

| t | 0.00 | 0.40 | 0.50 | 0.65 | **0.80** | 0.90 | 0.95 |
|---|---|---|---|---|---|---|---|
| surf_ratio | 1.098 | 1.360 | 1.102 | 0.862 | **0.295** | 0.212 | 0.218 |
| overall hyd | 0.433 | 0.261 | 0.295 | 0.361 | 0.382 | 0.378 | 0.377 |

**The deficit appears abruptly between t ~ 0.65 and t ~ 0.80**, then settles
at ~0.21. Before t = 0.65 there is no burial-hydrophobicity relationship at
all. So over-idealisation is produced by the **final ~20-35% of the
trajectory**, the contraction onto the data manifold -- not by the latent
prior, not by the solver, not by the autoencoder.

Snapshots before t = 0.30 are sparse or absent because the decoded states
failed the >= 10-exposed-residue gate, exactly as the pre-registered caveat
anticipated: a mid-trajectory x_t is not a sample, and decoding it is
off-distribution for AE1. The trend is readable; small-t absolutes are not.

### The residual confound, stated

Valid geometry and over-segregation emerge in the *same* phase of the
trajectory, so these interventions alone cannot fully separate "the terminal
contraction causes the deficit" from "any sample with realistic compact
geometry shows the deficit." The burial decomposition argues for the first
reading -- compactness per se buys only ~7% of the odds ratio -- but a
compactness-matched intervention would be needed to close it properly.

---

## 6. Conclusions, separated as the brief requires

### Confirmed
1. Suppression of the rare (type x burial) tail, graded by training frequency:
   rho = +0.821, holding within both hydrophobic and polar classes separately.
2. The surface-hydrophobic deficit is real and survives composition
   normalisation (3.1-3.4x), residue-type decomposition, the AFDB-monomer
   control, and independent SASA reimplementation.
3. It is an **assignment** phenomenon (~89%), not a backbone one (~7%).
4. It is **absent from the autoencoder**: `ae_recon` matches experimental on
   every assignment bin. It arises in generation.
5. Practically consequential: 5.3-8x fewer >= 3-residue surface hydrophobic
   patches; 2.9-4.4x less exposed hydrophobic SASA.
6. The deficit is a **count** deficit; clustering of what remains is normal or
   better.
7. **It is not discretisation error.** Within the regime that produces valid
   geometry (nsteps >= 200) the deficit is present and flat: 0.183 vs 0.228.
   Lower step counts give surf_ratio ~ 1.0 only because they give noise --
   CA-CA 23.2 A at 25 steps. Fewer steps is not a fix.
8. **It emerges late**, between t ~ 0.65 and t ~ 0.80 of the trajectory, during
   the contraction onto the data manifold.
9. Robust across seeds (0.228 / 0.197 / 0.131), and the cached bank was **not
   implicitly filtered** -- `scripts/knob_sample.py` stores every sample
   unconditionally, with no quality threshold or rejection step.

### Refuted
1. **Latent concentration as the mechanism.** Generated latents are ~2%
   narrower than encodings of the training distribution; gate G1 failed; the
   estimator was calibrated against a known 0.5x contraction and passed.
2. **"Over-idealisation" as a core-packing or general-smoothness story.** The
   core is mildly over-packed, not idealised; the defect is on the surface.
3. The earlier framing that LD1 "over-segregates hydrophobics" -- directionally
   right, mechanistically wrong. It under-produces surface hydrophobics.
4. **Coarse-solver / discretisation error as the cause** (intervention A,
   read together with the geometry controls).

### Suggestive
1. A modest genuine backbone contribution (bimodality 2.313 vs 2.006/2.044;
   RSA < 0.05 fraction 0.252 vs 0.212/0.142), worth ~7% of the odds ratio.
2. CYS and TRP fall below 30 residues in the entire generated set, hinting at
   outright type-level dropping, but underpowered as measured.
3. MET is *over*-exposed (0.398 vs 0.097/0.310), the one clear exception to the
   rarity law and unexplained.

### Inconclusive
1. Whether catalytic/binding-site geometry specifically is affected beyond the
   patch statistics, which are a proxy for interface capability rather than a
   measurement of function.
2. Whether the terminal contraction *causes* the deficit or merely coincides
   with the emergence of compact geometry (see 5b, residual confound). The
   backbone decomposition favours causation by the contraction, but the
   interventions run here cannot settle it.
3. Whether LD1's surfaces resemble those of **human de novo designs**, which
   are themselves documented as idealised. This does not affect the finding --
   LD1 differs from AFDB, its own training distribution, which is the correct
   reference -- but it would say whether "over-idealisation" is a shared
   property of design-space structures.

### Not done, deliberately
No correction method. The brief forbids it until the problem is established,
and the honest state is that the *mechanism* is localised but not yet
identified. Note also that the obvious fix is blocked by an earlier result:
repacking cannot help, because it holds residue identity fixed, and a count
deficit in identities is exactly what this is.

---

## 7. Limits

- 80 generated, 90 crystal, 90 AFDB proteins for the main arms. Sampling
  settings are no longer unexamined (5b: five step counts, three seeds), but
  the intervention arms are only n = 8 proteins at L = 128 each, so their CIs
  are wide. Temperature and guidance strength were **not** swept.
- All burial figures use monomer SASA. Real crystal surfaces include interface
  residues; the AFDB monomer control addresses this and agrees with crystals,
  but AFDB predictions are themselves models.
- `MAX_ASA` is the Tien et al. theoretical Gly-X-Gly scale, so RSA > 1 occurs
  legitimately and "RSA > 0.5" means exposed on that scale, not an absolute.
- Patch thresholds (RSA >= 0.25, CB-CB <= 8 A) were pre-registered, but no
  sensitivity sweep was run over them.
- The rarity correlation rests on 17 residue types, i.e. 17 points.
