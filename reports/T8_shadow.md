# T8 — Shadow-atom readout: is conformation type-agnostic at the coordinate head?

**Inputs** `results/shadow.parquet` (30,445 rows), `results/shadow_meta.json`.
**Set** 3,389 leucines from 200 chains (the full T1 set), plus 12,000 sampled
residues of other types for the step-4 diagnostic.
**Direction for step 5** `d_raw_mean:tp->mt`, canonical frame, n_src = 571,
n_dst = 1,245, operating dose α = 4.92 (T3's headline).
**Seed** 0. **Checkpoint** `AE1_ucond_512.ckpt`, SHA-256 `898da17022cd…`.

---

## Step 1 — The gate passed

The task is only well posed if the coordinate head emits all 37 slots before
any residue-type masking. It does. In
`vendor/la-proteina/proteinfoundation/partial_autoencoder/decoder.py:164-171`,

```python
logits_out    = self.logit_linear(seqs)   * mask[..., None]   # [b, n, 20]
coors_flat_nm = self.struct_linear(seqs)  * mask[..., None]   # [b, n, 37*3]
```

the `mask` applied to the coordinates is the **residue** mask `[b, n]`, not an
atom mask. `atom_mask` is computed separately at lines 186-190 from
`argmax(logits_out)` and is never applied to `coors_nm`.

Verified numerically against the live model rather than inferred from the
source:

| check | result |
|---|---|
| coordinate head emits `[L, 37, 3]`, all finite | **yes** |
| slots absent from the decoded residue are still populated (non-zero) | **yes**, 6,025 of them |
| native-type slots identical to the masked `decode` path | **yes**, max abs diff `0.0` |
| forcing a different sequence changes a coordinate | **no**, max abs diff `0.0` |

The last row is the one that matters most: coordinates are bit-identical under
a forced sequence that differs from the decoded one at every position, so
identity provably does not enter the coordinate head. That is the same fact
Part A used for its forced-sequence ablation, re-established here as a
precondition rather than cited.

---

## Steps 2–3 — Headline: the slots agree far better than chance, and the
## pre-registered line does not resolve

atom37 gives the γ position of different residue types different slots. Five
are emitted from one latent at the same time and are free to disagree:

| slot | residue types reading χ1 from it |
|---|---|
| CG | LEU, MET, PHE, TYR, TRP, HIS, ASP, ASN, GLU, GLN, LYS, ARG, PRO |
| CG1 | VAL, ILE |
| OG | SER |
| OG1 | THR |
| SG | CYS |

Spread is computed across **slots**, not across types. Thirteen types share CG,
so counting them separately would weight one slot thirteen times and
manufacture agreement out of nothing. That caps the number of independent χ1
estimates at five.

**Result.** Across-slot circular standard deviation of shadow χ1, per leucine,
n = 3,389:

| quantity | value |
|---|---|
| median | **14.95°** |
| chain-level bootstrap 95% CI (2,000 replicates) | **[14.75°, 15.21°]** |
| IQR | [10.7°, 20.5°] |
| fraction below the 15° line | 0.504 |
| permutation null (median) | 54.65° ± 0.23° |
| **z against the null** | **−171.5** |
| permutation p | < 1 × 10⁻⁴ |

**The pre-registered dichotomy does not resolve, and that has to be said
plainly.** The plan fixed a 15° line in advance and the measurement landed on
it: median 14.95°, CI [14.75, 15.21], 50.4% of residues on each side. Reading
"median < 15° ⇒ type-agnostic" off that would be reporting the third decimal
place of a threshold chosen for roundness. The dichotomy as posed is a
coin-flip here.

**What does resolve is the comparison to the null.** The null permutes each
slot's χ1 across residues independently, preserving every slot's marginal χ1
distribution and its radius exactly while destroying any per-residue agreement.
It gives 54.65° ± 0.23°. The observed 14.95° is 171 standard deviations below
it. So the slots are emphatically not independent — they encode one shared
direction — while also being far from identical.

That null is necessary and not decorative. The shadow slots sit only 0.86 Å
apart on average and 0.86–1.52 Å from CB, so a sceptic could reasonably ask
whether their χ1 values agree merely because they are crowded into the same
small region near the backbone. The null rules that out.

**Pairwise structure.** Agreement is uneven and the pattern is chemical, not
random:

| pair | circular mean offset | circular SD |
|---|---|---|
| CG \| SG | −0.92° | **13.48°** |
| CG \| CG1 | −4.44° | **13.78°** |
| CG \| OG1 | −13.57° | 20.96° |
| CG1 \| OG1 | −9.00° | 21.64° |
| CG \| OG | +3.72° | **37.69°** |
| CG1 \| OG | +8.08° | 41.71° |

The carbon and sulphur slots track each other tightly (SD ≈ 13.5°); the
oxygen slots are the noisy ones (SD up to 41.7°). Offsets are small
(≤ 17°), so this is genuine per-residue agreement and not agreement up to a
fixed rotation — a distinction worth separating, because a constant offset
would also be produced by a single generic γ rendered into each slot with
slot-specific geometry, which is a much weaker claim.

Against the **native** χ1 of the real residue, the slot that belongs to the
decoded type is almost exact and the shadows degrade in the same order:

| slot | MAE vs native χ1 |
|---|---|
| CG (native for LEU) | **2.9°** |
| SG | 11.2° |
| CG1 | 12.6° |
| OG1 | 20.8° |
| OG | 30.0° |

---

## Step 4 — The bond-length diagnostic: type-specific for the decoded type's
## own slot, shrunk for every other

The plan offered two outcomes: each slot at its own Engh–Huber radius (type
information reaches the coordinates) or all slots at a common radius (the head
places a generic γ). **Neither happened.** The split is along a line the plan
did not anticipate, and it is sharp.

Ideals are derived from the vendored Engh–Huber table, not hand-copied — an
earlier draft had them typed in and they had drifted by up to 0.015 Å, most of
a standard deviation for the tighter bonds.

**The slot belonging to the decoded residue type is placed correctly:**

| slot | observed | Engh–Huber ideal | z | n |
|---|---|---|---|---|
| CG | 1.515 Å | 1.510 Å | **+0.20** | 4,942 |
| CG1 | 1.520 Å | 1.530 Å | **−0.41** | 445 |
| OG | 1.409 Å | 1.418 Å | **−0.69** | 187 |
| OG1 | 1.423 Å | 1.428 Å | **−0.26** | 176 |
| SG | 1.791 Å | 1.812 Å | **−1.29** | 39 |

Every one within 1.3 standard deviations, across a 0.40 Å range of bond
lengths from OG to SG. The trunk does recover the residue type from the latent
and does place that type's γ at its own covalent radius — including the C–O and
C–S bonds, which it was never told about except through z.

**Every other slot is pulled in toward the backbone:**

| slot | observed | ideal | observed / ideal | z | n |
|---|---|---|---|---|---|
| CG (on non-CG types) | 0.827 Å | 1.510 Å | **0.55** | −27.7 | 847 |
| CG1 | 0.980 Å | 1.530 Å | **0.64** | −22.4 | 5,344 |
| OG1 | 0.957 Å | 1.428 Å | **0.67** | −23.6 | 5,613 |
| SG | 1.164 Å | 1.812 Å | **0.64** | −40.5 | 5,750 |
| OG | 1.071 Å | 1.418 Å | **0.76** | −26.7 | 5,602 |

Mean shadow shrinkage 0.65. This is what a conditional-mean decoder with an
atom-masked training loss does: a slot the model believes is empty receives no
gradient except what leaks through shared weights, so it regresses toward a
small-norm default, which after the Cα offset means a position part-way from CB
back toward Cα.

Pooling the two populations would have been a serious error — it would average
a correct measurement with a meaningless one and conclude the head is mediocre
at geometry, when it is in fact excellent at the only geometry it was trained
on. Note also that CG appears in both tables: on a residue whose decoded type
has no CG it is itself a shadow and is shrunk to 0.55, so the effect is about
whether the slot is *occupied*, not about which slot it is.

**Resolving power, stated rather than averaged away.** The diagnostic has very
different power per pair. SG's ideal sits 0.302 Å from CG's and OG's 0.092 Å,
both far above the ~0.025 Å within-type standard deviation, so those
comparisons are decisive. CG1's sits 0.020 Å from CG's, below it, so that pair
can never be resolved whatever the data. OG versus OG1 is 0.010 Å and likewise
unresolvable.

**Taken with step 3, the answer to T8 is a split one: the conformational
*direction* is shared across slots, the covalent *radius* is not.** The head
encodes one γ direction from the latent and renders it into every slot, but
gives a chemically correct bond length only to the slot it believes is
occupied. Identity selects which atoms are rendered faithfully; the geometry
they are rendered *at* is shared.

---

## Step 5 — Steering cross-check: one direction moves every slot together

Repeating the readout on T3's edited latents at the operating dose
(α = 4.92, canonical frame, 150 residues, direction `d_raw_mean:tp->mt` fitted
on **leucine only**):

| slot | mean χ1 shift | SD | fraction moved > 60° |
|---|---|---|---|
| CG | +10.03° | 60.92° | 0.320 |
| CG1 | +12.32° | 67.73° | 0.327 |
| OG | +8.46° | 52.11° | 0.253 |
| OG1 | +14.71° | 68.68° | 0.333 |
| SG | +11.96° | 53.82° | 0.267 |

Every slot moves in concert — same sign, same order of magnitude, and the
fraction crossing 60° is 0.25–0.33 for all five. The leucine-fitted direction
does not merely move leucine's CG; it moves the γ position that SER, THR, CYS,
VAL and ILE would read, by a comparable amount, without any refitting.

**Against T6's per-type fits.** T6 fitted VAL and MET separately and obtained
joint success 0.515 and 0.948. The shadow result says the *geometric* part of
that transfers for free: one direction shifts every slot's χ1. What it does not
say is that steering would succeed for those types, because success requires
identity to survive as well, and that is a property of the identity head rather
than the coordinate head. The gap between "the atoms move" (shared) and "the
edit succeeds" (type-dependent, 0.515 vs 0.948) is exactly the gap T10's
steerability law is built to explain.

---

## What this task establishes

1. The gate holds exactly: coordinates are provably independent of the identity
   head (bit-identical under a forced sequence), so shadow atoms are a real
   readout and not an artefact.
2. Conformational **direction** is encoded type-agnostically: across-slot χ1
   agreement is 14.95° against a 54.65° null, z = −171.
3. The plan's 15° line does **not** decide the question — the CI straddles it —
   and the informative statement is the null comparison, not the threshold.
4. Covalent **radius** is type-specific only for the decoded type's own slot
   (all five within |z| ≤ 1.3); shadow slots are shrunk to 0.65 of ideal.
5. One leucine-fitted direction shifts all five slots' χ1 together, so the
   conformational part of steering is shared across types even though steering
   success is not.

## Limitations

- Thirteen types read χ1 from CG, so the shadow readout cannot distinguish
  them; there are five independent χ1 estimates, not twenty. Nothing here
  speaks to differences *within* the CG group.
- Shadow radii are outside the range the model ever trained on, so the shadow
  χ1 values are extrapolations. Their agreement is a statement about the trunk's
  shared representation, not evidence that any shadow position is physically
  meaningful.
- SG's native-slot population is 39 residues (cysteine is rare and often
  disulphide-bonded); its z = −1.29 is the weakest of the five.
- Step 5 uses one direction and one dose on 150 residues. It shows the slots
  move together; it does not map the dose–response per slot.
- Everything here is one checkpoint in one frame, and inherits Part A's
  out-of-distribution caveat: the model was trained on AFDB predictions and is
  evaluated here on X-ray structures.
