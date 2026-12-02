# T12 — Symmetry degeneracy: what the encoder spends on a label with no physical content

**Inputs** `results/symmetry.parquet` (11,040 rows, 4 shards),
`results/symmetry_meta.json`.
**Set** 240 residues per (type, swap kind), canonical frame for the headline,
global frame labelled as a control. Shards stopped early once every
(type, kind) cap was filled.
**Controls** a no-op swap (GLY/ALA, nothing to exchange), an off-target swap
(swap a *different* residue, read the latent at this one), a global-frame
condition, and a shuffled-label control on every probe.
**Seed** 0. **Bootstrap** 2,000 chain-level replicates.

---

## The question

Several side chains contain atoms that are chemically indistinguishable.
Exchanging PHE's CD1 with CD2 produces the *same molecule* — the labels are a
convention of the deposited file, not a property of the protein. An encoder
that represented chemistry would be blind to the exchange.

**It is not blind. It is about as sensitive to a meaningless relabelling as it
is to a real chemical change.**

---

## Step 1 — Swap displacement

`swap_displacement = ‖z_swapped − z‖ / ‖z‖`, canonical frame, chain-level
bootstrap CIs.

| kind | type | n | median | 95% CI | cosine |
|---|---|---|---|---|---|
| **symmetric** (no chemical change) | ARG | 240 | **0.475** | [0.457, 0.497] | +0.905 |
| | TYR | 240 | **0.713** | [0.696, 0.734] | +0.768 |
| | PHE | 240 | **0.765** | [0.757, 0.779] | +0.704 |
| | GLU | 240 | **0.815** | [0.769, 0.860] | +0.663 |
| | ASP | 240 | **0.940** | [0.856, 1.013] | +0.695 |
| *asymmetric* (real change, positive control) | HIS | 240 | 0.545 | [0.530, 0.561] | +0.890 |
| | GLN | 240 | 0.786 | [0.760, 0.828] | +0.720 |
| | ASN | 240 | 0.981 | [0.855, 1.105] | +0.762 |
| *prochiral* (real change, positive control) | VAL | 240 | 0.877 | [0.843, 0.926] | +0.558 |
| | LEU | 240 | 0.918 | [0.865, 0.947] | +0.656 |
| *no-op* (negative control) | ALA | 240 | **0.0000** | [0.0000, 0.0000] | +1.000 |
| | GLY | 240 | **0.0000** | [0.0000, 0.0000] | +1.000 |

Pooled: symmetric **0.743** [0.733, 0.754], asymmetric-heteroatom 0.719
[0.684, 0.760], prochiral 0.897 [0.874, 0.920], no-op 0.000.

**The symmetric swaps and the chemically real swaps are the same size.** The
pooled symmetric median (0.743) is *higher* than the pooled heteroatom median
(0.719), and the two confidence intervals overlap. Relabelling two identical
atoms moves the latent about three-quarters of its own norm — the same
distance as converting an amide to something chemically distinct.

For scale, Part A measured that rotating the whole protein in space moves `z`
by about 0.87 of its norm. **Swapping two indistinguishable atom names costs
nearly as much latent motion as rotating the entire structure.**

### The controls

- **No-op: exactly 0.0000** for GLY and ALA, cosine exactly +1.000. The
  harness does not manufacture displacement where there is nothing to swap.
- **Off-target: 0.00000 to 0.00005 median** (max 0.024) across all three swap
  kinds. Swapping a *different* residue's atoms and reading the latent here
  produces essentially nothing. The displacement is local to the residue
  swapped, so it is **not** encoder receptive-field leakage — the single most
  important alternative explanation, and it is ruled out.
- **Global frame (control): symmetric 0.697, prochiral 1.059** — the same
  picture, so the effect is not an artefact of canonicalisation.

---

## Step 2 — Can a probe read the arbitrary ordering label?

The deposited CD1/CD2 ordering is a bookkeeping convention. A grouped-CV
linear probe, on the latent alone:

| type | n | balanced accuracy | majority | shuffled control |
|---|---|---|---|---|
| PHE | 240 | **0.880** | 0.500 | 0.495 |
| TYR | 240 | **0.787** | 0.500 | 0.470 |
| ASP | 240 | **0.772** | 0.500 | 0.492 |
| GLU | 240 | 0.486 | 0.500 | 0.499 |

Every shuffled control sits at chance, so these are real. For PHE, TYR and
ASP the latent carries the file's atom-naming convention at well above chance.
**GLU is at chance** — its χ3 periodicity leaves no readable trace.

ARG is not in this table: `ordering_label` is undefined for its NH1/NH2 pair
under the geometric convention used here, so it has no labelled rows. Its
displacement (0.475, step 1) is still measured and is the smallest of the five.

---

## Step 3 — Does the decoder reproduce the ordering?

| type | n | reproduces input ordering | flips when input flips | input balance |
|---|---|---|---|---|
| TYR | 240 | **1.000** | 0.996 | 0.53 |
| PHE | 240 | **0.996** | 0.992 | 0.57 |
| ASP | 240 | 0.958 | 0.867 | 0.67 |
| GLU | 240 | 0.904 | 0.908 | 0.58 |

The decoder is not emitting a constant: the most common output never exceeds
the input balance by much, and the "flips when input flips" column shows the
output tracks the input rather than a fixed preference. **The model
round-trips a label that carries no physical information, faithfully, in both
directions.**

---

## Step 4 — What the ordering costs, and the T9 anomaly it explains

T9 left a question open: **PHE (fiber dimension 1.999) and TYR (1.931) have
two torsions each yet sit below the χ-less floor of 2.25**, while ASP (4.626)
and GLU (4.119) — which share the π-periodic χ — sit near the top. No property
available to T9 separated them.

The variance along the ordering direction does:

| type | share of within-type variance along the ordering direction | isotropic expectation | fiber dim |
|---|---|---|---|
| TYR | **0.677** | 0.125 | 1.93 |
| PHE | **0.610** | 0.125 | 2.00 |
| GLU | 0.369 | 0.125 | 4.12 |
| ASP | 0.281 | 0.125 | 4.63 |

### Removing the circularity

That direction is fitted on the same latents whose variance it then measures,
which inflates the share. Two checks remove the problem (step 4b):

| type | \|cos(ordering dir, PC1)\| | PC1 share (unfitted) | held-out share | fiber dim | PR bound from PC1 alone |
|---|---|---|---|---|---|
| TYR | 0.979 | **0.702** | 0.670 | 1.93 | ≤ **2.03** |
| PHE | 0.929 | **0.689** | 0.617 | 2.00 | ≤ **2.11** |
| GLU | 0.944 | 0.396 | 0.124 | 4.12 | ≤ 6.36 |
| ASP | 0.852 | 0.317 | 0.279 | 4.63 | ≤ 9.96 |

**The ordering direction is essentially the principal axis** of the within-type
cloud (|cos| 0.85 to 0.98). PC1's share is computed with no reference to any
ordering label, so it is not fitted to anything. And since the participation
ratio obeys `PR ≤ 1/f₁²` for a top eigenvalue share `f₁`, PC1's share does not
merely correlate with the fiber dimension — **it bounds it**. For PHE the
bound is 2.11 and the observed value is 2.00; for TYR the bound is 2.03 and
the observed value is 1.93. **The bound is nearly saturated**, so for these
two types the fiber dimension is almost entirely determined by how much
variance sits on that one axis.

The held-out column confirms the rest. Refitting the direction on half the
labelled residues and measuring on residues that were never labelled
reproduces the share for PHE (0.617), TYR (0.670) and ASP (0.279). **GLU drops
to 0.124 — the isotropic expectation exactly** — meaning GLU's ordering
direction does not generalise at all, which is the same conclusion its
chance-level probe reached in step 2, by an independent route.

So T9's anomaly is resolved, and not by the explanation T9 rejected:

- It is **not** π-periodicity as such. ASP and GLU are π-periodic and are
  unaffected, exactly as T9's control showed.
- It is **how much of the type's within-type variance the encoder spends on
  the ordering label.** PHE and TYR spend about 70% of it on a single
  chemically meaningless axis. ASP spends 28%, GLU effectively none.

For PHE and TYR, **the single largest axis of within-type latent variation
encodes nothing about the molecule.**

---

## Step 5 — Does any Part A number need correcting?

Derived from the tables rather than asserted, then checked row by row against
the actual sweeps:

- Part A steered **LEU, MET and VAL**.
- Types with a degenerate χ (`SWAP_PERIODIC_CHI` = PHE, TYR, ASP, GLU):
  **none of the three**.
- Rotamer changes checked across all Part A sweeps: **4,007**.
- Degenerate relabels found: **0**.

**No correction to Part A is needed.** None of its reported rotamer changes
could have been a degenerate relabel, because none of the three steered types
has a torsion whose 180° rotation leaves the molecule unchanged. This is a
clean negative, and it is worth being explicit that it is a *lucky* one: the
three types Part A happened to steer are exactly the ones this failure mode
cannot touch. Had Part A steered PHE or TYR, the finding above would have put
a substantial share of its reported changes in question.

---

## What this does and does not establish

**Established.** The encoder is not invariant to exchanging chemically
indistinguishable atoms: the displacement is 0.74 of the latent norm, matching
chemically real changes (0.72 heteroatom, 0.90 prochiral), against an
off-target control of 0.00003 and a no-op control of exactly 0. The deposited
ordering convention is linearly readable at 0.88 (PHE), 0.79 (TYR), 0.77 (ASP)
against shuffled controls at chance, and the decoder round-trips it at 0.90 to
1.00. For PHE and TYR that convention occupies ~70% of within-type variance
along the principal axis, which bounds and essentially determines their fiber
dimension, resolving T9's open anomaly. Part A requires no correction.

**Not established.** That this costs the model accuracy — nothing here
measures reconstruction quality against a symmetry-canonicalised baseline, so
"wasted capacity" is an inference from the variance share, not a measurement
of harm. That ARG behaves like the others — it has no ordering label under
this convention and only its displacement (the smallest, 0.475) is measured.
That the effect generalises beyond these five types.

**A caveat on the ordering label.** `ordering_label` is a geometric
convention computed from the deposited coordinates, not a field read out of
the PDB file. It is reproducible and the shuffled controls are clean, but it
is this project's definition of "which one is CD1", and a different convention
could partition the same residues differently.
