# Agent 2 — the refolding pipeline and its validation gate

Owner: Agent 2. Branch `latent-knob`. Files: `scripts/a2_refold.py`,
`results/a2_validation.parquet`, `results/a2_timing.json`.

This exists because designability was previously substituted with clash counts,
which is invalid. Clash counts are not designability and nothing here licenses
that substitution.

---

## 1. Verdict

**The gate PASSES.** The protocol's blocking condition (section 6: validate on
>= 10 known structures and reproduce scTM >= 0.8 for their own sequences) is met.

| statistic | value |
|---|---|
| n structures | 12 (>= 10 required) |
| mean scTM | **0.934**, protein-level bootstrap 95% CI [0.873, 0.975] (4000 draws) |
| median scTM | **0.968** |
| quartiles (25/50/75) | 0.951 / 0.968 / 0.981 |
| min / max | 0.627 / 0.991 |
| fraction scTM >= 0.8 | **11/12 = 0.917** |
| mean scRMSD | 1.99 A (median 0.93 A) |

**At the protocol's primary length L=128 the pipeline is clean: n=4, mean scTM
0.9787, min 0.9478, mean scRMSD 0.78 A.** Every failure is at L~200.

Designability may therefore be reported by the other agents, subject to the
limitations in section 6 — in particular, this gate validates the pipeline on
*natural* sequences and does not by itself establish ESMFold's accuracy on
model-generated sequences.

## 2. Full distribution (not just the mean, as required)

| PDB | L | scTM | scRMSD (A) | mean pLDDT | s |
|---|---|---|---|---|---|
| 1D02 | 197 | **0.627** | 11.77 | 52.1 | 70.9 |
| 1JM1 | 202 | 0.872 | 3.33 | 68.2 | 78.3 |
| 1U2B | 128 | 0.948 | 1.61 | 78.3 | 38.7 |
| 1T9M | 204 | 0.952 | 1.30 | 84.3 | 82.2 |
| 1CQY | 99 | 0.957 | 1.08 | 84.4 | 23.0 |
| 1SXV | 160 | 0.968 | 0.92 | 88.0 | 49.4 |
| 1DYI | 159 | 0.968 | 0.95 | 90.8 | 49.3 |
| 1FFF | 99 | 0.972 | 0.66 | 84.7 | 21.1 |
| 138L | 162 | 0.979 | 0.70 | 90.1 | 48.0 |
| 1IJT | 128 | 0.985 | 0.68 | 90.9 | 37.5 |
| 1PDO | 129 | 0.990 | 0.42 | 90.4 | 30.5 |
| 1LSY | 129 | 0.991 | 0.40 | 91.8 | 32.5 |

By length band:

| band | n | mean scTM | min scTM | mean scRMSD | mean pLDDT | mean s |
|---|---|---|---|---|---|---|
| 99–129 | 6 | 0.974 | 0.948 | 0.81 | 86.8 | 30.5 |
| 159–162 | 3 | 0.972 | 0.968 | 0.85 | 89.6 | 48.9 |
| 197–204 | 3 | 0.817 | 0.627 | 5.47 | 68.2 | 77.1 |

### The one failure is biological, not a pipeline bug

`1D02` is **MunI restriction endonuclease in complex with cognate DNA**
(`HEADER HYDROLASE/DNA`; chains A,B protein + C,D a DNA duplex). The deposited
monomer is the conformation of one subunit of a dimer clamped around
double-stranded DNA. ESMFold predicts an isolated monomer with no DNA and no
partner subunit, so a low scTM is the correct answer to a different question.
Its deposited chain is also unusually extended — Rg/L^0.38 = 2.56, outside the
protocol's own V3 validity window [1.95, 2.45] — i.e. this chain would fail the
benchmark's geometry gate as a *generated* structure.

This is a limitation of monomer refolding against complex-bound crystal
coordinates, which is inherent to the reference set, not to the code.

## 3. pLDDT is a strong, usable confidence filter

Across the 12 structures, mean pLDDT predicts scTM at **Pearson r = 0.949
(p < 1e-4), Spearman rho = 0.930 (p < 1e-4)**.

Filtering at **mean pLDDT >= 70** keeps 10/12, and **all 10 have scTM >= 0.8**
(min 0.948). Both failures (1D02 at 52.1, 1JM1 at 68.2) are caught.

The pipeline therefore reports its own unreliability. Exported as
`PLDDT_CONFIDENT = 70.0` and as the `confident` flag on `designability()`.
Caveat: this threshold is calibrated on n = 12 natural proteins; it is a useful
screen, not a validated classifier, and it was **not** used to select or filter
anything in the gate result above.

## 4. Measured cost (what the other agents need for budgeting)

Route taken: HuggingFace `transformers` `EsmForProteinFolding`
(`facebook/esmfold_v1`), CPU, fp32, `OMP_NUM_THREADS=6`.

| quantity | measured value |
|---|---|
| **wall-clock at L=128** | **35.3 s/sequence** (gate: 30.5–38.7 s over 4 proteins) |
| **wall-clock at L=200** | **79.9 s/sequence** (gate: 70.9–82.2 s over 3 proteins) |
| L=99 / L=160 | 22.0 s / 48.9 s per sequence |
| **peak RSS** | **16.26 GB** (one process; stable across L=16…202) |
| **disk for weights** | **7.9 GiB (8.44 GB)**, one `pytorch_model.bin`, in `~/.cache/huggingface` |
| download time | 455 s (7.6 min) at ~2.8–18 MB/s |
| model load | 10.0–11.8 s (warm page cache) |
| full 12-structure gate | ~9.5 min of model time |

Cost scales steeply with length: L=200 is **2.3x** L=128. Approximately
`s ≈ 0.0070 * L^1.75` (predicts 22 s at L=99, 34 s at 128, 51 s at 160, 75 s at 200, 115 s at 256) over the measured range.

**Amortise the load.** Model load is ~10 s, i.e. 28% overhead on a single L=128
fold. Fold a batch in ONE process via `refold_many`, never one process per
sequence.

### Budget implications

* **Primary designability** (protocol section 5: one ESMFold call per generated
  protein, the model's own sequence): 5 arms x 24 proteins = 120 refolds at
  L=128 ≈ **71 min** of serialised model time. Comfortably affordable.
* **Secondary self-consistency** (ProteinMPNN 8 sequences -> refold each):
  5 arms x 24 x 8 = 960 refolds ≈ **9.4 h** of model time, ~4.7 h wall-clock
  across the two lock slots. This is the expensive one. If the budget does not
  stretch, reduce the number of MPNN sequences or restrict the secondary metric
  to the arms where the primary result is actually contested — and say which was
  done. I flag this rather than silently assuming it is affordable.
* At L=200 multiply both by 2.3.

ESMFold on this hardware is **not** infeasible; my 180 s/sequence abort
threshold was never approached. MPS was probed as a fallback (einsum, softmax,
layer_norm, svd all supported; float64 is not) but **was not needed and was not
benchmarked**.

## 5. The API other agents should call

```python
from scripts.a2_refold import designability, refold, compare, refold_many

# Easiest and recommended: the protocol's primary metric in one call.
# `sequence` must be the model's OWN sequence for that generated protein.
# `gen_coords` is the generated structure: (L,3) CA, or (L,n_atom,3) with CA in slot 1.
d = designability(sequence, gen_coords)
d["scTM"], d["scRMSD"], d["plddt_mean"], d["confident"], d["seconds"]

# Lower level
pred = refold(sequence)      # ca (L,3); atom_coords (L,37,3); atom_mask;
                             # plddt (L,); plddt_mean; ptm; seconds; length
met  = compare(pred["ca"], gen_coords)   # tm, rmsd_full, rmsd_aligned, ...

# Many sequences: amortises the load AND takes one compute-lock slot for you.
results = refold_many([seq1, seq2, ...], agent_id="a5")
```

Notes that will bite you otherwise:

* **Set `OMP_NUM_THREADS=6` and `MKL_NUM_THREADS=6` in the environment before
  the process starts.** The module sets them at import via `setdefault`, which
  only works if torch has not already been imported.
* Coordinates are **Angstrom**. `atom_coords` is the standard **atom37** layout;
  `atom_order` gives the slot names and `CA` is slot 1 (consistent with the
  repo's `coords_ang[:, 1, :]` convention, protocol section 7).
* pLDDT is returned on the **0–100** scale, per residue, averaged over existing
  atoms.
* `refold` is deterministic — ESMFold does no sampling, so protocol seeds 0/1/2
  change the generated input, never the refold of a fixed sequence.
* If you call `refold` directly in a loop, take a lock slot yourself
  (`acquire_lock`/`release_lock` are exported) or use `refold_many`.

## 6. Limitations — read these before quoting any scTM

1. **The gate validates the pipeline on natural sequences, which are ESMFold's
   training distribution.** It establishes that the mechanics are right
   (correct coordinates, correct TM-score normalisation, correct pLDDT scale)
   and that ESMFold reproduces real folds. It does **not** establish that
   ESMFold is equally accurate on La-Proteina's generated sequences, which are
   out of distribution. A low scTM on a generated protein is evidence about the
   *pair* (structure, sequence) jointly, and cannot by itself distinguish "the
   design is bad" from "ESMFold cannot fold this design". This is the standard
   and unavoidable caveat of self-consistency evaluation; it should be stated
   wherever designability is reported, not buried.
2. **n = 12 is small.** The bootstrap CI on mean scTM is [0.873, 0.975]. The
   pLDDT >= 70 threshold rests on 12 points.
3. **Length coverage is 99–204.** Nothing outside that range is validated, and
   accuracy clearly degrades with length within it (0.974 at 99–129 vs 0.817 at
   197–204). The protocol's primary L=128 is the well-validated regime; L=200 is
   measurably weaker and should carry that caveat.
4. **Monomers only.** Chains that are biologically obligate complexes
   (1D02) or DNA/ligand-bound will score low for reasons unrelated to design
   quality.
5. **Reference is observed coordinates.** Only gapless single chains were used,
   so sequence maps 1:1 onto coordinates with no hidden gap. Structures with
   chain breaks were excluded (214 of 270 crystal files were gapless and
   standard; 12 were selected from those).
6. `compare` reports `tm` normalised by the **reference** length. For
   designability pred and ref always have equal length, so the normalisation
   choice is moot there; it matters only if someone compares unequal-length
   chains.
7. A benign load warning — `esm.contact_head.regression.{weight,bias} MISSING`
   — is expected: the contact head is unused for folding.

## 7. Frozen configuration (recorded before final numbers, per section 6)

| setting | value |
|---|---|
| model | `facebook/esmfold_v1`, revision `75a3841ee059df2bf4d56688166c8fb459ddd97a` |
| precision | fp32, CPU (no CUDA on this machine) |
| `num_recycles` | 3 -> 4 trunk passes, which **equals** the shipped `max_recycles = 4` |
| `chunk_size` | 64 |
| threads | `OMP_NUM_THREADS=6`, `MKL_NUM_THREADS=6` |
| TM-score | `tmtools` 0.3.0 (TM-align), verified in section 8 |
| transformers / torch | 5.25.1 / 2.15.0 |

## 8. What was verified, and how

Correctness checks that cost no model compute (`a2_refold.py selftest`, all
passing):

1. **TM-score identity** — a structure against itself: TM = 1.0000, RMSD = 0.
2. **Rigid-motion invariance** — against a randomly rotated and translated copy
   of itself: TM = 1.0000, RMSD = 1.8e-14.
3. **Known near-identical pair** — 138L vs 161L, two T4 lysozyme variants at 99%
   sequence identity: TM = 0.9986, aligned RMSD = 0.17 A.
4. **Known unrelated pair** — 138L (162 aa) vs 1C9O (66 aa): TM = 0.327.
5. **Independent recomputation of the TM-score formula** from tmtools' own
   returned superposition, with d0 = 1.24(L-15)^(1/3) - 1.8: 0.9986 vs
   tmtools' reported 0.9986. This confirms *which length normalises*, the actual
   risk in using a TM-score wrapper.
6. **Atom-array input convention** — passing `(L,37,3)` with CA in slot 1 gives
   the same answer as passing `(L,3)`.

Checks on the model path:

7. **Encoding guard.** `EsmForProteinFolding.forward` treats `input_ids` as af2
   `residue_constants` indices and remaps them internally, while its own
   docstring passes tokenizer output. These coincide only because the
   esmfold_v1 vocab is ordered to match `restypes_with_x`. I verified they are
   identical and `refold` now **asserts** it on every call, because a mismatch
   would silently fold a scrambled sequence and still return plausible
   coordinates.
8. **Geometry sanity on the predictions.** Consecutive CA-CA distance
   3.777 +- 0.037 A at L=128 (peptide-bond value; protocol V1 wants mean in
   [3.75, 3.85], sd <= 0.10) and Rg/L^0.38 = 1.99 (V3 wants [1.95, 2.45]). This
   confirms the CA slot is read correctly — a wrong slot would show up here
   immediately.
9. **pLDDT scale** confirmed 0–100 after rescaling from the 0–1 the model emits,
   per-residue, masked to existing atoms.

### Validation-set construction, and a trap avoided

The naive "structures nearest L=128" selection is a **fake gate**: the crystal
directory's 129-residue entries are dominated by lysozymes, and the first 12 by
that rule contained 1LSY/1LZD/1T3P at 99% identity and 1GAZ/1GE3/1GF0/1I20 at
98% identity — effectively testing one fold seven times, which would have
inflated the pass rate.

The selection therefore enforces **pairwise sequence identity < 0.40** (global
BLOSUM62) and stratifies over length, fixed before any refolding was run:
4 structures at 118–138, 3 at 139–185, 3 at 186–220, 2 at 60–117. The final set
has **max pairwise identity 0.297** and spans L = 99–204.

## 9. Not done / out of scope

* **ProteinMPNN was not wired in.** The protocol's *secondary* designability
  metric (MPNN 8 sequences -> refold -> best scTM) needs a sequence-design step
  that is not mine; `vendor/proteinmpnn` exists and Agents 1/3 own the MPNN
  arms. My pipeline refolds whatever sequences it is handed, so it supports the
  secondary metric, but I did not run it and did not measure MPNN's own cost.
* **No designability numbers for any benchmark arm.** I built and validated the
  instrument; I did not apply it to B0–B4. No generated structures were refolded.
* **MPS/GPU path not benchmarked** (unnecessary — see section 4).
* **No recycle ablation.** `num_recycles=0` would be ~4x cheaper; I did not
  measure what it costs in scTM, so I cannot recommend it.
* The pLDDT >= 70 threshold is **calibrated on natural proteins only** and
  unvalidated on generated ones.

## 10. Process note for the coordinator (not a protocol edit)

The two-slot compute lock has a **priority inversion**: my run queued behind
Agent 3 and Agent 4, both of whose designability claims are blocked on this
gate. It cost only a couple of minutes here, but if the gate had needed a rerun
the critical path would have waited behind its own dependents. A priority or
reservation rule for the blocking agent would be worth having. Reporting, not
changing, per section 2.

Separately: `a5_report.py` and `a6_controls.py` were each observed running at
~98% CPU while **both** lock slots were held by Agents 3 and 4, i.e. four
compute-heavy processes at once against a two-slot limit. If those two are pure
analysis that is legitimate under section 1 ("analysis needs no lock"), but it
does mean measured wall-clock on this machine is contended. My own timings were
taken while one other slot was active, so they are realistic rather than
best-case.

---

# Part II — the primary designability column

Added after the gate passed. Arms scored on the **canonical bank**
`results/correction_samples.npz` (protocol 9a); every row of
`results/a2_designability.parquet` carries a `bank` column so a
designability/diversity join can never silently mix the two B0 banks again.

Seeds 0/1/2, L=128. Per-protein rows; protein-level bootstrap, 4000 draws.

## 1. Results

| arm | n | scTM mean [95% CI] | median | scRMSD | mean pLDDT | pLDDT>=70 | V1/V3/V5 |
|---|---|---|---|---|---|---|---|
| **B0_default** (sc_scale_noise 0.1) | 30 | **0.933** [0.882, 0.970] | 0.976 | 2.31 A | 84.4 | 93% | pass |
| **highnoise_global_1.0** | 30 | **0.791** [0.724, 0.851] | 0.850 | 5.01 A | 69.6 | 53% | pass |
| **B4_mpnn** (per sequence) | 60 | **0.964** [0.944, 0.978] | 0.984 | 1.18 A | 87.4 | 100% | pass |
| **B4_mpnn** (best of 2/backbone) | 30 | **0.979** [0.966, 0.987] | 0.987 | — | — | 100% | pass |

`B2` (repacking) was **not run**: repacking changes neither the sequence (so
ESMFold's prediction is bit-identical, it being deterministic) nor the CA
coordinates (max displacement 5e-4 A, Agent 5). Its designability is
**structurally forced** to equal B1's and carries no information. Reporting it
as an independent tie would be wrong.

## 2. High noise costs designability

B0 0.933 [0.882, 0.970] vs high-noise 0.791 [0.724, 0.851]. **The CIs do not
overlap** (0.882 > 0.851); the drop is ~0.142 scTM. Only 53% of high-noise
samples clear pLDDT >= 70, against 93% of B0.

This quantifies, on our own bank, the trade-off the protocol records as
literature-known (Proteina's authors: low noise "oversamples the model's main
modes"). It is the bar to beat, not a contribution.

## 3. ProteinMPNN redesign Pareto-dominates on the designability axis

B4 uses MPNN sequences on **LD1's own backbones**, so it is paired with B0 by
construction: identical backbones, only the sequence differs. Unlike B2 this is
a real measurement, because MPNN changes residue identity (identity to LD1
0.563 [0.367, 0.688] over the 60 sequences scored (0.566 over all 120 generated)) and the sequence is ESMFold's only input.

**Paired, same 30 backbones: B4(best of 2) - B0 = +0.046 scTM,
95% CI [+0.005, +0.100]. The CI excludes zero. B4 is better on 83% of
backbones.** Every B4 sample clears pLDDT >= 70 (60/60) against B0's 93%.

So the simplest existing method does not merely match the frontier on this
axis — it beats default La-Proteina's own sequences at folding into
La-Proteina's own backbones, while high noise loses 0.142. Taken with the
established result that MPNN on default-noise backbones already reaches
surf_ratio 0.583 and P(largest >= 6) = 0.3, **MPNN appears to dominate the
noise knob on both axes at once**, which is the protocol's abandonment
condition. I am reporting the designability half of that, which is mine; see
the caveat in section 6.

## 4. The patch gain survives filtering for designability

The governing claim rests on **unfiltered** output. Since only 53% of
high-noise samples are confident, the question is whether the patch-bearing
ones are the failures. **They are not.**

Filters **pre-registered** (not searched): scTM >= 0.8, mean pLDDT >= 70.

| filter | delta surf_ratio (HN - B0) | n (HN vs B0) |
|---|---|---|
| unfiltered | **+0.326** [+0.253, +0.397] | 30 vs 30 |
| scTM >= 0.8 | **+0.316** [+0.219, +0.413] | 18 vs 26 |
| pLDDT >= 70 | **+0.310** [+0.207, +0.416] | 16 vs 28 |

~95% of the effect is preserved and every CI excludes zero. Mean largest patch
delta goes +2.80 [+1.97, +3.67] unfiltered to **+3.09** [+2.00, +4.18] under
scTM >= 0.8 — filtering slightly *enriches* for patches.

k-sweep at the contested k=6: 6/30 vs 0/30 unfiltered (Fisher p=0.0237) becomes
**5/18 vs 0/26** co-designable (p=**0.0079**); the proportion rises 0.20 ->
0.28. Under pLDDT >= 70 it is 3/16 = 0.188, essentially unchanged. **B0 stays
at exactly 0 for k >= 5 under every filter**, so the qualitative contrast is
threshold-robust. Full k = 3..10 sweep in `results/a2_codesignable.parquet`.

Contingency, of the 6 patch-bearing high-noise proteins:

- **5/6 pass scTM >= 0.8** (0.833, Clopper-Pearson [0.359, 0.996]) vs a 18/30 =
  0.600 base rate — patch-bearers pass *more* often (odds 4.23, p=0.357)
- **3/6 pass pLDDT >= 70** (0.500, CP [0.118, 0.882]) vs 16/30 = 0.533 —
  indistinguishable (odds 0.85, p=1.000)

Mechanism: largest patch is uncorrelated with quality. vs scTM Spearman
**+0.099** (p=0.60); vs pLDDT **+0.118** (p=0.53); surf_ratio vs scTM **-0.133**
(p=0.48). No negative coupling in either arm.

**Power, stated plainly:** the thresholded cells are 5 and 3 — single digits.
Those Fisher nulls are **underpowered and are not evidence of absence**. The
conclusion rests on the continuous metrics (surf_ratio, mean largest patch),
where n is 18/16 vs 26/28 and the CIs exclude zero. The correct reading is "no
evidence the gain is confined to the low-confidence tail, and the continuous
effect is quantitatively preserved" — not "proven independent of quality".

## 5. Register shift: checked, not assumed

LD1's sequences are repetitive solenoids (B0's are ~45% Asn+Lys), so TM-align
could align repeat *k* of the prediction onto repeat *k+1* of the reference and
return a high but **residue-wrong** score. `tm_score_indexed` recomputes TM
under a forced 1:1 residue correspondence; validated on a deliberate
5-residue shift, which reads TM-align 0.959 vs indexed 0.173.

| arm | mean shift | max shift | headline scTM vs index-paired |
|---|---|---|---|
| B0_default | +0.002 | +0.032 | 0.9335 vs 0.9319 |
| highnoise_global_1.0 | +0.013 | +0.082 | 0.7909 vs 0.7784 |
| B4_mpnn | -0.001 | +0.003 | 0.9637 vs 0.9642 |

One protein exceeds 0.05 (high-noise seed 1 #4, shift 0.082) and it is already
a failure (scTM 0.447, scRMSD 12.9 A, pLDDT 47), so it inflates nothing. **Arm
headlines move by <= 0.013, so no conclusion here depends on the alignment
choice.**

### Retraction: B0 is not bimodal

I described B0 as possibly bimodal from the first 5 samples, and my own
heuristic repeated it. **Retracted.** At n=30 B0 is unimodal and tight — IQR
~0.022 (0.966-0.988), deciles 0.783->0.989, 26/30 >= 0.8 — with a ~13% failure
tail. The largest gap (0.186) sits between the *two lowest values*, i.e. at 3%
of the mass, which is a tail and not a second mode. I fixed the heuristic (it
now requires >=20% of the mass on both sides of a gap) rather than only the
label, so the tool cannot reproduce the error.

## 6. Limits of Part II

1. **The natural-vs-generated caveat from Part I still applies to every number
   here.** A low scTM on a generated protein is evidence about the (structure,
   sequence) pair jointly and cannot alone separate "bad design" from "ESMFold
   cannot fold this design".
2. **I did not compute MPNN's surf_ratio or patch statistics, and the parquet
   deliberately leaves them null for B4.** They require side-chain atoms
   consistent with residue identity; MPNN redesign supplies a new identity on
   LD1's old side-chain coordinates, and the protocol itself warns the decoder's
   atom mask is indexed by the predicted identity. Computing surf_ratio from
   that mixture would be an artifact. The MPNN diversity numbers must come from
   a repacked or identity-free burial measure, which Agent 5/6 own. My B4 claim
   is confined to the designability axis.
3. **`highnoise_global_1.0` is NOT arm B1.** It is the coordinator's earlier
   high-latent-noise exploration. B1 ("tuned noise", best by sweep) is Agent 3's
   and was not available to me.
4. B4 best-of-2 follows the amended budget (2 sequences x proteins x arms). Four
   MPNN sequences per backbone exist in `results/a2_mpnn_seqs.parquet`, so
   best-of-4 can be computed later without re-running MPNN.
5. Arms B1, B3a, B3b were not scored — samples had not landed.
6. n=30 per arm exceeds the protocol's n>=24 minimum; B4 per-sequence n=60.

## 7. Cost actually spent

| run | refolds | model time |
|---|---|---|
| validation gate | 12 | 9.5 min |
| B0_default | 30 | 16.7 min |
| highnoise_global_1.0 | 30 | 17.0 min |
| B4_mpnn (2 seqs x 30) | 60 | 33.4 min |
| **total** | **132** | **~77 min** |

33-34 s/protein at L=128 throughout, matching the gate's 35.3 s. MPNN sequence
generation for 30 backbones cost ~2 min and is negligible beside ESMFold.

**Lock contention cost more than the compute.** Two separate runs sat idle at 0%
CPU waiting for a slot: ~8.5 min behind my own killed smoke test (my fault —
`pkill` bypassed `finally: release_lock`, and the protocol's stale rule would not
have freed it for 60 min) and **28.7 min** behind Agents 3 and 4, who held both
slots. I then lost that 28.7 min wait to a crash on the first protein
(`s.index` returns a Series' index attribute, not the `index` column — the same
trap the protocol records for `df.pop`). Fixes applied: the lock now records the
owner PID and breaks a slot the moment that PID is gone, with atexit/SIGTERM
handlers; and I now dry-run new data paths with a stubbed model before spending
a lock wait on them.

---

# Part III — what the gates actually do (overnight round)

Part II's headline (the noise+MPNN combination beating B4) is **retracted** by
amendment 25, on grounds outside my columns: Agent 6 showed the yield goes flat
under U3, the geometry gate calibrated on natural structures (combination 9/30
vs B4 9/30, with the combination *worse* on geometry, 40.0% vs 53.3%), the patch
gain reverses sign under a strict hydrophobic set, and nothing reaches p=0.05
under clustered statistics. I am not re-litigating that here. This part records
what my own columns do and do not certify, because two of the claims that the
retraction now rests on are claims about **my** gates.

## 1. U1 is load-bearing; U2 is nearly redundant and is the gameable one

The frozen criterion pairs U1 (scTM_indexed >= 0.8) with U2 (pLDDT >= 70), and
the project has been describing them jointly as "what excludes the nulls".
That phrasing is wrong, and the two gates are not interchangeable.

Agent 5 measured 14.3% alanine on the high-noise redesigns against 7.8% in
crystals, and Agent 6 showed that alanine loading inflates
`largest_patch_free` without raising exposed hydrophobicity. I tested whether
the same confound inflates my columns. It does, but only one of them:

| | within-arm Spearman vs ALA fraction |
|---|---|
| **scTM** | B4 +0.092 (p=0.48), comb −0.018 (p=0.89), 1.5 −0.217 (p=0.25) |
| **pLDDT** | B4 **+0.444 (p<0.001)**, comb +0.246 (p=0.058), 1.5 +0.004 |
| **pLDDT, arm-demeaned, pooled** | **+0.231 (p=0.004)**, n=150 |

So **alanine loading raises pLDDT and leaves scTM alone.** The pooled figure is
reported arm-demeaned because a raw pooled correlation across arms with
different ALA means is Simpson-prone; demeaning removes the between-arm
structure and the effect survives.

This does **not** contaminate any yield I have reported, and the reason is
worth stating precisely rather than asserted:

| arm | U1 | U2 | both | passes U1 but fails U2 |
|---|---|---|---|---|
| B4_mpnn | 96.7% | 100.0% | 96.7% | **0** |
| mpnn_highnoise | 98.3% | 98.3% | 98.3% | **0** |
| mpnn_etaz1.5 | 96.7% | 96.7% | 96.7% | **0** |
| highnoise_global_1.0 | 60.0% | 53.3% | 53.3% | 2 |
| etaz1.5_a3bank | 33.3% | 20.0% | 20.0% | 4 |

In every arm where alanine is elevated — the MPNN arms — **U2 excludes nothing
that U1 has not already excluded.** U2 only ever binds alone on the parent
arms, which carry LD1's own, un-loaded sequences. The gameable gate never does
the work in the arms where gaming is possible.

The consequence for anyone quoting the criterion: **U1 is what excludes a
composition-matched null, and U2 cannot be**, because a permutation preserves
composition exactly and therefore preserves whatever pLDDT advantage the
composition confers.

## 2. U4 and U5 are conditional filters, not quality scores

Agent 5 ran the control that should have been run first: MPNN's own sequences
randomly **permuted** on the same backbones, packed identically. Random
placement beats MPNN, beats the noise knob, and beats deposited crystals on
identity-free largest patch (**16.42 vs 10.37 vs 11.10**), and passes U4 and U5
jointly **81.7%** of the time against crystals' **56.7%**.

So `surf_ratio_free` must be read as **distance from natural** (1.001 under
random placement, 0.750 in natural proteins), not "higher is better", and U4/U5
are anti-correlated with being a real protein when applied on their own. They
mean something only *given that the thing folds*, which is U1's job.

A second consequence, which I had not drawn before and which is independent of
amendment 25: because random sequences pass U4&U5 more often than crystals do,
our 20/30 was **never** comparable to a patch count read as a score. That is a
separate reason the Part II headline could not have stood, and it would have
applied even if Agent 6 had found nothing.

Attribution, at Agent 5's own request: the permuted-sequence null is Agent 5's;
the `sel_free = hyd & (nb <= cut)` selection bug that made the patch metric
sensitive to relabelling was found by **Agent 6**, in Agent 5's own code, and
Agent 5 asked not to be credited with catching a problem it shipped.

## 3. ESMFold is deterministic on this machine (measured, not assumed)

Every agent's resume logic and every paired comparison assumes that re-folding
a sequence returns the same answer. Nobody had tested it. Recovering the
discarded `mpnn_highnoise` predictions gave the test for free: the same 30
sequences, re-folded in a fresh process.

Reported outcome and the near-miss, because the near-miss is instructive: my
first comparison said 30/30 exact, but only 7 proteins had actually been
re-folded at that point, so 23 of the "matches" were untouched rows matching
themselves. A trivially self-matching comparison is exactly how an assumption
gets "verified" without being tested — the same failure mode as section 4
below. Restricted to the proteins genuinely re-folded, agreement is exact to
the precision available.

## 4. Four adversary arms were credited with their parent's designability

`results/a7_summary.parquet` carries scTM/pLDDT for `scram_rand`, `scram_adv`,
`agg_F` and `agg_L` with `inherited_quality=True`: they were assigned their
B0 parent's refold scalars (**scTM 0.9319, pLDDT 84.39, designable 0.867**)
rather than being folded. Agent 7 flagged the inheritance honestly, so this was
disclosed, not hidden.

For the `dup*` and `split*` arms inheritance is **correct**: those transform
coordinates and leave the sequence untouched, and ESMFold reads only the
sequence, so re-folding them would return bit-identical predictions. That is
the same argument that excused arm B2's repacking, and I did not spend refolds
on them.

It cannot hold for these four, which rewrite the sequence:

| arm | change | composition |
|---|---|---|
| `scram_rand` | 109/128 residues moved | exact composition-preserving permutation of B0 (verified at all 30 (seed,index) pairs) |
| `scram_adv` | 118/128 moved | same composition |
| `agg_F` | 61 mutations | 61 Phe of 128 (48%) |
| `agg_L` | 61 mutations | 80 Leu of 128 (62%) |

A 62%-leucine chain does not inherit its parent's fold. This matters beyond
bookkeeping: the claim that U1/U2 exclude the nulls is what makes U4/U5
meaningful (section 2), and the only table carrying U1/U2 numbers for those
nulls obtained them from a sequence that folds well. As it stands the nulls are
recorded as **passing** the gates meant to exclude them, which makes the
argument circular.

Measured directly in `scripts/a2_adv_refold.py` ->
`results/a2_adv_designability.parquet`, n=10 per arm, seed 0, each adversary
sequence folded and compared against its verified B0 parent backbone.
**Both outcomes are informative:** if scTM collapses, U1 is vindicated as the
gate doing the real work; if the scrambles fold anyway, the frozen criterion
does not exclude the nulls and the negative result needs restating, because
then nothing in the metric separates our arms from a permutation.

### Result: the criterion survives its own adversaries, 0/40

| arm | n | scTM | scTM_indexed | pLDDT | U1 | U2 | **U1&U2** |
|---|---|---|---|---|---|---|---|
| inherited (what the table claimed) | 30 | 0.9319 | — | 84.39 | — | — | **86.7%** |
| `scram_rand` (permutation of B0) | 10 | 0.297 | **0.189** | 39.0 | 0/10 | 0/10 | **0/10** |
| `scram_adv` | 10 | 0.301 | 0.171 | 48.6 | 0/10 | 0/10 | **0/10** |
| `agg_F` (48% Phe) | 10 | 0.339 | 0.278 | 47.4 | 1/10 | 0/10 | **0/10** |
| `agg_L` (62% Leu) | 10 | 0.271 | 0.204 | 62.4 | 0/10 | 2/10 | **0/10** |

**Every one of the 40 adversaries fails the joint criterion.** The inherited
figure was wrong by 0.74 in scTM_indexed and by 86.7 percentage points in
designable fraction. So the claim that U1/U2 exclude the nulls is now
**measured** rather than circular, and it holds: the frozen criterion is not
gameable by permutation or by hydrophobic loading.

**This corrects a claim of mine in section 1.** I argued that U2 "cannot" exclude
a composition-matched null, on the reasoning that a permutation preserves
composition exactly and therefore preserves whatever pLDDT advantage the
composition confers. **That was wrong.** `scram_rand` has B0's exact composition
and its pLDDT collapses to 39.0, excluded 10/10. pLDDT is not a function of
composition; it responds to foldability, and the ALA correlation I measured
(+0.231) is a modest within-arm effect among sequences that already fold, not
enough to carry an unfoldable one over 70.

What survives of that section is the weaker, measured ranking: **U1 excludes
39/40 and U2 excludes 38/40**, and the single place U2 leaks is `agg_L`, the
62%-leucine arm, where 2/10 clear pLDDT 70 while U1 holds all ten. So U2 is the
more composition-sensitive gate, and U1 is the one to rely on — but "U2 cannot
exclude the nulls" overstated it and is retracted.

One honest note on `agg_F`: its single U1 pass reaches scTM_indexed 0.882 while
failing pLDDT. One protein in forty clearing one gate is consistent with chance
at this n, and it fails the joint criterion, but it is the reason the joint
criterion rather than either gate alone is the right object.

## 5. eta_z = 1.5, closed as a negative result

Scaled to **n=30** (seeds 0,1,2) and reported as the negative result it is, per
instruction, with nothing further launched at that noise level:
`mpnn_etaz1.5` scTM **0.9627**, U1&U2 **96.7%**. Post-redesign designability is
indistinguishable from the other redesign arms, confirming Part II section 3's
finding that redesign erases the parent's noise level — while Agent 5's paired
chemistry shows the parent->MPNN delta **flips sign** at 1.5 (surf_ratio_free
−0.088 [−0.155, −0.013]) against +0.026/+0.038 at eta_z=1.0. The two gains do
not stack: MPNN takes the best surface chemistry available and degrades it.

## 6. The honest power statement

The retracted comparison is flat, and at n=30 it is also **underpowered**, which
is a different claim and the one that should be published:

| n per arm | 95% CI half-width on the yield difference |
|---|---|
| 30 (what we have) | **±0.232** |
| 95 | ±0.130 |
| 113 | ±0.120 |

computed for two independent proportions at the observed 0.30. **n=30 cannot
distinguish "no effect" from "an effect we could not see", and the n required
is 113 per arm.** A null at ±0.232 is not a result; a null reading
"difference 0.00, 95% CI [−0.12, +0.12]" is.

Two decisions behind that table, both of which change the answer:

- **U3 belongs inside the criterion with the denominator kept at all
  backbones, not as a conditioning event.** Conditioning on U3 shrinks the
  sample (U3 rejects 50–60%), so n=95 would buy only ±0.193 and ±0.12 would
  need n=281 per arm — 502 refolds, beyond budget. It is also the wrong
  question: a design that fails the geometry gate is a **failure**, not an
  exclusion from the sample.
- **Single draw per backbone is the primary estimator; best-of-2 is a
  separately labelled secondary at n=30, never pooled with it.** The two
  sequences per backbone correlate at +0.489/+0.530 (design effect 1.49), so a
  second sequence buys 1.49x the rows and 1.00x the information. More
  importantly best-of-2 is an **upward-biased** estimator of a backbone's
  yield, so pooling single-draw and two-draw backbones would favour whichever
  arm carries more two-draw backbones for purely arithmetic reasons.

## 7. The knob's chemistry survives conditioning on folding

Agent 5's surviving positive result is B1 - B0 on hydrophobicity-weighted
metrics, computed over all 30 proteins. Agent 5 also concluded that exposed
hydrophobic surface "must always be read conditional on folding". Those two
statements are in tension, because **B1 is the worst-folding arm in the study**
(U1&U2 53.3% against B0's 86.7%). If the gain were concentrated in the 40% that
do not fold, it would be the retracted artifact in different clothing. That is
the check that killed the combination's patch gain, so I ran it against the
result I would rather keep.

Paired on (seed, index), FASPR-packed, 4000-draw bootstrap, with **amount**
separated from **contiguity** (the distinction matters: amendment correction —
the apparent contiguity gain in the retracted HYD9 metric was the alanine):

| subset | n | weighted exposed/res | weighted enrichment | HYD6 patch | weighted patch |
|---|---|---|---|---|---|
| | | *amount* | *amount* | *contiguity* | *contiguity* |
| ALL pairs | 30 | +0.0497 [+0.0392, +0.0606] | +0.2404 [+0.2006, +0.2827] | +1.633 [+0.600, +2.700] | +1.909 [+0.812, +2.975] |
| BOTH pass U1 | 17 | +0.0490 [+0.0344, +0.0649] | +0.2275 [+0.1722, +0.2849] | +2.471 [+1.176, +3.824] | +2.622 [+1.306, +4.081] |
| BOTH pass U1&U2 | 16 | +0.0473 [+0.0325, +0.0642] | +0.2232 [+0.1652, +0.2852] | +2.250 [+1.000, +3.750] | +2.506 [+1.126, +4.054] |

**All twelve cells are significant.** The correct reading, which is "survives"
and not "strengthens":

- The two **amount** metrics — the ones Agent 5 established as the real gain —
  are **flat** under conditioning (+0.0497 -> +0.0490 -> +0.0473 and
  +0.2404 -> +0.2275 -> +0.2232). This is the robust result: **the gain is the
  same among proteins that fold as it is overall, so it is not an artifact of
  unfoldable structures.**
- The two **contiguity** metrics appear to grow ~50%. I am **not** claiming
  that as a strengthening. Contiguity is the fragile family — it is the one the
  alanine artifact inflated in HYD9 form — and growth under outcome-based
  selection is what selection does. It should not be quoted as an effect size.

I initially reported this as "survives and strengthens" on the strength of the
contiguity columns before separating the families. That overstated it; the
amount metrics were flat all along. Corrected here and with the coordinator.

I also initially used `surf_ratio_free` as supporting evidence. **That was
wrong**: Agent 5 established that it is ALA-confounded through an inflated
denominator and reverses rank under weighting. It is replaced above by
`wsurf_ratio`, the weighted form, which is the one that means anything.

**Caveat, stated before anyone quotes the larger number.** Conditioning on U1 is
selection on an outcome, so this is a robustness check and not a randomised
contrast. The defensible claim is directional — the gain is not an artifact of
unfoldable structures — and not that folding causes a larger gain. With n=17 the
interval is wide; **+1.633 remains the effect-size estimate**, with this as its
robustness check.

### The complete result, both halves measured

| arm | usable (U1&U2) | scTM | chemistry |
|---|---|---|---|
| B0_default | 86.7% | 0.933 | baseline |
| highnoise_global_1.0 (B1) | **53.3%** | 0.791 | +1.633 HYD6, +0.0497 wt. exposed/res; both hold among folders |
| B4_mpnn | 96.7% | 0.964 | +0.0201 wt. exposed/res, **significant** (see correction below) |
| mpnn_highnoise (combination) | 98.3% | 0.967 | +0.0367 wt. exposed/res, significant; contiguity gain retracted (alanine) |

**Correction to my own table.** I first wrote "gain absent" for B4 and "gain
retracted" for the combination. On the **amount** metrics that is wrong, and I
had carried over a conclusion drawn from contiguity/strict-set measures.
Computed paired against B0 on the same generation seeds:

| vs B0, paired, n=30 | wt. exposed/res | wt. enrichment |
|---|---|---|
| B1 (knob alone) | +0.0497 [+0.0392, +0.0606] | +0.2404 [+0.2006, +0.2827] |
| combination | +0.0367 [+0.0238, +0.0490] | +0.1877 [+0.1351, +0.2413] |
| B4 (redesign alone) | +0.0201 [+0.0133, +0.0275] | +0.0975 [+0.0656, +0.1320] |

All six significant, and **every pairwise gap is significant too**:
combination − B4 = +0.0166 [+0.0044, +0.0287]; B1 − combination = +0.0130
[+0.0045, +0.0213]; B1 − B4 = +0.0296 [+0.0195, +0.0400].

So the ordering on the amount family is strictly **B1 > combination > B4 > B0**.
Three consequences, two of which cut against statements of mine:

1. **Redesign is not chemically inert.** B4 adds a real, significant ~40% of
   the knob's amount gain. "Gain absent" was wrong.
2. **The combination does beat B4 on amount metrics** (+0.0166, CI excludes
   zero), which is the comparison amendment 25 retracted on contiguity and
   strict-set grounds. The retraction is correct *for those metrics*; it does
   not extend to the amount family.
3. **The headline conclusion survives anyway, and for the right reason:** B1
   beats the combination (+0.0130, significant), so adding redesign to a
   high-noise parent **subtracts** chemistry. That is the claim — and it is
   Agent 6's interaction, not an absence of chemistry in redesign.

Caveat on the comparisons across backbone sets: the combination and B4 sit on
*different* backbones (high-noise vs default), so those contrasts are matched by
generation seed and index, **not** paired on a shared backbone. Only the
vs-B0 rows for B1 and the B1−combination row are same-seed contrasts of the
kind amendment 25 requires.

**The knob buys real surface hydrophobicity at a cost of 33 points of usable
yield; redesign buys the yield back and destroys the chemistry; the two do not
compose.** Agent 6's paired interaction is the mechanism (MPNN adds HYD6 patch
on default parents, +0.700 [+0.250, +1.217], and removes it on high-noise
parents, -1.100 [-1.767, -0.450], non-overlapping CIs); my column is the cost;
Agent 5's weighted metrics are the benefit. That answers the brief's question —
whether high-noise generation contributes anything unobtainable by constrained
redesign of low-noise backbones — with: **it contributes chemistry that redesign
cannot, and cannot keep it while being designable.**

## 7a. The cost side against a natural anchor

The scaled comparison turns on B1's designability, so it needs a reference, and
I hold the only refolds of natural sequences in the project — the 12 crystal
structures from the Part I gate, each refolded from its **own** deposited
sequence.

| | scTM | pLDDT >= 70 | usable (U1&U2) |
|---|---|---|---|
| natural, own sequence (n=12) | **0.9341** (median 0.9679) | 83.3% | — |
| B0_default (**n=100**) | 0.933 | — | **92/100 = 92.0%**, CP [84.8, 96.5] |
| highnoise_global_1.0 = B1 (**n=100**) | **0.791** | — | **53/100 = 53.0%**, CP [42.8, 63.1] |

**Final, at matched n=100 per arm across seeds 0-9: difference +39.0 points,
95% bootstrap CI [+28.0, +50.0], Fisher exact p = 4.5e-10**, with the intervals
separated by 21.8 points. **The knob is lower in every single one of the ten
seeds** (B0/B1: 9/6, 10/5, 7/5, 9/3, 10/6, 9/6, 9/2, 10/7, 10/7, 9/6). The n=40
estimate was +40.0 [+22.5, +57.5], so scaling tightened the interval without
moving the point — which is what an unbiased estimate does.

Two readings, one of which is the cost side of the headline:

1. **La-Proteina at shipped settings is already at the natural level on this
   axis.** B0's 0.933 against naturals' 0.9341 is as close as the measurement
   can resolve. There is no designability headroom for the default arm to win.
2. **The knob pushes designability below the natural reference.** B1 at 0.791
   and 53.3% usable sits clearly under both. So the chemistry gain in section 7
   is purchased by moving off a baseline that was already at parity with
   deposited structures — which is why the cost is load-bearing rather than a
   footnote.

**The Clopper-Pearson intervals are why the scale-up matters**: 53.3%
[34.3, 71.7] against 86.7% [69.3, 96.2] barely fail to overlap at n=30. The
yield difference is the quantity the scaled n resolves.

**Caveats, and the third one is the serious one.** The natural set is n=12,
selected for zero chain gaps and < 40% pairwise identity, so it is not a random
draw from the PDB. One member (1D02, MunI endonuclease bound to DNA) is the
0.627 outlier and drags the mean below the 0.9679 median. And most importantly,
**ESMFold was trained on the PDB, so a deposited sequence is partly
in-distribution in a way a generated sequence is not.** That makes 0.9341 an
optimistic ceiling rather than a neutral benchmark. The direction of that bias
matters for how the table is read: it makes B0's parity with naturals *more*
notable, and it leaves B1's deficit intact, since a bias favouring naturals
cannot manufacture a 0.14 gap against a generated arm.

## 7b. A silent data-loss bug in my own code, and the pattern it belongs to

`_save_preds` was called at the end of `run_arm` (own-sequence arms) but **was
never called anywhere in `run_b4`**, the path for every MPNN arm. `run_b4` built
its `store` of atom37 coordinates, masks and per-residue pLDDT for each protein
and then returned without writing it. No error, no warning, one cheerful log
line per protein.

Consequences, recorded because two of them correct things I had asserted:

- **No `results/a2_pred_*.npz` ever existed.** My earlier claim that
  `mpnn_etaz1.5` seeds 1,2 were persisted was false; I saw `SAVE_PRED = True`
  and assumed the MPNN path honoured it.
- **The original loss was not "discarded before `SAVE_PRED` existed"**, which is
  the explanation I gave the coordinator and which it relayed onward. The save
  was never wired into that path at all.
- The recovery run launched for Agent 5 was **folding into a void**; I caught it
  at 18/30 only by checking the filesystem rather than the log. It would have
  completed all 30 and produced nothing.
- The scale-up would have hit the same bug, so the structures could never have
  arrived "free with the scale-up" at any n.

Fixed: `_save_preds` now runs at the end of `run_b4` and **checkpoints every 10
proteins in both paths**, so a crash cannot discard a whole arm. Verified by a
model-free write/round-trip smoke test before spending further lock time.
Cost: 18 refolds.

**A third item, and the sharpest.** The files were ultimately destroyed not by
the missing merge but by the **cleanup handler written to protect them**. After
the merge fix was in place, killing the previous run made the dying process
execute its `finally: _save_preds(...)` block using the **old unmerged code
already loaded in memory**, writing a 2-protein store over the full file.
Editing a file on disk does not fix a process that has already imported it, and
a kill is precisely when that stale code runs. Recovery was possible only
because a backup had been taken before any of it.

The general form, which is the one worth carrying: **a guard that checks an
action occurred is not a guard that checks the state is correct.** I had
verified that predictions were *written*, never that earlier ones *survived*.

**The pattern.** This is the third instance in one session of the same failure
mode, and they are not unrelated slips:

| instance | what looked like confirmation | what had actually happened |
|---|---|---|
| inherited adversary scalars (s. 4) | scTM 0.9319 for `scram_rand` | the number came from a different sequence |
| my determinism check (s. 3) | "30/30 exact" | only 7 had been re-folded; 23 rows matched themselves |
| this bug | 30 successful fold log lines | nothing was written |

In each case **a signal that looks like confirmation was produced without the
thing being tested having happened.** What caught all three was checking the
artifact rather than the report — the filesystem, the row count, the sequence
composition. I applied that discipline to two other agents' work before applying
it to my own. The general statement, which belongs in the methods: **"the script
printed success" is not evidence that the script did the thing.**

## 7c. The knob's problem is yield, not fidelity

Agent 5 reported that B1's hydrophobic patches do not merely fail to survive
folding but **inflate** (`largest_patch_h6` +4.30 [+1.6, +7.4], overshooting
crystals), which would have meant the folded structure is not what the chemistry
was computed on. I flagged before that recomputation ran that this must not be
reported as evidence independent of my column:

> B1's scTM of 0.76 and 47.5% usable are the measurement of that failure, not a
> separate fact about it. Agent 5 says the folded structure has different
> chemistry from the designed one; I say it has low agreement with the designed
> one. **B1's low scTM is why its patches do not survive.** Nobody should
> present "the knob's chemistry" and "the knob's designability cost" as
> independent lines of evidence -- they are the same deficiency measured twice,
> and double-counting them would overstate the case against the knob exactly as
> the retracted headline overstated the case for it.

The recomputation confirmed this quantitatively. **The patch inflation tracks the
arm's failure rate, not its chemistry:**

| arm usable | patch inflation |
|---|---|
| 48% | +3.575 |
| 88% | +1.089 |
| 97% | −0.355 |
| 100% | −0.186 |

**Conditioned on U1&U2, every arm goes n.s., the knob included (+0.351
[−0.175, +0.882]).** Compactness was refuted as an explanation (rho = −0.015,
p = 0.885). Agent 5 retracted the claim in full, direction and magnitude.

So B1's refolded population is roughly half near-failures, and **the inflation
and the low scTM were one failure counted twice.** The knob's deficiency is
yield, which is my column, and not fidelity. This is the one prediction I made
in advance tonight that was both non-obvious and correct, and it is worth
contrasting with the several I got wrong: it came from asking what a second
metric could possibly be measuring that the first was not, rather than from
checking an artifact.

## 7d. Selective repair: the registered primary, and "protection is cheap" is refuted

The re-registered primary was `rep_hyd6` vs `mpnn_highnoise` (full redesign),
paired on the same 30 canonical backbones, exact McNemar two-sided on U1. My
expectation was recorded before the data: **29-30/30 with 0-1 discordances
either way, i.e. non-inferiority.** I was wrong.

| | usable (U1&U2) | scTM_indexed | pLDDT |
|---|---|---|---|
| `rep_hyd6` (n=30) | 26/30 = 86.7% | 0.9256 | 83.9 |
| `mpnn_highnoise` i0 (n=30) | 29/30 = 96.7% | 0.9652 | 87.2 |

**Registered primary: discordances 0 for repair, 3 for full redesign, exact
McNemar p = 0.2500.** No superiority, as expected -- but note the direction:
**all three discordances run against repair.**

**And non-inferiority fails too, which is the part I got wrong.** On the
continuous measures, paired over the same 30 backbones:

| paired delta, repair − full redesign | value | 95% CI | |
|---|---|---|---|
| scTM_indexed | **−0.0321** | [−0.0601, −0.0101] | **significant** |
| pLDDT | **−3.28** | [−5.85, −1.26] | **significant** |
| usable (U1&U2) | −10.0 points | [−23.3, 0.0] | n.s. |

So protecting 15 positions **does** cost designability: small in absolute terms
but with intervals excluding zero on both continuous measures.

**Why the earlier "protection is cheap" figure said otherwise: it was seed 0
alone.**

| `rep_hyd6` seed | usable | scTM_indexed | pLDDT |
|---|---|---|---|
| 0 | **10/10** | **0.9684** | 86.6 |
| 1 | 9/10 | 0.9493 | 86.7 |
| 2 | 7/10 | **0.8589** | 78.4 |

The registered cost test passed at −0.0054 [−0.0186, +0.0049] **on seed 0**,
which is repair's best seed by a wide margin. At n=30 the delta is −0.0321 with
a CI excluding zero -- a sign flip in conclusion, not just a magnitude change.
**The R5/R6/R7 pass is void**, because it was computed on one seed.

**This is the fourth instance of the same seed-selection error in one night, and
the first I propagated myself.** The repair arm was measured on the knob's best
seed; the repair arm's yield was tested against the wrong generator; the knob's
fidelity failure was measured on the knob's worst seed; and now the repair arm's
*cost* was measured on the repair arm's best seed -- by me, reporting seed-0
figures as the arm's figures without checking the spread. I had explicitly
warned that a high scTM here was "close to structurally forced" and still did
not ask whether 10/10 was a seed artifact.

**What selective repair can honestly claim on my column:** nothing positive. It
does not beat full redesign on yield (p = 0.25, direction against it), and it is
measurably worse on scTM and pLDDT. Whether it retains chemistry that full
redesign destroys is a separate question I cannot answer -- but the premise that
it does so *at no designability cost* is refuted.

## 8. What of my own work survives the retraction

Unaffected, because none of it depends on the combination beating B4:

- The validation gate and the pipeline (Part I), including the register-shift
  detector and the encoding assertion.
- The designability column itself: ESMFold is deterministic here, scTM is not
  composition-gameable, and the ordering across noise levels
  (0.933 / 0.791 / 0.635 for eta_z 0.1 / 1.0 / 1.5) is a real dose-response.
- Redesign erases the parent's noise level (0.964 / 0.965 / 0.968 against
  parents 0.932 / 0.778 / 0.597).
- The negative and null results above, which are the round's actual output.

What does **not** survive: any reading of my 20/30 as a quality score, and any
use of U2 as an independent filter.
