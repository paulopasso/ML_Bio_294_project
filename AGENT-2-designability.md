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
0.566 [0.336, 0.703]) and the sequence is ESMFold's only input.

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
