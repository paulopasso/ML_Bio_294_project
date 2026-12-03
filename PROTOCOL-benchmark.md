# Shared experimental protocol — six-agent quality/diversity benchmark

Coordinator-owned. **Every agent reads this before writing code and does not
change it.** If something here is wrong, report it to the coordinator rather
than editing: silent divergence is what makes six agents' numbers
incomparable.

Branch `latent-knob` only. **`main` must remain untouched** (it sits at
`8fdc159`).

---

## 0. What is already established (do not re-derive, do cite)

Measured and committed earlier on this branch:

| fact | value |
|---|---|
| surface-hydrophobic deficit, composition-normalised (`surf_ratio`) | LD1 0.16 vs crystal 0.59, AFDB 0.65 |
| robustness of that deficit | 2.0–3.7x across 3 hydrophobic sets x 3 RSA cuts |
| P(largest exposed hydrophobic patch >= 6) | LD1 **0/30**, crystal 0.378, AFDB 0.656 |
| cause split (ProteinMPNN on the same backbones) | ~43% identity assignment, ~57% backbone |
| ProteinMPNN is NOT biased on natural backbones | 0.612 vs native 0.605 |
| exposed hydrophobics are enriched at functional sites | OR 2.385 [1.918, 2.925] |
| emergence along the trajectory | abrupt between t ~ 0.65 and 0.80 |
| `sc_scale_noise` 0.1 -> 1.0 | surf_ratio +0.326 [+0.251, +0.400], 6/30 patches>=6, p=0.0237 |

**Retracted, do not cite:** the rarity-grading correlation (rho = 0.821 was
induced by its own definition) and the earlier "89% assignment / 7% backbone"
split. See `EXPLORATORY-rarity-retraction.md`.

**Known from the literature, so NOT a contribution:** raising the inference
noise scale trades designability for diversity. Proteina's own authors state
low noise "oversamples the model's main modes". Any claim of novelty must beat
a *tuned* noise baseline, not the default.

---

## 1. Hardware and the compute lock

14 cores (10 performance), 36 GiB RAM, 60 GiB free disk. One machine, six
agents: **model execution must be serialised or it will thrash.**

Set `OMP_NUM_THREADS=6` and `MKL_NUM_THREADS=6` for any model run. At most
**two** concurrent model runs, via two lock slots.

### AMENDMENT 1 (coordinator, after Agent 2's measurements) — ESMFold is single-slot

Agent 2 measured **peak RSS 16.26 GB per ESMFold process**. Two concurrent
ESMFold runs would need ~32.5 GB of 36 GiB and a third would OOM — and an OOM
kill would destroy other agents' multi-hour runs, not just the offender's.

Therefore:
- **Only Agent 2 executes ESMFold**, and **never more than one process at a
  time.** It is the sole owner of refolding execution.
- Other agents do **not** call ESMFold. Save samples to your own
  `results/aN_samples.npz` keyed by (arm, seed, index) with `coords_ang` and
  `aatype`, and designability will be joined in by Agent 2.
- While an ESMFold process is live, the other lock slot may only be used for
  something light (FASPR, analysis). Not LD1 generation, which peaked at
  6.7 GB.

### AMENDMENT 2 — the designability budget

Measured cost: **35.3 s/sequence at L=128**, 79.9 s at L=200
(`s ~ 0.0070 * L^1.75`).

- **Primary** (scTM/scRMSD/pLDDT of ESMFold on the model's OWN sequence),
  all 5 arms x 24 proteins = 120 refolds ~ **71 min**. REQUIRED.
- **Secondary** (standard self-consistency: ProteinMPNN -> refold -> best
  scTM) at 8 sequences x 24 x 5 arms would be 960 refolds ~ **9.4 h**. That is
  not "minimal cost" and is NOT approved as specified. Reduced to:
  **4 sequences x 24 proteins x 3 arms** (B0 default, the strongest baseline,
  and the best proposed arm) = 288 refolds ~ **2.8 h**, and run only after the
  primary column is complete. If budget forces a cut, the secondary metric is
  dropped and that is reported, not silently reduced.

### AMENDMENT 3 — carry this caveat wherever scTM is quoted

The gate validated the pipeline on **natural** sequences (mean scTM 0.934
[0.873, 0.975], 11/12 >= 0.8; at L=128 mean 0.979, min 0.948). It does **not**
establish ESMFold's accuracy on **generated** sequences, which is a different
and unvalidated question. Any designability number for a generated arm inherits
that uncertainty. Also note mean pLDDT predicts scTM at r = 0.949 in the gate
set, so pLDDT is a usable cheap screen but not a substitute.

The single gate failure was 1D02 (scTM 0.627), MunI endonuclease crystallised
as a DNA-clamped dimer and refolded as a monomer — a biological mismatch, not a
pipeline bug.

The lock mechanism:

```bash
LOCKDIR=/private/tmp/claude-501/-Users-paulruiz-Documents-ML-Bio-294-project/09167c41-c4bd-452e-b62b-c40a175bbad5/scratchpad/locks
acquire() {  # usage: acquire <agent-id>; blocks until a slot is free
  mkdir -p "$LOCKDIR"
  while :; do
    for slot in a b; do
      if mkdir "$LOCKDIR/$slot" 2>/dev/null; then
        echo "$1 $(date +%s)" > "$LOCKDIR/$slot/owner"; echo "$slot"; return
      fi
      # break a stale lock older than 60 min
      if [ -f "$LOCKDIR/$slot/owner" ]; then
        t=$(awk '{print $2}' "$LOCKDIR/$slot/owner" 2>/dev/null || echo 0)
        [ $(( $(date +%s) - t )) -gt 3600 ] && rm -rf "$LOCKDIR/$slot"
      fi
    done
    sleep 20
  done
}
release() { rm -rf "$LOCKDIR/$1"; }
```

Hold a slot only while a model is actually running. Analysis, writing and
reading need no lock. **Report your measured wall-clock per sample** — runtime
is one of the reported metrics.

## 2. File namespacing (prevents conflicting edits)

Agent N writes **only**:
- `scripts/aN_*.py`
- `results/aN_*.parquet` / `.csv` / `.npz`
- `AGENT-N-<topic>.md`

Never edit another agent's files, `laprot/*`, existing `scripts/*` that lack
your prefix, `PROTOCOL-benchmark.md`, or anything on `main`. If you need a
change inside `laprot/`, copy the function into your own script instead.
Reading anything is always fine and encouraged.

Commit your own files only, on `latent-knob`, message ending:
`Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>`

## 3. Fixed experimental design — identical for every agent

- **Seeds: 0, 1, 2.** Always all three. Matched across arms: arm A seed 1 must
  be compared against arm B seed 1.
- **Lengths: 128 primary.** 200 as a secondary check where budget allows.
- **n = 8 samples per (arm, seed) => 24 proteins per arm.** No arm is
  evaluated on fewer than 24.
- Reference populations already on disk: `data/crystal/*.pdb` (experimental),
  `data/structures/*.pdb` (AFDB, filter mean pLDDT >= 80),
  `data/crystal_raw/*.pdb` (raw, with ligands and all chains),
  `results/knob_samples.npz` (the cached 80-sample LD1 bank).
- Uncertainty: **protein-level bootstrap, 4000 draws**, percentile CIs.
  Residues within a protein are not independent — never bootstrap residues.
- Multiple comparisons: Bonferroni over the number of arms compared against
  the baseline. State the corrected alpha in your output.

## 4. The five benchmark arms (coordinator assembles; agents feed them)

| arm | definition | owner |
|---|---|---|
| **B0** default | shipped settings, `local_latents.sc_scale_noise = 0.1` | Agent 3 |
| **B1** tuned noise | best independent backbone/latent noise found by sweep | Agent 3 |
| **B2** high noise + established refinement | B1-or-higher noise then FASPR/SCWRL/Rosetta | Agent 5 |
| **B3** high noise + physical guidance | our training-free guidance in the hook | Agent 4 |
| **B4** literature baselines | e.g. MPNN redesign, best-of-N / noise search | Agents 1, 3 |

Our existing greedy chi1 repacker (`scripts/baseline_repack.py`) is the **weak**
baseline, included for reference only — it is already known to destroy H-bonds
(-42%) and salt bridges (-37%).

## 5. Metrics — one definition each, no re-invention

Reuse these implementations; do not write a second version of a metric that
already exists:

| metric | definition / source |
|---|---|
| **designability (primary)** | scTM + scRMSD of ESMFold(**the model's own sequence**) vs the generated structure, plus mean pLDDT. Agent 2 owns the pipeline. |
| designability (secondary) | standard self-consistency: ProteinMPNN(8 seqs) -> refold -> best scTM vs generated backbone |
| hydrophobic patches | `scripts/diag_hydrophobic_patches.py`: RSA >= 0.25, CB-CB <= 8 A single linkage. Primary: **P(largest >= 6)**; also patches>=3, exposed-hyd SASA |
| `surf_ratio` | P(hyd \| RSA>0.5) / own hydrophobic fraction, as `scripts/exp_correction_noise.py::measure` |
| chemical diversity | chi1 entropy, rotamer-state TVD vs AFDB, within-well sd — `scripts/audit_structural.py` |
| sequence–structure compat. | burial/hydrophobicity odds ratio (RSA<0.25), and MPNN recovery of the model's own sequence |
| clashes | non-bonded heavy-atom pairs < 2.2 A per residue, excluding \|i-j\|<=1; plus near-clash at 3.0 A |
| H-bonds / salt bridges / buried unsatisfied polar | `scripts/audit_structural.py` (3.5 A / 4.0 A / RSA<0.25) |
| covalent geometry | CA-CA consecutive distance mean+sd; bond/angle/omega deviation |
| **aggregation risk** | total exposed hydrophobic SASA and **largest patch area in A^2** — the recognised structural determinant. Label it a proxy; no sequence-based predictor is installed. |
| runtime | wall-clock seconds per sample, **including** decode/differentiation/refinement overhead |

`MAX_ASA` is the Tien et al. 2013 **theoretical** Gly-X-Gly scale, so RSA > 1
is legitimate. Pi-periodic chi2 (ASP/GLU/PHE/TYR) is folded into [-90, 90).

## 6. Pre-registered gates and success criteria

**Validity gates — an arm failing ANY gate is reported as failed and its
headline metric does not count, however good it looks:**

- V1 CA-CA consecutive distance: mean in [3.75, 3.85], sd <= 0.10 A
- V2 clashes <= 0.10 per residue
- V3 Rg/L^0.38 in [1.95, 2.45]
- V4 mean RSA in [0.20, 0.45]
- V5 n >= 24 proteins actually measured

**Agent 2's pipeline gate (blocks all designability claims):** the refolding
pipeline must be validated on >= 10 known structures and reproduce
scTM >= 0.8 against the deposited coordinates for their own sequences. If this
fails, designability is **not reported at all** — clash counts are NOT a
substitute.

**SUCCESS CRITERION (the user's, and it is strict):** a measurable improvement
in the quality–diversity trade-off over the **strongest existing baseline**,
not over default La-Proteina. Concretely, an arm wins only if it **Pareto-
dominates** the best baseline:

1. designability not worse — its scTM CI lower bound >= the baseline's scTM
   point estimate; **and**
2. a diversity metric strictly better — P(largest >= 6) by Fisher exact, or
   chi1 entropy by bootstrap, with the CI excluding the baseline at the
   Bonferroni-corrected alpha; **and**
3. all validity gates V1-V5 pass; **and**
4. runtime overhead reported honestly.

**Abandonment rule:** if a tuned existing method (noise, FASPR, MPNN) achieves
the same frontier, say so explicitly and abandon the proposed method. A
rigorous negative result is the expected outcome and is worth more than a
confounded positive one.

**Exploratory vs final:** tuning happens on **seed 0 only**. Final numbers are
computed on **all three seeds** with the configuration frozen beforehand.
Record the frozen config in your write-up before reporting final numbers. Do
not select metrics or thresholds retrospectively.

**Aggregation caveat the user requires:** explicitly test whether recovering
exposed hydrophobic patches raises aggregation risk. Do not assume matching
natural frequencies is beneficial.

## 7. Known pitfalls, paid for already

- `laprot.encoder._add_paths()` must run before `from openfold.np import residue_constants`.
- The bank's mask key is `M`, not `mask`.
- ALA and GLY are keys of `CHI_ATOMS` with **empty** lists — membership alone is not enough.
- NumPy 2 removed `ndarray.ptp`; use `np.ptp(x)`.
- `df.pop` is a DataFrame method: `df.pop == "x"` is `False`, use `df["pop"]`.
- The decoder's atom mask is indexed by the **predicted** identity, so atom
  displacement is blind to identity change.
- `ca_nm` is nanometres, `coords_ang` is Angstrom: `10 * ca_nm == coords_ang[:, 1, :]`.
- `FlowSampler.sample(nres, nsamples, seed, hook)`; `hook(step, x)` fires after
  every Euler step with live `local_latents` / `bb_ca` and may mutate in place
  or return a replacement.
- A mid-trajectory `x_t` is **not** a sample. Decoding it is off-distribution.
  Guide on **predicted clean** structures, never raw noisy intermediates.
- `head` cannot line-buffer: never end a Monitor filter with `| head -N`.
- Low step counts give nonsense geometry (CA-CA 23 A at 25 steps), not better
  proteins. Never read a low-step arm as a quality win.
