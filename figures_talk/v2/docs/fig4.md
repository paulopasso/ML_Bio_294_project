# Figure 4 — the chemical realism problem

Two separate files. **4a** is a conceptual schematic (warm tint, marked
`SCHEMATIC`, no axes, no numbers). **4b** is a measured figure (white
background, real axes). They are never combined.

| panel | script | output |
|---|---|---|
| 4a | `figs2/fig4a_hydrophobic_intuition.py` | `figures_talk/v2/fig4a_hydrophobic_intuition.{png,pdf,json}` |
| 4b | `figs2/fig4b_enrichment_bars.py` | `figures_talk/v2/fig4b_enrichment_bars.{png,pdf,json}` |

Each script writes a JSON sidecar with every number it drew.

---

## 4a — the intuition (schematic)

**Takeaway.** Water drives greasy residues into the core; real proteins
nevertheless keep greasy patches on the surface, where they bind partners;
La-Proteina over-segregates and buries more than nature does.

**What is drawn.** Three stylised cross-sections: *The idea* (water pressing
inward, grease driven to the middle), *A real protein* (a less pure core plus
three greasy patches sitting on the surface layer, highlighted), and
*La-Proteina, default* (a solid greasy core and a surface layer with nothing
greasy on it at all).

**Dataset origin.** None. Nothing on 4a is measured. No experimental unit, no
sample size, no statistics. The direction it illustrates is the one measured
in 4b, and the script's docstring records that direction explicitly so the
schematic cannot drift away from the data.

**Honest construction.** All three cross-sections carry *exactly* the same
number of greasy dots (32 of 81), asserted at render time. Only the placement
differs. That mirrors what the metric in 4b does — it divides by each
protein's own hydrophobic fraction — so the picture and the measurement ask
the same question. The figure says so in one gray line.

**Colour.** `S.GREEN` hydrophobic, `S.ORANGE` polar/charged, `S.GRAY` for the
backbone outline and for the solvent, which is a light gray stipple on a warm
tint and is labelled in words. No blue anywhere.

**Limitations a reviewer could raise.**
- A 2-D disc of ~81 dots is not a protein; burial is 3-D and continuous, and a
  real "surface layer" is defined by solvent accessibility, not by a ring.
- Panels 1 and 3 look alike by design. That is the point — the model draws the
  textbook cartoon — but someone could read it as a duplicated panel.
- "Greasy patches are where proteins bind partners" is asserted, not shown.
  The project's own functional-site evidence is the odds-ratio analysis
  (Agent 6 F3: the defensible estimator is 1.600 [1.363, 1.872], not the 2.385
  quoted elsewhere). If challenged in the talk, quote 1.600, not 2.385.

---

## 4b — the measurement

**Takeaway (one sentence).** The default model's surface is far less
hydrophobic than any real protein's — enrichment 0.19 against 0.59 (crystal)
and 0.65 (AFDB) — so it buries too much and exposes too little.

### Source

`results/a6_reproduce.parquet`, column **`sr_rsa`**, written by
`scripts/a6_reproduce.py` (SASA helpers in `scripts/a6_lib.py`). This is the
only saved table that holds all three arms' surface enrichment measured by a
single function, in one run, on one threshold.

The null is computed inside `figs2/fig4b_enrichment_bars.py` from
`results/a6_residues.parquet` (the per-residue `name` / `rsa` / `hyd` that
`a6_reproduce` used). The script asserts that recomputing `sr_rsa` from that
per-residue table reproduces the published column with **max absolute
difference 0.0** across all 260 proteins, so the null is on the same code path
as the bars.

### Metric, as implemented

```python
hyd  = name in {ALA VAL LEU ILE MET PHE TRP PRO CYS}      # HYD9
rsa  = Bio.PDB.SASA.ShrakeRupley(probe_radius=1.40, n_points=480)
       / Tien et al. 2013 theoretical per-residue maximum
expo = rsa > 0.50
sr_rsa = hyd[expo].mean() / hyd.mean()
```

- **Metric column:** `sr_rsa`. *Not* `surf_ratio_free` and *not* `wsurf_ratio`.
  `surf_ratio_free` is identity-free in its burial definition (virtual CB from
  N/CA/C, exposure = CB-neighbour count below a cut) and would change the
  threshold entirely; `wsurf_ratio` replaces the residue set with a
  hydrophobicity weighting. Mixing any of them into this panel would mix
  exposure definitions.
- **Verbal definition on the figure matches the code.** "The fraction of
  EXPOSED residues that are hydrophobic, divided by the overall hydrophobic
  fraction" is literally `hyd[exposed].mean() / hyd.mean()`.
- **Exposure threshold: RSA > 0.50**, strictly greater. Stated on the figure.
  One threshold, one panel. Note that the *patch* statistics elsewhere in this
  project use RSA >= 0.25 — a different threshold for a different metric. They
  are not plotted here.
- **Side chains:** no repacking of any kind. Generated structures carry the
  model's own side-chain atoms, crystals the deposited ones, AFDB the
  predicted ones. Because every arm is treated identically, the repacking
  circularity that inflated the B4 artifact by 72.6% cannot arise here.

### Bars

| bar | value | 95% CI | n (proteins) | mean L | hyd. fraction | origin |
|---|---|---|---|---|---|---|
| La-Proteina, default | **0.1906** | [0.1522, 0.2318] | 80 | 162.8 | 0.378 | `results/knob_samples.npz` — stock LD1, 400 integration steps, **no noise knob**, L 64–300, GENERATED (not refolded) |
| crystal structures | **0.5920** | [0.5498, 0.6343] | 90 | 166.3 | 0.428 | `data/crystal`, deposited PDB entries |
| AFDB structures | **0.6496** | [0.6113, 0.6870] | 90 | 154.9 | 0.434 | `data/structures`, AlphaFold DB, mean pLDDT >= 80 |

Filtering (identical for all arms, `scripts/a6_reproduce.py::structures` via
`results/hydrophobic_patches.parquet`): 40 <= L <= 320, no non-canonical
residues, complete canonical atom37 side chains, AFDB additionally mean
pLDDT >= 80.

**Experimental unit: the protein.** Bars are means over proteins; whiskers are
a 95% iid bootstrap resampling **proteins** (20 000 draws, seed 0). Nothing is
pooled over residues.

### The null — and why it is on the figure

`sr_rsa` is **non-monotone**. Random placement of the same composition drives
it to 1.0; real proteins sit *below* 1.0 because hydrophobics are
preferentially buried. Without the null line an audience reads the y-axis as a
quality scale and concludes the model is "worse at being greasy", which is the
wrong frame: the model is *further from nature in the direction of excess
burial*, and the interventions elsewhere in this project push enrichment *up*
toward nature, not down.

- **Plotted null: 0.9997, 95% CI [0.9945, 1.0048]**, over all 260 proteins.
  Within-protein permutation of the residue labels, 20 draws per protein,
  geometry and composition held fixed. Per arm: generated 0.9975,
  experimental 0.9965, AFDB 1.0047.
- **Independent corroboration** from a completely different pipeline:
  `results/a5_null.parquet` (`scripts/a5_null.py` — composition-matched
  sequences on high-noise backbones, FASPR-packed, mdtraj SASA) gives
  `surf_ratio` **1.0286 [0.9959, 1.0617]**; per arm 1.0210 (`shuf_mpnn`),
  1.0285 (`shuf_ld1`), 1.0362 (`comp_nat`). The brief's expected 1.02–1.04 is
  confirmed. I plotted the 1.00 permutation null instead because it is on the
  same proteins and the same code path as the bars; the a5 value is not
  directly comparable (different backbones, repacked side chains).

### Controls already in the repo that this panel rests on

- **C7** (`results/a6_controls.parquet`): Biopython vs mdtraj SASA agree to a
  mean relative deviation of 0.0100 over 12 structures. The choice of SASA
  implementation does not drive the gap.
- **C6**: replacing HYD9 with a random 9-of-20 residue set pushes generated
  `sr_rsa` from 0.159 to 0.913 and crystal from 0.596 to 0.986. The metric is
  reading real chemistry, not an arbitrary labelling.
- **C5**: P(hyd | buried) 0.5991 vs P(hyd | exposed) 0.2760 over 40 proteins.
- **Length restriction** (Agent 6, A3): the arms are already length-matched
  (162.8 / 166.3 / 154.9), and restricting to common length windows leaves the
  deficit intact.

### Numbers I rejected, and why

| rejected | where it comes from | why rejected |
|---|---|---|
| **0.155** | `results/a3_noise_sweep.parquet`, arm `bb0.1_lat0.1`, 46 rows | **Pooling artifact.** The 46 rows span three heterogeneous sub-arms — 30 canonical L=128 at 0.1607, 8 exploratory L=128 at 0.1825, 8 exploratory L=200 at 0.1041 — because the filter `~arm.contains("PILOT\|FINAL")` does not exclude `stage == "exploratory"`. Separately, a "0.155" in repo prose is **0.155 Å all-atom motif RMSD** from the LD4 experiment: a unit confusion, not an enrichment value. Do not use. |
| **0.182** | `a3_noise_sweep.parquet`, `stage == "exploratory"`, L=128; equivalently `a5_proteins.parquet` `source == "a3_bb0.1_lat0.1_L128"`, `refiner == "none"` | n = 8. An exploratory pilot of the same setting, far too small for a headline bar. |
| **0.1607** | `a5_b4.parquet` `b0/none` == `a5_proteins.parquet` `source == "low"`, `refiner == "none"` | Legitimate and reproducible (the two tables are bit-identical; I verified), but n = 30 on the canonical L=128 bank. It pairs with the n=30 natural references and belongs on the η_z-sweep figure, labelled as such — not here. |
| **0.6902** (crystal) | `results/cf/cf7_cycle.parquet`, arm `nat`, n = 8 | A different population: extra filters 60 <= L <= 200 and complete side chains. |
| **0.4963** | `cf7_cycle` `gen_z0` / `cf8_phaseB2` `P0` | Not the default arm — these are the high-noise generated arms. |
| `surf_ratio_free`, `wsurf_ratio` | `a5_b4.parquet` | Different exposure definitions (CB-neighbour count; hydrophobicity weighting). Including them would mix thresholds inside one panel. |

### Discrepancies with repo prose

1. **Three mutually incompatible natural reference pairs exist in the repo**:
   0.5920 / 0.6496 (n = 90/90, `a6_reproduce`), 0.5946 / 0.6457 (n = 30/30,
   `a5_proteins` / `a5_b4`), and 0.6902 crystal (n = 8, `cf7_cycle`, extra
   filters). This figure uses the n = 90/90 pair and names it on the figure.
   **Other figures in this deck use the n = 30 pair**, so the natural
   reference lines differ slightly between slides. If anyone lines the slides
   up, say so rather than explaining it away: the populations differ, the
   conclusion does not.
2. **`fig6a_tradeoff.json` plots 0.1547 for the default arm** and the n = 30
   natural references alongside it. That is the pooling artifact described
   above combined with the other reference pair. Flagged for the orchestrator;
   I did not edit another agent's figure.
3. **Direction.** Several repo write-ups state the direction backwards. The
   confirmed reading, used throughout both panels: random placement = 1.0,
   naturals sit *below* 1.0, the model sits far below the naturals, therefore
   the model **under-exposes** hydrophobics and the interventions push
   exposure **up** toward nature.
4. `scripts/a5_b4.py` names `surf_ratio_free` "identity-free", and its own
   amendment-25 note already corrects this: it is immune to *repacking* but
   not to *relabelling*, because the selection still reads the sequence. Not
   used here, but worth knowing if anyone asks why this panel uses `sr_rsa`.

### Limitations a reviewer could raise in the talk

- **Generated, not refolded.** The model bar is measured on La-Proteina's own
  co-generated all-atom output. It is not an ESMFold refold, and it is not
  experimental. A sceptic can ask whether the model's side-chain placement is
  simply low-quality rather than systematically over-buried; the identity-free
  burial checks (Agent 6, A1) and the weighted metrics in `a5_b4` were built
  to answer that, but they are not on this slide.
- **n = 80 / 90 / 90 proteins**, single sampling configuration, one checkpoint
  (`LD1_ucond_notri_512`). Nothing here speaks to other La-Proteina variants
  or to the conditional models.
- **HYD9 includes alanine and proline.** Amendment 25 showed the 9-set is
  sensitive to alanine loading; the strict 6-set (VLIMFW) over-corrects,
  because crystals carry 22.8% alanine in their own largest patch. The
  sensitivity table lives in `a6_set_sensitivity.parquet`; the C6 control
  above shows the gap is not an artifact of the set choice.
- **Composition differs between arms** (hydrophobic fraction 0.378 generated
  vs 0.428 / 0.434 natural). The metric divides by each protein's own
  hydrophobic fraction precisely to absorb that, but the division is exact
  only if exposure and composition are independent, which is not guaranteed.
- **The bars are not an independent replication of each other.** They are one
  code path by design — that is what makes them comparable — so a systematic
  error in that path would move all three. The a5 pipeline reaching
  0.1607 / 0.5946 / 0.6457 through mdtraj and a different parser is the
  independent check, and it agrees on the conclusion.
