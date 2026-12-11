# Figure 3 — Molecular view of three successful interventions

**Claim.** The latent edit rotates a real side chain about its Cα–Cβ bond,
keeps the amino-acid identity, and moves the Cα by **exactly zero**.

## Source
| | |
|---|---|
| script | `figs/fig3_molecular.py` |
| selection pool | `results/steering.parquet` |
| directions | refitted from `results/canonicalised.parquet` |
| structures written | `fig3_structures/*.pdb` (6 files, before/after × 3) |
| sidecar | `fig3_molecular_steering.json` |

This figure **re-runs the intervention** (same frame, same directions, same
decoder call as `scripts/part_b.py`) rather than reusing a cached image, so the
PDBs on disk are the exact coordinates plotted. Cost: 3 encoder + 3 decoder
passes.

## Selection rule, fixed before any rendering
1. Keep dose-6 direction-arm cases that are successful on the **strictest**
   criterion: target reached **and** identity unchanged **and** zero new clashes
   **and** backbone shift < 0.10 Å. → **185 qualifying cases**.
2. Take the **three most frequent amino-acid types** among them, so the examples
   are typical rather than exotic.
3. Within each type, order by |χ₁ − ideal(target)| and take the **median** case.

Step 3 is the anti-cherry-pick clause: these are ordinary successes, not the
three best available.

## The three cases
| protein | residue | transition | χ₁ before → after | target ideal | Cα moved | clashes | identity |
|---|---|---|---|---|---|---|---|
| A0A0P6XR31 | LEU 44 | m→t | −66.3° → −174.3° | 180° | 0.00 Å | 0 → 0 | kept |
| A0A0G1R5U0 | SER 49 | m→t | −58.0° → −173.5° | 180° | 0.00 Å | 0 → 0 | kept |
| A0A0K8VPL0 | THR 2 | m→p | −51.8° → +55.6° | +60° | 0.00 Å | 0 → 0 | kept |

Cα displacement is **identically zero**, not merely small: the decoder consumes
(z, Cα) and passes Cα through (verified elsewhere to 1.2 × 10⁻⁶ Å). Holding the
backbone fixed while editing the latent is exact by construction.

## Rendering
PyMOL is not installed on this machine. Rendering is matplotlib 3-D sticks from
the same coordinates written to the PDB files, so the figure can be regenerated
in PyMOL unchanged. Camera (elev 18°, azim −62°) and a 3.9 Å half-span box are
**identical within each column**. Orange marks the rotated Cα–Cβ bond and the
four χ₁ atoms; pale gray in the lower row is the pre-intervention side chain.

## Limitations
- Three cases out of 185 are an illustration, not evidence. The evidence is
  Figure 2.
- These are the *successful* cases by construction. 38.5% of dose-6 edits fail
  the no-new-clash criterion and none of those are shown here.
- Structures are decoded from an AFDB input, so the "before" is already a
  reconstruction, not the deposited model.

## Provenance
Our own experiment.
