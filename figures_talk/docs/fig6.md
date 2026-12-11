# Figure 6 — Side-chain optimisation and autoencoder capacity

**Claim.** Natural-level surface chemistry is physically reachable on a
generated backbone without touching the backbone or the sequence; the
autoencoder retains about 80% of that improvement; and the size of the claim
depends on which metric you use.

## Source
| | |
|---|---|
| script | `figs/fig6_sidechain.py` |
| search | `results/cf/cf8_phaseB2.parquet` |
| round trip | `results/cf/cf7_cycle.parquet`, `results/cf/cf7_cycle.json` |
| retention statistics | `results/cf/cf11_phaseCD.json` |
| sidecar | `fig6_sidechain_and_autoencoder.json` |

## Arms
| arm | meaning |
|---|---|
| `P0` | generated baseline, η_z = 1.0 bank |
| `T` | **target-directed** rotamer search, `SR_TARGET = 0.649` (the AFDB mean) |
| `C0` | **unconstrained** rotamer search, no target cap |
| `R` | random-rotamer control at matched move budget |

Every backbone atom is frozen; only χ angles move. Acceptance gates on the
**validated angular H-bond metric** (`cf_hbond`), whole-structure, no
subsampling — not on a distance-only proxy.

## Panel A — paired, per protein
Eight proteins, all eight improved. Paired Δ surf_ratio = **+0.206**,
95% CI [0.110, 0.330] (20,000-draw paired bootstrap over the 8 proteins).
Crystal reference 0.690.

## Panel B — the claim is metric-dependent
Values relative to crystal:

| metric | generated | rotamer search | unconstrained |
|---|---|---|---|
| surface enrichment (normalised) | 0.72 | **1.01** | **1.60** |
| absolute exposed apolar area | 0.88 | 0.92 | 0.97 |
| fraction of hydrophobics exposed | 0.60 | 0.77 | 1.07 |

The unconstrained arm reaches **1.60× crystal** on the normalised ratio while
sitting at **0.97×** on absolute area. **The mechanism:** generated backbones are
over-compact (mean RSA 0.280 vs 0.322 natural), so there is less total surface
to work with. Rotating side chains redistributes surface; it cannot create it.
A claim stated only on `surf_ratio` is therefore not safe.

## Panel C — retention through the autoencoder
R_F = [F(cyc S*) − F(cyc S0)] / [F(S*) − F(S0)]

| quantity | value | 95% CI |
|---|---|---|
| improvement before round trip | +0.195 | [0.085, 0.325] |
| improvement after round trip | +0.156 | [0.066, 0.262] |
| **R_F** | **0.801** | **[0.680, 0.902]** |
| re-encoding alone (control) | +0.020 | [0.000, 0.055], p = 0.19 |

**The CI on R_F was absent from the original analysis** — `cf11_phaseCD.py:86`
carries a comment promising a paired bootstrap above a line that simply divides
two point estimates. It is computed here and it clears the pre-registered 0.5.

**Encoding used the deterministic posterior mean**, not a stochastic latent
sample (`cf7_cycle.json: encoder_deterministic = true`; Cα alignment max
difference 1.192 × 10⁻⁷ Å).

## Supporting statistics
| | rotamer search (T) | re-encoding cycle |
|---|---|---|
| backbone RMSD | 0.000 Å (frozen) | 0.042 Å |
| side-chain RMSD | 1.23 Å | 0.066 Å |
| Cα RMSD | 0.000 Å | 0.000 Å |
| sequence identity changed | 0% | 0% |
| clash / residue | 0.0342 → 0.0342 | 0.0322 |
| H-bonds / residue | 0.9111 → 0.9180 | 0.9072 |

No structural cost: clashes unchanged, H-bonding marginally better, backbone
untouched.

## Limitations
- **Eight proteins.** Every interval here rests on eight clusters. This is the
  weakest-powered of the central experiments.
- The "free +0.0197 from re-encoding" is **one protein out of eight**:
  per-protein cycle gains are 0.0184, 0.1394, 0, 0, 0, 0, 0, 0. Six are exactly
  zero and the control's p = 0.19. The standing recommendation to re-encode is
  **not supported by its own data** and should be dropped.
- The search optimises the same `surf_ratio` it is scored on in panel A; panels
  B and C are the independent checks.
- Nothing here was experimentally validated, and no claim implies these proteins
  would fold or function better.

## Provenance
Our own experiment.
