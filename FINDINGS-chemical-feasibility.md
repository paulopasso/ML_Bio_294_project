# Findings: which bottleneck limits La-Proteina's chemical controllability?

Branch `research/chemical-feasibility-and-representation`.
Preregistration: `PREREG-chemical-feasibility.md` (+ Amendments 1, 2).
Log of what was tried, what broke and what was corrected:
`RESEARCH-LOG-chemical-feasibility.md`.

**Unit of inference throughout: the protein. 8 independent generated proteins
and 8 natural crystal references.** That is a small number of clusters and it
is the binding limitation on everything below. No residue-level interval is
quoted as protein-level evidence anywhere in this report.

---

## The answers

**1. Is the desired chemical improvement physically achievable?**
**Yes, decisively.** With sequence fixed, *all* backbone heavy atoms fixed, and
hard whole-structure validity constraints, discrete χ1/χ2 rotamer choice alone
reaches `surf_ratio` **0.6913** from 0.4963 — the AFDB natural value is 0.649 —
a gain of **+0.1950 [+0.0853, +0.3260]**, with clash unchanged, H-bonds
*improved* (+0.53%), peptide geometry untouched (`cn_bad` = 0), and **half the
side-chain movement** of the latent method. 7/8 proteins improve.

**2. Does La-Proteina's representation preserve it?**
**Yes.** Through the frozen encoder and decoder, `R_F = 0.801`, with the
absolute cycle-controlled numerator at **+0.1562 [+0.0658, +0.2620]** and zero
identity changes. Natural crystals reconstruct at **0.267 Å** side-chain RMSD
with a `surf_ratio` change of −0.0106. The autoencoder is not a lossy
bottleneck for this property.

**3. Does the flow model adequately sample these configurations?**
**No.** Three independent lines of evidence, one of which was already in the
repository:

- AE reconstructions reproduce natural χ1 marginals at **0.0056** TVD against
  a **0.0172** sampling floor — below the noise of the comparison — while
  LD1-generated proteins sit at **0.1256** and retain only **49.6%** of natural
  side-chain coordination.
- **Merely re-encoding a generated structure improves its chemistry for free:
  +0.0197** `surf_ratio`, which is **32% of Agent 4's entire gradient
  intervention**, obtained with no objective and no optimization.
- Flow-sampled `z₀` carries more spread than encoder latents in **7/8**
  dimensions for `E(S₀)`, and in **4/8** dimensions even against encoded
  **natural** proteins (dim 1: 0.923 [0.856, 0.996]; dim 2: 0.825
  [0.781, 0.871]). Dimension 5 runs the other way (1.118 [1.066, 1.175]), so
  this is **dimension-specific, not a uniform narrowing**.

**4. Are the configurations locally accessible through latent optimization?**
**Only partly, and constrained gradients do not help.** `Jᵀ` achieved +0.0621
where **+0.1950 was available at lower structural cost**. Phase E finds the
chemistry and structural-quality gradients nearly orthogonal (global cosine
**+0.056**), so there is little conflict to resolve — and gradient projection
delivers **exactly zero** benefit (projected − plain = +0.0000, CI [0, 0] at
10 and 20 iterations), while failing to protect peptide geometry. Both latent
arms plateau at +0.05 to +0.08 against physical space's +0.1950. The
configurations are **not** fully reachable by local latent descent, and the
limit is not gradient conflict.

**5. Which bottleneck is best supported?**
**Outcome D (generative distribution) and Outcome E (objective) jointly, with a
secondary Outcome A (optimization) component. Outcomes B and C are excluded.**

| outcome | verdict | basis |
|---|---|---|
| **A** optimization | **secondary, real, but not fixable by projection** | 2.5–4× gap between latent arms (+0.05 to +0.08) and attainable (+0.195); gradients near-orthogonal, and projection gives exactly zero benefit |
| **B** encoder | **excluded** | encoder preserves 80% of the improvement (`R_F` = 0.801) |
| **C** decoder representation | **excluded** | decoder reproduces improved *and* natural chemistry; natural recon 0.267 Å |
| **D** generative distribution | **primary** | AE 0.0056 vs LD1 0.1256 TVD; free +0.0197 from re-encoding; latent spread mismatch in 4/8 dims vs natural |
| **E** biological / objective | **primary, but *objective* not biological** | chemistry is physically free (so not biological); but the two chemistry metrics **rank methods oppositely** |

**6. What correction is justified?**
See §5. The short answer: **not another latent optimizer.**

---

## 1. Phase A — the damage was largely a measurement artefact

The metric behind every "H-bond" number in this project
(`audit_structural.analyse`) counts, for each **side-chain** polar atom, how
many neighbouring residues carry any N/O within 3.5 Å. It has **no angular
criterion**, and backbone `N`/`O` are verifiably absent from its focal-atom
list, so **backbone–backbone hydrogen bonding is invisible to it**.

A replacement was built and **validated before use**: constructed amide
hydrogens with N–H···A ≥ 120° for backbone donors, a heavy-atom surrogate
(≥ 110°) for rotatable side-chain donors. On 30 natural crystals it recovers
**0.591** bb–bb bonds/residue, peaks at the α-helical **i→i+4** (40.9% of
bb–bb), agrees with Kabsch–Sander/DSSP at **Jaccard 0.762**, and removing the
angular term inflates counts by **83%** — which is the false-positive load the
legacy metric carries.

Re-measured at Agent 4's operating point (the legacy metric reproduces −30.97%
on these same regenerated structures, so this bears on the original result):

| | change |
|---|---:|
| legacy side-chain contact metric | −31.0% [−37.8, −24.5] |
| **angular H-bonds, total** | **−4.7% [−5.6, −3.8]** |
| backbone–backbone | **+0.4% [−0.9, +1.5]** — unchanged |
| backbone–side-chain | −14.3% |
| side-chain–side-chain | −46.5% |

**The fold's hydrogen-bond scaffold was never damaged.** The loss is
side-chain polar contacts, localised to the residues the intervention moved
(−11.2% on targeted, **+0.25% — zero — on untargeted**; −12.8% buried, 0%
exposed). 9.0% of bonds lost, 4.3% newly formed.

**A-H2 was falsified.** I predicted damage confined to objective-adjacent
quantities. Clashes actually *improve* (−0.030), but **peptide-bond geometry
degrades**: `cn_bad` +0.0168 [+0.0098, +0.0246], `cn_sd` 0.021 → 0.035, rising
monotonically with iterations. That is genuine objective-independent damage,
and it is what Phase E's constraint was then built from.

**A-H3: the backbone moves but is not the cause.** N/C/O RMSD 0.118 Å (Cα
exactly 0, as pinned). The hybrid diagnostic — jt30 side chains on the original
backbone, 0 peptide-bond violations — is *slightly worse* on H-bonds, so the
backbone's share of the damage is ≈0. The hybrid retains **84%** of the
chemistry gain with zero backbone movement, which foreshadowed Phase B.

**A4 — the DLS audit found no implementation error**, and sharpened the
mechanism: with the frozen **per-residue** λ, heavier damping never recovers
`Jᵀ` (λ = 10·σ_max still gives 0.079×) because each residue is divided by its
own σ_max², re-weighting residues against one another; a **global constant** λ
recovers it exactly (1.0000×). `Jᵀ` puts 86% of its energy in the top two
singular directions, DLS 85% in the bottom five.

## 2. Phase B — the chemistry is free in physical space

| arm | gain | H-bonds | Δclash | cn_bad | sc RMSD | bb RMSD |
|---|---:|---:|---:|---:|---:|---:|
| `P1` Jᵀ latent | +0.0621 | **−4.75%** | −0.030 | **+0.017** | 0.870 | 0.102 |
| `P2` repacking | −0.0016 | −1.16% | −0.031 | 0.000 | 0.517 | 0.000 |
| **`T` natural-target** | **+0.1950** | **+0.53%** | 0.000 | **0.000** | **0.414** | **0.000** |

`T` beats `Jᵀ` on every axis at once: **+0.1330** more gain [+0.0710, +0.1948],
**+5.27 pp** more H-bonds [+4.08, +6.41], **−0.0168** `cn_bad`. Not the DLS
trap — its side-chain RMSD is 48% of `Jᵀ`'s, so it is active, not inert.

**B-H2 not delivered:** ordinary repacking gives −0.0016 [−0.0149, +0.0144].
Repacking repairs side-chain *coordination* (established in
`EXPLORATORY-coordination.md`) but does nothing for surface chemistry. Two
different problems; the brief was right to separate them.

**Caveat stated in advance:** the action space is discrete rotamer wells, a
**floor** for the physical-space family. A continuous-torsion or full-energy
packer could do better, so "achievable" is a lower bound.

## 3. The objective is not a safe target

Under *strict* validity — nothing worse than the start on clash or H-bonds —
the search drives `surf_ratio` to **1.184**, i.e. **1.72× natural**. But those
structures have **essentially exactly natural absolute exposed hydrophobic
SASA (0.997×)**, so they are not absurd on that axis. The sharper problem:

| arm | surf_ratio × natural | exposed hyd. SASA × natural |
|---|---:|---:|
| `Jᵀ` | 0.81 | **1.01** |
| `T` | **1.00** | 0.90 |
| `C0` | 1.72 | **1.00** |

**The project's two surface-chemistry metrics rank the methods oppositely**
(Spearman 0.617 across arms). By exposed hydrophobic SASA, `Jᵀ` was *already
at natural* and `T` is 10% short; by `surf_ratio`, the reverse. `surf_ratio` is
a composition-normalised ratio over a narrow RSA > 0.5 shell; the other
integrates over everything. **Any claim of the form "we closed the
surface-chemistry gap" is metric-dependent.** This is Outcome E evidence, and
it only appeared because the optimizer was finally strong enough to reach the
regime — Agent 4's intervention was too weak to expose it.

## 4. Phase C/D — representation is fine; sampling is not

| arm | `R_F` | absolute numerator |
|---|---:|---|
| `T` natural-target | **0.801** | +0.1562 [+0.0658, +0.2620] |
| `C0` strict-validity max | 0.776 | +0.5340 [+0.4241, +0.6719] |
| repacking | **withheld** | denominator −0.0016, CI spans zero |

`R_F` was withheld for repacking per the preregistration rather than reported
with a caveat. The cycle alone shifts `surf_ratio` by **+0.0197**, 32% of
`Jᵀ`'s whole effect, which is why the paired cycle-controlled form was
mandatory: comparing `E(S*)` against `z₀` directly would have credited the
method with the autoencoder's free gain.

**The anti-circularity control passes, after I fixed my own test.** My script
used an absolute 0.05 threshold and printed that the latent shift *was* an
artefact of our objective. The question is comparative: on the correct test,
`E(S*)` exceeds structures our objective never touched by only **+13.8%**
(0.0434 vs `E(S₀)` 0.0381, `E(repacked)` 0.0408). The displacement is generic
to encoder latents, so it is **not** something our objective constructed.

## 4b. Phase E — gradient projection buys nothing, and the reason is clean

A diagnostic, not an optimizer project. `H` was built from **Phase A's**
findings (peptide-bond deviation + soft clash) rather than the legacy H-bond
count, because Phase A showed `cn_bad` is what degraded while backbone–backbone
bonding did not.

| | value |
|---|---:|
| global cosine(g_F, g_H) | **+0.056** |
| residues where the gradients conflict | 47.5% |
| ‖g_safe‖ / ‖g_F‖ after projection | 0.896 |
| ‖g_H‖ / ‖g_F‖ | 0.057–0.111 |

Complete-case comparison (6/8 proteins; two excluded because one arm produced
degenerate structures — see below):

| iters | plain gain | projected gain | plain `cn_bad` | proj. `cn_bad` |
|---|---:|---:|---:|---:|
| 5 | +0.0327 | +0.0373 | 0.0000 | 0.0000 |
| 10 | +0.0466 | **+0.0466** | 0.0013 | 0.0013 |
| 20 | +0.0536 | **+0.0536** | 0.0079 | 0.0052 |
| 30 | +0.0835 | +0.0659 | 0.0171 | 0.0157 |

**E-H1 NOT SUPPORTED.** Projected − plain is **exactly +0.0000, CI [0, 0]** at
10 and 20 iterations, and −0.0176 [−0.0655, +0.0102] at 30. It is **not** the
DLS trap: projected displacement is 1.00× plain's, so the arm is active, it
simply confers no benefit. Projection also fails at its own stated purpose —
`cn_bad` is 0.0157 vs 0.0171, essentially unchanged.

The mechanism is consistent end to end: the gradients are nearly orthogonal, so
there is almost nothing to project out; projection alters the direction's
magnitude by only 10.4%; and `surf_ratio` is a **threshold** quantity
(hydrophobic fraction among RSA > 0.5), so a 10% direction change moves no
residue across the boundary. Hence the exact zeros.

**The important number is the comparison to physical space**: both latent arms
plateau at **+0.05 to +0.08** while rotamer choice alone reaches **+0.1950**
with `cn_bad` = 0 and the backbone untouched. The latent route under-reaches by
**2.5–4×**, and constrained gradients do not close the gap.

**Degenerate structures, counted not dropped:** the descent produced
coincident-atom structures in 3 of 80 decodes (plain at 30 iters: 1;
projected at 30 iters: 2), affecting proteins 4 and 7. These are invalid
structures, and the SASA library aborts the *process* on them (it calls
`exit`, so `try/except` cannot catch it). Both the full-population and
complete-case numbers are reported; the full-population it=30 projected mean
was contaminated by survivorship over 6 of 8 proteins, which is why the
complete-case table above is the one used for inference.

## 5. What correction is justified — and what is not novel

**Not novel, and must not be presented as such.** Damped least squares (Buss,
inverse kinematics). Gradient projection for multi-objective conflict.
Fixed-backbone side-chain packing (Rosetta, PIPPack, FlowPacker, DiffPack).
Surface hydrophobic patch penalties (Rosetta `hpatch`). Buried-unsatisfied-polar
penalties (Coventry & Baker 2021, 3BOP). **Critically: inference-time
reward-guided search over La-Proteina's own latent generator is already
published — Proteina-Complexa does exactly this, with beam search and
Feynman–Kac steering, and explicitly does not require a differentiable
reward.** Any "guided latent search" from this project must be positioned
against it, not offered as new.

**Justified next steps, in order of cost:**

1. **Re-encode, for free.** One autoencoder cycle on a generated structure buys
   **+0.0197** `surf_ratio` at zero optimization cost, with clashes slightly
   improved and identity untouched. A second cycle adds +0.0064 (diminishing).
   This is the cheapest defensible intervention in the project and it was
   sitting in plain sight.
2. **Fix the objective before optimising anything else.** Two metrics that rank
   methods oppositely cannot both be the target. This is a definitional task,
   not a compute task, and every downstream result depends on it.
3. **Physical-space packing, not latent optimization**, if the goal is surface
   chemistry for a *given* backbone: it is 3× more effective, structurally
   free, and needs no gradients.
4. **Latent distribution correction** (Outcome D) is the research-worthy
   direction — the mismatch is concentrated in latent dimensions 0–2 and is
   measurable against encoded natural proteins. But it must be positioned
   against Proteina-Complexa.

**Explicitly not justified:** another latent optimizer, and specifically not a
constrained one. Phase E tested that directly and it returned **exactly zero**
benefit at matched displacement. The optimization gap is real (2.5–4×) but it
is not a constraint-conflict problem, the largest available effect is free, and
the target metric is not yet trustworthy.

## 6. What would be genuinely new

A quantified decomposition of chemical controllability in a **partially latent**
protein generator that separates decoder capacity, encoder inference, flow
sampling and local accessibility — using the autoencoder's own reconstruction
as the reference. The general phenomenon (aggregate-posterior / prior-hole
mismatch; reconstruction quality exceeding sample quality) is well established
in the VAE literature. What is not established is its **measurement for a
partially latent protein generator with chemistry as the probe**, together with
the finding that **the free autoencoder cycle recovers a third of what a
gradient intervention achieves**. That is a diagnosis, not a method, and it is
the only novelty claimed.

**No claim is made** that matching a natural distribution establishes improved
function, stability or experimental designability. Nothing here was refolded;
no co-designability was measured; 8 proteins is 8 proteins.

## 7. Errors found and corrected in this round

Recorded because several would have produced flattering false positives:

1. **The first Phase B run was invalid.** Its validity penalty sampled every
   4th residue — 74% of the structure was unpenalised — and the greedy search
   drove `surf_ratio` to 1.41 with a 20× clash increase while my analysis
   printed "B-H1 SUPPORTED". Replaced with hard whole-structure rejection
   constraints, validated to match `a4_projection.geom` exactly.
2. **An inverted verdict in the B-H2 test** declared repacking "DELIVERED" the
   objective from a gain of +0.0277 with CI [−0.0343, +0.1121], **p = 0.518**.
3. **An inverted anti-circularity verdict** in Phase D3 (absolute threshold
   where a comparison was required) reported the opposite of the truth.
4. **My own first H-bond definition failed its own validation** (peak at
   |i−j| = 2, angular term worth only 3%) and was replaced, not patched.
5. My "`surf_ratio` is gameable" claim was **incomplete**; the real finding is
   metric disagreement.
6. Three crashes from crystal structures with missing atoms parked at the
   origin by `nan_to_num`, and a 21 Å RMSD from comparing a decoder-centred
   frame against a crystal frame.
7. Degenerate decoded structures (coincident atoms) during Phase E's descent
   are **counted and reported**, not silently dropped.
