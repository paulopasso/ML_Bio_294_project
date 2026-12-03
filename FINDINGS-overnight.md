# Overnight findings — La-Proteina's quality–diversity trade-off on surface chemistry

**For Abdullah and Prof.** Draft of 2026-12-03, ~01:20 PST. Numbers below are
committed and reproducible; items still running are marked **[open]** at the end.
Full decision log: `OVERNIGHT-PROTOCOL.md`, amendments 21–33.

---

## 1. The result in one line

> **Raising La-Proteina's latent-noise knob buys real, physically-measurable
> surface hydrophobicity at a cost of ~33 points of usable yield. ProteinMPNN
> redesign buys the yield back and destroys the chemistry. The two do not
> compose.**

| arm | usable (fold gates) | scTM | surface chemistry vs default |
|---|---|---|---|
| **B0** default La-Proteina | 86.7% | 0.933 | baseline |
| **B1** latent noise η_z = 1.0 | **53.3%** | 0.791 | **+2.25 HYD6 patch residues (significant)** |
| **B4** MPNN redesign of B0 | 96.7% | 0.964 | gain absent |
| **combination** B1 + MPNN | 98.3% | 0.967 | **gain retracted — it was alanine** |

Three agents measured the three halves independently: the paired interaction is
the *mechanism*, the refolding column is the *cost*, the weighted chemistry is
the *benefit*.

---

## 2. What we set out to do, and what actually happened

The plan was **selective sequence repair**: preserve the unusual chemical
environments high-noise sampling creates, repair the rest. Overnight this went
through three complete reversals, each forced by measurement:

1. **Premise looked false.** Full redesign *improved* the chemistry → the
   combination became the headline (20/30 usable vs the baseline's 14/30).
2. **The headline collapsed.** Three independent audits killed it (§4).
3. **The premise turned out true after all**, but only on high-noise parents
   and only once alanine left the metric — which is why selective repair is now
   running as the one remaining way the two effects could compose. **[open]**

---

## 3. What we can defend

**(a) The latent-noise knob is a real, unexplored axis.** Every shipped
La-Proteina config pins η_z = 0.1 and sweeps the *backbone* noise instead;
Table 1 never varies η_z. Raising it closes **87% of the weighted deficit to
natural** on surface hydrophobicity, with **flat radius of gyration**
(2.122 → 2.090) — so this is genuine surface chemistry, **not** the protein
merely unfolding. All amount-metrics significant:

| B1 − B0 | difference | 95% CI |
|---|---|---|
| HYD6 patch | +1.633 | [+0.600, +2.700] |
| weighted patch (Phe-equivalents) | +2.422 | [+1.195, +3.691] |
| weighted enrichment | +0.240 | [+0.189, +0.291] |

This survives the hard test. Restricted to proteins that **actually fold**, the
amount-metrics are **unchanged** — weighted enrichment +0.240 → +0.223,
weighted exposed/residue +0.0497 → +0.0473 — so **the gain among proteins that
fold is the same size as the gain overall, and is therefore not an artifact of
unfoldable junk.** (Caveat: conditioning on folding is selection on an outcome,
so this is a robustness check, not a randomised contrast. The *contiguity*
metrics do grow under conditioning, but contiguity is the fragile family the
alanine artifact inflated, and growth under outcome-based selection is simply
what selection does — it is not quoted as an effect size.)

**(b) Why the two don't compose — measured, not assumed.** On *identical*
backbones, redesign **adds** strict-set patch on default parents
(**+0.700, p = 0.0047**) and **removes** it on high-noise parents
(**−1.100, p = 0.0048**) — non-overlapping CIs. It rewrites 61–66% of residues,
overwriting the very placements the noise created. The two are competing for
the same degrees of freedom.

**(c) Sequence, not backbone, is the binding constraint on yield** — redesign
multiplies usable yield ~10× over La-Proteina's own sequence. *(Not novel: the
gap sits in La-Proteina's own Table 1, co-designability 68.4 vs MPNN-8
designability 93.8, uncommented.)*

---

## 4. What we retracted, and why it is the most useful part

Our own primary diversity metric was **gameable**, and we proved it against
ourselves:

- **A random permutation of the sequence beats our best method *and* beats
  deposited crystals** on patch size (16.42 vs 10.37 vs 11.10).
- **The threshold is cleared by chance 95% of the time**, and every real arm —
  crystals included — passes it *less often than chance*.
- **The ranking flips on the choice of hydrophobic alphabet.** Our apparent
  +3.53 gain was **alanine padding**: 35.7% ALA in the patch against nature's
  22.8%, at the lowest per-residue hydrophobicity of any arm. Patch *count*
  rose; hydrophobic *mass* did not.
- **No weighting scheme rescues it** — a permuted sequence genuinely has more
  exposed hydrophobicity, correctly weighted, *because it does not fold*.

**Conclusion with teeth: exposed hydrophobic surface is not a quality metric in
any formulation. It is only meaningful conditioned on folding.** Our joint
criterion survives only because the folding gate does the work — and of the two
folding gates, scTM is load-bearing while pLDDT is itself composition-gameable.

**Generated backbones also fail geometry calibrated on 180 natural structures
50–60% of the time**, binding almost entirely on steric clash (2.2× the natural
ceiling). This is invisible to every gate in the literature because **nobody
calibrates gates on natural structures.**

---

## 5. The likely contribution

Not the method — that is published. Genie (ICML 2023) already selects its noise
scale by a harmonic mean of designability and diversity, using the same symbol
η; and La-Proteina's own authors have retrained on MPNN-distilled sequences to
remove the need for redesign.

What survives is **the axis and the evaluation**. Across **18 surface-chemistry
terms × 10 papers**, aggregation propensity, SAP, Kyte–Doolittle, solvation and
hydrophobicity appear **zero times**. Genie's F1 cannot separate our two
redesigned arms *at all*, because its diversity term is structural and blind to
surface chemistry. We have a frozen joint metric that survives seven adversary
families that defeat four published alternatives (hypervolume, Genie-F1,
novelty search, compute-normalised yield) **and our own criterion**.

---

## 6. Limitations we state rather than wait to be asked

- **n = 30 is underpowered.** The combination-vs-baseline null is
  0.000 [−0.233, +0.233], power 0.25. Settling it needs **n ≈ 90–113/arm** —
  more samples, not more metrics. Scale-up in progress. **[open]**
- Our patch threshold and aggregation range are **chosen, not derived**; SAP
  was defined from full-antibody MD, not static structures.
- Single length (L = 128), single model, CPU-only; no retraining possible.
- If NVIDIA's retrained checkpoint is released, our comparison must be re-run
  against it — it is not currently public.

---

## 7. Still running **[open]**

Patch survival through folding · scale-up to n = 113 · negative-alanine-bias
redesign (decides whether the retraction is final) · MPNN temperature sweep
(tests whether *their* knob substitutes for ours) · selective repair pilot ·
adversary nulls refolded rather than inherited.
