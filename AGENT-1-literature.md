# Agent 1 — literature, novelty verdict, and baselines for arm B4

Branch `latent-knob`. Written against `PROTOCOL-benchmark.md` section 0 (what is
established), section 4 (the arms) and section 6 (the abandonment rule).

Everything below was checked against primary sources, in two passes: a first
sweep, then a deliberately adversarial second sweep whose job was to find out
we are *not* novel. It succeeded, and it also **corrected a factual error in
the first draft of this file** (what RFdiffusion's potentials are
differentiated with respect to — see §1, item 6). Where I could only read an
abstract page and not the body, I say so. Where a search engine summarised a
paper and I could not verify the mechanism, I say so rather than dressing it up
as a citation; §5 lists the items still flagged unverified.

---

## 0. VERDICT on the WINNING ARM: raised latent noise + MPNN redesign

**Written 03:xx PST 2026-12-03, after the method changed. Blunt version: the
pipeline is not novel and I would not claim it. Two of the three things the
coordinator hoped were unreported are published, one as the standard
evaluation protocol of the entire backbone-diffusion literature. What survives
is the *axis we measure on* and the *specific knob*, not the recipe.**

### Item 1 — "raise noise for diversity, let a fixed-backbone designer absorb the quality cost": PUBLISHED, and it is the field's default protocol

This is the answer I least wanted to give and the one I am most confident in.

For backbone-only generators, **designability is *defined* as the result of
discarding nothing and redesigning with ProteinMPNN, then refolding.** So
every sampling-noise sweep in that literature is already, by construction,
"raise the noise, let MPNN absorb the cost, measure what is left". It is not a
method anyone proposed; it is how the field reports results.

The explicit statements:

- **RFdiffusion's own README** recommends `denoiser.noise_scale_ca=0.5` and
  says in so many words that noise reduction *"improves the quality of models
  coming out of diffusion, but at the expense of diversity"*, with separate
  knobs for translations (`noise_scale_ca`) and rotations
  (`noise_scale_frame`). <https://github.com/RosettaCommons/RFdiffusion>
- **CA_RFdiffusion** (Baker lab) documents a community sweep — 0.05 found
  *"most effective for efficiency of generating designs that pass filters"* —
  and explicitly invites *"higher noise_scale to trade diversity for
  efficiency of passing design filters"*.
  <https://github.com/baker-laboratory/CA_RFDiffusion>
- **Genie** (Lin & Alquraishi, ICML 2023) — **read in full from the PDF, all
  quotes below verified verbatim**, <https://proceedings.mlr.press/v202/lin23a/lin23a.pdf>.
  §3.2: *"we adjust the noise scale at sampling time by multiplying the
  sampled noise vector with a constant factor η, analogous to low-temperature
  sampling"* — **note they call it η, the same symbol La-Proteina uses.**
  Appendix D.1: *"Generally, lower sampling noise leads to higher quality
  structures at a cost of lower diversity. With a sampling noise scale of 0.4,
  Genie achieves an optimal balance between sample quality and sample
  diversity."* And §3.2: *"To better assess this tradeoff between
  designability and diversity, we compute the F1 score as the harmonic mean of
  designability (p_structures) and diversity (p_clusters)"*, with β = 1 "to
  weigh both equally". Designability is **ProteinMPNN at sampling temperature
  0.1, eight sequences per structure, refolded with OmegaFold (ESMFold also
  tried, "similar trends"), scTM > 0.5**; diversity is clusters over total at
  TM cutoff 0.6.
  **This is our arm's logic, published in 2023, with a scalar objective over
  the noise knob and the same symbol for the knob.** Genie sweeps η, finds its
  designability cost is absorbed by eight MPNN redesigns, and picks the
  optimum. We cannot claim that as a method.
  **Two things in its favour for us, both verified:** its F1 terms are *both
  population-level fractions* (counts over total generated), so it is not a
  per-protein joint score — Agent 7's framing survives; and the strings
  "hydrophobic", "SASA", "solvent-accessible" and "surface" appear **zero
  times in the entire paper**. It optimises η against *fold* diversity only.
- **Proteina** (ICLR 2025 oral) sweeps γ and states noise reduction *"often
  improv[es] designability at the cost of diversity"*, while conceding it *"is
  not a principled way to reduce the temperature"*.
- A Generalized-Poisson-Flow ablation puts numbers on the same curve: γ=0.3
  → designability 97.7 / diversity 0.27; γ=0.5 → 82.6 / 0.45.
  <https://arxiv.org/abs/2607.09039>

**There is no method contribution in "raise the noise and redesign".** If we
write that sentence as a contribution, Genie's §F1 noise sweep is the reviewer's
one-line rebuttal.

### Item 2 — "a co-design model's own sequence is worse than MPNN redesigning its backbone": PUBLISHED as a known general pattern

Also pre-empted, and from two directions.

**Stated as an established fact in the literature.** SeedProteo (ByteDance
Seed, arXiv:2512.24192v2, <https://arxiv.org/html/2512.24192v2>), §3
introductory paragraph, of *"numerous diffusion-based co-design methods"* in
*"either backbone or all-atom form"*:

> *"the sequence consistency of their outputs is generally lower than that
> achieved by redesigning structures using ProteinMPNN"*

No citation is given for it — it is asserted as common knowledge, which is
worse for us than a citation would be. Corroborating: **A-CODE** reports the
gap between one-stage co-design and two-stage MPNN pipelines *"has shrunk, but
it remains non-negligible"*; **Pallatom**'s own sequences score slightly below
ProteinMPNN's; and SeedProteo separately finds ProteinMPNN-derived sequences
had higher average success rates than pure co-design, attributing it to
ProteinMPNN being tuned for fixed-backbone recovery.

**And the number is already in La-Proteina's own Table 1.** Read from
<https://arxiv.org/html/2507.09466v2>, La-Proteina rows (column mapping
verified by position — re-check before quoting in the paper):

| (η_x, η_z) | co-designability, all-atom (own sequence) | designability MPNN-8 | designability MPNN-1 |
|---|---|---|---|
| (0.1, 0.1) | **68.4** | **93.8** | 82.6 |
| (0.2, 0.1) | 60.6 | 95.4 | 80.2 |
| (0.3, 0.1) | 53.8 | 94.6 | 76.0 |
| tri (0.1, 0.1) | **75.0** | **94.6** | 84.6 |
| tri (0.3, 0.1) | 71.6 | 95.2 | 83.4 |

Their own paper shows MPNN redesign of their backbone beating their own
sequence by ~25 designability points at default noise. §4.1 says the model
*"designability uses ProteinMPNN … to produce sequences for generated
structures"* while *"co-designability evaluates how well co-generated
sequences fold into generated structures"* — so the two columns are exactly
"their sequence" vs "MPNN's sequence on their backbone".

**The one thing that is genuinely unreported here**, and it is a framing
rather than a fact: *nobody comments on the gap.* I searched §4.1 and found no
sentence acknowledging that MPNN beats their own sequence head, no discussion
of discarding their sequence, and no comparison of their sequence head to an
inverse-folding model. The numbers are published and the implication is not
drawn. That is a thin contribution — "we read their Table 1 carefully" — and I
do not think it carries a paper on its own. It is a good *paragraph*.

### Item 3 — "ProteinMPNN improves its input's chemistry": PARTLY KNOWN, and our version contains a contradiction we must resolve first

Mixed, and I could not find a clean head-to-head.

- **Supportive precedent:** Amann et al., *Protein Science* 2026
  (<https://doi.org/10.1002/pro.70614>) redesigned non-conserved positions of
  *Plasmodium falciparum* proteins with ProteinMPNN and cut hydrophobic
  surface fraction (e.g. 0.34 → 0.24), reading it as reduced aggregation
  tendency. So "MPNN redesign lowers exposed hydrophobic surface" has a
  published instance.
- **Counterevidence:** Goverde et al. (*Nature* 630, 2024) found stock
  ProteinMPNN *"consistently recovered the surface hydrophobics"* on
  membrane-like topologies, needing a retrained SolubleMPNN to reduce them.
- **Null:** a design benchmark reports ProteinMPNN at 0.43 surface
  hydrophobicity against native 0.43–0.44 — i.e. **matching** native, neither
  improving nor degrading.

So the direction is context-dependent and nobody reports the specific joint
claim we have.

**MPNN's documented bias runs OPPOSITE to our result, which makes it a
finding and also tells us the ablation a reviewer will demand.** This is the
most useful thing in this section. ProteinMPNN is known to over-produce
*charged* surface residues:

- **HyperMPNN** (bioRxiv 2024.11.26.625397): redesigning *E. coli* proteins
  gave *"a large increase in charged lysine and glutamate residues on the
  surface, a ProteinMPNN bias observed previously"*, and MPNN *"did not
  recover"* the distinctive surface composition of hyperthermophiles — they
  had to retrain the network to fix it.
- **The ProteinMPNN preprint itself** (bioRxiv 2022.06.03.494563) reports the
  model favours surface glutamate, disfavours glutamine, and disagrees
  strongly with Rosetta on surface lysine.
- **Crucially:** the same source reports that MPNN's amino-acid bias **is a
  function of its sampling temperature, with low temperatures introducing
  *more* charged residues on the surface.**
- **ZetaDial** (arXiv:2609.05451) steers net charge at inference time by
  biasing K/R and D/E logits, for therapeutic developability — i.e.
  inference-time control of MPNN's surface chemistry is an active area, and
  the vendored CLI already exposes `--bias_AA_jsonl` to do it.

So the field's expectation is that MPNN **polarises** surfaces. We report it
*growing* exposed hydrophobic clusters. Against the documented bias that is a
genuine and surprising finding — and it is consistent with the coordinator's
measured mechanism (amendment 23: total exposed hydrophobic SASA unchanged at
+11.3 Å², p = 0.685, while the same area spreads over more residues at lower
area-per-residue, 174.2 → 129.9, and lower peak intensity, SAP_hyd_max
0.990 → 0.806, p = 0.0006). MPNN is not adding hydrophobic surface — which
would contradict its known bias — it is **reorganising** it. The two facts fit
together, and stating both is much stronger than stating ours alone.

**TWO ABLATIONS A REVIEWER WILL DEMAND, and the first is cheap and dangerous.**
Because MPNN's surface composition is documented to depend on its own
sampling temperature, our pipeline has **two** temperature-like knobs, and we
have only varied one.

- **B4-8 (new, highest priority): sweep ProteinMPNN's sampling temperature on
  DEFAULT-noise backbones.** If raising MPNN's temperature alone recovers the
  patches on stock La-Proteina backbones, η_z = 1.0 is unnecessary and our arm
  collapses to "we used MPNN at a different temperature". This needs **no new
  generation** — it is MPNN re-runs on backbones we already have, plus
  refolds, and `scripts/exp_fixed_backbone.py` already sweeps T = 0.1 / 0.3.
  **I would run this before spending n ≈ 95.** It is the single cheapest
  experiment that could kill the arm, and the documented
  temperature-dependence of MPNN's surface charge means a reviewer *will*
  think of it.
- **B4-9: MPNN with `--bias_AA_jsonl` biased toward hydrophobics on
  default-noise backbones.** The directly-targeted alternative to our whole
  pipeline, one CLI flag, no retraining. If a hand-set amino-acid bias closes
  the gap as well as the noise knob does, our contribution is weaker — though
  note this *forces* composition, which we have already shown fails for
  placement (Goverde), so I expect it to raise `surf_ratio` without building
  contiguous patches. **That expected dissociation is itself worth measuring
  and would make a strong figure**: a composition knob and a placement knob
  producing different patch structure at matched composition.

Also worth recording: our MPNN temperature must be **reported and held
constant across arms**, and if any arm used a different T, that is a confound
to resolve before the write-up.

### The most dangerous competitor, and it is not the one I was sent to find

**Reidenbach et al., "Consistent Synthetic Sequences Unlock Structural
Diversity in Fully Atomistic De Novo Protein Design", arXiv:2512.01976**
(<https://arxiv.org/html/2512.01976>). I had read this earlier only for
whether it reports surface metrics. Read for *method*, it is a direct
competing solution to the exact problem our arm exists to solve.

What they do: for each AFDB cluster representative they generate four
ProteinMPNN sequences, refold, keep the one with lowest CA-RMSD to the
original structure, and **retrain the generator on those pairs** (dataset
`D_SYN`). They retrain **La-Proteina itself** on it, alongside their own
Proteina-Atomistica. Their claim is that the resulting models **"remove the
need for ProteinMPNN re-design afterward."**

So the diagnosis underlying our arm — *La-Proteina's own sequence is the weak
component, and ProteinMPNN's is better* — is not just known (SeedProteo,
Table 1); **it has already been acted on, at training time, by a paper whose
entire contribution is fixing it.** Ours is the inference-time version of
their fix, on the un-retrained model.

That is a real contribution gap but a narrow one, and a reviewer will ask the
obvious question. **Our answer has to be:** (a) ours is training-free and
needs no AFDB-scale retraining, which is the standard and defensible claim for
an inference-time method against a data-curation method; and (b) more
importantly, **their fix does not address what we measure.** They still use
*low-temperature* sampling — the paper says *"Using multimodal low temperature
sampling, both Proteina-Atomistica and La-Proteina leverage the known
trade-off"* — and their metrics are CODES-AA, DES-M1, DIV-AA, novelty vs
PDB/AFDB, secondary-structure content and side-chain geometric accuracy.
**No surface, SASA, hydrophobicity or aggregation metric anywhere.** Their
Figure 6 compares amino-acid frequencies between datasets, which is bulk
composition, not burial-stratified composition.

Note also that sentence's wording: *"the known trade-off"*. In the
La-Proteina lineage specifically, the noise/temperature-versus-diversity trade
is written down as already known. That is a third independent confirmation
that item 1 has no method novelty.

**Their numbers, and why they are worse for us than I first thought.** From
their Tables 8–10, retrained La-Proteina against the `D_AFDB-clstr` baseline:

| setting | CODES-AA (own sequence) | DIV-AA |
|---|---|---|
| lengths 100–500, baseline | **68.4%** | **206** |
| lengths 100–500, `D_SYN-ours` | **86.8%** | **318** |
| max len 250, baseline / `D_SYN` | 84.4% → 96.2% | 208 → 242 |
| max len 400, baseline / `D_SYN` | 76.0% → 90.6% | 308 → 460 |

**The 68.4 / 206 baseline row is exactly La-Proteina's published Table 1
co-designability and diversity**, so that is the real checkpoint, not a weak
re-implementation. And note what the arrow does: **co-designability and
diversity both rise.** We are navigating a trade-off; they *removed* it, by
fixing the training data. Their model reaches 86.8% co-designability with its
**own** sequence, close to stock MPNN-8's 93.8%, which is what substantiates
"removes the need for ProteinMPNN re-design".

**And this is the same lab.** Reidenbach et al. are NVIDIA — La-Proteina's own
authors. The sequence-quality problem our arm exploits has already been
diagnosed and fixed by the people who built the model we are attacking.

**The testable prediction that now matters more than anything else in this
section.** Their training sequences *are ProteinMPNN sequences*. Our entire
surviving chemical claim is that **MPNN redesign improves surface chemistry**.
A model distilled on MPNN sequences should therefore **inherit MPNN's surface
chemistry** — which means `D_SYN`-retrained La-Proteina may close our
exposed-hydrophobic-patch gap *as a side effect*, at default noise, with no
sequence discarded and no yield cost. **If that is true we have nothing.** I
cannot test it: the **dataset** is released (NGC, "Consistency Distilled
Synthetic Protein Database",
<https://catalog.ngc.nvidia.com/orgs/nvidia/clara/collections/proteina-atomistica/>)
but **I found no retrained checkpoint or code release** for either
Proteina-Atomistica or their retrained La-Proteina, on NGC, HuggingFace or the
`NVIDIA-Digital-Bio` GitHub org. So the experiment is not available to us —
which is a reprieve on compute and a live risk at review.

**Action for the coordinator, in priority order:**
1. **Do not let this paper be a passing citation.** It must be answered in
   related work, by name, with its numbers.
2. **Our claim must be stated so that their result does not subsume it:** not
   "La-Proteina's sequences are bad and MPNN's are better" (they showed that
   and fixed it), but "the surface-chemistry axis is unmeasured, and *neither*
   stock nor distilled La-Proteina is evaluated on it". Their paper reports
   CODES-AA, DES-M1, DIV-AA, novelty, secondary-structure content and
   side-chain geometry, and **no surface, SASA, hydrophobicity or aggregation
   metric at all** — that absence is now load-bearing for us and should be
   stated explicitly in the paper.
3. **If anyone later releases that checkpoint, our result needs re-running
   against it.** Write that into the limitations section pre-emptively rather
   than being asked.
4. Their `D_SYN` *dataset* being public means a reviewer could ask us to
   retrain. We cannot — one Mac, no CUDA — and the limitations section should
   say so plainly.

### What actually survives, and it is narrow

1. **The diversity axis.** Every noise-vs-designability result above measures
   *structural* diversity — pairwise TM, cluster counts, fold coverage. I
   verified that SHAPES, Protein FID, Proteina's FPSD/fS/fJSD, Scaffold-Lab,
   Genie and Reidenbach **do not measure surface chemistry at all** —
   Scaffold-Lab does not contain the strings "hydrophobic", "surface" or
   "SASA", and Genie's full PDF has **zero** occurrences of any of them. The
   closest precedent for "a distributional defect that designability does not
   catch" is Protein FID, which reports generated proteins have *higher
   redundancy of tertiary motifs* and differ from the PDB in *inter-residue
   contact order* (<https://arxiv.org/abs/2505.08041>) — a structural analogue
   of our chemical claim, and a useful citation for the *form* of our argument. So "the noise knob buys *surface-chemistry* diversity, and a
   fixed-backbone designer keeps it" is a claim about a quantity nobody in
   this literature has tracked. **This is our strongest remaining claim and it
   is a measurement claim.**
2. **η_z alone, past the authors' range.** Verified: every La-Proteina row in
   Table 1 pins η_z = 0.1 and sweeps η_x only; η_z is raised only in Appendix
   J.4, and only *jointly* with η_x, to 0.9. We raise η_z alone to 1.0 with
   η_x held at 0.1. Note RFdiffusion also separates its two noise knobs
   (`noise_scale_ca` vs `noise_scale_frame`), so "separate noise knobs exist"
   is not novel — but **backbone-vs-latent** separation in a partially-latent
   model, with latent >> backbone, is unexplored upstream and the protocol
   already identifies it as our novelty. It survives scrutiny.
3. **The yield framing** (Agent 7's metric) — see §4 and my message to Agent 7.

### THE ABSENCE, MEASURED: a term-occurrence audit of ten papers

Since the whole claim now rests on this absence, I measured it rather than
asserting it. **Method:** full PDFs including appendices for the arXiv papers,
Nature full text for RFdiffusion and Chroma, Europe PMC full text for
Scaffold-Lab and SHAPES; case-insensitive regex counts for seven terms; every
non-zero hit read in context. Machine-readable version with contexts in
**`results/a1_surface_term_audit.csv`**.

| paper | hydrophob(ic\|icity) | SASA | solvent-access | surface | aggregation | patch | verdict |
|---|---|---|---|---|---|---|---|
| Genie (ICML 2023) | 0 | 0 | 0 | 0 | 0 | 0 | **absolute zero** |
| La-Proteina (ICLR 2026) | 1 | 0 | 0 | 0 | 0 | 0 | zero metrics |
| Proteina (ICLR 2025) | 0 | 0 | 0 | 0 | 3 | 0 | zero (ML sense) |
| Reidenbach `D_SYN` (2025) | 0 | 0 | 0 | 0 | 0 | 0 | **absolute zero** |
| Protein FID (2025) | 0 | 0 | 0 | 0 | 0 | 0 | **absolute zero** |
| **ProteinBench (2024)** | **5** | 0 | 0 | 1 | 0 | 0 | **partial — see below** |
| RFdiffusion (Nature 2023) | 0 | 0 | 0 | 2 | 1 | 1 | zero metrics |
| Chroma (Nature 2023) | 0 | 0 | 0 | 0 | 0 | 0 | zero metrics |
| Scaffold-Lab (2024) | 0 | 0 | 0 | 1 | 0 | 0 | zero (reference title) |
| SHAPES (2025) | 0 | 0 | 0 | 0 | 0 | 0 | **absolute zero** |

**Five papers contain not one occurrence of any of the seven terms.** Every
non-zero hit, read in context, is one of: the ML sense of "aggregate"
(Proteina's *"aggregate these averages"*, *"aggregating information from
neighboring atoms"*; RFdiffusion's *"aggregated from ... design
trajectories"*), a binding site rather than a chemical patch (RFdiffusion's
*"two patches that are optimal for binding"*), an interface area
(RFdiffusion's *"increased surface area"*), a prose case study (La-Proteina's
*"hydrophobic substrate channel"* for 5YUI), or **a reference title**
(Scaffold-Lab's only "surface" is inside Gainza et al., *"learned surface
fingerprints"*). Scaffold-Lab additionally scores **zero** on "burial",
"buried", "exposed", "exposure" and "solubility".

**I must report one genuine partial exception, and it is instructive rather
than fatal. ProteinBench** does measure hydrophobic content — but only in its
*antibody design* task, as **PHR, "the proportion of hydrophobic residues in
the generated CDR-H3 sequences"**, used as a *specificity* proxy ("potential
non-specific binding due to high hydrophobicity"), not as a structural
surface property. Separately, in its distributional metrics, it compares
*"residue exposures (e.g., surface residue that contacts the solvent)"* by
Jaccard similarity and mutual information. **So ProteinBench holds both of
our ingredients — bulk hydrophobic proportion, and geometric exposure — and
never crosses them.** It has no burial-stratified composition, no patch
statistic, and nothing of either kind for structure generation. That is
precisely the gap I identified in §1 as our surviving diagnostic
contribution, and ProteinBench is now the sharpest evidence for it: the
closest paper in the field got both halves into the same document and did not
multiply them.

**One corroboration worth keeping, from Chroma.** Chroma's four "solubility"
mentions are a **wet-lab split-GFP assay** used to prioritise designs, not a
computational metric — and **40 of 42 (95%) scored above the negative
control**, with high soluble-expression success. That is exactly what one
expects if generators systematically over-polarise surfaces, so it is mild
independent support for our governing claim, from an experiment rather than a
metric. It also sharpens the Ovo counter-position: the field's designs are
*already* unusually soluble, which is either a virtue or a symptom depending
on which side of that argument one takes, and we should present it as both.

**EXTENDED AGAINST SYNONYM ATTACK (the stated risk).** Because a reviewer
defeats a table like this with one counterexample, I re-ran it over **12
further terms**: `exposed/exposure`, `buried/burial`, `solvation`,
`lipophilic`, `apolar/non-polar`, `amphipathic`, `greasy`, `solubility`,
`SAP`/`aggregation propensity`, `accessible surface area`/`ASA`,
`Kyte-Doolittle`/`hydropathy`, `Eisenberg`. **18 terms × 10 papers = 180
cells.** Results:

- **`SAP`, `aggregation propensity`, `accessible surface area`/`ASA`,
  `Kyte-Doolittle`/`hydropathy`, `Eisenberg`, `solvation`, `lipophilic`,
  `amphipathic` and `greasy` are ZERO in all ten papers.** Not one occurrence
  of any established hydrophobicity scale or aggregation metric anywhere.
- **Genie, Reidenbach and Protein FID are zero across all 18 terms.**
  Scaffold-Lab, La-Proteina, Proteina and SHAPES are zero on all 12 synonyms,
  their only hits being the ones already explained above.
- Every remaining hit is accounted for, and **none is a surface-chemistry
  metric**: ProteinBench's four `Exposed` hits are a **metrics-table header**
  (`*Exposed residue J↑`), i.e. a *geometric* exposed-residue Jaccard, with no
  chemistry crossed into it; RFdiffusion's are the enzyme auxiliary-potential
  discussion (*"exposed on the surface"* vs *"buried in the protein core"*)
  and *"the non-polar sites targeted here"* (binder target sites); Chroma's
  four are the wet-lab split-GFP assay. **SHAPES's single `exposed` is the
  software sense** — *"an analogous parameter is not exposed to the user"* —
  so it is a non-hit.

**The table is therefore robust to the synonym attack.** The defensible
sentence is: *"Across ten evaluation and generation papers we find no
occurrence of any established hydrophobicity scale (Kyte-Doolittle, Eisenberg)
or aggregation metric (SAP), and no surface-chemistry evaluation metric; the
sole partial exception, ProteinBench, measures geometric residue exposure and
bulk hydrophobic proportion in separate, uncrossed metrics, the latter only
for antibody CDR design."*

**THE STRONGEST COUNTEREXAMPLE TO MY OWN TABLE, which I would rather raise
than have a reviewer raise.** The table covers *papers*. The field's
**tooling** is a different matter, and there is one clear instance:
**BindCraft's `default_filters.json`** (verified by direct download:
218 keys, **54 active thresholds**, ANDed per design) contains
**`Surface_Hydrophobicity` with threshold 0.35 and `higher: false`** — i.e. a
hard pass/fail gate on surface hydrophobicity, alongside `pLDDT ≥ 0.8`,
`i_pTM ≥ 0.5`, `ShapeComplementarity ≥ 0.6`, `n_InterfaceUnsatHbonds ≤ 4`.
(`Interface_Hydrophobicity` is present with threshold `null` — reported but
not filtered.)

**How to handle it, honestly:** our differentiators are real but narrower than
the bare table implies. BindCraft's quantity is a **surface hydrophobic
fraction**, not SAP and not patch *size*; it is **binder** design, not
unconditional all-atom monomers; and it is a **wet-lab candidate-acceptance
filter**, never an axis of a published generative-model *evaluation* metric or
a reported yield. State all three. Do **not** claim "nobody in protein design
gates on surface hydrophobicity" — claim *"no published evaluation of
generative protein models reports a surface-chemistry metric; the one
widely-used conjunctive filter that includes a surface-hydrophobicity
threshold, BindCraft's, is a binder-design acceptance filter rather than a
model-evaluation metric."*

**And note which way its threshold points, because it helps us.**
BindCraft gates surface hydrophobicity **downward** (≤ 0.35). The single place
the field does gate on this quantity, it treats exposed hydrophobicity purely
as a liability to be minimised. That is consistent with our governing claim —
design pipelines systematically push surfaces polar — and it also states the
Ovo counter-position in deployed code rather than in prose. Worth citing for
both purposes.

**Caveat on coverage, so nobody overstates this.** The Nature and Europe PMC
texts are main text plus Methods; **linked Supplementary PDFs were not
searched**, and Chroma in particular carries 40+ supplementary figures. The
honest claim is therefore *"no surface-chemistry metric appears in the main
text, Methods or appendices of any of these ten papers, with ProteinBench's
antibody-only PHR the sole exception"* — not "the term appears nowhere in the
literature". Say it that way in the paper.

### A FALSIFIABLE PREDICTION our work makes

Stated as a prediction rather than buried as a threat, because we understand
the mechanism well enough to say where it should reappear.

> **Prediction.** La-Proteina retrained on Reidenbach et al.'s
> ProteinMPNN-distilled dataset (`D_SYN`) will show **larger exposed
> hydrophobic clusters at lower peak SAP than the stock checkpoint, at default
> noise and at no yield cost** — because its training sequences are
> ProteinMPNN sequences, and our measured mechanism is that ProteinMPNN
> redistributes exposed hydrophobic surface from sharp, intense patches into
> broader, milder ones at constant total area. Distillation should transfer
> that redistribution into the model's own sequence head.
>
> **It will not, however, close the gap by itself**, because the total exposed
> hydrophobic area is set upstream of the sequence: our measurement is that
> the noise knob *creates* that area (408 → 1335 Å², 3.3×) while MPNN only
> *reorganises* it (total unchanged, +11.3 Å², p = 0.685). A distilled model
> sampled at low temperature should therefore inherit the better
> *organisation* of a small area, and still under-produce the area itself.
>
> **Falsified if:** `D_SYN`-retrained La-Proteina at default noise reaches
> comparable largest-patch values to our combination, or its total exposed
> hydrophobic SASA approaches natural levels without a raised noise scale.

This is a good prediction to publish: it is specific, it is cheap for anyone
with the checkpoint to test, and if it holds it *strengthens* the two-part
mechanism rather than threatening it.

### Pre-written LIMITATIONS paragraph

Drafted now, as requested, rather than at 08:00. For the paper, lightly edited
to taste:

> **Limitations.** Our comparison is against the publicly released
> La-Proteina checkpoint. Concurrent work (Reidenbach et al., 2025) retrains
> La-Proteina on a ProteinMPNN-distilled sequence dataset and reports
> substantially higher all-atom co-designability and structural diversity
> (68.4% → 86.8% and 206 → 318 at lengths 100–500), with the stated aim of
> removing the need for post-hoc ProteinMPNN redesign. We were unable to
> evaluate our intervention on that model: at the time of writing we could
> locate the released training dataset but no retrained checkpoint or
> inference code on NGC, HuggingFace or the authors' GitHub organisation. Our
> results should therefore be read as characterising the released model, and
> the prediction stated in §X — that a sequence-distilled model inherits
> ProteinMPNN's redistribution of exposed hydrophobic surface but not its
> *magnitude*, which is set upstream by the sampling noise — remains untested.
> We note also that their dataset *is* public, so retraining is in principle
> possible; it was not feasible here, as all experiments in this work were run
> on a single Apple-Silicon workstation without CUDA, within a total compute
> budget of under N GPU-free hours. Finally, our surface-chemistry metrics are
> computational: we report SAP, which is validated against hydrophobic
> interaction chromatography in the antibody literature (ρ = 0.58), but we
> perform no wet-lab validation, and the relationship between larger, milder
> exposed hydrophobic clusters and either function or aggregation in practice
> remains an open experimental question.

### Checkpoint hunt: closed, and the absence is itself reportable

Time-boxed as instructed, and I am stopping. Searched: NGC catalog
(`nvidia/clara` collections, including the `proteina-atomistica` collection),
HuggingFace, the `NVIDIA-Digital-Bio` GitHub organisation (`la-proteina`,
`proteina`), the paper's own text at two offsets, and
`research.nvidia.com`. **Result: the training dataset is released** — NGC,
"Consistency Distilled Synthetic Protein Database", listed as a single dataset
resource under the `proteina-atomistica` collection, and v3 of the paper
states it is made available as an open-source resource. **No retrained
checkpoint, no weights and no inference code for either Proteina-Atomistica or
the retrained La-Proteina could be located.** The only La-Proteina weights
available remain the original `AE1_ucond_512.ckpt` on NGC. Stating this once
and stopping, as agreed; the absence is a fact we can report in limitations.

## 0b. AFTER AMENDMENT 25 — the two claims that are now load-bearing

Amendment 25 retracts the headline. I note first, for the record and without
satisfaction, that **my weak-residue objection was not refuted but
confirmed**: under a strict hydrophobic set the patch gain reverses sign, and
redesign loads the patch with alanine at nearly twice the crystal rate. The
amendment-23 rebuttal computed hydrophobic fraction over the contested set
itself. The adversarial flag was the right call and the correct conclusion is
Agent 6's, not mine-then-overruled.

With the surface-chemistry *result* gone, two **new** claims become
load-bearing, and both are literature questions. I checked both.

### Claim A: "nobody in this literature calibrates validity gates on natural structures" — PROVISIONALLY TRUE, and this is now our best contribution

I searched for quantile- or false-rejection-calibrated physical-validity
filters for generative protein models and **found no precedent.** What the
field actually does:

- **Fixed-threshold tool suites.** La-Proteina uses **MolProbity** for bond
  angles and clashes and compares rotamer distributions against PDB/AFDB
  references — reference *distributions*, but **not a gate with a calibrated
  rejection rate**.
- **PoseBusters** (the closest analogue in spirit) is a physical-plausibility
  test battery for ligands: ring planarity, standard bond lengths/angles,
  steric clash. It is the right comparator and must be cited, but it is
  **rule-based with fixed tolerances**, not calibrated to a false-rejection
  rate on natives, and it is ligand-side.
- **Tolerance rules.** e.g. "valid when every covalent bond length deviates by
  no more than 20% from the PoseBusters DG reference bounds" — a hand-set
  margin, not a calibration.
- **Validity term lists.** The Gauss-Seidel projection paper
  (<https://arxiv.org/abs/2510.08946>) enumerates clash, chirality, bond
  stereochemistry, planarity, internal geometry — again fixed criteria.
- **The only genuine natural-structure calibration I found is in
  crystallography, not generative modelling**: Moriarty et al.,
  *FEBS J.* 2014, on conformation-dependent backbone geometry restraints,
  which studies how increasingly stringent filters affect residuals in
  high-resolution PDB structures. Right idea, different field, 2014, and not
  a generative gate.

**So the claim stands, and it is stronger than the retracted one because it is
methodological rather than empirical.** Our gate is calibrated so that natural
structures are rejected at 5%, and it then rejects **50–60% of every generated
arm**. That is a statement about the whole field's evaluation practice, it does
not depend on our intervention working, and it survives the retraction intact.

**Two recommendations on how to frame it, both of which strengthen it:**

1. **Name it in conformal terms.** "A conformal validity gate, calibrated to a
   5% false-rejection rate on natural structures" is the principled framing
   and connects it to an established statistical literature instead of looking
   like an ad-hoc quantile choice. The multiple-comparison defect you already
   found and fixed — a gate of six bounds rejecting a tenth of real proteins —
   is *exactly* the failure mode conformal calibration exists to prevent, and
   saying so turns a bug you fixed into evidence that the framing is the right
   one.
2. **Lead with the 50–60% number, not with our arm.** "Validity gates in this
   field are set by fixed tolerances; calibrate one on natural structures and
   it rejects over half of every published-style generated sample" is a
   finding that reviewers of *any* of these papers have to care about. Cite
   MolProbity-as-used-by-La-Proteina and PoseBusters as the state of practice
   it departs from.

**I did the targeted pass I said was needed, and Claim A needs REWORDING, not
retracting.** Searching "conformal", "calibrated filter" and "false discovery"
against protein ML: the machinery **is** established in this field, but never
for gating *generated structures*.

- **"Functional protein mining with conformal guarantees"** (*Nature
  Communications* 2025, 10.1038/s41467-024-55676-y) uses **conformal risk
  control to learn a similarity threshold achieving a 1% false-negative rate**,
  embedding SCOPe and clustered AFDB with Protein-Vec, and also reports
  FDR-controlled thresholds at α = 0.1. **This is the strongest precedent for
  the methodological move we are making** — but it is *retrieval* of existing
  proteins, not filtering of generated designs.
- **CPEC** (*PLOS Comput Biol*, 10.1371/journal.pcbi.1012135) applies
  conformal prediction to enzyme-function annotation with a user-specified FDR
  guarantee.
- **TxConformal** (bioRxiv 2026) uses conformal selection to control FDR when
  selecting top-ranked therapeutic candidates **under distributional shift**.

**So do not write "nobody calibrates".** Write: *"Conformal and
FDR-calibrated thresholds are established in protein machine learning for
retrieval and function annotation, but to our knowledge have never been
applied to physical-validity gating in generative structure evaluation, where
thresholds remain fixed and hand-set."* That is narrower, it is true, and it
is **more** respectable because it shows we know the statistical lineage
rather than appearing to reinvent it.

**And TxConformal hands us a real caveat on our own gate, which we should
state before a reviewer does:** our calibration set is **natural structures**
and our candidates are **generated** ones. That is textbook
**distribution shift**, and the conformal guarantee is only valid when the
calibration set is representative of the candidates. Our gate is therefore
*calibrated*, not *guaranteed*: it controls the rejection rate on naturals by
construction, and says nothing rigorous about its error rate on generated
backbones. Saying so costs us nothing and pre-empts the sharpest available
objection.

### Claim B: "random sequences beat every method on patch count", and the alanine artifact — THERE IS A CHEAP DECISIVE TEST

Agent 6's objection is that redesign loads the patch with **alanine at nearly
twice the crystal rate**, so the identity-free metric moves while the physical
quantity does not. The literature both corroborates this and hands us the
experiment that settles it.

- **Alanine excess in MPNN output is a known practitioner problem, corrected
  by hand.** Goverde et al. (*Nature* 630, 2024) report that for their
  designs *"the best results came from a positive sampling bias for polar
  amino acids and a negative sampling bias to alanine."* **Practitioners add a
  negative alanine bias to ProteinMPNN because its alanine output is too
  high.** That is a citation for Agent 6's finding, and it means the artifact
  is a known property of the tool rather than a quirk of our pipeline.
- Relatedly, the ProteinMPNN preprint reports **Rosetta** over-represents
  alanine in core and boundary positions, so the comparison literature is
  alert to alanine as a design pathology.
- Caveat for honesty: I found **no** paper documenting alanine
  over-representation as a systematic *ProteinMPNN* artifact in so many words.
  The evidence is practitioner correction plus the Rosetta comparison. Do not
  write "it is known that ProteinMPNN over-produces alanine" — write "a
  negative alanine sampling bias is used in practice with ProteinMPNN
  (Goverde et al. 2024)".

**THE DECISIVE EXPERIMENT, and I think it should be the next thing run.**
Re-run the redesign with a **negative alanine bias** via
`--bias_AA_jsonl` (flag already verified present in the vendored CLI), on the
same high-noise backbones, and recompute the patch metric.

- If the patch gain **disappears**, Agent 6 is right without remainder: the
  effect was alanine filling, and the retraction is final. That is a clean,
  publishable negative — *"the identity-free patch metric is gameable by
  alanine, and the one method that appeared to improve it was exploiting
  that"* — which is a real contribution to evaluation methodology and fits the
  gate story in Claim A perfectly.
- If the gain **survives** with alanine suppressed, the result is partially
  rehabilitated on a stricter footing than it had before, and we would know
  exactly why.

Either outcome is worth having, it needs **no new generation** — MPNN re-runs
on existing backbones plus refolds — and it is the only experiment I can see
that converts the retraction from a dead end into a finding. **It also
subsumes B4-9**, which I proposed earlier for the opposite bias direction.

### C4. The random-sequence null: checked, and essentially unprecedented

I checked this rather than leaving it flagged. **No paper runs a
random- or shuffled-sequence negative control through a designability or
surface-chemistry metric.** The one genuine precedent is structural, not
sequence-level: **FoldingDiff** (*Nat. Commun.* 2024,
10.1038/s41467-024-45051-2) includes a randomised control that *"shuffle[s]
naturally occurring angles and use[s] these shuffled angles to reconstruct a
structure"*. That is the closest published analogue and must be cited as
prior art for the *idea* of a generative null.

**So "random sequences beat every method on patch count" is a reportable
finding**, and it is the sharpest possible one-line demonstration that the
patch metric does not measure what we wanted it to. Combined with the alanine
loading and the alphabet-sensitivity flip, we have three independent
demonstrations of the same conclusion, which is a much stronger evaluation
paper than one.

**Two cautions on how to report it, both from the literature:**
1. **Compare the null against *natural* designability, not against 100%.**
   PDB and AFDB are themselves below 100% designable, so a perfect model
   cannot score 100% and a null's score is only interpretable against the
   natural reference. The same applies to our patch metric: the null must be
   read against the crystal value, not against the arms alone.
2. **A null check must be paired with a diversity or distributional measure**,
   because a generator can reach 100% designability by emitting one designable
   structure repeatedly. Our null beating every method on patch *count* is
   exactly the patch-metric analogue of that failure, and should be presented
   as such.

## 0c. PRIOR ART FOR THE FAILURE — the worked example is largely unclaimed

Task 2. Both halves come back as findings, and one carries a citation that
says our gap is *explicitly* unstudied, which is the best kind of support.

### C1. "A hydrophobic-patch metric's ranking depends on the hydrophobic alphabet": UNREPORTED, and the gap is named in the literature

No paper tests how changing the hydrophobic residue set changes patch
*rankings between methods*. But two pieces of prior art matter enormously, and
the first is a warning about our own metric:

- **Lijnzaad, Berendsen & Argos** (the classic patch-detection work,
  <https://dspace.library.uu.nl/bitstream/handle/1874/20982/c3.pdf>) state
  that *"connecting contiguous apolar atoms is not enough to delineate
  hydrophobic patches, because the relatively strong hydrophobicity of the
  protein surface (around 60%) results in one large hydrophobic surface."*
  **Our metric is contiguity-based.** This is a 1990s-vintage, well-known
  failure mode of exactly our construction: naive contiguity over-merges and
  produces one giant patch, which is why the established definitions use a
  *thresholded potential* rather than bare adjacency. **This must be cited and
  our metric must be defended against it explicitly** — and it is a second,
  independent reason the 9-set metric behaved badly, alongside the alanine
  loading. It also predicts the direction we saw: a looser alphabet merges
  more, so patch size inflates.
- **"Mapping Hydrophobicity on the Protein Molecular Surface at Atom-Level
  Resolution"** (<https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4252106/>)
  performs a sensitivity analysis over *atom*-type classifications, and says
  in terms that *"a sensitivity analysis regarding the number of atom types,
  as well as study comparing the protein molecular surfaces obtained using
  atom- or amino acid-level hydrophobicity is lacking."* **A paper in this
  area states that the residue-level sensitivity analysis we accidentally
  performed is missing from the literature.** That is a direct, quotable
  warrant for reporting the 9-set/6-set ranking flip as a contribution rather
  than an embarrassment.

**Recommended framing:** *"The choice of hydrophobic alphabet is treated as a
convention rather than a parameter. We show that a between-method ranking on
an identity-free patch metric reverses between a 9-residue and a 6-residue
set, with the apparent gain attributable to alanine loading (14.3% vs 7.8% in
crystals). A sensitivity analysis of this kind has been called for at
atom-level resolution and, to our knowledge, has never been performed at
residue level for generative model evaluation."* That is defensible, it is
useful to others, and it does not require our generation arm to have worked.

### C2. "A design metric gamed by sequence composition": the general critique exists, our specific instance does not

- **Established:** designability is openly understood as a *proxy*. Papers
  note it measures *"consistency between well-established sequence and
  structure prediction models"*, that *"it is currently debated whether a
  protein generative model should aim to have as high designability as
  possible since designability is influenced by the inductive biases of the
  structure prediction model"*, and that PDB and AFDB themselves score below
  100%, so a perfect model cannot reach it. Scaffold-Lab recommends sc-TM for
  length-invariance and advocates robustness checks.
- **Not established:** I found **no** published case of a protein-design
  metric being *gamed by residue composition* — no alanine- or glycine-rich
  exploit of self-consistency, no composition exploit of a surface metric.
- So the *genre* (metrics are biased proxies) is well populated; **our
  specific instance (an identity-free structural metric whose selection
  silently reads the sequence, and is therefore inflatable by alanine) appears
  to be new.** That is a clean, citable contribution to evaluation
  methodology, and it is strictly stronger for being a self-inflicted wound we
  found and reported.

### C3. Generated backbones failing natural-calibrated geometry: nobody could have seen it

Consistent with §0b Claim A. The closest practice is **La-Proteina's own use
of MolProbity with comparison against PDB/AFDB rotamer *distributions*** —
the reference data is there, but it is used descriptively, never as a gate
with a calibrated rejection rate. **So our clash result (11× the natural 99th
percentile, after FASPR already cuts clashes fourfold) is not contradicted by
anything published; it is simply a quantity nobody computes.** Combined with
U3 rejecting 50–60% of every generated arm, the honest and strong claim is:
*"the field reports physical-validity statistics but does not gate on them,
and when a gate is calibrated so that natural structures pass at 95%, the
majority of every generated arm fails."*

**One caution I want on the record.** C1's Lijnzaad warning cuts against us as
well as for us: if our contiguity metric over-merges, then **our headline
diagnostic** — that La-Proteina essentially never produces exposed hydrophobic
patches ≥ 6 — was measured with a construction known to *inflate* patch sizes.
That makes the original deficit finding *more* robust, not less (a metric
biased toward large patches still found none), and that argument is worth
stating explicitly, because it is one of the few places tonight where a known
metric flaw works in our favour.

## 0d. THREE CORRECTIONS THAT CUT AGAINST US, from the QD survey

Recorded prominently because two of them narrow claims I made earlier tonight.

**1. SAP applied to a single static structure departs from its own
definition — and this now touches U5 and my own Ovo citation.** Chennamsetty
et al. (PNAS 2009) define SAP from **full-antibody atomistic MD simulation**,
averaging exposure over a trajectory, **not from one static structure**.
Computing SAP_max on a single generated backbone is therefore already a
departure from the published method, and at least one antibody study found SAP
reduction **did not** correlate with reduced aggregation. There is **no
published "natural range" for SAP_max** and no false-positive
characterisation on de novo backbones.
**Consequence for the paper:** U5's interval [0.143, 1.433] and U4's threshold
of 6 are **chosen, not derived**, and must be labelled as such with their
provenance recorded. The first reviewer who asks "why 6?" ends the
conversation otherwise. This is also where the genuine novelty lives, so it is
worth defending properly rather than asserting — and the ρ = 0.58 Ovo anchor
should be presented as *validation of SAP-as-a-concept on antibodies*, not as
validation of our single-structure variant.

**2. The decompaction attack IS published, and I told Agent 7 otherwise.**
SHAPES names it explicitly: *"The number of clusters can be arbitrarily
increased by generating a single alpha helix with increasing lengths."* It is
aimed squarely at **cluster-count diversity**, which is the form our diversity
term takes. **I have retracted this to Agent 7.** What remains unpublished is
only the *continuum* version — sitting just inside a compactness bound rather
than degenerating to a bare helix — and any Rg- or length-normalised diversity
measure. Combined with Foldseek issue #147 (alntmscore > 0.5 achievable *"for
very short fragments, e.g. just a single helix"*), **the single-helix
degenerate case defeats both halves of a TM-cluster diversity metric**, and
whether one of our six physical bounds is a compactness bound is therefore
load-bearing rather than a detail.

**3. The Pareto designability–diversity frontier is published, by the same
Reidenbach paper.** Its Figure 4 caption: *"Pareto frontier of the
co-designability-diversity trade-off of Proteina-Atomistica and La-Proteina
for proteins with length in [50, 400]"*. So the frontier exists; what has
never been done is collapsing it to a scalar. Also, its diversity is computed
**among co-designable samples only** — that conditioning convention is
standard and **must not be presented as new**. Its metric taxonomy
(`DES-M1`/`DES-M8` for ProteinMPNN 1 or best-of-8, `CODES`, `CODES-AA`) is the
cleanest published vocabulary for the distinction our §0 item 2 rests on, and
we should adopt its column names rather than invent our own.

**One further citation that helps, and one that constrains.** Korbeld,
Viliuga & Fürst (bioRxiv 10.64898/2025.12.09.693122) computed Rosetta energy
and SAP (via `SapScoreMetric()` in
`pyrosetta...guidance_scoreterms.SAP`) *"for all mutants deemed designable by
AF2 MSA"* and found *"a clear trend of markedly elevated median energies and
SAP scores with an increasing fraction of mutated residues, strongly
suggesting their unphysical nature."* **This is the best available argument for
ANDing physical bounds into a usable-design criterion — SAP catches garbage
that scRMSD + pLDDT passes** — and it is the closest precedent to using SAP in
an evaluation context. It constrains us too: they report SAP as a
*distribution*, never as pass/fail inside a metric, so the pass/fail step is
still ours, and it is the step that needs justifying.

## 0e. ROSETTA `hpatch` (2012) — our metric already exists, better built, and it is immune to the artifact that killed us

This is the most important thing I found tonight and it arrived last. It is
simultaneously a pre-emption of our diagnostic framing, a counterexample to my
own audit table, and **the concrete fix for the alanine artifact**.

**Jacak, Leaver-Fay & Kuhlman, "Computational Protein Design with Explicit
Consideration of Surface Hydrophobic Patches", *Proteins* 2012, PMID
22223219.** Shipped as the Rosetta `hpatch` score term in **v3.3**.
Documentation:
<https://docs.rosettacommons.org/docs/latest/application_documentation/design/fixbb-with-hpatch>

**1. Our governing distinction is published, and it is hpatch's motivation.**
Verbatim from the Rosetta documentation:

> *"The surfaces of most native proteins do not expose large amounts of
> hydrophobic surface area"* … *"even though, generally, about 30% of the
> surface-exposed residues are hydrophobic."*

and designs from the then-current energy function *"do tend to expose large
amounts of hydrophobic surface area."*

**That is our "composition is solved by both methods; placement by neither",
published in 2012.** Native-like *percentage* of hydrophobic surface residues
coexisting with wrong *patch* structure is precisely the composition/placement
dissociation we have been treating as our contribution. **We must cite this
and we must never claim the distinction as ours.** The Goverde
forcing-natural-composition failure we recorded earlier has a 2012 ancestor
that is specifically about patches.

**2. It is a counterexample to my §0 audit, in the same class as BindCraft but
stronger**, because unlike a filter threshold it is a genuine hydrophobic-patch
*metric*, in the most widely used protein design package, also usable as
standalone structural analysis. The audit claim must therefore be stated
strictly as: *no published **evaluation of generative models** reports a
surface-chemistry metric* — the design-energy literature has had one for
thirteen years. A reviewer from the Rosetta world would otherwise dismiss the
whole table.

**3. And here is the part that matters most for our actual problem. hpatch is
AREA-based and atom-level, and it is therefore immune to the alanine
inflation that destroyed our result.** Its construction, from the docs:

- tracks the **SASA of every atom**;
- maps **exposed hydrophobic atoms** to a graph, with **edges between atoms
  whose SASA overlaps**;
- takes **union-find connected components** as the patches;
- **"Each patch is assigned a score based on its area."**
- The documentation explicitly notes it disfavours **large patches** rather
  than **total hydrophobic surface area** — the same extent-versus-total
  distinction the coordinator derived independently in amendment 23.

**No residue counts anywhere.** Our metric counts contiguous *residues* from a
9- or 6-member alphabet; hpatch integrates *atomic hydrophobic area*. Alanine
has one methyl group: it inflates a residue count and contributes almost
nothing to hydrophobic surface area. **An area-weighted atom-level patch score
would not have been fooled by MPNN's 14.3% alanine, and the 9-set/6-set
ranking flip could not arise, because there is no residue alphabet to choose.**

This also retrospectively explains the Lijnzaad warning: the established
definitions are atom-level and threshold- or area-based *precisely because*
residue-level contiguity over-merges and miscounts. We reimplemented a 2012
metric badly and were bitten by the exact failure mode its design avoids.

### THE RECOMMENDATION I WOULD MAKE ABOVE ALL OTHERS

**Recompute the patch metric as hpatch — atom-level, SASA-overlap connected
components, scored by area — and re-run the arm comparison.** PyRosetta is
already a dependency elsewhere in this project (Korbeld et al.'s
`SapScoreMetric()` lives in the same `guidance_scoreterms` namespace), so this
is a metric swap on existing structures with **no regeneration and no
refolding**.

Three outcomes, all valuable:
- **The combination's gain survives under area weighting.** Then the
  retraction was a metric artifact, not a result artifact, and we have a
  genuine finding measured with a thirteen-year-old peer-reviewed statistic
  instead of a homemade one. This is the only route I can see back to a
  positive result.
- **The gain disappears.** Then the retraction is confirmed by an independent,
  established metric, which is far stronger than confirming it with our own
  strict-set variant, and the evaluation paper gets its cleanest result:
  *residue-count patch metrics are inflatable by alanine; the area-based metric
  the design community has used since 2012 is not; and a generative-evaluation
  literature that measures neither would not have caught the difference.*
- **The arms separate differently.** Also publishable, and it would make the
  alphabet-sensitivity section concrete.

**Caveat, honestly:** I verified hpatch's construction and motivation from the
Rosetta documentation, not from the 2012 paper itself, which I could not
retrieve. The documentation gives **no published native reference distribution
of patch sizes** — only the qualitative contrast and the ~30% figure — so if
we need a natural baseline we must still compute it ourselves on crystals, as
we have been doing. Verify the paper's benchmark numbers before quoting any.

### Recommendation, as bluntly as I can put it

**Do not frame the paper around the pipeline.** "Raise noise, redesign with
MPNN" is Genie 2023 plus the default protocol of every backbone diffusion
paper, and "co-design sequences are worse than MPNN redesign" is asserted as
common knowledge in SeedProteo and visible in La-Proteina's own Table 1.
Claiming either will be caught.

**Frame it around what is actually unmeasured:** that the quality–diversity
trade-off in protein generation has only ever been evaluated on fold
structure, that on *surface chemistry* the trade-off has a different and more
favourable shape, and that 66.1% of the gap to natural exposed-hydrophobic
clustering can be closed by a pipeline nobody tried because the model's
headline metric (co-designability) penalises throwing its own sequence away.
That last clause is the honest and interesting version of item 2: not "their
sequence is bad" — which is known — but **"optimising for co-designability is
what hid this result."**

And keep the negative results in: the method we abandoned (gradient guidance,
published as GOLD) and the one we killed tonight (selective repair, refuted by
Agent 5) are more informative than the arm that worked.

---

## 0a. EARLIER VERDICT, now largely moot — selective sequence repair

**Posted first and committed early because Agent 4 is implementing against the
clock. Based on four verified hits plus one paper I could not fetch yet
(bioRxiv 429); the sources are named so Agent 4 can check my reasoning rather
than trust it.**

### The position-selection rule is published, repeatedly, and in our direction

"Choose which positions to redesign by the designer model's own per-residue
confidence, protect the confident ones, re-decode the unconfident ones" is
**not new**. It is a recognised inverse-folding inference procedure with at
least four publications, one in *Nature Machine Intelligence*:

| paper | what it does |
|---|---|
| **Protein Sequence Design by Entropy-based Iterative Refinement** — bioRxiv [10.1101/2023.02.04.527099](https://www.biorxiv.org/content/10.1101/2023.02.04.527099.full.pdf), Feb 2023 | Scores each position by **entropy**, keeps the low-entropy positions as "the more trustworthy ones", rebuilds the sequence from that partial context, and iterates, with an entropy-weighted average over iterations. Reports improved native sequence recovery across several inverse-folding baselines. **This is our selection rule.** |
| **MapDiff** — *Nature Machine Intelligence* 7 (2025), [s42256-025-01042-6](https://www.nature.com/articles/s42256-025-01042-6), arXiv [2412.07815](https://arxiv.org/html/2412.07815) | Mask-prior-guided denoising diffusion for inverse folding: **masks the highest-entropy residues in a designed sequence and re-predicts them**, explicitly framed as iterative refinement. Same rule, same direction, in a journal. |
| **Refold** — arXiv [2603.14350](https://arxiv.org/html/2603.14350) | Refines inverse folding and reports that gains **concentrate where the base model is uncertain**: recovery 0.18 → 0.45 at high-entropy positions, 0.34 → 0.55 at mid-entropy, less at low-entropy. |
| **Protein Inverse Folding From Structure Feedback** — arXiv [2506.03028](https://arxiv.org/pdf/2506.03028) | Multiple rounds of iterative refinement with a fine-tuned ProteinMPNN, reporting recovery and TM-score per round. |

And **constrained partial MPNN redesign with a protected residue set is
standard published practice**: *Improving Protein Expression, Stability, and
Function with ProteinMPNN* (Sumida et al., bioRxiv
[10.1101/2023.10.03.560713](https://www.biorxiv.org/content/10.1101/2023.10.03.560713v1.full.pdf),
PMID [38194293](https://pubmed.ncbi.nlm.nih.gov/38194293/)) fixes ligand-proximal
and **highly conserved residues (30–70% MSA conservation threshold)** and
redesigns the rest, to "preserve the native protein function". Emyx
(arXiv [2606.19377](https://arxiv.org/html/2606.19377)) holds ligand and motif
identities fixed and redesigns only scaffold positions. `--fixed_positions_jsonl`
is a documented, widely used feature.

### What is NOT published, and it is narrow but real

1. **The purpose.** Every paper above selects by confidence in order to make
   inverse folding *more accurate* — native sequence recovery, structural
   fidelity. **Not one of them evaluates diversity, and none frames protected
   redesign as a diversity-preserving intervention with a quality–diversity
   evaluation.** I found no QD evaluation of constrained redesign anywhere.
2. **Cross-model repair rather than self-refinement.** All four refine the
   inverse-folding model's *own* output, iterating it toward its own fixed
   point. We start from a **different** generator's sequence (La-Proteina's)
   and protect it *against* MPNN. That is the opposite information flow: they
   trust the designer, we treat the designer as the thing to be resisted.
   Nothing I found does this, and it is only possible because La-Proteina
   emits a sequence of its own.
3. **The protection criterion.** Theirs is confidence (entropy) or MSA
   conservation. Ours is **biophysical and structural** — exposed hydrophobic
   environments identified by burial geometry. Protecting a set defined by a
   surface-chemistry property, rather than by conservation or confidence, I did
   not find.
4. **The mutation-budget sweep** (5/10/20/40%) as an explicit
   quality–diversity dial. Not found as a published axis.

### Verdict: INCREMENTAL, and safe to build tonight — but reframe it now

The method is **not a duplicate**, and I would not abandon it. But the
mechanism is prior art and the write-up cannot claim the selection rule. The
defensible claim is: *protected, budgeted partial redesign as a
quality–diversity operator on an all-atom generator's own sequence* — where
the novelty is the **objective and the protected set**, not the algorithm.
Cite Sumida et al. for constrained redesign, the entropy-refinement line and
MapDiff for confidence-ordered position selection, and say plainly that we
invert their purpose.

### ADVERSARIAL WARNING — the two halves of the method may fight each other

This is the thing I most want Agent 4 to see before it implements, and it
comes from our own numbers, not the literature.

The budget rule redesigns **lowest-MPNN-support positions first**. Our
established fact (§4) is that MPNN's identity to LD1 is **0.384 on high-noise
backbones vs 0.566 on default** — MPNN disagrees with La-Proteina *most
precisely where the diversity lives*. Low MPNN support is therefore an
**estimator of exactly the unusual surface placements we are trying to keep.**

So "redesign the lowest-support positions first" is, to first order, **a rule
that spends its mutation budget destroying the diversity the method exists to
preserve.** The protection set is not a refinement of the budget rule; it is
the only thing standing against it, and the two are in direct conflict.

Three concrete consequences:

- **The matched control must be the right one.** Versus a *random* position
  control, confidence-ordered selection may look good simply because it mutates
  more positions that MPNN would change anyway. The control that actually tests
  the hypothesis is **highest-support-first** (the reverse ordering) at the same
  budget. If lowest-first and highest-first give the same diversity, the
  ordering is doing nothing and only the budget matters.
- **Test whether the protection set subsumes the ordering.** Run
  protect-only + random order. If that matches protect + lowest-first, the
  confidence ordering is decoration — which is the likely outcome and a clean
  negative worth reporting.
- **Measure the overlap directly**: what fraction of the protected exposed-
  hydrophobic positions fall in the lowest-support decile? If it is high, say
  so — it is a mechanistic result that explains both the 0.384 identity and why
  full redesign destroys diversity, and it is cheap to compute from MPNN
  `--unconditional_probs_only` / `--conditional_probs_only` output with no lock.

On the lower-priority question — **is MPNN known to destroy its input's
chemical features?** — see §6 below; short answer so far is that the
*composition* side is documented (ProteinMPNN over-represents surface Lys/Glu:
HyperMPNN, and Reidenbach et al. say so of their own training data) but I have
found **no paper reporting that MPNN discards unusual surface hydrophobic
placements specifically**. That looks like a finding rather than a citation,
and the overlap measurement above is how to nail it.

---

## 1. VERDICT, up front

**The proposed method is not novel. The exact recipe — differentiate a
data-space objective through a frozen decoder with respect to the latent, on
the predicted clean sample, at inference time — has been published
independently at least four times since February 2023, and by 2026 it is cited
in related-work sections as the expensive standard baseline that new papers are
written to avoid. Two papers in particular leave almost nothing:**

- **GOLD** (Si et al., arXiv:2610.22992, **NeurIPS 2026 Spotlight**, six weeks
  before this was written, <https://arxiv.org/abs/2610.22992>) is our
  algorithm, for RNA. Its abstract: *"we further introduce a training-free,
  gradient-guided sampling mechanism. By decoding the generated sequence
  probabilities and side-chain geometries into structures during the sampling
  process, we compute analytical gradients from physical constraints."* Guided
  score `s̃_θ(z_t) = s_θ(z_t) − γ∇_{z_t}E(z_t)` with
  `E_total = ω_ss E_ss + ω_clash E_clash` and
  `E_clash = ½Σ_{non-adj} max(0, τ − D_ab)²` on reconstructed coordinates —
  a squared-hinge steric repulsion, decoded, differentiated into the latent,
  *"completely training-free."* Differences in our favour: RNA inverse folding
  with the backbone given, decoded object is side-chain torsions rather than a
  130M-parameter Atom37 decoder, no attractive-interaction or diversity term.
  It also reports the degradation we would hit: *"relying heavily on a single
  constraint (e.g. ω_clash = 1.0) can distort the latent manifold, leading to
  a decrease in Sequence Recovery."*
- **MPGD-LDM** (He et al., ICLR 2024, Algorithm 2) is the canonical generic
  citation we would be reduced to re-applying.

**And the protein-domain version has shipped as a user-facing feature of
RFdiffusion since 2023.**

Our proposal was: at each Euler step, take the predicted clean latent, decode
it with the frozen decoder, compute a differentiable physical objective on the
decoded all-atom structure, differentiate w.r.t. the latent, nudge the
trajectory. No retraining.

Each of those clauses is published, and several papers publish all of them
together:

1. **Evaluate the objective on the predicted clean sample** rather than on the
   noisy intermediate — reconstruction guidance (Ho et al., *Video Diffusion
   Models*, NeurIPS 2022, <https://arxiv.org/abs/2204.03458>, Eq. 8, which
   also already backpropagates through a *fixed differentiable operator*), and
   Diffusion Posterior Sampling (Chung et al., ICLR 2023,
   <https://arxiv.org/abs/2209.14687>). Our scheme is DPS with the decoder
   folded into the forward operator `A`. This is the standard target, not a
   choice we get credit for — and note that La-Proteina's own sampler already
   computes it: `product_space_flow_matcher` calls
   `nn_out_add_clean_sample_prediction` every step and stores `x_1`.
2. **Any off-the-shelf differentiable objective, training-free** — LGD (Song
   et al., ICML 2023, <https://proceedings.mlr.press/v202/song23k.html>)
   generalises DPS from a measurement operator to *any differentiable loss*;
   Universal Guidance (Bansal et al., CVPR-W 2023); FreeDoM (Yu et al., ICCV
   2023); TFG (Ye et al., NeurIPS 2024).
3. **Gradient w.r.t. the LATENT, backpropagated through the frozen decoder, on
   the DECODED predicted clean latent.** Four independent publications, in
   order:
   - **Universal Guidance** (Bansal et al., Feb 2023,
     <https://arxiv.org/abs/2302.07121>), §4.1 verbatim: *"To perform forward
     guidance on Stable Diffusion, we forward the predicted clean latent
     variable computed by Equation (3) through the image decoder of Stable
     Diffusion to obtain predicted clean images."* That is our sentence, three
     and a half years early, with arbitrary off-the-shelf objectives.
   - **FreeDoM** (Yu et al., ICCV 2023, <https://arxiv.org/abs/2303.09833>),
     §4.3 and Fig. 19: *"We first decode the clean latent code x₀|t into the
     image domain … Note that the computation of the Decoder and affine
     transformation is all differentiable, so the energy gradient to x_t is
     computable."*
   - **PSLD** (Rout et al., NeurIPS 2023, <https://arxiv.org/abs/2307.00619>) —
     the same update with provable recovery theory in a linear setting.
   - **MPGD-LDM** (He et al., ICLR 2024, <https://arxiv.org/abs/2311.16424>),
     Algorithm 2, which is line-for-line our update rule:
     `z₀|t ← z₀|t − c_t ∇_{z₀|t} L(D(z₀|t); y)` with `D` a frozen VQGAN
     decoder, applied every step to the Tweedie-predicted clean latent. MPGD
     also pre-empts the motivation we would most naturally reach for: it
     *proves* the decoder's Jacobian projects the guidance gradient onto the
     data manifold's tangent space, so "the frozen decoder keeps us on the
     manifold" is their theorem, not our insight.

   Worse than being published, it is published *as the thing to beat*:
   **ReSample** (Song et al., ICLR 2024, <https://arxiv.org/abs/2307.08123>)
   writes "Latent-DPS" — `z_t − ζ∇_{z_t}‖y − A(D(ẑ₀(z_t)))‖²` — explicitly as
   the naive baseline, and replaces the single gradient nudge with a full inner
   optimisation to convergence plus stochastic resampling. And **TFG** (Ye et
   al., NeurIPS 2024, <https://arxiv.org/abs/2409.15761>) claims by
   construction that DPS, LGD, FreeDoM, Universal Guidance and MPGD are all
   special cases of one four-hyperparameter family, running its own Stable
   Diffusion experiment on `D(z₀|t)` "a decoded image generated from the
   estimated clean latent variable". A reviewer who reaches for TFG will say we
   occupy a point in its published design space.
4. **The same thing for flow matching rather than diffusion** — OC-Flow
   (ICLR 2025), already demonstrated on all-atom peptide design.
   <https://arxiv.org/abs/2410.18070>
5. **Physical/steric energy as the guidance objective, differentiated on the
   predicted clean sample, in a biomolecular generator** — MLIPDiff scores each
   predicted clean ligand with four energy terms including an analytic steric
   clash term and uses their gradients to shift the reverse-process mean
   (<https://arxiv.org/abs/2610.33315>); ConfDiff applies force-field
   energy/force guidance to an SE(3) protein conformation model
   (<https://arxiv.org/abs/2403.14088>).
6. **In proteins, as a shipped feature.** RFdiffusion exposes "Using Auxiliary
   Potentials": eight hand-written differentiable potentials (`monomer_ROG`,
   `binder_ROG`, `dimer_ROG`, `binder_ncontacts`, `interface_ncontacts`,
   `monomer_contacts`, `olig_contacts`, `substrate_contacts`), pure PyTorch
   with no learned parameters, autograd at sampling time, with
   `potentials.guide_scale` and `constant/linear/quadratic/cubic`
   `guide_decay`. <https://github.com/RosettaCommons/RFdiffusion>
   **Correction to an earlier draft of this file:** the README prose implies
   the potential is evaluated on the t=0 prediction, but the code is
   definitive and does otherwise — `inference/utils.py` calls
   `get_potential_gradients(xt.clone(), …)` and adds
   `get_guide_scale(t) * grad_ca` to the CA deltas, i.e. **the gradient is
   taken at `xt`, not at `px0`**, and every potential indexes `xyz[:,1]`, so
   it is **CA-only**. The source even carries the comment that the call "can
   be moved to below where the full atom representation is calculated to allow
   for potentials involving sidechains." So RFdiffusion is a strong precedent
   for training-free hand-written gradient guidance of a protein generator,
   and its authors wrote down *our* extension as an unimplemented TODO — which
   cuts both ways.
7. **In a protein model's own latent/embedding space, inference-time,
   training-free, reward evaluated on the denoised prediction** — EmbedOpt
   does RMS-normalised gradient ascent on a reward evaluated at the denoised
   prediction, in the conditioning-embedding space of an AlphaFold3
   reproduction (<https://arxiv.org/abs/2602.05285>); the ICML 2026
   inference-time-optimization paper optimises AF3 latents against an ensemble
   log-likelihood combined with a force-field prior and reports improvements in
   "diversity, physical energy, and agreement with data"
   (<https://arxiv.org/abs/2602.24007>).
8. **On La-Proteina's own architecture family, at test time** —
   Proteina-Complexa (ICLR 2026, <https://arxiv.org/abs/2603.27950>). I read
   the body: it **builds on La-Proteina's partially-latent flow-matching
   framework and reuses La-Proteina's autoencoder without modification**, then
   runs best-of-N, beam search, Feynman-Kac steering, MCTS and a
   generate-and-hallucinate hybrid at inference. Its rewards are `fipAE`
   (interface predicted aligned error) and **`fH-Bond`, an interface
   hydrogen-bond energy computed on re-folded structures following Rosetta via
   Tmol with HBPlus**, including a combined fipAE + fH-Bond beam search. So
   "physical/energetic reward, at test time, on La-Proteina's own autoencoder"
   is **taken**.
9. **Exposed hydrophobic SASA as a test-time objective in protein generation** —
   Uehara et al. use exactly "minimizes the average solvent-accessible surface
   area of hydrophobic residues (V, I, L, F, M, W)" as one of their test-time
   rewards, alongside globularity and pLDDT
   (<https://arxiv.org/abs/2502.14944>); Villegas-Morcillo et al. steer an
   antibody sequence/structure co-design diffusion model by a Kyte–Doolittle
   hydropathy objective at sampling time, training-free
   (<https://doi.org/10.1101/2023.11.22.568230>).

So the honest description of our proposal is: *MPGD-LDM with an RFdiffusion-style
hand-written physical potential, on La-Proteina.* A reviewer who knows either
paper will write exactly that sentence, and they will be right.

### By 2026 the technique is background knowledge, not a contribution

This is the most damaging evidence, because it shows the recipe is now a line
item in other people's related work:

- *Not All Prediction Targets Keep Training-Free Diffusion Guidance on the
  Manifold* (<https://arxiv.org/abs/2607.00647>), Appendix F, verbatim: *"**DPS
  in latent space.** For latent diffusion models (DiT, SiT), guidance with
  pixel-space objectives requires VAE decoding. The guidance gradient becomes
  `g_t = ρ∇_{z_t} log p(y | D(ẑ))` where `D` is the **frozen VAE decoder** and
  `ẑ` is the latent clean estimate."* It is listed as a known baseline
  configuration, with its three drawbacks (a decoder forward pass per step,
  stored decoder gradients, reconstruction artifacts) already catalogued.
- *Linear Probes Can Guide* (<https://arxiv.org/abs/2611.33037>), related work,
  verbatim: *"Training-free alternatives apply off-the-shelf predictors to the
  **decoded clean estimate** […] but **decode and backpropagate through the
  predictor and denoiser at every step**."* The entire paper exists to avoid
  doing what we proposed to do.

### The protein-specific instances: decoder-gradient guidance already exists

Three papers close the "but ours is proteins" escape route.

- **Hierarchical protein backbone generation with latent and structure
  diffusion** — Yim, Jaakik, Liu, Gershon, Kreis, Baker, Barzilay, Jaakkola,
  arXiv:2504.09374 (ICLR 2025 GEM workshop,
  <https://arxiv.org/abs/2504.09374>). Latent diffusion over a
  ProteinMPNN-encoder VAE whose long-range-contact guidance is our mechanism:
  the gradient, w.r.t. the noisy latent, of a quantity computed from the
  **pretrained decoder's** contact-map output, evaluated on the **denoised
  latent estimate ẑ_θ**, with no new network trained. The paper's own words:
  *"we use guidance towards more LRCs by leveraging the decoder's contact map
  predictions p_ψ."* Backbone-only, no physical energy.
- **ProtScape** — arXiv:2410.20317, <https://arxiv.org/abs/2410.20317>.
  Appendix B.1.2 writes the decoder pullback explicitly:
  **`∇_z U(z) = J_gdec^T(z) · ∇_x U(g_dec(z))`** with `U` the **AMBER14 force
  field via OpenMM**, as vector-Jacobian products. So "pull an all-atom
  physical energy back through a protein decoder's Jacobian into the latent"
  is published. Two saving differences: that gradient appears only in separate
  latent Langevin / NEB / energy-descent procedures and **not** in the
  flow-matching sampling loop, and its autoencoder is trained with an energy
  regulariser, so it is not fully training-free.
- **ProteinZen** — Alex J. Li & Tanja Kortemme, MLSB @ NeurIPS 2024,
  **La-Proteina's direct architectural predecessor** (SE(3) frames +
  per-residue latents, decoder → sequence probabilities + side-chain
  torsions). Its §2.4 "passthrough losses" feed denoiser outputs straight into
  the latent decoder *"to ensure the model is well calibrated in both latent
  and physical space"* — the training-time version of our idea. And §3 states:
  *"We note that we occasionally observe clashes, which could potentially be
  mitigated with the implementation of a clash loss on decoder outputs."*
  **Our objective was written down, as future work, in the direct ancestor of
  our model.**

### The protein-side architectural precedent: PLAID

Worth knowing because it is the closest protein analogue of our *setting*, not
our method. PLAID — *All-Atom Protein Generation with Latent Diffusion*
(<https://doi.org/10.1101/2024.12.02.626353>, code
<https://github.com/amyxlu/plaid>) — is a latent diffusion model sampling in a
pretrained predictor's latent space, whose samples are decoded to all-atom
coordinates by **frozen** heads (the CHEAP decoder, then ESMFold's frozen
structure decoder). That is structurally the same situation as ours: a latent,
a frozen decoder, all-atom output. But PLAID controls generation with
**classifier-free** guidance on Gene Ontology and organism prompts, not with
gradients through the decoder.

So in proteins specifically, the remaining unoccupied square is "PLAID- or
La-Proteina-style latent-plus-frozen-decoder architecture + MPGD-LDM's
update". That is a square, not a contribution: both halves are published and
the join is mechanical. Note also PLAID's own stated limitation — its structure
decoder is deterministic — which is equally true of La-Proteina's decoder given
`(z, CA)`, and is the reason the latent is the only lever we have.

### The one narrow gap, and why it is not defensible

The precise combination *latent **flow matching** + frozen decoder* is not yet
a named generic method. OC-Flow (ICLR 2025), Feng et al. (ICML 2025,
<https://arxiv.org/abs/2502.02150>), Coupled Guidance
(<https://arxiv.org/abs/2610.40109>) and Pokle et al.
(<https://arxiv.org/abs/2310.04432>) all stay in data space — OC-Flow and Feng
et al. contain zero occurrences of "decoder" — and D-Flow (ICML 2024,
<https://arxiv.org/abs/2402.14017>) does latent flow matching through a decoder
but differentiates through the *whole* ODE with respect to the source noise
rather than nudging a one-step x̂₁.

**Do not build a paper on this gap.** Porting an x̂₀/x̂₁ gradient from diffusion
to flow matching is a schedule-coefficient change that Pokle et al. already
published in pixel space, and Coupled Guidance has already diagnosed the
subtleties of that transfer. Claiming the port as the contribution invites
exactly the review we would deserve.

### Three further attacks we are currently exposed to

- **CEP** (Lu et al., ICML 2023, <https://arxiv.org/abs/2304.12824>) derives
  the *exact* intermediate guidance for an arbitrary unnormalised energy and
  shows that the naive substitution "energy evaluated at x̂₀" is **wrong**. Our
  objective is exactly that naive substitution. This is the sharpest
  theoretical objection and we have no answer to it.
- **SAG** (<https://arxiv.org/abs/2312.12030>) argues the one-step clean
  estimate is inaccurate at high noise — which is precisely the regime we
  propose to work in, since the whole point of arm B3 is to repair *high*
  sampling noise. If we run B3 we owe an ablation on the estimate quality.
- **SVDD** (Li, Uehara et al., NeurIPS 2025,
  <https://arxiv.org/abs/2408.08252>) is derivative-free by design, built so
  that non-differentiable scientific rewards (docking, QED, SA) work. Together
  with FK steering (ICML 2025) it means a reviewer can ask why we did the
  differentiability engineering at all — and our objective did not need to be
  differentiable.

### La-Proteina's Appendix J.4, read in full — and `sc_scale_noise` **is** their η

Read directly from <https://arxiv.org/html/2507.09466v2>. My earlier summary
was right in substance; here are the verified details, because the coordinator
is right that missing this would have been embarrassing.

**The knob is ours, exactly.** §3.4 defines η_x and η_z as *"set to values
less than or equal to one, to control the magnitude of the injected noise"*,
multiplying the stochastic term in Eq. 7 as `√(2β_x(t_x)η_x) dW` and
`√(2β_z(t_z)η_z) dW`. And in the vendored code,
`proteinfoundation/flow_matching/rdn_flow_matcher.py:370` computes

```
std_eps = torch.sqrt(2 * gt * sc_scale_noise * dt)
```

with `gt` = β(t). **So `sc_scale_noise` is η, identically** — not an analogue,
the same quantity. `configs/inference_base.yaml` sets it to 0.1 for both
`bb_ca` and `local_latents`, i.e. the paper's default (η_x, η_z) = (0.1, 0.1).

**What J.4 reports.** Amino-acid frequencies of samples *filtered by all-atom
co-designability* — the same samples as Table 1 — against a **UniProt**
reference. Verbatim: *"all methods over- and under-represent certain residues
when compared against the UniProt reference distribution."* La-Proteina's
distribution is *"very similar to the ones produced by ProteinMPNN"*, and the
authors state *"We view this as a positive outcome"* because ProteinMPNN
sequences are *"generally acknowledged to possess highly desirable
properties."* Raising the temperature jointly to (0.5, 0.5) and (0.9, 0.9)
over 1000 length-100 samples *"leads to distributions that get increasingly
closer to the UniProt reference"*, with all-atom co-designability
**90% → 54% → 11%**, and *"this increase in temperature comes at the cost of
performance in other metrics."*

**So the composition drift is not framed as a defect at all** — it is framed
as acceptable, even positive, and the temperature cure is framed as too
expensive. That is a *different* claim from ours and we should say so plainly
rather than letting a reader think we are contradicting them on their own
ground.

**Three things J.4 and Table 1 verifiably do not do**, and these are where our
result still lives:

1. **No burial, no surface.** The words hydrophobicity, solvent accessibility,
   SASA, surface-versus-buried and hydrophobic patch appear **nowhere in
   Appendix J (J.1–J.4)**. It is global composition only.
2. **Table 1 never sweeps η_z.** Every La-Proteina row in Table 1 holds
   η_z = 0.1 and varies only η_x: (0.1, 0.1) → (0.2, 0.1) → (0.3, 0.1), with
   all-atom co-designability 68.4 → 60.6 → 53.8 and structure diversity
   206 → 198 → 180. Note what that means: **in the authors' own η_x sweep,
   more noise lowers co-designability *and* diversity** — it does not buy
   diversity at all. η_z is raised only in J.4, and only jointly with η_x.
   **Our result varies the latent noise alone, to 1.0, which is outside their
   reported range in both respects.**
3. **Both J.4 and Table 1 measure filtered samples.** J.4's frequencies are
   computed on co-designable samples; Table 1's diversity and novelty are
   "computed on all-atom co-designable samples". Our measurement is on
   unfiltered unconditional output. Conditioning composition on passing a
   designability filter is exactly the selection effect that could hide a
   surface deficit, since the filter is scTM-based and indifferent to surface
   chemistry.

**One discrepancy I could not resolve and we must not paper over:** J.4 quotes
90% all-atom co-designability at (0.1, 0.1) while Table 1 reports 68.4%
(no-tri) and 75.0% (tri). J.4 says its samples are those of Table 1; the
numbers do not match. Likely a different length/length-set or model variant
for the 1000-sample temperature study. **Do not cite the 90% figure as
La-Proteina's headline co-designability** — cite the trend (a ~8x relative
collapse from default to η = 0.9) and cite Table 1 for absolute values.

### A-CODE, read in full: it does not take the diagnosis

A-CODE (Cheng, Guan, Ren, Gong, Liu, Chen, Liu, Xiao, arXiv:2605.03360,
5 May 2026, <https://arxiv.org/abs/2605.03360>) was my top unverified flag.
Read now. The bias claim is real and sits in the **§4.1 results discussion
after Figure 3**: La-Proteina *"relies on latent codes to decode the residue
type and thus has an inductive bias towards more frequent amino acids."*

But on the four dividing lines the coordinator named, it stops short of us:

| question | answer |
|---|---|
| composition only, or **burial-stratified**? | **Composition only.** Figure 3 gives amino-acid type distributions scored by total variation distance. Composition is **not** broken down by burial, solvent exposure, SASA or RSA anywhere. "Solvent-accessible regions" appears once, qualitatively, in a non-canonical-amino-acid methyllysine example. |
| surface hydrophobicity, patches, patch **size**? | **None of them.** The paper does not discuss hydrophobicity, hydrophobic patches, patch size or surface composition at all. |
| does it propose a correction, and is it training-free / noise-like? | It proposes **no correction for La-Proteina**. It attributes A-CODE's own better coverage of rare residues (His, Met, Trp, Cys) to a *"position-wise weighting scheme to balance the residue distribution in an implicit way"*, hedged with *"probably"*. That is a **training-time loss weighting** (§3.2.1, App. B.2), so it needs a retrained model and is **not** training-free and **not** a noise-scale analogue. |
| model and reference distribution? | Two variants, "La-Proteina" and "La-Proteina (w/ tri)", citing arXiv:2507.09466, under *"the recommended inference setup with the official checkpoints"*; no specific checkpoint named. Reference is the **PDB**, not UniProt or AFDB. (Table 5's frequencies are from Beals et al. and are used for loss weighting, not evaluation.) |

So A-CODE is the closest published statement of the *mechanism* — and it is a
one-sentence aside, global-composition only, with a retraining-based fix. It
narrows our framing (we cannot claim to be first to say La-Proteina's latent
decoding skews toward frequent residues) without taking the burial-stratified
measurement or the patch statistic.

### Reidenbach et al.: they do not measure our deficit, and their data may make it worse

Checked in full (<https://arxiv.org/html/2512.01976v1>, both halves).
**Hydrophobicity, hydrophobic patch, solvent accessibility, SASA, RSA,
surface residue and buried residue appear nowhere in the paper.** The only
composition content is Fig. 6, which compares the amino-acid distribution of
the *training datasets* (natural AFDB-cluster vs their synthetic set), not of
generated samples, and the authors note ProteinMPNN *"does overrepresent
certain residue types, particularly charged species (E, K)"*, flagged as
*"an important consideration for downstream usage"*. They state no claim to
correct any residue-type or composition bias; their stated focus is
sequence–structure consistency.

**So the answer to the coordinator's question 3 is: no, their retrained model
is not shown to fix our deficit — and there is a concrete reason to expect it
does not.** Their 0.46M-sample synthetic database pairs each AFDB cluster
representative with the best of four **ProteinMPNN** sequences. Charged E/K
over-representation is a *surface* phenomenon (HyperMPNN measures exactly
this, finding *"a large increase in charged lysine and glutamate residues on
the surface"*). Training a generator on MPNN sequences should therefore
*amplify* a charged-surface / hydrophobic-deficient surface chemistry, not
repair it. Their own limitations section concedes *"challenges in balancing
natural sequence distribution learning with generated sample diversity."*

That is a **testable prediction and a genuine opening**: the model that gained
+54% structural diversity and +27% co-designability may have a *worse* surface
chemistry deficit, and nobody measured it. It is also a result we cannot
produce here — their checkpoints are not on disk and retraining is out of
reach — so it belongs in the discussion as a prediction, not a claim.

### What is genuinely unclaimed

Four things survive, and **none of them is the method**:

- **Burial-stratified composition and the patch-size statistic on an all-atom
  generator.** Verified absent from every generator benchmark checked: SHAPES
  (<https://doi.org/10.1101/2025.01.09.632260>, which embeds local residue
  environments with ProteinMPNN/ESM3 but never measures identity, exposure or
  hydrophobicity), Protein FID, Proteina's FPSD/fS/fJSD, Scaffold-Lab,
  Genie 2, and the 13-model *Genomics Proteomics Bioinformatics* benchmark
  (<https://doi.org/10.1093/gpbjnl/qzag014>) — which does report composition
  drift (enrichment of Lys/Glu, depletion of Asn/Gln/His/Trp/Ser) but never
  stratifies by solvent exposure and does not include La-Proteina.
  ProteinBench has a hydrophobic-residue proportion, but only for antibody
  CDR-H3. **Caveat:** our patch metric has ancestors — Lijnzaad, Berendsen &
  Argos (*Proteins* 1996) defined the connected-patch algorithm; MolPatch's
  **LHP** (largest hydrophobic patch) is a standard descriptor
  (<https://doi.org/10.1093/bioadv/vbac002>); and **Jacak, Leaver-Fay &
  Kuhlman** (*Proteins* 2012, <https://doi.org/10.1002/prot.23241>) built the
  Rosetta `hpatch` term precisely to penalise *large* exposed patches. Cite
  them; do not present the statistic as new.
- **The direction of the objective.** Every protein paper found that touches
  exposed hydrophobicity *minimises* it — Uehara et al.; Villegas-Morcillo et
  al.; the soluble-analogue line; ProteinMPNN's `--use_soluble_model`;
  RFdiffusion3's RASA conditioning, which is used to *bury*. I found nobody
  deliberately *raising* exposed hydrophobicity to restore a natural
  statistic, and the de novo SARS-CoV-2 binder work supplies the motivation in
  the literature's own words: surface hydrophobicity is "a limited design
  resource that must be carefully distributed rather than simply minimized or
  maximized" (<https://pmc.ncbi.nlm.nih.gov/articles/PMC13753715/>).
  **But note the direction has history on the other side:** Rosetta's
  parameterisation already limited surface hydrophobics to roughly the natural
  28% frequency, and the classical failure mode was patches *too large*
  (Jacak et al. 2012). And the suppression is partly deliberate: ProteinMPNN's
  own paper notes that in Rosetta design *"hydrophobic amino acids are often
  restricted on the protein surface as they can stabilize undesired multimeric
  states."* Do not imply generators were always too polar.
- **Chemical/amino-acid diversity as an inference-time guidance objective.**
  No precedent found in any protein generator. This is the most defensible
  novel component of the objective — and the hardest to motivate physically.
- **The pre-existing measurement that most threatens us** gets its own section
  below, because the coordinator is right that it must be stated at full
  strength rather than listed: **Ovo** already measured our deficit and called
  it good. See "The counter-position, at full strength".
- **The framing**: guidance as a *distributional-realism / mode-coverage* fix
  rather than a designability or constraint-satisfaction fix. Every guidance
  paper above optimises a target property or satisfies a measurement; none
  tries to put back a distributional feature the model dropped.
- **A measurement gap I can point at precisely, twice over.**
  Inference-Time Compute Scaling for Flow Matching runs unconditional protein
  generation with FoldFlow2 and **does not measure diversity or novelty for
  proteins at all** — diversity is quantified only for ImageNet
  (<https://arxiv.org/abs/2510.17786>, §5.2 and App. B.3). And
  Proteina-Complexa, the one paper working on La-Proteina's own autoencoder,
  does not address unconditional generation and does not analyse mode
  coverage. So "what inference-time intervention does to the *diversity* of an
  all-atom latent protein generator" is genuinely unmeasured, and that is the
  hole our benchmark fits.

The first and third are **findings**, not methods. That is what we have.

### The counter-position, at full strength: the deficit may be a feature

The brief asked independently whether recovering exposed hydrophobic patches
*raises aggregation risk*. The literature's answer is that it does, that this
is measured, that it is experimentally validated, and that the field removes
those patches **on purpose**. This is the strongest argument against our entire
framing and it deserves to be put as well as its proponents put it. I read the
Ovo full text (Europe PMC `PMC13658209`) rather than relying on a summary.

**1. The descriptor exists, and its direction of merit is the opposite of
ours.** Ovo's ProteinQC computes *"a normalized hydrophobic patch surface
fraction (scaled 0–1) that measures the fraction of solvent-exposed surface
occupied by hydrophobic patches, **with elevated values indicating higher
aggregation and insolubility risk**"* (PEP-Patch), compared against **full-PDB
reference distributions** rendered with *"custom green-yellow-orange color
scales corresponding to optimal, neutral, and sub-optimal regions of the
distribution"*. So a community tool **colour-codes a low exposed-hydrophobic-
patch fraction as "optimal"**.

**2. They measured the deficit we measured, and reported it as success.** Of
361 accepted de novo designs: *"The distributions of these descriptors for the
361 de novo designs showed overall improved sequence-based solubility, **lower
fractions of hydrophobic-patch surface area**, and slightly lower net charge at
pH 7.4. Collectively, these results indicate that expression and solubility
patterns are comparable to those observed in natural proteins."* The section is
titled *"Charge and solubility analysis shows similarity to well-behaved
natural proteins."*

**3. It has experimental support, which our functional argument does not.**
On clinical-stage monoclonal antibodies with measured pre-developability
assays, Ovo reports *"a good correlation between Hydrophobic SAP score and HIC
retention time (hydrophobic interaction chromatography, Spearman's ρ = 0.58)"*,
because *"HIC retention increases with exposed hydrophobicity, since proteins
with larger hydrophobic patches bind more strongly to the nonpolar HIC resin
and elute later."* Separately, the SAP score *"evaluates exposed
hydrophobicity, positive scores implying a greater aggregation risk."*
**Note that this is patch *size*, wet-lab-anchored** — so our patch-size
statistic is not unopposed either.

**4. The field removes these patches deliberately, as a default.** BindCraft,
one of the two pipelines Ovo wraps, *"performs a sequence redesign that
resamples non-interface positions with **SolubleMPNN (default)** or
ProteinMPNN to improve expression and solubility."* ProteinMPNN's own paper
says that in Rosetta design *"hydrophobic amino acids are often restricted on
the protein surface as they can stabilize undesired multimeric states."* The
suppression we measured is, in the design world, the intended behaviour.

**What this does and does not refute.** It refutes any framing in which the
deficit is self-evidently a *defect*, and it forbids us from using
"distributional realism" as the justification. It does not refute the measured
facts, and three distinctions survive:

- **Different object.** Ovo measures patch **surface fraction / area** on
  **361 accepted designs** — and acceptance is brutal (*"typically, only
  ~0.1–1% of RFdiffusion outputs are accepted"*), from pipelines whose explicit
  job is to minimise exposed hydrophobicity. That is a selection effect
  measured on a filtered population, not a property of a generator's
  unconditional distribution. The same caveat applies to La-Proteina's J.4,
  computed on co-designable samples.
- **Different claim.** Ovo's claim is about **monomeric developability**:
  expression, solubility, aggregation. Ours is about **functional capability** —
  our own measured OR 2.385 [1.918, 2.925] enrichment of exposed hydrophobics
  at annotated functional sites. These are not contradictory; they are the two
  halves of the sentence the de novo SARS-CoV-2 binder work already wrote:
  surface hydrophobicity is *"a limited design resource that must be carefully
  distributed rather than simply minimized or maximized"*
  (<https://pmc.ncbi.nlm.nih.gov/articles/PMC13753715/>), where active binders
  kept their hydrophobic surface **concentrated at the interface**. Huang,
  Boyken & Baker put the same tension in *Nature* in 2016: proteins that bind
  other proteins *"usually have hydrophobic residues on their surface and are
  therefore more prone to aggregation"*, and adding functional sites *"will
  compromise this ideality"*.
- **Different failure mode across eras.** Rosetta-era design produced patches
  *too large* (Jacak, Leaver-Fay & Kuhlman, *Proteins* 2012, whose `hpatch`
  term exists to penalise exactly that). We claim modern latent generators
  overshot in the other direction. Both can be true, and saying so is more
  defensible than claiming a monotonic "more is better".

**The consequence for the write-up, which I recommend adopting.** Do not
frame the paper as "the deficit is a bug". Frame it as the *distribution
versus placement* distinction: generators do not merely reduce exposed
hydrophobic surface, they **fail to produce the spatially clustered exposed
hydrophobic patches that interfaces and pockets are built from, anywhere** —
including where function requires them. And the protocol's §6 aggregation
caveat must be reported as a first-class result, not a footnote: if an arm
recovers patches, its total exposed hydrophobic SASA and largest patch area go
in the same table, labelled as the aggregation-risk proxy they are, with
Ovo's ρ = 0.58 HIC anchor cited as the reason that proxy is taken seriously.

### Published results that predict our method fails

This is the part that should change what we do next.

- **A geometric verifier does not buy designability.** The same flow-matching
  inference-time-scaling paper repeats its protein experiments with a verifier
  built from "fast and easily computable geometric properties (Ca distance,
  number of clashes, etc.)" and reports, verbatim: *"optimizing for the
  geometric verifier function does not optimize protein designability"*, with
  the results appearing "uncorrelated" (App. B.3). Our steric-repulsion term is
  that verifier. The published expectation is that it will not repair the
  quality loss that high noise causes — which is the entire purpose we assigned
  it in arm B3.
- **Plug-in reward guidance hacks the reward instead of moving the
  distribution.** Dandapanthula & Boffi show in closed form that reward hacking
  in reward-guided diffusion/flow arises from the finite-particle plug-in
  estimation of the Doob h-function itself, and that it has two failure modes:
  over-optimisation of the reward *within* each mode, and an inability to
  *select* high-reward modes. <https://arxiv.org/abs/2606.02884> Our objective
  is a within-mode quantity and our target (exposed hydrophobic patches) is a
  mode-selection problem. The predicted outcome is: the objective improves, the
  distribution does not move, patches stay absent. They propose a closed-form
  reward damping schedule, and they say best-of-n is what compensates for the
  mode-selection failure — i.e. the baseline, not our method, is the thing that
  addresses our actual problem.
- Relatedly, the ICML 2026 AF3 latent-optimisation paper explicitly warns that
  "perturbing AlphaFold3 embeddings can artificially inflate model confidence."
  Latent nudging inflates the metrics computed downstream of the latent. Any
  arm-B3 result must be checked against a metric that does not pass through the
  guided latent.
- **Base-space optimisation reportedly beats guidance outright.**
  *Diffeomorphic Optimization* (Winkler, Leaver-Fay, Kleinhenz, Kessel,
  Prescient Design/Genentech, arXiv:2607.00947,
  <https://arxiv.org/abs/2607.00947>) minimises the **real Rosetta all-atom
  energy** (`beta_nov2016_cart` via the differentiable `tmol` PyTorch
  implementation) by gradient descent on the *base-space* variable of frozen
  flows, backpropagating through the generative ODE. It reports that
  *"diffeomorphic optimization significantly outperforms guidance"* against
  tuned baselines, beats OC-Flow on peptide affinity at twice the speed, and
  argues optimal-control/guidance methods *"inject control into the flow and
  can pull trajectories off manifold."* That is a published head-to-head
  against the family our method belongs to, with the exact energy we would
  want, by the group that also ships `tmol`.
- **Closed-form projection is argued to dominate on cost.** *Inference-Time
  Projection for Physically Valid Biomolecular Diffusion Models*
  (arXiv:2610.07037, <https://arxiv.org/abs/2610.07037>) applies closed-form
  projections to x̂₀ (inter-chain van der Waals declash, ligand distance
  geometry) on Boltz-2 and OpenFold-3, arguing potential-based steering
  *"multiplies sampling cost and memory"* while projections need *"no network
  evaluations, gradients, or importance sampling."* **AtomSteer**
  (arXiv:2610.38517, <https://arxiv.org/abs/2610.38517>) does the same thing
  as bounded damped steps on the *endpoint prediction*, training-free, with
  bond-length/angle, intramolecular steric-clash and planarity constraints.
- **The one group that tried direct force-field energy guidance abandoned
  it.** ConfDiff's authors report *"inherent challenges with normalization
  intricacies in the energy computed by OpenMM … significant numerical
  volatility"* and therefore train a force network instead. Their stated
  obstacle is that FASPR is non-differentiable so no gradient reaches CA
  coordinates — which a frozen differentiable decoder does remove, and is the
  one honest technical argument in our favour.

### Survivor audit: which of the four diagnostic claims still stand

The coordinator asked for a blunt ruling on the four survivors I listed, after
A-CODE and J.4. Here it is, claim by claim.

| claim | verdict | why |
|---|---|---|
| **1. Burial-stratified composition** | **STANDS** | A-CODE does composition only, vs PDB, with no burial / SASA / RSA breakdown. La-Proteina J.4 does global composition only, vs UniProt, and the words burial, SASA, solvent accessibility and surface do not appear in Appendix J at all. Reidenbach et al. have none of these terms anywhere. HyperMPNN has the burial-stratified method but applies it to inverse folding and measures the charged-surface side. Nobody has run it on an all-atom generator. **But the headline must change:** we cannot claim first observation that La-Proteina's composition is skewed, nor that the latent decoding is the mechanism (A-CODE §4.1), nor that temperature trades realism for co-designability (J.4). The claim is now specifically *the skew is burial-structured*, which is a narrower and more defensible statement than the one in our current notes. |
| **2. Patch-size statistic on an all-atom generator** | **STANDS, WEAKENED** | No paper reports an exposed-hydrophobic-patch **size** distribution for a generative model's output. But it is weakened at both ends: the metric has a 1996 lineage (Lijnzaad et al.), a 2012 Rosetta `hpatch` ancestor, and a standard descriptor name (MolPatch LHP); and Ovo already reports patch **surface fraction** on 361 accepted designs with the deficit in the same direction, plus a wet-lab HIC anchor at ρ = 0.58 for patch size as a *liability*. We are first to measure it on an all-atom generator's unconditional output. We are not first to measure it, nor first to care about it. |
| **3. The direction (deliberately raising exposed hydrophobicity)** | **STANDS as unoccupied, but is now CONTESTED** | Still no paper that tries to raise it. But after reading Ovo in full, "nobody has tried this" and "this is a good idea" are clearly different statements, and the honest reason nobody has tried it is that the design field considers it harmful and has partial experimental grounds for that. The direction survives only if the justification moves from *distributional realism* to *functional-site capability*, carried by our own OR 2.385 result — and even then it must be reported alongside the aggregation proxy. |
| **4. Chemical-diversity guidance as an objective** | **STANDS, but it is now the weakest of the four** | Still no precedent found in any protein generator. But it was always the hardest to motivate physically, and it is an *objective* for a method we are recommending be abandoned. If arm B3 goes, this survivor goes with it unless it is re-homed in a baseline such as Particle Guidance. Treat it as contingent. |

**Blunt answer: two and a half of the four survive, and none of them is the
method.** The diagnostic contribution is not dead, but it is now one
specific sentence rather than a story: *the composition skew that La-Proteina's
authors and A-CODE both report globally is **burial-structured**, and its
sharpest consequence is the near-total absence of spatially clustered exposed
hydrophobic patches — configurations enriched 2.4x at annotated functional
sites — in unfiltered unconditional output.* Every clause in that sentence is
load-bearing: drop "burial-structured" and A-CODE has it; drop "unfiltered"
and J.4 and Ovo both have a version of it; drop "functional sites" and Ovo's
developability argument wins the framing.

**Not a duplicate, then — but a much smaller paper than we were planning, and
it is a measurement paper.**

### Recommendation

**Do not publish this as a method.** Under the protocol's own abandonment rule
(§6) the method arm is in trouble before it is run. The generic algorithm is
MPGD-LDM; the biomolecular latent version with a clash energy is GOLD, a
NeurIPS 2026 Spotlight from six weeks ago; the decoder-Jacobian pullback of an
AMBER force field into a protein latent is ProtScape; decoder-output guidance
in a protein latent diffusion model is Yim et al.; the objective was written
down as future work in La-Proteina's own predecessor; and three separate
papers argue our family loses to base-space optimisation, to closed-form
projection, or to gradient-free search on this very model.

The residual gap is real but thin — per-step gradient guidance of a genuinely
all-atom physical objective through a frozen Atom37 decoder into the latent of
a protein *structure-generating* latent flow model — and it is a mechanical
composition of four published pieces, two of them held by groups one step from
closing it: NVIDIA, which built La-Proteina and chose gradient-free search for
Proteina-Complexa; and Prescient/Genentech, which ships `tmol` explicitly
advertising "gradient-based guidance of generative models".

Publish instead the measurement, stated at the right altitude now that
La-Proteina's Appendix J.4 is in view: *global composition drift and the
noise/realism trade-off are already published by the model's authors; what is
not is that the drift is **burial-structured**, that it nearly annihilates
exposed hydrophobic patches specifically, that those configurations are
enriched at functional sites, and which inference-time interventions recover
them at what cost.* Arm B3 becomes one arm among published baselines, and a
rigorous negative result for it is a contribution.

The measurement holes are real and I can name them precisely: no generator
benchmark measures burial-stratified composition (verified across SHAPES,
Protein FID, Proteina's metrics, Scaffold-Lab, Genie 2, and the 13-model GPB
2026 benchmark); no paper reports an exposed-hydrophobic-patch *size*
distribution for generative-model outputs; 2510.17786 measures no protein
diversity at all; and Proteina-Complexa addresses neither unconditional
generation nor mode coverage.

**If we insist on a method anyway**, the better bet is not arm B3. It is
**Particle Guidance applied to a protein structure generator** — verified
unoccupied, aimed at mode coverage which is actually our problem, and needing
no decoder gradient at all.

---

## 2. Closest competitors

Full machine-readable version: `results/a1_competitors.csv`. The columns that
matter are *does it evaluate the objective on the predicted clean sample*,
*does it differentiate through a decoder into a latent*, and *is it
training-free*. Our claim needs all three to be unoccupied. They are not.

#### 2a0. The two papers that settle it

| # | method | venue | the three columns | what it already achieves that we claimed |
|---|---|---|---|---|
| **0** | **GOLD** — Si, Liu, Wang, Su, Han, Li, Guo, Qi, Cheng, *Geometric Optimized Latent Diffusion for Structure-Aware RNA Inverse Folding* <https://arxiv.org/abs/2610.22992>, code `github.com/darkflash03/GOLD` | **NeurIPS 2026 Spotlight** | **yes / yes / yes**, with a **steric clash energy** | **Our method, for RNA.** Training-free gradient-guided sampling: decode sequence probabilities and side-chain geometries into structures *during* sampling, compute analytical gradients from physical constraints, guide the score as `s̃ = s − γ∇_z E` with `E = ω_ss E_ss + ω_clash E_clash`, `E_clash = ½Σ max(0, τ − D_ab)²`. Also pre-reports our failure mode: a dominant clash weight "can distort the latent manifold". Differences: RNA, inverse folding with the backbone given, torsion decoder not an Atom37 decoder, no attractive or diversity term. |
| **0b** | **ProtScape** <https://arxiv.org/abs/2410.20317> | arXiv 2024/2026 | **yes / yes** / separate procedure | App. B.1.2 writes the pullback `∇_z U = J_gdec^T ∇_x U(g_dec(z))` with `U` = **AMBER14 via OpenMM**. "All-atom physical energy pulled back through a protein decoder's Jacobian into the latent" is published. Saving graces: not inside the flow-matching sampling loop, and the autoencoder is trained with an energy regulariser. |
| **0c** | **Yim et al.**, *Hierarchical protein backbone generation with latent and structure diffusion* <https://arxiv.org/abs/2504.09374> | ICLR 2025 GEM workshop | **yes / yes / yes** | Guidance in a **protein** latent diffusion model by the gradient of a quantity computed from the **pretrained decoder's** contact-map output, evaluated on the denoised latent estimate, no new training. Backbone-only, no physical energy. |
| **0d** | **ProteinZen** — Li & Kortemme | MLSB @ NeurIPS 2024 | training-time analogue | **La-Proteina's direct architectural predecessor.** Its "passthrough losses" feed denoiser outputs into the latent decoder to calibrate "both latent and physical space", and §3 states clashes "could potentially be mitigated with the implementation of a clash loss on decoder outputs" — **our objective, written down as future work in our model's ancestor.** |

#### 2a. The generic-method cluster — all three columns occupied

| # | method | venue | the three columns | what it already achieves that we claimed |
|---|---|---|---|---|
| 1a | **MPGD-LDM** — He et al., *Manifold Preserving Guided Diffusion* <https://arxiv.org/abs/2311.16424> | ICLR 2024 | **yes / yes / yes** | **Our algorithm, exactly.** Alg. 2: loss on `D(z₀|t)`, gradient w.r.t. the latent through a frozen VQGAN decoder, plus the theorem that the decoder's Jacobian projects the gradient onto the data manifold's tangent space, plus a 3.8x speed-up. **This is the citation we would be reduced to re-applying.** |
| 1b | **Universal Guidance** — Bansal et al. <https://arxiv.org/abs/2302.07121> | CVPR-W 2023 | **yes / yes / yes** | Earliest statement of the recipe (Feb 2023): decode the predicted clean latent, apply any off-the-shelf objective, differentiate back. Establishes "arbitrary differentiable objective, no retraining" as not ours. |
| 1c | **FreeDoM** — Yu et al. <https://arxiv.org/abs/2303.09833> | ICCV 2023 | **yes / yes / yes** | Training-free *energy* guidance of a latent diffusion model via the decoded clean latent, with the explicit observation that the decoder is differentiable so the energy gradient is computable. Occupies the word "energy" in our pitch. |
| 1d | **PSLD** — Rout et al. <https://arxiv.org/abs/2307.00619> | NeurIPS 2023 | **yes / yes / yes** | The same latent update with provable recovery theory, plus a "gluing" term that re-encodes to keep the latent consistent. If we wanted theory for our scheme, it exists and is not ours. |
| 1e | **Latent-DPS / ReSample** — Song et al. <https://arxiv.org/abs/2307.08123> | ICLR 2024 | **yes / yes / yes** | Writes our update down as *the naive baseline*, then beats it by solving `argmin_z ½‖y − A(D(z))‖²` to convergence every ~10 steps with stochastic resampling, for nonlinear operators. **Our method is the baseline this paper was written to beat.** |
| 1f | **TFG** — Ye et al. <https://arxiv.org/abs/2409.15761> | NeurIPS 2024 | **yes / yes / yes** | Claims DPS, LGD, FreeDoM, Universal Guidance and MPGD are special cases of one four-hyperparameter family, with a search recipe, over 7 models / 16 tasks / 40 targets. **The most dangerous citation: it asserts subsumption by construction.** |
| 1g | **D-Flow** — Ben-Hamu et al. <https://arxiv.org/abs/2402.14017> | ICML 2024 | partial / **yes** / no | Latent *flow matching* through a decoder, but differentiating the loss through the entire ODE solve w.r.t. the source noise. The expensive-but-correct version; ours is its cheap one-step approximation. |
| 1h | **CEP** — Lu et al. <https://arxiv.org/abs/2304.12824> | ICML 2023 | theory | Derives the exact intermediate guidance for an arbitrary unnormalised energy and **proves the naive "energy at x̂₀" substitution is wrong**. The sharpest theoretical objection to our objective, and we have no answer. |
| 1i | **SVDD** — Li, Uehara et al. <https://arxiv.org/abs/2408.08252> | NeurIPS 2025 | derivative-free | Per-step candidate sampling with a soft look-ahead value, built specifically so non-differentiable scientific rewards work. Removes the need for the differentiability engineering our method is built on. |

#### 2b. The protein-domain cluster

| # | method | venue | the three columns | what it already achieves that we claimed |
|---|---|---|---|---|
| 2 | **RFdiffusion auxiliary potentials** — Watson et al. <https://www.nature.com/articles/s41586-023-06415-8>, README <https://github.com/RosettaCommons/RFdiffusion> | Nature 2023 | clean-sample **yes** (t=0 prediction), decoder-gradient n/a (not latent), training-free **yes** | Hand-written differentiable potentials, gradient-biased updates on the predicted clean structure, with `guide_scale`/`guide_decay` schedules, shipped as a documented user feature. Subsumes "training-free physical guidance of a protein generator" as prior practice, not prior art to extend. |
| 3 | **Proteina-Complexa** — *Scaling Atomistic Protein Binder Design with Generative Pretraining and Test-Time Compute* <https://arxiv.org/abs/2603.27950> | ICLR 2026 | clean-sample **yes**, decoder-gradient **no** (all methods are gradient-free search/resampling), training-free at inference | **Reuses La-Proteina's autoencoder unmodified** and runs best-of-N, beam search, FK steering, MCTS and generate-and-hallucinate against `fipAE` and a Rosetta-derived interface **hydrogen-bond energy** `fH-Bond` on re-folded structures. Occupies "inference-time intervention with a physical reward on a partially-latent all-atom protein flow model". **Verified to leave open:** no gradient into the latent, no unconditional generation, no formal mode-coverage analysis, and "reduced noise injection" used without any tuning sweep. |
| 4 | **EmbedOpt** — Li, Han, Cossio, Wu <https://arxiv.org/abs/2602.05285> | arXiv Feb 2026 | clean-sample **yes** (`x̂₀`), decoder-gradient **through the denoiser**, training-free **yes** | Inference-time gradient ascent on a reward evaluated at the denoised prediction, in a protein model's embedding space, no parameter changes. Subsumes "guide a protein generator by differentiating a reward w.r.t. an internal continuous representation". |
| 5 | **IT-optimization** — Maddipatla et al. <https://arxiv.org/abs/2602.24007> | ICML 2026 | clean-sample **yes**, latent optimisation, training-free (implied) | Optimises AF3 latents against ensemble log-likelihood **combined with a force-field prior**; reports beating state-of-the-art guidance on "diversity, physical energy, and agreement with data". This is the closest in *spirit*: latent optimisation + physics + diversity. |
| 6 | **MLIPDiff** <https://arxiv.org/abs/2610.33315> | arXiv 2026 | clean-sample **yes**, data-space gradient, training-free **yes** | Four energy terms on the predicted clean sample — MLIP interaction and strain, plus **analytic steric clash** and pocket anchoring — gradients shift the reverse mean. Subsumes our steric-repulsion + attractive-interaction objective, for ligands. |
| 7 | **OC-Flow** <https://arxiv.org/abs/2410.18070> | ICLR 2025 | clean-sample **yes**, data-space, training-free **yes** | Training-free guided **flow matching** with optimal-control theory, evaluated on all-atom peptide design. Closes the "but ours is flow matching, not diffusion" gap. |
| 8 | **ConfDiff** <https://arxiv.org/abs/2403.14088> | ICML 2024 | clean-sample **yes**, data-space, partly training-free | Force-field energy/force guidance of an SE(3) protein structure generator at sampling time. Subsumes "physical guidance of a protein structure generative model". |
| 9 | **FK steering (proteins)** — Hartman, Wallin, Malmström, Olsson <https://arxiv.org/abs/2511.09216> | arXiv v2 Apr 2026 | clean-sample **yes**, gradient-free, training-free **yes** | Particle resampling of RFdiffusion trajectories against guiding potentials built from ProteinMPNN **and structural relaxation**, reporting 89.5% binder designability. The gradient-free twin of our method and therefore our mandatory ablation. |
| 10 | **FK steering (general)** — Singhal et al. <https://arxiv.org/abs/2501.06848>, <https://proceedings.mlr.press/v267/singhal25b.html> | **ICML 2025** | clean-sample **yes**, gradient-free, training-free **yes** | The framework: interacting particles resampled against any reward, no gradients, no fine-tuning. Note its own framing that fine-tuning is "prone to mode collapse". |
| 11 | **Uehara et al.**, reward-guided iterative refinement <https://arxiv.org/abs/2502.14944> | arXiv 2025 | clean-sample **yes** (via ESMFold), derivative-free, training-free **yes** | Uses "the average solvent-accessible surface area of hydrophobic residues (V, I, L, F, M, W)" as a test-time reward, with globularity and pLDDT. **Our objective already exists in the literature** — pointed the other way. Base model is EvoDiff (sequences), baselines SVDD/SMC/GA. |
| 12 | **Villegas-Morcillo et al.** <https://doi.org/10.1101/2023.11.22.568230> | NeurIPS 2023 MLSB | clean-sample **no**, gradient-free, training-free **yes** | Sampling-time steering of DiffAb by Kyte–Doolittle hydropathy and predicted ΔΔG, via a property-aware prior and per-timestep sampling-by-property. Precedent for "steer a protein generator's surface chemistry at sampling time". |
| 13 | **Temporal Score Rescaling** <https://arxiv.org/abs/2510.01184> | arXiv 2025 | n/a (sampler-level), training-free **yes** | Time-dependent score rescaling giving a sharper-or-broader distribution than training, "does not require any finetuning", "any off-the-shelf model", **protein design among its five tasks**. The principled version of our `sc_scale_noise` knob — it makes arm B1 a weak baseline unless B1 uses this. |
| 14 | **Ma et al.**, inference-time scaling via noise search <https://arxiv.org/abs/2501.09732> | CVPR 2025 | n/a, training-free **yes** | Establishes the verifier × search-algorithm design space over initial noises. The canonical citation for our best-of-N baseline. |
| 15 | **Inference-Time Compute Scaling for Flow Matching** — Stecklov et al. <https://arxiv.org/abs/2510.17786> | arXiv 2025 | n/a, training-free **yes** | Noise search preserving the linear interpolant; FoldFlow2 unconditional protein generation; beats random best-of-N. **Also publishes the negative result that a CA-distance/clash geometric verifier does not optimise designability**, and does not measure protein diversity. |
| 16 | **SHAPES** — Lu, Liu, Chen, Kim, Huang <https://doi.org/10.1101/2025.01.09.632260> | bioRxiv 2025 / Cell Systems | n/a (evaluation) | Fréchet Protein Distance coverage across generators and sampling settings; documents that coverage rises and designability falls with temperature/noise. Kills any novelty in "raising noise increases diversity" and supplies the field-standard coverage metric. |
| 17 | **Calibrating Generative Models to Distributional Constraints** <https://arxiv.org/abs/2510.10020> | arXiv 2025 | requires **fine-tuning** | Same *problem statement* as ours — make a generator's sampling statistics match target values — solved by constrained fine-tuning (relax loss, reward loss) across hundreds of constraints, protein design included. Not a runnable baseline here, but it occupies the problem framing. |
| 18 | **ProtComposer** — Stark, Jing, Geffner, Yim, Jaakkola, Vahdat, Kreis <https://arxiv.org/abs/2503.05025> | **ICLR 2025 oral** | conditioning, needs training | Conditions on 3D ellipsoid layouts and reports (verified abstract quote) "expanded Pareto frontiers between designability, novelty, and diversity". A search snippet attributed the stronger claim that this frontier "far surpasses that of adjusting inference-time parameters" to the body; **I did not verify that sentence** — read the paper before using it. |
| 19 | **Are we really tilting?** — Dandapanthula & Boffi <https://arxiv.org/abs/2606.02884> | arXiv Jun 2026 | theory | Reward hacking in guided diffusion/flow comes from the plug-in h-function estimate itself: within-mode over-optimisation plus inability to select modes. Proposes closed-form reward damping; notes best-of-n compensates for the mode-selection failure. Predicts our failure mode. |
| 20 | **Gauss-Seidel projection / ProteinGS** <https://arxiv.org/abs/2510.08946> | arXiv 2025/26 | data-space, **not** training-free | Differentiable projection of provisional all-atom diffusion coordinates onto the nearest physically valid configuration, enforced at training *and* inference. A stronger way to get steric validity than a soft penalty. |

Items I list but did not verify mechanistically from the body of the paper (I
read abstract pages or secondary summaries only): #2's exact gradient target
beyond what the README states, #18's body claim about inference-time
parameters, #20. #3's internals **are** verified — read from the arXiv HTML.
Agent-level caution: do not quote numbers from the unverified ones without
reading the body.

#### 2c. The adversarial cluster — published arguments that our family loses

| # | method | venue | claim against us |
|---|---|---|---|
| 21 | **Diffeomorphic Optimization** — Winkler, Leaver-Fay, Kleinhenz, Kessel (Prescient Design/Genentech) <https://arxiv.org/abs/2607.00947> | arXiv Jul 2026 | Minimises the real **Rosetta all-atom energy** (`beta_nov2016_cart` via differentiable `tmol`) by gradient descent on the base-space variable of frozen flows. Reports *"significantly outperforms guidance"* against tuned baselines, beats OC-Flow at 2x speed, and argues guidance *"inject[s] control into the flow and can pull trajectories off manifold."* |
| 22 | **Inference-Time Projection** — Qurat-ul-ain, Teh, Deane, Cagiada <https://arxiv.org/abs/2610.07037> | arXiv Oct 2026 | Closed-form projections on x̂₀ for vdW declash and distance geometry (Boltz-2, OpenFold-3). Potential steering *"multiplies sampling cost and memory"*; projections need *"no network evaluations, gradients, or importance sampling."* **Also our new baseline B4-5.** |
| 23 | **AtomSteer** <https://arxiv.org/abs/2610.38517> | arXiv Oct 2026 | Training-free bounded damped correction of the **endpoint prediction** under steric-clash and geometry constraints, on FlowMM / ET-Flow / Boltz-2. The gradient-free endpoint-correction twin of our method. |
| 24 | **ConfDiff** <https://arxiv.org/abs/2403.14088> | ICML 2024 | **Not training-free** — and the reason matters: direct OpenMM energy guidance gave *"significant numerical volatility"*, so they trained a force network. Their stated blocker (FASPR is non-differentiable, so no gradient reaches CA) is the one obstacle a frozen differentiable decoder genuinely removes. |
| 25 | **tmol** — Leaver-Fay, Didi, … Kuhlman, Baker, DiMaio <https://arxiv.org/abs/2611.21857> | arXiv Nov 2026 | Batched differentiable Rosetta energy, explicitly advertised for *"gradient-based guidance of generative models"*, already used by #21 and by Proteina-Complexa. Its existence makes our idea the obvious next step for that group. |
| 26 | **MMFF94 force-field guidance** — Lai et al., *J. Cheminformatics* 18(1) 2026 <https://doi.org/10.1186/s13321-026-01198-2> | journal, May 2026 | A PyTorch MMFF94 plus `E_vdW + E_Q` against the protein, added as a gradient term in posterior sampling of SemlaFlow/EDM — *"steric repulsion + attractive chemical interactions"*, training-free, plug-in. **Pre-empts the framing of our objective most cleanly.** |
| 27 | **ProteinGenerator** — Lisanza, Gershon, … Baker, *Nat. Biotechnol.* 2024 <https://doi.org/10.1038/s41587-024-02395-w> | journal | *"We implemented sequence-based potentials to guide the diffusive process … enabled the design of proteins with a range of user-defined hydrophobicities."* The closest precedent for a hydrophobicity objective inside sampling — but global, sequence-only GRAVY with no burial or spatial patch notion. Our claim must be that *geometry-coupled* is the new part. |
| 28 | **RFdiffusion3** <https://doi.org/10.1101/2025.09.18.676967> | bioRxiv 2025 | Ships **atom-wise relative solvent accessibility (RASA) conditioning** in four bins (`select_buried` / `select_partially_buried` / `select_exposed`) **plus built-in classifier-free guidance** (`cfg_scale` default 1.5, `cfg_features` incl. `ref_atomwise_rasa`). Trained conditioning used to *bury*, not training-free guidance used to expose — but burial-aware all-atom generation is now a shipped feature. |
| 29 | **Reidenbach et al.**, *Consistent Synthetic Sequences Unlock Structural Diversity…* <https://arxiv.org/abs/2512.01976> | arXiv Dec 2025 | **Retrains La-Proteina** on a consistency-distilled synthetic database for **+54% structural diversity, +27% co-designability**. The "why not just retrain" answer, from our model's own authors. |
| 30 | **Ovo** — Prihoda et al., *Commun. Biol.* 9:1336 (2026) <https://doi.org/10.1038/s42003-026-10497-1> | journal | Already measures a normalised **hydrophobic-patch surface fraction** (PEP-Patch) against full-PDB references and reports de novo designs have *"lower fractions of hydrophobic-patch surface area"* — our direction of effect, reported as a virtue. **The paper most likely to be cited at us as "already reported".** |
| 31 | **Jacak, Leaver-Fay & Kuhlman** <https://doi.org/10.1002/prot.23241> | *Proteins* 2012 | The Rosetta `hpatch` term: clusters exposed apolar atoms and penalises *large* patches, because Rosetta already limited surface hydrophobics to ~28% natural frequency "but does not prevent the formation of hydrophobic patches that are considerably larger than those observed in naturally occurring proteins". The 2012 ancestor of our metric, and the opposite failure mode. |
| 32 | **Particle Guidance** — Corso, Xu, de Bortoli, Barzilay, Jaakkola <https://arxiv.org/abs/2310.13102> | ICLR 2024 | Joint diversity potential over simultaneously sampled particles; images and molecular conformers. **Verified never applied to protein structure generation** — the one open slot that matches our actual problem (mode coverage), and cheaper than our method since the repulsion needs no decoder. |

Two further leads worth a read but not load-bearing here: Amalga
(<https://doi.org/10.1101/2023.11.07.565939>, inference-time folding and
inverse-folding guidance of backbone diffusion), and Chroma's programmable
conditioner framework (Ingraham et al., Nature 2023), which is the other
pre-2024 precedent for arbitrary differentiable constraints at sampling time.

### One more thing a reviewer will find in our own repo

`vendor/la-proteina/proteinfoundation/generate.py` and
`flow_matching/product_space_flow_matcher.py` already implement
**classifier-free guidance and autoguidance** (`guidance_w`, `ag_ratio`,
`ag_ckpt_path`), and the validation configs already sweep `sc_scale_noise`
across 0.0 / 0.35 (`configs/generation/validation_local_latents.yaml`) and use
0.15 / 0.05 for long proteins (`configs/inference_ucond_notri_long.yaml`). So
"La-Proteina has no guidance" is false, and "nobody tuned the noise scale" is
false. Arm B1 must be described as reproducing the authors' own practice.

And `sc_scale_noise` is not merely *like* the paper's η — it **is** η, as
`rdn_flow_matcher.py:370` makes explicit
(`std_eps = sqrt(2 * gt * sc_scale_noise * dt)` against the paper's
`√(2β(t)η) dW`). Write it as η in the paper, cite §3.4 and Table 1 for the
authors' own sweep, and state plainly what is new in ours: **they vary η_x
with η_z pinned at 0.1 and only raise η_z jointly, to 0.9, in Appendix J; we
vary η_z alone to 1.0 and measure a surface-chemistry outcome they never
measure.** That is a defensible difference. "We tuned the noise scale" is not.

---

## 3. Recommended baselines for arm B4

Cost unit, from `NOTES-local.md:948`: 8 samples at L=100 with a per-step hook
took **10.4 min**, i.e. ~78 s/sample; L=200 was cut at ~30 min. Call L=128
**~2 min/sample**, so one 24-sample arm is **~50 min of locked model time**.
Every estimate below is in those units and assumes the protocol's two lock
slots.

Environment facts I verified, some of which correct the brief:

- `transformers 5.25.1` **is** installed (the brief said it was not), with
  `accelerate`, `tokenizers`, `huggingface_hub`, `lightning`, `mdtraj`,
  `biopython`, `tmtools`, `scikit-learn`. `fair-esm` is **not** — but it is not
  needed: I checked that `transformers.EsmForProteinFolding` exists in this
  venv, so the scTM verifier route is `facebook/esmfold_v1` through
  `transformers`, with no `fair-esm` install and no CUDA. Agent 2 owns the
  pipeline; this is recorded only so the verifier recommendation in B4-2 is not
  resting on an assumption.
- ProteinMPNN is fully vendored at `vendor/proteinmpnn/repo` with **three**
  weight sets: `vanilla_model_weights`, `soluble_model_weights`,
  `ca_model_weights`. Its CLI exposes `--score_only`, `--save_score`,
  `--sampling_temp`, `--backbone_noise`, `--bias_AA_jsonl`, `--ca_only`,
  `--use_soluble_model`.
- **FASPR is already built** at `vendor/faspr_dl/FASPR-master/FASPR` —
  verified `Mach-O 64-bit executable arm64`, with `dun2010bbdep.bin` present.
  (Agent 5's arm; noted so nobody rebuilds it.)
- `results/knob_samples.npz` holds 80 samples at L = 64/100/150/200/300 — **no
  L=128**, so no best-of-N arm can be assembled from the cache for free.
- Checkpoints on disk: `AE1_ucond_512.ckpt` (3.8 G) and
  `LD1_ucond_notri_512.ckpt` (2.7 G) only. **No conditional model and no
  autoguidance "bad" checkpoint**, so CFG and autoguidance are not runnable.
- 60 GiB free disk. (Per the standing note about disk pressure on this machine,
  check before any multi-GB download; ESMFold's `facebook/esmfold_v1` is
  ~2.6 GB and fits, but it is Agent 2's call.)

### B4-1 (top priority) — ProteinMPNN fixed-backbone redesign, with its own knobs

**Why it is the baseline most likely to beat us.** Our own established split
(PROTOCOL §0) says ~43% of the surface-hydrophobic deficit is identity
assignment. MPNN redesign fixes that term outright, for free, and
`--bias_AA_jsonl` is a one-line JSON that dials surface hydrophobicity
directly. The literature already treats AA-biasing MPNN as a legitimate
intervention on surface chemistry — the soluble-analogue line biased *toward*
hydrophilic residues and retrained on soluble proteins only
(<https://www.nature.com/articles/s41586-024-07601-y>). Biasing the other way
is the mirror image and costs nothing. If this baseline recovers
P(largest ≥ 6) at no designability cost, arm B3 is dead on arrival.

Four sub-arms, all cheap:

| sub-arm | command sketch | purpose |
|---|---|---|
| a | `--sampling_temp 0.1 0.3` vanilla | the field-standard redesign |
| b | `--bias_AA_jsonl` with +Δ on A/V/I/L/M/F/W/Y | the direct attack on our metric |
| c | `--use_soluble_model` | the *opposite*-direction control; should push patches down |
| d | `--ca_only` with `ca_model_weights` | matched to La-Proteina's own explicit CA output |

**Cost:** minutes on CPU, no lock. Already 90% implemented —
`scripts/exp_fixed_backbone.py` writes backbone-only PDBs and shells out to
`protein_mpnn_run.py` at a temperature list, with gate G2 on sequence recovery.
Needs a new `scripts/a1_*.py` copy pointed at the frozen L=128 benchmark set.

**Two caveats the coordinator must rule on before this is run.** (i) MPNN
returns a *sequence*, not an all-atom structure, so to be comparable on
side-chain metrics it must be chained through FASPR — making this arm
"MPNN + FASPR" and overlapping Agent 5's B2. Agree the chaining once. (ii) It
changes the residue identity, so the protocol's *primary* designability metric
("ESMFold of **the model's own sequence**", §5) no longer applies; this arm can
only be scored on the *secondary* self-consistency metric. That asymmetry must
be stated in the results table or the comparison is unfair in our favour.

Published caveat to report: side-chain packers "work well on experimental
backbones but fail to generalize in repacking AlphaFold-generated structures"
(*To pack or not to pack*, <https://doi.org/10.1101/2025.02.22.639681>;
benchmark code at <https://github.com/Bhattacharya-Lab/PackBench>). Expect
FASPR to underperform on LD1 backbones, and say so rather than discovering it.

**A second published caveat that lowers my confidence in sub-arm (b), and
which I am flagging against my own recommendation.** Goverde et al. (*Nature*
630, 2024, <https://doi.org/10.1038/s41586-024-07601-y>) tried exactly this
intervention in the opposite direction: a **sampling-time composition bias**
toward hydrophilic residues in ProteinMPNN *"improved the solubility of the
designs slightly, however, the number of successful designs generated was
low"* — judged to help only marginally. Retraining on soluble-only structures
(SolubleMPNN) was what worked. So `--bias_AA_jsonl` may well be a *weak*
baseline rather than the one that kills us. That is still worth knowing early
and costs an hour; but if it comes out weak, sub-arm (a) (plain redesign,
which repairs the ~43% assignment term structurally rather than by a logit
bias) is the real competitor, not (b).

The burial-stratified methodology to copy is **HyperMPNN**
(<https://doi.org/10.1101/2024.11.26.625397>), which classifies surface vs
core with a Rosetta per-residue SASA metric at a 30 Å² cutoff and compares
ProteinMPNN redesign composition against source proteomes, finding *"a large
increase in charged lysine and glutamate residues on the surface"*. It
measures the charged-surface side of the same coin and never the exposed
hydrophobic side — the template for our analysis, and a citation we owe.

### B4-2 — Best-of-N / verifier-based noise search

**Why.** Proteina-Complexa reports that on easy targets *plain best-of-N
already outperforms all baselines*, and Stecklov et al. call random search
best-of-N a "competitive baseline" that their method only narrowly beats. The
theory paper (#19) says best-of-n is specifically what compensates for the
mode-selection failure that our gradient guidance cannot fix. This is the
baseline a reviewer will reach for first.

**It must be compute-matched.** Measure arm B3's wall-clock overhead factor
first (decode + backward per step), then set N to that factor. Reporting
best-of-N at N=1 against guidance at 4x cost is the standard way to fake a
win and we should not do it.

**Verifier choice is the whole experiment.**

- *scTM via ESMFold* — gold standard, Agent 2's pipeline. ~1–3 min/sequence on
  CPU at L=128; N=8 x 24 = 192 refolds ≈ 3–10 h. Heavy but the only verifier
  with published support.
- *ProteinMPNN `--score_only`* on the model's own sequence and its own
  backbone — seconds per protein, no lock, no download. Legitimate and cheap,
  but I found **no published evidence** that MPNN log-likelihood tracks
  designability; label it exploratory.
- *Geometric verifier* (CA-CA distance, clash count) — include it **because**
  of the published negative: "optimizing for the geometric verifier function
  does not optimize protein designability" (<https://arxiv.org/abs/2510.17786>
  App. B.3). It is the cheapest possible arm and it pre-registers the expected
  failure of our steric term.
- **Never** use `P(largest ≥ 6)` or `surf_ratio` as the verifier. Selecting on
  the outcome metric is circular, and it is the identical error already
  retracted in `EXPLORATORY-rarity-retraction.md` — a statistic induced by its
  own definition.

**Cost:** N=4 → ~3x sampling ≈ 2.5 h/arm plus verifier; N=8 → ~7x ≈ 6 h/arm
plus verifier. Both fit a serialised overnight slot; neither fits a casual
afternoon.

### B4-3 — Feynman-Kac / SMC particle steering on the *identical* objective

**Why this is the single most important baseline for our methodological claim.**
It is our method with the gradient removed. If K-particle resampling against
the same physical objective matches gradient guidance, our contribution is
zero and we have a clean, publishable negative. Precedent: Singhal et al.
(general, <https://arxiv.org/abs/2501.06848>), Hartman et al. on RFdiffusion
with ProteinMPNN-and-relaxation potentials
(<https://arxiv.org/abs/2511.09216>), and FK steering is one of
Proteina-Complexa's four strategies.

**It is implementable in the existing hook, and cheaper per step than B3.**
`FlowSampler.sample(nres, nsamples, seed, hook)` fires `hook(step, x)` after
every Euler step with live `local_latents` / `bb_ca` which "may mutate in place
or return a replacement" (PROTOCOL §7). Run the particle ensemble as the
`nsamples` batch dimension and implement resampling as copying particle *i*'s
latent and CA state over particle *j*'s inside the hook. No autograd through
the decoder is needed, so each decode is forward-only.

**Cost control:** K=4 particles, decode-and-resample every 20 steps (20 resample
events over 400 steps) → ~4x sampling plus 80 forward decodes per sample, call
it ~3–4 h/arm. Do **not** decode every step; PROTOCOL §7 already warns that a
mid-trajectory `x_t` is not a sample, so resample on predicted-clean decodes
only.

**Cheaper cousin if FK bookkeeping proves awkward:** SVDD
(<https://arxiv.org/abs/2408.08252>) selects among M per-step candidates by a
soft look-ahead value instead of maintaining particle weights, and was built
precisely so that non-differentiable scientific rewards work. Same message for
us: the objective never needed to be differentiable. One of FK or SVDD is
mandatory; both is better.

### B4-4 — Temporal Score Rescaling as the principled tuned-temperature arm

**Why.** TSR is training-free, works on any off-the-shelf model, includes
protein design among its five tasks, and gives a *scheduled* sharper/broader
knob rather than a single scalar
(<https://arxiv.org/abs/2510.01184>). SHAPES and the Genie "generative
modeling trilemma" framing (<https://proceedings.mlr.press/v202/lin23a/lin23a.pdf>)
have already established the crude noise-diversity trade-off, so a flat
`sc_scale_noise` is the weak form of this baseline. If arm B1 is a flat scalar
and TSR beats it, our "tuned noise baseline" was never tuned.

**Implementation caveat, and it is real.** TSR rescales the score *inside* the
step; our hook fires *after* the step. A faithful implementation needs to wrap
`ProductSpaceFlowMatcher.nn_out_add_simulation_tensor` (or the per-modality
equivalent) rather than use the hook. Per PROTOCOL §2 that must be a monkeypatch
inside an agent's own `scripts/aN_*.py`, not an edit to `laprot/` or `vendor/`.
Moderate effort — half a day — and no sampling overhead once working
(~50 min/arm).

**Cheap cousin worth one hour of anyone's time:** our own measurement says
patch emergence is abrupt between t ≈ 0.65 and 0.80 (PROTOCOL §0). A baseline
that raises noise **only inside that window** is a two-line change to B1 and
costs nothing extra. If it recovers patches, arm B3 is unnecessary and we have
saved ourselves the whole method. I would run this before B3.

### B4-5 (NEW, and it should probably be run before B3) — closed-form projection on the decoded predicted clean structure

**Why this arrived late and matters.** Two 2026 papers argue that the cheap,
gradient-free alternative to our guidance dominates it: *Inference-Time
Projection* (<https://arxiv.org/abs/2610.07037>) applies closed-form
projections to x̂₀ for van der Waals declash and distance geometry, stating
projections need *"no network evaluations, gradients, or importance
sampling"*, and **AtomSteer** (<https://arxiv.org/abs/2610.38517>) does
bounded damped correction of the **endpoint prediction** under a weighted
residual plus a proximity penalty, `min_z ½‖r(z)‖²_W + (λ/2)d(z,x)²`,
training-free, with intramolecular steric-clash and geometry constraints.

**Why it is the single most implementable arm in this document.** It needs no
autograd through the 130M-parameter decoder: decode the predicted clean
latent, resolve clashes in *coordinate* space by projection, re-encode or
simply carry the corrected structure forward. Cost is one forward decode per
intervention step plus a closed-form solve — strictly cheaper than B3, which
needs the backward pass as well.

**The one implementation subtlety, and it is ours to solve.** Projection gives
corrected *coordinates*; the trajectory state is `(z, CA)`. Either apply the
correction to CA only (the decoder passes CA through exactly — `laprot.steering`
documents this to 1.2e-6 Å, so CA corrections are exact by construction), or
re-encode the corrected all-atom structure with AE1's encoder to get a
corrected `z`. The second is the honest version and costs one encoder pass.

**If this arm matches or beats B3, B3 is finished** — and the literature
predicts it will. Budget: ~1.5x a plain sampling arm, so ~75 min plus encoder
passes. I rank it above B4-4 and would run it before committing compute to B3.

### B4-6 — Particle Guidance, the one diversity method nobody has applied to protein structure generation

Corso, Xu, de Bortoli, Barzilay & Jaakkola, ICLR 2024,
<https://arxiv.org/abs/2310.13102>: a joint potential over simultaneously
sampled particles that enforces diversity, validated on images and molecular
conformers and — verified — **never applied to protein structure generation**.

It fits our problem statement better than a physical objective does, because
our problem *is* mode coverage. It is also trivially cheap here: the repulsion
is computed between latents, so it needs **no decoder and no decoder
gradient** — one pairwise term over the `nsamples` batch inside the existing
hook. Known failure mode: too much repulsion destabilises sampling.

Listed as a baseline because it is the fair comparator for "did we improve
coverage"; but note honestly that it is also an unoccupied slot, and a more
defensible method contribution than arm B3 is.

### B4-7 — low priority / explicitly not runnable

| candidate | verdict | reason |
|---|---|---|
| Classifier-free guidance, autoguidance | **not runnable** | implemented in `generate.py` (`guidance_w`, `ag_ratio`, `ag_ckpt_path`) but we hold only the unconditional AE1/LD1 pair — no conditional model, no "bad" AG checkpoint. Say this in the paper; it is a limitation, not an omission. |
| Calibration fine-tuning <https://arxiv.org/abs/2510.10020> | **not runnable** | requires fine-tuning a 2.7 GB flow model; no CUDA, 36 GiB RAM. Cite as related work occupying our problem statement. |
| ProtComposer, SPID distillation | **not runnable** | different models, require training. Cite only. |
| Rosetta FastRelax / PyRosetta | **not runnable** | no binary, no licence, no arm64 wheel in `.venv`. Agent 5 should confirm rather than assume. |
| DiffPack / AttnPacker / FlowPacker | **high risk, low priority** | weights are small but they need `torch_scatter` / `torch_geometric`, which are absent — `vendor/shims/torch_scatter.py` is a stub, not the real package, and building these on arm64 without CUDA is a known time sink. FASPR covers the same ground at 0.1 s/structure. |
| Our greedy chi1 repacker `scripts/baseline_repack.py` | **reference only** | already known to destroy 42% of H-bonds and 37% of salt bridges (PROTOCOL §4). Keep it in the table as the weak floor, never as "the baseline". |
| Diffeomorphic Optimization <https://arxiv.org/abs/2607.00947> | **not runnable** | adjoint backprop through a 400-step ODE on a 2.7 GB model, CPU-only. Cite it — it is the strongest published argument against our method family — but do not attempt it. |
| Retraining La-Proteina on consistency-distilled synthetic data <https://arxiv.org/abs/2512.01976> | **not runnable** | Reidenbach, Cao, Zhang, Didi, Geffner, … Kreis retrain La-Proteina from scratch and report **+54% structural diversity and +27% co-designability**. This is the "why not just retrain" answer, published by our model's own authors, and we cannot run it. It must be acknowledged in the paper as the stronger intervention we could not test. |
| FK steering with PyRosetta packing in the loop <https://arxiv.org/abs/2511.09216> | **partially runnable** | the published protein FK arm runs ProteinMPNN then **PyRosetta pack+relax** then scores interface ΔG per guidance step. No PyRosetta here, so substitute FASPR + our own H-bond/clash terms, and say that the substitution weakens the comparison. |

### Ranked summary

1. **B4-1 ProteinMPNN redesign** (plain first, AA-bias second) — minutes, no
   lock, already half-implemented, and the most likely to Pareto-dominate arm
   B3. Note the Goverde caveat: the *bias* sub-arm may be weak; the *plain
   redesign* sub-arm is the real competitor.
2. **B4-5 closed-form projection on the decoded predicted clean structure** —
   ~75 min/arm, no decoder gradients, and the published claim is that it
   dominates potential-based steering on both validity and cost. **Run this
   before spending compute on B3.**
3. **B4-3 FK/SMC steering on the identical objective** — 3–4 h/arm, implementable
   in the existing hook; the only baseline that isolates what the *gradient*
   buys. Without it arm B3 has no claim at all.
4. **B4-2 compute-matched best-of-N** — 2.5–6 h/arm, needs a verifier decision;
   the baseline a reviewer demands, and the one the theory says should win.
5. **B4-4 Temporal Score Rescaling** (plus the free t ∈ [0.65, 0.80] windowed-noise
   variant) — makes "tuned noise" an honest baseline.
6. **B4-6 Particle Guidance** — cheap, latent-only, and the fair comparator for
   a mode-coverage claim.
7. Everything in B4-7 — cite, do not run.

---

## 4. Metrics the literature will expect, that we do not currently have

Flagged for the coordinator, not acted on (PROTOCOL §5 forbids me re-inventing
metrics):

- **A distributional coverage metric.** SHAPES uses Fréchet Protein Distance on
  structure embeddings (<https://doi.org/10.1101/2025.01.09.632260>, Cell
  Systems); Protein FID (<https://arxiv.org/abs/2505.08041>) is the other
  option. Our diversity metrics are all local (χ1 entropy, rotamer TVD). A
  reviewer asking "did you improve coverage or just one marginal?" has no
  answer in the current metric set.
- **Genie's F1** = harmonic mean of designability and diversity
  (<https://proceedings.mlr.press/v202/lin23a/lin23a.pdf>) is the established
  single-number summary of the trade-off our success criterion is about.
- Both require embeddings we do not have installed, so neither is free. I am
  not proposing we add them; I am recording that their absence is a known
  reviewer objection.

**Metric-integrity warning, and it touches our reference numbers.** A 2026
paper withheld its diversity and novelty figures because of *"a bug recently
identified in the `alntmscore` output of FoldSeek versions prior to v10
(release 10-941cd33), which renders many previously reported TM-based metrics
incorrect"*. **Citation correction, now resolved.** I previously attributed that quote to
arXiv:2604.21809; **that ID is "Quotient-Space Diffusion Models" and the
attribution was wrong.** An arXiv full-text search for `all:alntmscore`
returns **zero hits — there is no paper to cite.** The primary source is the
Foldseek issue tracker:
**[steineggerlab/foldseek#312, "alntmscore output is wrong"](https://github.com/steineggerlab/foldseek/issues/312)**,
filed 2024-07-23, **closed 2025-01-19 with v10**, with two defects confirmed
by Steinegger in-thread: (i) **column-order corruption** — *"If you print out
`qtmscore,ttmscore,alntmscore` then the `alntmscore = ttmscore`… This is a
bug, which I will fix soon"*; and (ii) a **normalisation change in the same
fix**, from `min(backtrace.size(), min(dbLen, qLen))` to normalising by
backtrace size, **so alntmscore values changed across the v9/v10 boundary even
for correctly-ordered runs.** Issue #416 (alntmscore > 1, including 1.002 for
self-alignment) is a *separate and still-open* problem filed after v10.

**A third fact from that tracker is directly relevant to our diversity term:**
issue #147 notes that because alntmscore normalises by alignment length it
*"could be > 0.5 for very short fragments, e.g. just a single helix"* — which
dovetails exactly with the SHAPES single-helix attack on cluster-count
diversity (below). The corroborating
fact that *is* solid: La-Proteina's Appendix J.1 is titled "Novelty Results
with Newer Foldseek Version", so its authors hit this. **Any TM-based
diversity or novelty number we quote from a pre-v10 paper is suspect**, and if
we compute one ourselves we must record the Foldseek version.

---

## 5. Sources

Primary, read directly (abstract page or body as noted):

- He et al., *Manifold Preserving Guided Diffusion*, ICLR 2024 — <https://arxiv.org/abs/2311.16424> (body read via <https://ar5iv.labs.arxiv.org/html/2311.16424>; Alg. 2 confirmed)
- Watson et al., RFdiffusion, Nature 2023 — <https://www.nature.com/articles/s41586-023-06415-8>; potentials documentation <https://github.com/RosettaCommons/RFdiffusion> (README read)
- Geffner et al. / NVIDIA-Mila, *La-Proteina*, ICLR 2026 — <https://arxiv.org/abs/2507.09466>; code <https://github.com/NVIDIA-Digital-Bio/la-proteina> (vendored copy read)
- *Scaling Atomistic Protein Binder Design with Generative Pretraining and Test-Time Compute* (Proteina-Complexa), ICLR 2026 — <https://arxiv.org/abs/2603.27950>, <https://research.nvidia.com/labs/genair/proteina-complexa/> (body read via <https://arxiv.org/html/2603.27950v1>, first ~100k chars; the OpenReview PDF is behind a browser check and the arXiv PDF exceeds the fetch limit)
- Li, Han, Cossio, Wu, *Robust Inference-Time Steering of Protein Diffusion Models via Embedding Optimization*, Feb 2026 — <https://arxiv.org/abs/2602.05285> (body read)
- Maddipatla et al., *Inference-time optimization for experiment-grounded protein ensemble generation*, ICML 2026 — <https://arxiv.org/abs/2602.24007>, <https://icml.cc/virtual/2026/poster/62022>
- Wang et al., *OC-Flow*, ICLR 2025 — <https://arxiv.org/abs/2410.18070>
- *MLIPDiff* — <https://arxiv.org/abs/2610.33315>
- *ConfDiff: Protein Conformation Generation via Force-Guided SE(3) Diffusion Models* — <https://arxiv.org/abs/2403.14088>
- Singhal et al., *A General Framework for Inference-time Scaling and Steering of Diffusion Models* (FK steering), ICML 2025 — <https://arxiv.org/abs/2501.06848>, <https://proceedings.mlr.press/v267/singhal25b.html>
- Hartman, Wallin, Malmström, Olsson, *Controllable protein design with particle-based Feynman-Kac steering* — <https://arxiv.org/abs/2511.09216>
- Uehara et al., *Reward-Guided Iterative Refinement in Diffusion Models at Test-Time* — <https://arxiv.org/abs/2502.14944> (protein section read)
- Villegas-Morcillo, Weber, Reinders, NeurIPS 2023 MLSB — <https://doi.org/10.1101/2023.11.22.568230> (PDF read)
- Ma et al., *Scaling Inference Time Compute for Diffusion Models*, CVPR 2025 — <https://arxiv.org/abs/2501.09732>, <https://openaccess.thecvf.com/content/CVPR2025/html/Ma_Scaling_Inference_Time_Compute_for_Diffusion_Models_CVPR_2025_paper.html>
- Stecklov et al., *Inference-Time Compute Scaling for Flow Matching* — <https://arxiv.org/abs/2510.17786> (§5.2 and App. B.3 read)
- *Temporal Score Rescaling for Temperature Sampling in Diffusion and Flow Models* — <https://arxiv.org/abs/2510.01184>
- *SPID: Distilled Protein Backbone Generation* — <https://arxiv.org/abs/2510.03095>
- Lu, Liu, Chen, Kim, Huang, *SHAPES* — <https://doi.org/10.1101/2025.01.09.632260>, <https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11761634/>
- Smith et al., *Calibrating Generative Models to Distributional Constraints* — <https://arxiv.org/abs/2510.10020>, code <https://github.com/smithhenryd/cgm>
- Dandapanthula & Boffi, *Are we really tilting? The mechanics of reward guidance in flow and diffusion models* — <https://arxiv.org/abs/2606.02884>
- Chen et al., *Physically Valid Biomolecular Interaction Modeling with Gauss-Seidel Projection* — <https://arxiv.org/abs/2510.08946>
- Lin & Alquraishi, *Genie*, ICML 2023 — <https://proceedings.mlr.press/v202/lin23a/lin23a.pdf>
- Stark et al., *ProtComposer: Compositional Protein Structure Generation with 3D Ellipsoids*, ICLR 2025 (oral) — <https://arxiv.org/abs/2503.05025>
- *Protein FID* — <https://arxiv.org/abs/2505.08041>
- Vangaru & Bhattacharya, *To pack or not to pack: revisiting protein side-chain packing in the post-AlphaFold era* — <https://doi.org/10.1101/2025.02.22.639681>, <https://github.com/Bhattacharya-Lab/PackBench>
- FlowPacker, *Bioinformatics* 2025 — <https://academic.oup.com/bioinformatics/article/41/3/btaf010>
- DiffPack, NeurIPS 2023 — <https://arxiv.org/abs/2306.01794>
- Dauparas et al., ProteinMPNN, *Science* 2022 — <https://www.science.org/doi/10.1126/science.add2187>
- Goverde et al., soluble membrane-protein analogues, *Nature* 2024 — <https://www.nature.com/articles/s41586-024-07601-y>
- de novo SARS-CoV-2 binders, surface hydrophobicity as a limited design resource — <https://pmc.ncbi.nlm.nih.gov/articles/PMC13753715/>
- Amalga — <https://doi.org/10.1101/2023.11.07.565939>
- Lu et al., *All-Atom Protein Generation with Latent Diffusion* (PLAID) — <https://doi.org/10.1101/2024.12.02.626353>, <https://github.com/amyxlu/plaid>
- NOS, *Protein Design with Guided Discrete Diffusion*, NeurIPS 2023 — <https://arxiv.org/abs/2305.20009>
- RosettaSearch, ICML 2026 — <https://arxiv.org/abs/2604.17175>
- ProteoCraft — <https://arxiv.org/abs/2611.03963>
- TTS-Design, IJCAI 2026 — <https://www.ijcai.org/proceedings/2026/0616.pdf>

Protein-specific guidance, latent-decoder and surface/patch literature added
after a second, adversarial sweep (bodies read where quoted):

- Si et al., *GOLD: Geometric Optimized Latent Diffusion for Structure-Aware RNA Inverse Folding*, NeurIPS 2026 Spotlight — <https://arxiv.org/abs/2610.22992>, <https://github.com/darkflash03/GOLD>
- *ProtScape* — <https://arxiv.org/abs/2410.20317> (App. B.1.2)
- Yim et al., *Hierarchical protein backbone generation with latent and structure diffusion*, ICLR 2025 GEM workshop — <https://arxiv.org/abs/2504.09374> (Eq. 5)
- Li & Kortemme, *ProteinZen*, MLSB @ NeurIPS 2024 (§2.4 passthrough losses; §3 clash-loss-on-decoder-outputs remark)
- Winkler, Leaver-Fay, Kleinhenz, Kessel, *Diffeomorphic Optimization* — <https://arxiv.org/abs/2607.00947>
- Qurat-ul-ain, Teh, Deane, Cagiada, *Inference-Time Projection for Physically Valid Biomolecular Diffusion Models* — <https://arxiv.org/abs/2610.07037>
- Cai et al., *AtomSteer* — <https://arxiv.org/abs/2610.38517>
- Leaver-Fay, Didi, … Kuhlman, Baker, DiMaio, *tmol* — <https://arxiv.org/abs/2611.21857>
- Lai et al., *Improving protein-ligand complex generation with force field guidance*, *J. Cheminformatics* 18(1), 2026 — <https://doi.org/10.1186/s13321-026-01198-2>, code `MolecularAI/TorchMMFF94`
- Berlaga, Jones, Ferguson, *FlowBack-Adjoint* — <https://arxiv.org/abs/2508.03619> (inference-time hand-coded LJ + harmonic terms with CHARMM27 parameters)
- *DiffPIE* — <https://doi.org/10.1101/2025.04.27.650875>
- Ingraham et al., *Chroma*, *Nature* 623:1070–1078 (2023) — <https://doi.org/10.1038/s41586-023-06728-8>; its `Conditioner` API backpropagates the total energy to obtain forces, i.e. arbitrary differentiable energy conditioners at inference
- Watson et al., *RFdiffusion*, *Nature* 620:1089–1100 (2023) — <https://doi.org/10.1038/s41586-023-06415-8> (potentials verified from `rfdiffusion/potentials/potentials.py`, `potentials/manager.py`, `inference/utils.py`)
- *RFdiffusion3* — <https://doi.org/10.1101/2025.09.18.676967> (atom-wise RASA conditioning + CFG)
- Lisanza, Gershon, … Baker, *ProteinGenerator*, *Nat. Biotechnol.* 2024 — <https://doi.org/10.1038/s41587-024-02395-w>
- Reidenbach, Cao, Zhang, Didi, Geffner, … Kreis, *Consistent Synthetic Sequences Unlock Structural Diversity in Fully Atomistic De Novo Protein Design* — <https://arxiv.org/abs/2512.01976>
- Geffner et al., *Proteina*, ICLR 2025 oral — <https://arxiv.org/abs/2503.00710>
- Prihoda et al., *Ovo, an open-source ecosystem for de novo protein design*, *Commun. Biol.* 9:1336 (2026) — <https://doi.org/10.1038/s42003-026-10497-1>; open full text at <https://europepmc.org/articles/PMC13658209> (PMID 42321544), which is what I read
- Cheng, Guan, Ren, Gong, Liu, Chen, Liu & Xiao, *A-CODE: Fully Atomic Protein Co-Design with Unified Multimodal Diffusion* — <https://arxiv.org/abs/2605.03360> (bias claim in §4.1 after Fig. 3; loss weighting in §3.2.1 and App. B.2)
- La-Proteina, Appendix J.1–J.4, §3.4 and Table 1 — <https://arxiv.org/html/2507.09466v2>; the η / `sc_scale_noise` identity verified against `vendor/la-proteina/proteinfoundation/flow_matching/rdn_flow_matcher.py:370`
- Stam & Wood, *DE-STRESS*, *PEDS* 2021 — <https://doi.org/10.1093/protein/gzab029>
- Jacak, Leaver-Fay & Kuhlman, *Proteins* 80 (2012) — <https://doi.org/10.1002/prot.23241>
- van Gils et al., *MolPatch / LHP*, *Bioinformatics Advances* 2:vbac002 (2022) — <https://doi.org/10.1093/bioadv/vbac002>
- Hoerschinger, Waibl et al., *PEP-Patch*, *JCIM* 63:6964–6971 (2023) — <https://doi.org/10.1021/acs.jcim.3c01490>
- Lijnzaad, Berendsen & Argos, *Proteins* 25:389–397 and 26:192–203 (1996)
- Ertelt et al., *HyperMPNN* — <https://doi.org/10.1101/2024.11.26.625397>
- Goverde et al., *Nature* 630 (2024), SolubleMPNN — <https://doi.org/10.1038/s41586-024-07601-y>
- Jackson, Ollikainen, Covert, Kortemme & Wilke, *PeerJ* 1:e211 (2013)
- Huang, Boyken & Baker, *Nature* 537:320–327 (2016) — <https://doi.org/10.1038/nature19946>
- Corso, Xu, de Bortoli, Barzilay & Jaakkola, *Particle Guidance*, ICLR 2024 — <https://arxiv.org/abs/2310.13102>
- Barnett et al., *Benchmarking Generative AI Protein Models*, *Genomics Proteomics Bioinformatics* 24(2):qzag014 (2026) — <https://doi.org/10.1093/gpbjnl/qzag014>
- Lu & Huang, *The physical foundation beneath protein generative modeling* — <https://arxiv.org/abs/2609.04465> (a reviewer could cite this as "the idea is articulated here")

**Now read in full, and no longer flagged** (see §1): *A-CODE*
(<https://arxiv.org/abs/2605.03360>, §4.1 after Fig. 3); *La-Proteina*
Appendix J, §3.4 and Table 1 (<https://arxiv.org/html/2507.09466v2>);
*Reidenbach et al.* (<https://arxiv.org/html/2512.01976v1>, both halves);
*Ovo* (Europe PMC `PMC13658209`, full text).

Still flagged as **unverified or to re-check before citing**: *GPCRLMD*
(<https://arxiv.org/abs/2602.03902>); *MODS*
(<https://arxiv.org/abs/2610.28943>); *MoMST* (ICML 2026, PMLR v306
`yang26du`); and Lu & Huang's review (<https://arxiv.org/abs/2609.04465>, PDF
extraction failed).

**Two citation errors found and corrected, both mine:** arXiv:2604.21809 is
**"Quotient-Space Diffusion Models", not a Foldseek bug report** — the
`alntmscore` quote must not be attributed to it (see §4). And there is **no
biomolecular paper called "EnergyDiff"** — if that name is in our notes it is
wrong.

Generic training-free-guidance literature (the cluster that settles the
verdict; arXiv pages and, where quoted, the body or appendix):

- Bansal et al., *Universal Guidance for Diffusion Models*, CVPR-W 2023 — <https://arxiv.org/abs/2302.07121> (§4.1 quoted)
- Yu et al., *FreeDoM*, ICCV 2023 — <https://arxiv.org/abs/2303.09833> (§4.3 / Fig. 19 quoted) · <https://openaccess.thecvf.com/content/ICCV2023/html/Yu_FreeDoM_Training-Free_Energy-Guided_Conditional_Diffusion_Model_ICCV_2023_paper.html>
- Rout et al., *PSLD: Solving Linear Inverse Problems Provably via Posterior Sampling with Latent Diffusion*, NeurIPS 2023 — <https://arxiv.org/abs/2307.00619>
- Song et al., *ReSample* (and "Latent-DPS" as its stated baseline), ICLR 2024 — <https://arxiv.org/abs/2307.08123>
- Ye et al., *TFG: Unified Training-Free Guidance for Diffusion Models*, NeurIPS 2024 — <https://arxiv.org/abs/2409.15761>
- Ben-Hamu et al., *D-Flow*, ICML 2024 — <https://arxiv.org/abs/2402.14017>
- Chung et al., *Diffusion Posterior Sampling*, ICLR 2023 — <https://arxiv.org/abs/2209.14687>
- Song et al., *Loss-Guided Diffusion* (LGD), ICML 2023 — <https://proceedings.mlr.press/v202/song23k.html>
- Song, Vahdat, Mardani, Kautz, *ΠGDM*, ICLR 2023 — <https://iclr.cc/virtual/2023/poster/11030>
- Ho et al., *Video Diffusion Models* (reconstruction guidance, Eq. 8), NeurIPS 2022 — <https://arxiv.org/abs/2204.03458>
- Lu et al., *Contrastive Energy Prediction* (CEP), ICML 2023 — <https://arxiv.org/abs/2304.12824>
- Li, Uehara et al., *SVDD*, NeurIPS 2025 — <https://arxiv.org/abs/2408.08252>
- Pan et al., *Symplectic Adjoint Guidance* — <https://arxiv.org/abs/2312.12030>
- Feng et al., *On the Guidance of Flow Matching*, ICML 2025 — <https://arxiv.org/abs/2502.02150>
- *Coupled Guidance for Flow Matching* — <https://arxiv.org/abs/2610.40109>
- Pokle et al., *Training-free linear image inverses via flows* — <https://arxiv.org/abs/2310.04432>
- *Not All Prediction Targets Keep Training-Free Diffusion Guidance on the Manifold* — <https://arxiv.org/abs/2607.00647> (App. F quoted)
- *Linear Probes Can Guide* — <https://arxiv.org/abs/2611.33037> (related work quoted)
- Wu, Trippe, Naesseth, Blei, Cunningham, *Twisted Diffusion Sampler*, NeurIPS 2023 — <https://arxiv.org/abs/2306.17775>
- Dhariwal & Nichol, classifier guidance, NeurIPS 2021 — <https://arxiv.org/abs/2105.05233>
- Ho & Salimans, classifier-free guidance — <https://arxiv.org/abs/2207.12598>
- Zhao et al., *EGSDE*, NeurIPS 2022 — <https://arxiv.org/abs/2207.06635>

Checked and **does not exist**: there is no paper titled "Gradient Guidance for
Flow Matching"; the nearest real work is Feng et al. above. Noted so nobody
cites a title from memory.
