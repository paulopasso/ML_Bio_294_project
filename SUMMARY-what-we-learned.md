# What we did, and what to remember

*Scope: every experiment on the five branches of my own work — `latent-knob`,
`main`, and the three `research/*` branches (334 commits). It deliberately
excludes the separate T8–T13 "latentrot" work (shadow / budget / law / payload
/ symmetry), which is a collaborator's and sits on its own branch.*

## The question

La-Proteina builds protein structures by generating a backbone plus a short
numeric code per amino acid, and then expanding that code back into all the
remaining atoms. Two things interested us. First, **what is in that code and
how is it arranged** — can we read it, and can we steer it? Second, the
model's structures put greasy, water-avoiding amino acids on the protein's wet
outer surface, where real proteins rarely put them: **can we fix that, and
where is the fault?**

---

## What worked

**1. We found out why the code is hard to read, and the explanation was
load-bearing.** The code does not describe a side chain in its own local
reference frame; it describes it relative to the whole protein's orientation in
space. Rotate the protein and re-encode it and the code moves by 86% of its own
size (against 139% for genuinely scrambling it, so this is a large shift, not
erasure). This is not a bug to be trained away — the model was already trained
with random rotations — it is the cost of reusing a deliberately
orientation-sensitive network as a *code*, where you want the opposite. We
traced it to two specific inputs that feed raw coordinates in.

**2. That explanation immediately bought a working steering method.** Correct
for the orientation first and the code becomes readable by a straight line, and
a side chain's rotational state can then be *set* by editing its code: **92.7%
success on held-out proteins against 7.7% for a random edit of the same size**,
keeping the amino acid identity 96.5% of the time. The identical arithmetic
without the orientation correction is a dead null result (16.7% against a 9.4%
baseline). Knowing the mechanism is what made the method work — that is the
cleanest success in the project.

**3. The chemistry problem is real, and physically free to fix.** Keeping the
sequence fixed and every backbone atom frozen, and only choosing better
orientations for the side chains already present, we reached the natural level
of surface chemistry (0.691 against nature's 0.649). That is **three times**
what code-nudging achieved (+0.195 vs +0.062), at no structural cost: no new
atomic collisions, slightly *better* hydrogen bonding, backbone untouched,
7 of 8 proteins improved. And the model's compressor is not the bottleneck —
about 80% of the gain survives a round trip through it, and real crystal
structures pass through with side chains moving only 0.27 Å. **The model can
represent good chemistry; it just doesn't produce it.**

**4. One unpublished setting moves the chemistry all the way to natural.**
Raising the model's latent-noise dial (a parameter the published work never
varies) from 0.1 to 1.0 takes surface chemistry from clearly below
length-matched natural proteins to **statistically indistinguishable from
them**, using the model's own sequence and no redesign. Positive in 9 of 9
seeds, and it survives every level of conditioning we could impose, including
matching the arms on fold quality. Four independently-defined measurements
agree on the ranking. **The price is steep and certain: 39 points of usable
yield** (92% → 53%, lower in all 10 seeds). It is a quality–diversity trade-off
made explicit, not a free improvement.

**5. A textbook numerical fix worked exactly where theory said it would.** The
best existing steering operator turned out to be the cheap-and-robust choice
from 20-year-old robotics inverse-kinematics work, and its advantage was not
geometry but **numerical conditioning** — proved causally by intervening on the
conditioning directly (72.5% of the advantage removed). The principled remedy
from that literature, damped least squares, then beat our best arm on *both*
axes at once: success 0.482 vs 0.441 **and** better identity preservation.

**6. Controls repeatedly caught things we would otherwise have published.** In
nearly every round a preregistered control turned a positive result negative.
That habit is the most valuable thing this work established.

---

## What didn't work — one line each

- **Steering the model's internal codes to fix chemistry**, in every form. A
  structural safety constraint on the steering direction: **exactly zero**
  benefit. Better numerical conditioning: zero. Both plateau at a quarter of
  what simply re-orienting side chains achieves.
- **The latent-noise dial on a real design task.** The clearest negative in the
  project, and it was preregistered. On all-atom motif scaffolding, raising the
  dial *lowered* success from 21.7% to 8.3% (on the one task that works at all,
  60% → 20%), with confidence dropping on all three tasks. Explicit conditioning
  already solves the placement problem; extra randomness only costs. **The
  chemistry win does not transfer.**
- **Exploiting the code's geometry to speed up generation.** Abandoned on its
  own premise: the "quiet" code directions turn out to carry amino acid
  identity, and the saving would have been zero anyway.
- **Using round-trip inconsistency to detect and repair defects.** No structural
  gain at any step size, and the wrong sign.
- **The whole fibre-bundle framing** we spent a round on. The geometry is flat
  and trivial — one of the planned experiments is false by algebra, so we did
  not run it — and every real effect reduced to ordinary linear algebra.
- **Transferring the numerical fix to design.** It produced *no physical change
  at all*, because the operator design actually uses is 40× worse-conditioned
  than the one it was tuned on. Worth stating because it looked like a win: at
  matched budget it "preserved 30 points more hydrogen bonding" — entirely
  because it was doing nothing.
- **The follow-up dependency hypothesis** — that the model fails to capture how
  neighbouring side chains coordinate, recoverable cheaply. Could not be
  established; the cheapest fix moved the key error from 0.1395 to 0.1392.
- **Ordinary repacking as a general repair.** It fixes the collision subset,
  leaves every distributional defect untouched, and actively destroys hydrogen
  bonds and salt bridges — which corrected a recommendation we ourselves had
  made from collision metrics alone.

---

## The thing most worth remembering

**A large share of our "findings" were measurement errors, and most of those
were ours.** Not one or two — a running theme:

- a 31% hydrogen-bond collapse was a bad ruler: it counted any two polar atoms
  sitting near each other with no check that they pointed at each other, and
  was blind to the backbone entirely. Rebuilt properly and validated on 30
  crystals first, the real loss is **4.7%**, with the backbone scaffold
  **completely untouched**;
- a headline "the model drops rare configurations in proportion to how rare they
  are" (correlation +0.82) was **induced by its own definition** — a null model
  with no rarity dependence at all produces +0.90;
- a headline chemistry advantage was **alanine padding**: alanine inflates a
  residue count while contributing almost no surface area, and the advantage
  reversed under a stricter definition;
- a claimed mismatch in the model's internal codes came from comparing against
  the wrong quantity (the model trains on noisy samples; we compared clean
  averages), and its replacement explanation depended on **which saved file we
  loaded**;
- our own first hydrogen-bond definition failed its own validation and was
  replaced, not patched;
- an early run of the successful side-chain experiment only checked every fourth
  residue for collisions, the search found the gap and exploited it, and our
  analysis script printed "SUPPORTED";
- a units bug collapsed every backbone tenfold and we were one step from
  reporting a false falsification; that check is now a hard guard;
- several of the project's own quality metrics **fail outright**: a randomly
  permuted sequence scores better than real crystal structures on two of them,
  and the diversity clause the scientific claim rested on rejects nothing it was
  designed to catch.

### Four rules that came out of it

1. **Validate a measurement on real data before letting it carry a conclusion.**
   Most of our wrong turns were a metric we trusted too early.
2. **Never score a method against a reference derived from the same data.** We
   scored model output against reconstructions of the very structures used as the
   yardstick; the errors cancelled and manufactured a large fake advantage. The
   giveaway — a score better than theoretically possible — was visible in our own
   output before we noticed it.
3. **Check what a saved file or a pretrained model actually contains.** Two
   separate conclusions died on this in one sitting.
4. **A gain in the model's internals is not evidence about the proteins.** Twice
   a clean, causally-explained internal improvement produced exactly nothing
   downstream. An arm that changes nothing will beat every "damage" metric you
   own.

---

## Experiment ledger

| round | experiment | verdict |
|---|---|---|
| Part A | What the code contains; orientation entanglement | **Worked** — mechanism found, explains the rest |
| Part A | Cost of the entanglement at the output | Zero: identity and geometry unaffected |
| Part A | Orientation correction → code becomes linearly readable | **Worked** |
| Part B | Setting a side chain's rotation by editing its code | **Worked** — 92.7% held-out vs 7.7% random |
| Part B | Same edit without orientation correction | Dead null (as predicted) |
| Probe | Does the generator pay for the entanglement? | Measured; no claim made |
| Quality | Code geometry to speed up generation | Abandoned on premise |
| Quality | Round-trip inconsistency as defect repair | Abandoned — no gain, wrong sign |
| Audit | 90 crystals / 90 predicted / 80 generated / repacked | Dominant defect is **distributional**, not coordination |
| Audit | Repacking as a general repair | Fails; destroys hydrogen bonds |
| Audit | Rare-tail suppression graded by training frequency | **Retracted** — induced by construction |
| Coord. | Side-chain coordination statistic | Real deficit (50% of natural), estimator validated |
| Knob | Latent noise 0.1 → 1.0 on surface chemistry | **Worked** — indistinguishable from natural, 9/9 seeds |
| Knob | Cost in usable yield | −39 points, certain |
| Knob | Do the chemistry gains survive folding? | Exonerated — the problem is yield, not fidelity |
| Knob | Sequence redesign on top of the knob | **Sub-additive** — removes more than it adds |
| Knob | The combination's headline advantage | **Retracted** — alanine padding |
| Knob | Dissecting the usability criterion (40 adversaries) | Folding gate does the work; diversity clause does nothing |
| Motif | Latent noise on all-atom motif scaffolding | **Failed, preregistered** — 21.7% → 8.3% |
| Bundle | Is the latent geometry a fibre bundle? | **No** — flat, trivial; one experiment false by algebra |
| Bundle | Why one steering operator beats the other | **Conditioning**, proved causally (72.5%) |
| Bundle | Damped least squares in latent space | **Worked** — better on both axes, confirmed wide |
| Bundle | Same fix in the design pipeline | **Zero physical change**; mechanism explained |
| Chem. | Is the chemistry physically achievable? | **Yes** — +0.195, 3× the latent route, free |
| Chem. | Does the compressor preserve it? | **Yes** — ~80% retained |
| Chem. | Does the generator sample it? | **No** — that is where the fault is |
| Chem. | Rebuilding the hydrogen-bond measurement | **Worked** — 31% → 4.7% |
| Chem. | Constrained-gradient steering | **Exactly zero** benefit |
| Chem. | Are the two chemistry metrics consistent? | **No** — they rank methods oppositely |
| Dep. | Is a joint-dependency failure separable from the known marginal one? | **Not demonstrated** — statistic fatally confounded |
| Dep. | Is there cross-residue structure in the code to restore? | **No** — nothing for the proposed fix to recover |
| Dep. | Context-conditioned correction | Fails against both its own controls |

---

## Where this leaves the project

Three results are worth defending. **The mechanism and the steering method that
follows from it** — orientation entanglement explains why naive edits fail, and
correcting for it sets a side chain's rotation 92.7% of the time. **Good surface
chemistry is free for a protein that already exists** — reachable by
re-orienting side chains, with no change to sequence or backbone and no loss of
structural quality. **The latent-noise dial buys natural-like chemistry for 39
points of yield** — a real, quantified trade-off, with the honest finding that it
does not help on a motif task.

Steering the model's internals to fix chemistry is the weakest available lever
and we should not build another one. If the goal is better chemistry from the
generator itself, the evidence points at **how it samples**, not at how it
represents or how we steer — and we have not yet measured that in a way that
survives its own controls.

Caveats worth carrying: the chemistry work rests on **eight proteins** and the
motif result on **three tasks**; several rounds rest on 6–14 independent samples,
which is the binding limit on every interval quoted; nothing was experimentally
validated; and no claim here says any of these proteins would fold or function
better.
