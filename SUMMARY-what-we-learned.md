# What we did, and what to remember

## The question

La-Proteina generates protein structures. We wanted to steer its chemistry —
specifically, to stop greasy, water-avoiding amino acids from sitting on the
protein's wet outer surface, where real proteins rarely put them. Earlier work
had nudged the model's internal codes toward that goal and got a small
improvement that came with apparent structural damage. We set out to find why,
and whether a better nudge existed.

## What worked

**The chemistry is genuinely achievable, and cheaply.** Keeping the sequence
fixed and every backbone atom frozen, and only choosing better orientations for
the existing side chains, we reached the natural level of surface chemistry
(0.691 against nature's 0.649). That is **three times** the improvement the
earlier code-nudging approach achieved (+0.195 vs +0.062) — and it came with no
structural cost at all: no new atomic collisions, slightly *better* hydrogen
bonding, backbone untouched. Seven of eight proteins improved.

**The model's compressor is not the problem.** We pushed the improved
structures through the model's own encode/decode step and about 80% of the gain
survived. Real crystal structures pass through it with side chains moving only
0.27 Å. So the model *can* represent good chemistry — it just doesn't produce
it.

**Checking the ruler before trusting it.** The project's headline claim was
that steering destroyed 31% of the protein's hydrogen bonds. We rebuilt the
hydrogen-bond measurement properly — requiring correct geometry, not just
atoms being near each other — and validated it on 30 real crystal structures
before using it. The real loss is **4.7%**, and the backbone scaffold that
holds the fold together was **completely untouched**. The old number counted
any two polar atoms sitting close, with no check on whether they were actually
pointed at each other, and it was structurally blind to the backbone entirely.

**Controls repeatedly caught things we would otherwise have published.** In
nearly every round, a preregistered control turned a positive result negative.
That is the single most valuable habit this work established.

## What didn't work

- **Steering the model's internal codes**, in every form we tried. Adding a
  structural safety constraint to the steering direction gave **exactly zero**
  benefit. Fixing the numerical conditioning gave zero. The approach reaches
  about a quarter of what simply re-orienting side chains achieves.
- **The follow-up hypothesis** — that the model fails to capture how
  neighbouring side chains coordinate with each other, and that this could be
  restored cheaply. We could not establish it, and the cheapest fix we built
  changed nothing (a key error measure moved from 0.1395 to 0.1392).

## The thing most worth remembering

**Most of our "findings" were measurement errors, including several of our
own.** Across the work:

- the 31% hydrogen-bond collapse was a bad ruler;
- a claimed mismatch in the model's internal codes came from comparing against
  the wrong quantity — the model was trained on noisy samples, we compared
  against clean averages;
- a replacement explanation for the same thing turned out to depend on which
  saved file we loaded, and vanished on the correctly-formatted one;
- our own first attempt at a hydrogen-bond definition failed its own validation
  test and had to be replaced;
- an early run of the successful side-chain experiment was invalid because our
  collision penalty only checked every fourth residue, so the search found the
  gap and exploited it — and our analysis script printed "SUPPORTED".

Three practical rules came out of this:

1. **Validate a measurement on real data before letting it carry a
   conclusion.** Most of our wrong turns were a metric we trusted too early.
2. **Never score a method against a reference derived from the same data.** We
   compared model output against reconstructions of the very structures used as
   the yardstick; their errors cancelled, manufacturing a large fake advantage.
   The giveaway was a score better than theoretically possible — visible in our
   own output before we noticed it.
3. **Check what a saved file or a pretrained model actually contains.** Two
   separate conclusions died on this, in one sitting.

## Where this leaves the project

The useful, defensible result is the first one: **for a protein that already
exists, good surface chemistry is free** — reachable by re-orienting side
chains, with no change to sequence or backbone and no loss of structural
quality. Steering the model's internals is the weakest of the available levers,
and we should not build another one. If the goal is better chemistry from the
generator itself, the evidence points at how it samples, not at how it
represents or how we steer it — but we have not yet measured that in a way that
survives its own controls.

One caveat worth carrying: all of this rests on **eight proteins**, nothing was
experimentally validated, and no claim here says these proteins would actually
fold or function better.
