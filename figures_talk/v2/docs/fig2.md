# fig2 — "What is a rotamer?"

Script: `figs2/fig2_what_is_a_rotamer.py`
Outputs: `figures_talk/v2/fig2_what_is_a_rotamer.{png,pdf,json}`

## Classification: MEASURED / derived, not schematic

The three panels are built from a real residue in an experimental structure.
Nothing on the figure is idealised except the three target values of chi1
themselves. The figure carries the gray caps mark `MEASURED GEOMETRY` (not
`SCHEMATIC`) and sits on plain white, per the brief's schematic-vs-measured
rule. Option (a) of the spec, not option (b).

## Source files and data origin

- `data/crystal/10EI.pdb` — an **experimental crystal structure**, not AFDB,
  not generated, not refolded. (`data/crystal/` holds 270 deposited PDB
  entries; `data/structures/` by contrast holds 4217 AlphaFold DB models. The
  spec suggested `data/structures/*.pdb`; a deposited crystal residue is a
  strictly stronger source for "a real residue", so that is what is used. The
  figure says so.)
- Geometry helpers: `laprot.features.dihedral`, `laprot.features.load_atom37`,
  `laprot.constants.ATOM37_INDEX`. Side-chain connectivity follows the
  `SC_BONDS` convention of `figs/fig3_molecular.py`.
- No model, no checkpoint, no sampling is involved.

## Experimental unit and sample size

One residue. n = 1 by design: this is an explanatory figure of a definition,
not an estimate of anything. No statistics are computed and none are quoted.

## Selection rule (fixed before rendering, no picture was inspected first)

The amino-acid type **LEU** was fixed in advance (the spec offered LEU / MET /
LYS; LEU is compact, has two visually distinct distal carbons and only two chi
angles). The instance is then the **first LEU with all of N, CA, C, O, CB, CG,
CD1, CD2 present**, scanning `data/crystal/*.pdb` in sorted filename order and
residues in sequence order. That is **LEU 32 of 10EI**, deposited
chi1 = -66.3 deg. Leucine bond lengths and bond angles are essentially
invariant across instances, so the drawing does not depend on which leucine is
picked; only the retained chi2 does.

## How the three states are built

1. Keep every measured bond length and bond angle of LEU 32, and keep its
   measured chi2.
2. Rotate **only** the atoms distal to CB (CG, CD1, CD2) rigidly about the
   CA->CB axis by the angle needed to drive
   chi1 = dihedral(N, CA, CB, CG) to exactly -60 deg (`m`), 180 deg (`t`) and
   +60 deg (`p`). Rodrigues rotation; the sign convention is verified
   numerically and the achieved chi1 is asserted to within 1e-6 deg.
3. N, CA, C, O and CB are therefore bit-identical across the three panels.

All three panels use one common frame (origin at CA, +x along CA->CB) and one
identical camera and cube, so the panels are directly comparable.

## Metrics on the figure

- "Cdelta2 has moved X Å" — Euclidean distance of CD2 between that panel's
  coordinates and the `m` panel's coordinates. Measured off the plotted
  coordinates: **4.34 Å** for both `t` and `p`.
- "backbone has moved 0.00 Å" — max displacement over N, CA, C, O. Exactly
  0 by construction; the quoted max over backbone **and** CB is 0.00 Å.
- CD1 (the other distal carbon) moves 2.17 Å and CG moves 2.39 Å; both are in
  the sidecar JSON.

Note the symmetry: -60, 180 and +60 are mutually 120 deg apart on the ring, so
every pairwise displacement between states is the same number. This is stated
on the figure so nobody reads the equal values as a bug.

## Controls

None applicable. The backbone acts as its own internal control: it is the same
array of numbers in all three panels, and its displacement is printed.

## Statistical method

None. No inference is performed.

## One-sentence takeaway

A rotamer is one dihedral angle: the identity and the backbone are fixed and
only the rotation about CA–CB changes, yet the far end of the side chain moves
over 4 Å.

## Limitations a reviewer could raise

- **n = 1.** It is an illustration of a definition, not evidence. It says
  nothing about how often each state occurs, or about their relative energies.
- **The three states are imposed, not observed.** The deposited residue is at
  chi1 = -66.3 deg (an `m` rotamer); `t` and `p` here are constructed by
  rotation, not taken from three different crystals. A viewer must not read
  the `t` and `p` panels as observed conformations of this residue.
- **Rigid rotation ignores sterics.** Real `t`/`p` leucines relax slightly and
  the surrounding atoms are not drawn, so nothing here says the constructed
  states are clash-free in 10EI. No clash claim is made on the figure.
- **chi2 is held at the crystal value**, so the two methyls' exact placement
  is specific to this residue.
- LEU has two chi angles; residues with longer side chains have more, and the
  "one knob" framing is a simplification for the talk.
