"""T8: the shadow-atom readout.

The decoder's coordinate head emits all 37 atom37 slots from the trunk
representation, and the identity head is a separate linear map off the same
trunk (`decoder.py:164-184`). The decoded sequence therefore selects which
slots are declared to exist; it never enters the coordinates. Every slot that
does not belong to the decoded residue still receives a position, and those are
the shadow atoms.

They make a question answerable for free --- no steering, no retraining, one
decode pass. atom37 gives the gamma position of different residue types
*different slots*: CG for the thirteen types that have a carbon gamma, CG1 for
VAL and ILE, OG for SER, OG1 for THR, SG for CYS. All five are emitted from the
same latent at the same time, so they are free to disagree about what chi1 is.
If they agree, conformation is encoded type-agnostically and identity merely
picks which atoms render the same underlying geometry. If they disagree,
conformation is type-conditional and the fibered picture holds at the readout
too.

Two things this module is careful about:

* **The gate is checked, not assumed.** `gate_report` verifies in the live
  model that the coordinate head's output is masked only by the residue mask
  and that the native-type slots coming out of the unmasked path are
  bit-identical to what the ordinary decode returns. If masking happened inside
  the head the whole task would be ill-posed, and the plan says to stop rather
  than reconstruct the shadows some other way.

* **Shared slots are a limit, not a result.** Thirteen types read chi1 off the
  same CG slot, so the shadow readout cannot tell them apart and the honest
  number of independent chi1 estimates is five, not twenty. `SHADOW_CHI1_GROUPS`
  is keyed by slot for that reason, and the spread reported is the spread across
  *slots*.
"""
from __future__ import annotations

import numpy as np

from laprot.circular import circ_mean, circ_std
from laprot.constants import ATOM37_INDEX
from laprot.features import dihedral

from .constants import (SHADOW_AGREEMENT_LINE, SHADOW_CHI1_GROUPS,
                        SHADOW_CHI2_GROUPS, cb_gamma_ideal)

iN, iCA, iCB = (ATOM37_INDEX[a] for a in ("N", "CA", "CB"))


# --------------------------------------------------------------------------
# 1. the gate
# --------------------------------------------------------------------------
def gate_report(model, z, ca_nm) -> dict:
    """Verify the premise of T8 against the live model.

    Three checks, all numerical:

      `full_tensor`   the coordinate head emits [L, 37, 3] and the only mask
                      applied to it is the residue mask (so slot j of residue i
                      is a real number for every j, not a zero).
      `native_match`  the slots belonging to the decoded residue type are
                      bit-identical between the unmasked path this module uses
                      and `AutoEncoder.decode`, which masks them. Bit-identical,
                      not close: the two paths run the same forward pass, so
                      anything other than an exact match means they are not the
                      same computation.
      `identity_free` perturbing the identity head's output cannot move the
                      coordinates. Tested by decoding twice with a forced
                      sequence that differs from the decoded one and checking
                      the coordinates are unchanged to the last bit.

    Returns a dict; `passed` is the conjunction. A False `passed` means T8 must
    be redesigned, which is what the plan asks to stop and report.
    """
    out = {}
    dec = model.decode_full(z, ca_nm)
    coords = dec["coords_ang"]
    L = len(z)
    out["coord_shape"] = list(coords.shape)
    out["full_tensor"] = bool(coords.shape == (L, 37, 3)
                              and np.isfinite(coords).all())

    # every slot is populated even where the atom does not exist for that type
    absent = ~dec["atom_mask"]
    out["n_absent_slots"] = int(absent.sum())
    out["absent_slots_all_nonzero"] = bool(
        absent.sum() == 0 or (np.abs(coords[absent]).sum(-1) > 0).all())

    # the masked reference path
    ref = model.decode(z, ca_nm)
    ref_coords = ref["coords_ang"] if "coords_ang" in ref else ref["coors_nm"] * 10.0
    present = dec["atom_mask"]
    diff = np.abs(coords[present] - ref_coords[present])
    out["native_match_max_abs_diff"] = float(diff.max()) if diff.size else 0.0
    out["native_match"] = bool(diff.size and diff.max() == 0.0)

    # forcing a different sequence must not move a single coordinate
    forced = (dec["aatype"] + 1) % 20
    dec_f = model.decode_full(z, ca_nm, force_aatype=forced)
    d2 = np.abs(dec_f["coords_ang"] - coords)
    out["forced_seq_max_abs_diff"] = float(d2.max())
    out["identity_free"] = bool(d2.max() == 0.0)

    out["passed"] = bool(out["full_tensor"] and out["absent_slots_all_nonzero"]
                         and out["native_match"] and out["identity_free"])
    return out


# --------------------------------------------------------------------------
# 2. the readout
# --------------------------------------------------------------------------
def shadow_chi(coords: np.ndarray) -> dict:
    """Shadow chi1 and chi2 for every atom37 gamma/delta slot, all residues.

    coords: (L, 37, 3) UNMASKED decoder output.

    Returns `chi1[slot] -> (L,)` and `chi2[slot_pair] -> (L,)`, in degrees, with
    no pi-periodic folding applied. Folding is a per-residue-type convention
    (PHE chi2 is folded because its two branch atoms are equivalent) and the
    whole point here is to read the same slot without reference to a type, so
    folding would smuggle type information into a type-agnostic measurement.
    T12 handles degeneracy separately and explicitly.
    """
    coords = np.asarray(coords, dtype=float)
    N, CA, CB = coords[:, iN], coords[:, iCA], coords[:, iCB]

    chi1 = {}
    for slot in SHADOW_CHI1_GROUPS:
        G = coords[:, ATOM37_INDEX[slot]]
        chi1[slot] = dihedral(np.stack([N, CA, CB, G], axis=1))

    chi2 = {}
    for key in SHADOW_CHI2_GROUPS:
        g, d = key.split("-")
        G, D = coords[:, ATOM37_INDEX[g]], coords[:, ATOM37_INDEX[d]]
        chi2[key] = dihedral(np.stack([CA, CB, G, D], axis=1))
    return dict(chi1=chi1, chi2=chi2)


def gamma_radii(coords: np.ndarray) -> dict:
    """CB-gamma distance for every gamma slot, all residues. Angstrom."""
    coords = np.asarray(coords, dtype=float)
    CB = coords[:, iCB]
    return {slot: np.linalg.norm(coords[:, ATOM37_INDEX[slot]] - CB, axis=-1)
            for slot in SHADOW_CHI1_GROUPS}


# --------------------------------------------------------------------------
# 3. the headline: do the slots agree?
# --------------------------------------------------------------------------
def agreement(chi_by_slot: dict, slots=None, n_perm: int = 200,
              seed: int = 0) -> dict:
    """Per-residue circular spread of one chi across slots, against a null.

    `chi_by_slot`: {slot: (L,) degrees}. Returns per-residue arrays plus the
    distribution summary the plan's step 3 asks for, against the pre-registered
    15-degree line.

    The spread is computed across SLOTS, not across types: thirteen types share
    CG, so counting them separately would weight one slot thirteen times and
    manufacture agreement out of nothing.

    **The permutation null is not optional.** Measured on decoded leucines, the
    shadow slots sit only about 0.74 A apart in space and roughly 1.0 A from
    CB, so a reader is entitled to ask whether their chi1 values agree because
    they encode one shared direction or merely because they are all crowded
    into the same small region near the backbone, where any two points subtend
    a similar dihedral. The null answers it: each slot's chi1 is permuted
    across residues independently, which preserves every slot's marginal chi1
    distribution and its radius exactly while destroying any per-residue
    agreement between slots. The observed spread has to beat that, and
    `z_vs_null` is how far it does.
    """
    slots = list(slots) if slots is not None else list(chi_by_slot)
    M = np.stack([np.asarray(chi_by_slot[s], dtype=float) for s in slots], axis=1)
    sd = circ_std(M, axis=1)
    mean = circ_mean(M, axis=1)
    finite = np.isfinite(sd)

    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        P = np.stack([M[rng.permutation(len(M)), k] for k in range(M.shape[1])],
                     axis=1)
        null.append(float(np.nanmedian(circ_std(P, axis=1))))
    null = np.array(null)
    obs = float(np.nanmedian(sd))
    return dict(
        slots=slots, n_slots=len(slots),
        circ_sd=sd, circ_mean=mean,
        n=int(finite.sum()),
        median_circ_sd=obs,
        mean_circ_sd=float(np.nanmean(sd)),
        q25=float(np.nanpercentile(sd, 25)) if finite.any() else np.nan,
        q75=float(np.nanpercentile(sd, 75)) if finite.any() else np.nan,
        frac_below_line=float(np.nanmean(sd < SHADOW_AGREEMENT_LINE)),
        line=SHADOW_AGREEMENT_LINE,
        null_median_circ_sd=float(null.mean()),
        null_sd=float(null.std()),
        n_perm=int(n_perm),
        z_vs_null=(float((obs - null.mean()) / null.std())
                   if null.std() > 0 else np.nan),
        perm_p=float((null <= obs).mean()),
        verdict=("type-agnostic" if obs < SHADOW_AGREEMENT_LINE
                 else "type-conditional"),
    )


def slot_separation(coords: np.ndarray, resi=None) -> dict:
    """Pairwise spatial distance between gamma slots, and distance from CB.

    The quantity `agreement`'s permutation null exists to control for. Reported
    explicitly because "the slots agree about chi1" means something quite
    different when they are 0.1 A apart than when they are 1 A apart.
    """
    coords = np.asarray(coords, dtype=float)
    sel = np.arange(len(coords)) if resi is None else np.asarray(resi)
    slots = list(SHADOW_CHI1_GROUPS)
    P = {s: coords[sel, ATOM37_INDEX[s]] for s in slots}
    CB = coords[sel, iCB]
    pairs = {}
    for a in range(len(slots)):
        for b in range(a + 1, len(slots)):
            d = np.linalg.norm(P[slots[a]] - P[slots[b]], axis=-1)
            pairs[f"{slots[a]}|{slots[b]}"] = dict(
                mean=float(np.nanmean(d)), sd=float(np.nanstd(d)),
                min=float(np.nanmin(d)), max=float(np.nanmax(d)))
    return dict(
        n=int(len(sel)), pairs=pairs,
        mean_pairwise=float(np.nanmean([v["mean"] for v in pairs.values()])),
        radius_from_cb={s: float(np.nanmean(np.linalg.norm(P[s] - CB, axis=-1)))
                        for s in slots},
    )


def pairwise_slot_offsets(chi_by_slot: dict) -> dict:
    """Circular mean and SD of (slot_a - slot_b) over residues, per pair.

    A large circular SD means the two slots genuinely disagree residue by
    residue. A small SD with a large mean means they agree up to a FIXED
    offset, which is a different and much weaker finding --- it would say the
    head places every gamma at a constant rotation from every other, which a
    single generic gamma position plus per-slot geometry would also produce.
    Separating the two is what makes the step-3 dichotomy interpretable, so
    both numbers are reported for every pair.
    """
    slots = list(chi_by_slot)
    out = {}
    for i in range(len(slots)):
        for j in range(i + 1, len(slots)):
            a = np.asarray(chi_by_slot[slots[i]], dtype=float)
            b = np.asarray(chi_by_slot[slots[j]], dtype=float)
            d = a - b
            out[f"{slots[i]}|{slots[j]}"] = dict(
                circ_mean=float(circ_mean(d)), circ_sd=float(circ_std(d)),
                n=int(np.isfinite(d).sum()))
    return out


# --------------------------------------------------------------------------
# 4. the bond-length diagnostic
# --------------------------------------------------------------------------
def radius_diagnostic(radii: dict, native_slot=None) -> dict:
    """Does each gamma slot sit at its own type-specific covalent radius?

    Identity does not enter the coordinate head, so the head can only know the
    residue type through z. If every gamma slot comes out at a common radius,
    the head is placing a generic gamma and type information is not reaching
    the coordinates. If each slot comes out near its own Engh-Huber ideal, the
    trunk recovered the type from the latent and placed the slots accordingly.

    Measurement says: neither, and the split is along a line the plan did not
    anticipate. The slot that belongs to the DECODED residue type comes out at
    its ideal radius to within half a standard deviation --- a leucine's CG at
    1.516 A against an ideal of 1.510, a serine's OG at 1.420 against 1.418 ---
    while every other slot is pulled in to 0.84-1.15 A, far inside any real
    covalent bond. So the trunk does recover the type and does place that
    type's atoms correctly; what it does with the slots it believes are empty
    is shrink them toward the backbone.

    That is what a conditional-mean decoder with an atom-masked training loss
    would do: absent slots receive no gradient except what leaks through shared
    weights, so they regress toward a small-norm default. It also means the
    radius carries no information about any type but the decoded one, and
    `native_slot` is therefore required to report the two populations
    separately. Pooling them would average a correct measurement with a
    meaningless one and conclude that the head is mediocre at geometry, when in
    fact it is excellent at the only geometry it was trained on.

    `native_slot`: (n,) array naming each residue's own gamma slot (or '' where
    the decoded type has none, as for GLY and ALA). Omitted, every slot is
    treated as a shadow and `native` comes back empty.

    The test's power also differs sharply per pair and the report says so
    rather than averaging it away: SG's ideal sits 0.30 A from CG's and OG's
    0.09 A, both far above the ~0.025 A within-type standard deviation, so
    those pairs are decisive; CG1's sits 0.02 A from CG's, below it, so that
    pair can never be resolved whatever the data.
    """
    ideal = cb_gamma_ideal()
    native_slot = (np.asarray(native_slot) if native_slot is not None
                   else None)
    rows, native_rows = {}, {}
    for slot, r in radii.items():
        if slot not in ideal:
            continue
        ref = ideal[slot]
        r = np.asarray(r, dtype=float)
        is_native = (native_slot == slot) if native_slot is not None \
            else np.zeros(len(r), bool)

        def summarise(v):
            v = np.asarray(v, dtype=float)
            if not np.isfinite(v).any():
                return None
            return dict(
                n=int(np.isfinite(v).sum()),
                observed_mean=float(np.nanmean(v)),
                observed_sd=float(np.nanstd(v)),
                ideal=ref["length"], ideal_sd_within=ref["sd_within_type"],
                z=float((np.nanmean(v) - ref["length"]) / ref["sd_within_type"]),
                shrinkage=float(np.nanmean(v) / ref["length"]),
                n_types_sharing_slot=len(ref["types"]))

        shadow = summarise(r[~is_native])
        if shadow:
            rows[slot] = shadow
        nat = summarise(r[is_native]) if is_native.any() else None
        if nat:
            native_rows[slot] = nat
    # resolving power: is the slot-to-slot spread of the ideals bigger than the
    # observed scatter that would have to be seen through?
    names = list(rows)
    sep = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = rows[names[i]], rows[names[j]]
            d_ideal = abs(a["ideal"] - b["ideal"])
            d_obs = a["observed_mean"] - b["observed_mean"]
            noise = np.hypot(a["ideal_sd_within"], b["ideal_sd_within"])
            sep[f"{names[i]}|{names[j]}"] = dict(
                ideal_separation=float(d_ideal),
                observed_separation=float(d_obs),
                resolvable=bool(d_ideal > noise),
                recovered_fraction=(float(d_obs / d_ideal) if d_ideal > 1e-9
                                    else None))
    common = float(np.nanstd([rows[s]["observed_mean"] for s in names])) if names else np.nan
    return dict(
        per_slot=rows, native_slot=native_rows, pairs=sep,
        observed_spread_across_slots=common,
        ideal_spread_across_slots=float(
            np.nanstd([rows[s]["ideal"] for s in names])) if names else np.nan,
        # the headline of step 4, as one number per population
        shadow_mean_shrinkage=(float(np.nanmean([v["shrinkage"] for v in rows.values()]))
                               if rows else np.nan),
        native_mean_shrinkage=(float(np.nanmean([v["shrinkage"]
                                                 for v in native_rows.values()]))
                               if native_rows else np.nan),
        native_max_abs_z=(float(np.nanmax([abs(v["z"]) for v in native_rows.values()]))
                          if native_rows else np.nan),
        verdict=(
            "type-specific for the decoded type's own slot, shrunk for the rest"
            if native_rows and np.nanmax([abs(v["z"]) for v in native_rows.values()]) < 3
            and rows and np.nanmean([v["shrinkage"] for v in rows.values()]) < 0.9
            else "inconclusive"),
    )


__all__ = ["gate_report", "shadow_chi", "gamma_radii", "agreement",
           "pairwise_slot_offsets", "radius_diagnostic",
           "SHADOW_CHI1_GROUPS", "SHADOW_CHI2_GROUPS"]
