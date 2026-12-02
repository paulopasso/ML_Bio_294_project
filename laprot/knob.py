"""The knob: editing a residue's latent to set its conformation or identity.

Part B (`laprot.steering`) showed that a difference-of-class-means direction in
the 8-d latent moves a REAL residue's chi1 rotamer. This module generalises
that in three directions, which together are what makes it a control
capability rather than an observation:

  1. GENERATED latents. The directions are fitted on encoded (real) latents but
     applied to latents LD1 sampled from scratch. Nothing guarantees they
     transfer: LD1's latent distribution is measurably narrower than the
     encoder's and sits off the frame-consistency floor (README s7).
  2. IDENTITY, not just conformation. Each residue type occupies its own region
     of the latent -- La-Proteina's own Fig. 8 shows the t-SNE clusters. An
     A->B identity edit is z + t * (mu_B - mu_A), so t = 1 lands exactly on
     B's centroid and t is a dimensionless fraction of the inter-island
     distance, comparable across pairs that are 1.3 or 4.1 apart.
  3. SIMULTANEOUS edits, which is the only version that is an application: a
     whole-protein composition correction is ~50 edits at once, not one.

TWO FRAMES, and the distinction is load-bearing:

  RAW   -- the latent in whatever global orientation the sample happens to have.
           This is the only frame in which LD1's own z can be edited directly,
           so it is the only frame in which an edit is genuine post-processing.
  CANON -- the residue's own backbone frame. Reaching it for a generated sample
           costs an AE encode (rotate the decoded structure, re-encode), so
           CANON steering of a generated sample is steering the AE's reading of
           that structure, not LD1's output itself.

chi1 needs CANON and identity does not, which is not a quirk: chi1 is a
direction in space and therefore frame-dependent, while identity is a question
of which atoms exist. Measured, the two rotamer clouds' class means are ~0.4
source-cloud sd apart in RAW and ~6 sd apart in CANON, so a RAW chi1 direction
is mostly noise applied at large overshoot.

Everything here holds the alpha-carbon trace FIXED, which is exact rather than
approximate: the decoder consumes (z, Ca) and passes Ca through to 1.2e-6 A, so
any change in the decoded structure is attributable to the latent edit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .constants import AA3, AA_INDEX, ATOM37, ATOM37_INDEX, CHI_ATOMS
from .features import SIDECHAIN_SLOTS
from .steering import BACKBONE, clash_count  # noqa: F401  (re-exported)

CAN = [f"can{k}" for k in range(8)]   # column names: canonical-frame latent
RAW = [f"raw{k}" for k in range(8)]   # column names: global-frame latent
Z = [f"z{k}" for k in range(8)]       # column names in data/residues.parquet
iN, iCA, iC, iCB = (ATOM37_INDEX[a] for a in ("N", "CA", "C", "CB"))


# ----------------------------------------------------------------- directions
def state_direction(Zm: np.ndarray, states: np.ndarray, src: str, dst: str):
    """Part B's recipe: difference of class means, unit length.

    The dose unit returned is the spread of the SOURCE cloud along the
    direction, so a dose is "how many source-cloud standard deviations", which
    is what makes doses comparable across residue types whose clouds have very
    different scales.

    A difference of means rather than a classifier normal: at 40-700 residues
    per (type, state) cell a discriminative boundary is noisier, and the mean
    offset is also the edit we actually want -- move toward where the target
    state lives, not perpendicular to a decision surface.
    """
    a, b = Zm[states == src], Zm[states == dst]
    d = b.mean(0) - a.mean(0)
    n = np.linalg.norm(d)
    if n == 0:
        return None, 0.0
    d = d / n
    return d, float(np.std(a @ d))


def fit_chi1_directions(train, cols=CAN, min_per_state: int = 40) -> dict:
    """Per (residue type, rotamer transition), a unit direction and dose unit."""
    out = {}
    for aa, g in train.groupby("aa3"):
        Zm, st = g[cols].to_numpy(float), g.rotamer.to_numpy()
        for src, dst in (("m", "t"), ("t", "m"), ("m", "p"), ("p", "m")):
            if (st == src).sum() < min_per_state or (st == dst).sum() < min_per_state:
                continue
            d, sd = state_direction(Zm, st, src, dst)
            if d is not None and sd > 0:
                out[(aa, src, dst)] = (d, sd)
    return out


def fit_identity(train, cols=Z, label: str = "aa3"):
    """Per-type island centroid `mu` and within-island scatter `sd`.

    `sd` is the per-dimension root-mean-square scatter (sqrt of mean variance),
    reported so the inter-island gaps can be read in units of island width.
    """
    mu, sd = {}, {}
    for aa, g in train.groupby(label):
        X = g[cols].to_numpy(float)
        mu[aa] = X.mean(0)
        sd[aa] = float(np.sqrt(np.trace(np.cov(X.T)) / len(cols)))
    return mu, sd


def island_gap(mu: dict, a: str, b: str) -> float:
    """Distance between two type centroids: the natural dose unit for identity."""
    return float(np.linalg.norm(mu[b] - mu[a]))


def rand_unit(rng, n: int = 8) -> np.ndarray:
    v = rng.normal(size=n)
    return v / np.linalg.norm(v)


# -------------------------------------------------------------------- metrics
def cacb_length(coords, mask, i) -> float:
    """CA-CB bond length in Angstroms. 1.53 is ideal.

    A steering direction that "works" by stretching the CA-CB bond is not
    producing a rotamer, so this is a falsification check, not a diagnostic.
    """
    if not (mask[i, iCA] and mask[i, iCB]):
        return np.nan
    return float(np.linalg.norm(coords[i, iCA] - coords[i, iCB]))


def sidechain_bond_outliers(coords, mask, resname_i: str, i) -> tuple[int, int]:
    """(bad, total) consecutive side-chain bonds outside 1.0-2.1 A.

    Bonds come from the chi-atom chains, which traverse the side chain of every
    type that has one. The window is generous on purpose: S-C reaches 1.8 A, so
    a tighter bound would flag Met and Cys as broken when they are not.
    """
    chains = CHI_ATOMS.get(resname_i, [])
    seen, bad, tot = set(), 0, 0
    for names in chains:
        for a, b in zip(names[:-1], names[1:]):
            key = tuple(sorted((a, b)))
            if key in seen:
                continue
            seen.add(key)
            ia, ib = ATOM37_INDEX[a], ATOM37_INDEX[b]
            if not (mask[i, ia] and mask[i, ib]):
                continue
            d = np.linalg.norm(coords[i, ia] - coords[i, ib])
            tot += 1
            if not (1.0 <= d <= 2.1):
                bad += 1
    return bad, tot


def min_neighbour_dist(coords, mask, i, window: int = 1) -> float:
    """Closest approach from residue i's side chain to any residue outside
    [i-window, i+window].

    Complements the clash COUNT: it says how bad the worst contact is rather
    than how many there are, so a single severe overlap cannot hide inside a
    low count.
    """
    side = [k for k in range(37) if k not in BACKBONE and mask[i, k]]
    if not side:
        return np.nan
    others = np.ones(len(coords), dtype=bool)
    others[max(0, i - window): i + window + 1] = False
    om = mask & others[:, None]
    if not om.any():
        return np.nan
    d = np.linalg.norm(coords[i, side][:, None, :] - coords[om][None, :, :], axis=-1)
    return float(d.min())


def adjacent_clashes(coords, mask, i, cutoff: float = 2.5) -> int:
    """Side-chain contacts with the immediate sequence neighbours i-1, i+1.

    `clash_count` excludes these deliberately (they are covalently close). For
    "does the edit respect the chain" they are the quantity of interest: local
    covalent geometry and non-local packing can fail independently, and in fact
    do.
    """
    side = [k for k in range(37) if k not in BACKBONE and mask[i, k]]
    if not side:
        return 0
    nb = [j for j in (i - 1, i + 1) if 0 <= j < len(coords)]
    if not nb:
        return 0
    om = np.zeros(len(coords), dtype=bool)
    om[nb] = True
    m = mask & om[:, None]
    if not m.any():
        return 0
    d = np.linalg.norm(coords[i, side][:, None, :] - coords[m][None, :, :], axis=-1)
    return int((d < cutoff).sum())


def crowding(ca_ang: np.ndarray, i: int, radius: float = 8.0,
             seq_sep: int = 2) -> int:
    """Number of alpha-carbons within `radius` of residue i's, excluding
    residues within `seq_sep` in sequence.

    Sequence neighbours are always spatially close, so counting them would make
    every residue look equally crowded and destroy the contrast this is for.
    """
    d = np.linalg.norm(ca_ang - ca_ang[i], axis=-1)
    j = np.arange(len(ca_ang))
    return int(((d < radius) & (np.abs(j - i) > seq_sep)).sum())


# ---------------------------------------------------------------- composition
def composition(aatype: np.ndarray) -> np.ndarray:
    """Normalised 20-vector of amino-acid frequencies."""
    c = np.bincount(np.asarray(aatype).astype(int), minlength=20).astype(float)
    return c / max(c.sum(), 1.0)


def tvd(aatype_or_counts, ref: np.ndarray) -> float:
    """Total variation distance to a reference composition.

    TVD rather than KL: it is bounded, symmetric, and does not blow up on the
    types LD1 produces zero of (Trp appears 0.12 times per 150-residue
    protein), which is exactly where the bias lives.
    """
    x = np.asarray(aatype_or_counts, dtype=float)
    p = x / x.sum() if x.size == 20 and x.max() > 1 else (
        composition(aatype_or_counts) if x.size != 20 else x)
    return 0.5 * float(np.abs(p - ref).sum())


def transport_plan(aatype, nat_vec, mu, eligible, rng=None,
                   pick: str = "random", score=None
                   ) -> list[tuple[int, int, int]]:
    """Greedy cheapest-first plan moving surplus types to deficit types.

    Returns [(residue index, source type, target type), ...].

    Cost is the latent island distance |mu_B - mu_A|, so the plan spends its
    budget on the edits the latent geometry makes cheapest. The number of moves
    is floored at the integer matched mass, which puts a floor of roughly 0.05
    on the TVD this can reach -- that floor is the right thing to compare the
    result against, not zero.

    `score`, when given, makes the choice of WHICH residue to convert
    position-aware: among the surplus residues of a type, the one whose local
    environment best suits the new type is taken. This leaves the resulting
    COUNTS, and therefore the composition and its TVD, completely unchanged --
    it only decides where the edits land.

    `pick` chooses WHICH surplus residue of a type gets moved. The scratch
    implementation took the lowest index, which is a positional confound: the
    N-terminus would be edited preferentially, and the N-terminus is also less
    crowded. "random" removes it. Kept as an option so the confound can be
    measured rather than merely avoided.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    # `score(i, target)` ranks the candidate residues of a surplus type for a
    # given target type; without it the choice is random, which is unbiased
    # but position-blind.
    aatype = np.asarray(aatype).astype(int)
    L = len(aatype)
    cnt = np.bincount(aatype, minlength=20).astype(float)
    tgt = np.asarray(nat_vec, float) * L
    give = np.floor(np.maximum(cnt - tgt, 0.0)).astype(int)
    need = np.floor(np.maximum(tgt - cnt, 0.0)).astype(int)
    n_moves = int(min(give.sum(), need.sum()))

    pool: dict[int, list[int]] = {}
    for i in range(L):
        if eligible[i]:
            pool.setdefault(int(aatype[i]), []).append(i)
    for a in pool:
        if pick == "random":
            pool[a] = list(rng.permutation(pool[a]))

    cost = []
    for a in range(20):
        if give[a] <= 0 or AA3[a] not in mu or not pool.get(a):
            continue
        for b in range(20):
            if need[b] <= 0 or AA3[b] not in mu or b == a:
                continue
            cost.append((island_gap(mu, AA3[a], AA3[b]), a, b))
    cost.sort()

    plan: list[tuple[int, int, int]] = []
    used: set[int] = set()
    for _c, a, b in cost:
        while give[a] > 0 and need[b] > 0 and len(plan) < n_moves:
            cands = [i for i in pool.get(a, []) if i not in used]
            if not cands:
                break
            i = max(cands, key=lambda j: score(j, b)) if score else cands[0]
            used.add(i)
            plan.append((i, a, b))
            give[a] -= 1
            need[b] -= 1
    return plan


def plan_floor(aatype, nat_vec, mu, eligible) -> float:
    """TVD a perfectly executed plan would reach: the integerisation floor.

    Without this the composition result has no ceiling to be judged against,
    and "TVD 0.05" could be read as either a near-perfect correction or a
    mediocre one.
    """
    aatype = np.asarray(aatype).astype(int)
    c = np.bincount(aatype, minlength=20).astype(float)
    for _i, a, b in transport_plan(aatype, nat_vec, mu, eligible):
        c[a] -= 1
        c[b] += 1
    return tvd(c / c.sum(), np.asarray(nat_vec, float))


# -------------------------------------------------------------------- the knob
class Knob:
    """Encode, rotate into a residue's frame, and decode edited latents."""

    def __init__(self, ae):
        self.ae = ae

    def encode(self, X, M, aa, resseq=None) -> np.ndarray:
        return self.ae.encode(np.nan_to_num(X), M, aa, resseq)["mean"]

    def canonical_view(self, X, M, aa, i, resseq=None):
        """Rotate so residue i has the identity backbone frame, then re-encode.

        Returns (z_all, ca_nm_centred, X_rotated). The WHOLE protein's latent is
        re-encoded in that orientation, so every other residue keeps a latent
        that is self-consistent with the rotated Ca trace -- otherwise the
        decode would be testing an inconsistent state rather than the edit.
        """
        from .canonical import backbone_frame
        R = backbone_frame(X[i, iN], X[i, iCA], X[i, iC])
        Xr = (np.nan_to_num(X) - X[i, iCA]) @ R.T
        z = self.encode(Xr, M, aa, resseq)
        ca = Xr[:, iCA, :] * 0.1
        return z, ca - ca.mean(0), Xr

    def decode_doses(self, z0, ca_nm, i, vec, unit, doses):
        """One residue pushed along `vec` at each dose, as a single batch."""
        Zb = np.repeat(np.asarray(z0, float)[None], len(doses), axis=0)
        Zb[:, i, :] += np.asarray(doses)[:, None] * unit * np.asarray(vec)[None, :]
        return self.ae.decode(Zb, ca_nm), Zb

    def decode_multi(self, z0, ca_nm, edits, doses):
        """Many residues edited SIMULTANEOUSLY, at each shared dose.

        `edits` is [(i, vec, unit), ...]. Simultaneity is the point: the
        application edits ~50 residues at once, and whether those edits
        interfere is a real question that one-at-a-time testing cannot answer.
        """
        Zb = np.repeat(np.asarray(z0, float)[None], len(doses), axis=0)
        for i, vec, unit in edits:
            Zb[:, i, :] += np.asarray(doses)[:, None] * unit * np.asarray(vec)[None, :]
        return self.ae.decode(Zb, ca_nm), Zb


# ------------------------------------------------------------------ statistics
def boot_ci(x, n_boot: int = 4000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap CI of a mean. Returns (lo, hi)."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(1)
    return tuple(np.percentile(bs, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def two_prop_z(k1, n1, k2, n2) -> float:
    """Pooled-proportion z for two independent rates.

    Reported alongside every steering rate because a bare hit rate is
    meaningless without its null: the question is never "is 0.9 high" but
    "is 0.9 far from what a random direction of the same length achieves".
    """
    if min(n1, n2) == 0:
        return np.nan
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return float((p1 - p2) / se) if se > 0 else np.nan


def load_bank(path) -> list[dict]:
    """Load an LD1 sample bank written by scripts/knob_sample.py.

    Also accepts the older results/flow_samples.npz layout (z_0, z_1, ...),
    so the two banks can be pooled or compared without a conversion step.
    """
    out = []
    with np.load(path) as d:
        tags = sorted(k[2:] for k in d.files if k.startswith("z_"))
        for tag in tags:
            L = int(d[f"z_{tag}"].shape[0])
            out.append(dict(
                tag=tag, L=L,
                z=d[f"z_{tag}"].astype(float),
                ca=d[f"ca_{tag}"].astype(float),
                X=d[f"coords_{tag}"].astype(float),
                aa=d[f"aatype_{tag}"].astype(int),
                M=d[f"mask_{tag}"],
            ))
    return out


# ------------------------------------------------- context-aware placement
# A plan built from COUNTS alone chooses which residue to convert without
# looking at where it sits. Measured, that is not harmless: it installs
# helix-breakers inside helices (Gly at 3.3x and Pro at 3.1x their natural
# helix propensity) and makes 74% of edits less compatible with their local
# environment. The fix is to let the plan see the position, which is why
# `transport_plan` takes a `score` callable.

def write_pdb(path, coords, mask, aatype, chain: str = "A") -> int:
    """atom37 -> PDB, so mdtraj's DSSP can be run on a decoded structure.

    Validated against 7,596 residues of deposited structure with full DSSP-8
    agreement. coords in ANGSTROMS.
    """
    from pathlib import Path
    lines, serial = [], 1
    for i in range(len(aatype)):
        res = AA3[int(aatype[i])]
        for j in range(37):
            if not mask[i, j]:
                continue
            name = ATOM37[j]
            x, y, z = coords[i, j]
            if not np.isfinite([x, y, z]).all():
                continue
            # PDB atom-name column convention: short names are left-padded one
            # space so the element letter lands in the right column
            an = f" {name:<3s}" if len(name) < 4 else name
            lines.append(
                f"ATOM  {serial:5d} {an}{'':1s}{res:>3s} {chain}{i + 1:4d}{'':4s}"
                f"{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{0.0:6.2f}{'':10s}"
                f"{name[0]:>2s}{'':2s}")
            serial += 1
    lines += ["TER", "END"]
    Path(path).write_text("\n".join(lines) + "\n")
    return len(aatype)


def burial_tercile(rsa: np.ndarray) -> np.ndarray:
    """0 = buried, 1 = intermediate, 2 = exposed, on the usual RSA cuts.

    Fixed cuts rather than per-protein quantiles: a quantile split would make
    every protein have the same number of buried residues, which is false and
    would also make the reference table and the generated samples incomparable.
    """
    r = np.asarray(rsa, float)
    return np.where(r < 0.25, 0, np.where(r < 0.50, 1, 2))


def context_pmi(ref: pd.DataFrame, ss_col: str = "ss3",
                rsa_col: str = "rsa", aa_col: str = "aa3") -> dict:
    """Natural pointwise mutual information of residue type given context.

    PMI(type | ss3, burial) = log2 P(type | context) / P(type), estimated on
    real residues. Composition-independent by construction, which is what
    makes it a fair score here: the whole point of the intervention is to
    change composition, so any metric that rewards matching the natural
    composition would be circular.
    """
    d = ref[[aa_col, ss_col, rsa_col]].dropna().copy()
    d["bur"] = burial_tercile(d[rsa_col].to_numpy())
    pri = d[aa_col].value_counts(normalize=True)
    out: dict = {}
    for (ss, bur), g in d.groupby([ss_col, "bur"]):
        if len(g) < 50:
            continue
        p = g[aa_col].value_counts(normalize=True)
        out[(str(ss), int(bur))] = {
            a: float(np.log2(max(p.get(a, 1e-6), 1e-6) / pri[a]))
            for a in pri.index}
    return out


def pmi_scorer(pmi: dict, ss3: np.ndarray, bur: np.ndarray):
    """A `score(i, target_index)` for transport_plan: natural fit of the new
    residue type at position i. Unknown contexts score 0, i.e. neutral.
    """
    def score(i: int, b: int) -> float:
        tab = pmi.get((str(ss3[i]), int(bur[i])))
        return 0.0 if tab is None else tab.get(AA3[int(b)], 0.0)
    return score


# ------------------------------------------------------- on-manifold edits
# A plain translation z + (mu_B - mu_A) carries the residue's offset from its
# OWN island into the target island unchanged. That is wrong whenever the two
# islands have different shapes, and measured it is badly wrong: it leaves the
# edited latent ~3.8 sd outside the target island (36% beyond the real 99th
# percentile), worst for the tight islands -- ALA +10.8 sd, GLY +10.7, PRO
# +8.2 -- which is also what the cheapest-first plan preferentially buys.
#
# The Gaussian transport map is the right object: it is the optimal transport
# between two Gaussians, so it carries the residue's relative position WITHIN
# its island to the corresponding position within the target island. It lands
# on-manifold (0.0% beyond p99) and raises every outcome -- identity hit to
# 1.000 at the plan floor, chi1 0.887 -> 0.979 -- while lowering clashes.

def fit_islands(train, cols=Z, label: str = "aa3", shrink: float = 1e-3):
    """Per-type mean and covariance, plus the matrix square roots the
    transport map needs.

    `shrink` ridges the covariance before inversion: with 8 dimensions and a
    tight island (ALA, GLY) the smallest eigenvalue can be near zero, and an
    unregularised inverse would amplify noise along exactly the directions
    that carry the type signal.
    """
    out = {}
    for aa, g in train.groupby(label):
        X = g[cols].to_numpy(float)
        if len(X) < len(cols) + 2:
            continue
        mu = X.mean(0)
        C = np.cov(X.T) + shrink * np.eye(len(cols))
        w, V = np.linalg.eigh(C)
        w = np.maximum(w, 1e-12)
        out[aa] = dict(mu=mu, cov=C,
                       half=(V * np.sqrt(w)) @ V.T,
                       inv_half=(V / np.sqrt(w)) @ V.T,
                       n=len(X))
    return out


def ot_edit(islands, src: str, dst: str, z_i: np.ndarray,
            t: float = 1.0) -> np.ndarray:
    """Gaussian transport of one residue's latent from island `src` to `dst`.

    T(z) = mu_B + C_B^(1/2) C_A^(-1/2) (z - mu_A), interpolated by `t` so
    t = 0 is no change and t = 1 is the full map. Returns the DISPLACEMENT, so
    it drops into the same code path as a direction times a dose.
    """
    a, b = islands[src], islands[dst]
    target = b["mu"] + b["half"] @ (a["inv_half"] @ (np.asarray(z_i, float)
                                                     - a["mu"]))
    return t * (target - np.asarray(z_i, float))


def shrink_edit(islands, src: str, dst: str, z_i: np.ndarray,
                lam: float = 0.25) -> np.ndarray:
    """Land at mu_B but keep only `lam` of the residue's within-island offset.

    T(z) = mu_B + lam * (z - mu_A). Cruder than the transport map -- it shrinks
    the offset isotropically instead of reshaping it -- but it fixes most of
    the damage, because most of the damage is the translated point sitting far
    out in the target island's tail rather than the island's shape being wrong.

    Note the direction of `lam`: it is the fraction of the offset KEPT, so
    small lam means a large correction. lam = 1 is a plain translation and
    lam = 0 collapses every edited residue onto the centroid, which destroys
    the within-island variation that makes the edited residues distinct.
    """
    z = np.asarray(z_i, float)
    target = islands[dst]["mu"] + lam * (z - islands[src]["mu"])
    return target - z


def mahalanobis_off(islands, aa: str, z_i: np.ndarray) -> float:
    """How far outside its own island a latent sits, in island sd.

    The honest check on any edit: an edit that lands a residue somewhere no
    real residue of that type has ever been is not a mutation, whatever the
    label says.
    """
    isl = islands.get(aa)
    if isl is None:
        return np.nan
    d = np.asarray(z_i, float) - isl["mu"]
    return float(np.sqrt(d @ np.linalg.solve(isl["cov"], d)))


# ---------------------------------------------- frame-conditioned directions
# The canonical frame makes chi1 linearly steerable (class means ~6 sd apart)
# where the raw global frame does not (~0.39 sd). That was read as "chi1 needs
# the canonical frame", and the reading was wrong in a way that matters: it is
# a SINGLE direction shared across a residue type that fails in the raw frame,
# not raw-frame steering as such.
#
# The fix follows from what canonicalisation is. Rotating a residue into its
# own backbone frame is an invertible linear map on coordinates, and the
# encoder is smooth, so to first order the raw and canonical latents are
# related by a frame-dependent linear map z_can ~ J(R) z_raw + b(R). Fit that,
# and a canonical-frame direction can be pulled back into the raw frame for
# the residue's own R -- which comes free from its N/CA/C, no encoder pass.
#
# The pullback is J(R)^T d_can, not J(R)^-1 d_can. The inverse is the
# "correct" one for exactly reproducing a canonical displacement, but it
# amplifies the map's small singular values, which are precisely where the fit
# is least trustworthy. The adjoint instead weights each raw direction by how
# strongly it drives the canonical direction we want, and measured it is much
# better: 0.697 vs 0.505 hit at the same effort.
#
# This matters beyond tidiness: it edits LD1's own latent in a single decode,
# so chi1 steering becomes genuine post-processing and many edits can be
# applied at once. In the canonical frame they cannot be -- the decoder takes
# one (z, ca) pair and therefore one global frame, so N edits in N different
# residue frames need N sequential decodes.

def frame_features(z_raw: np.ndarray, r_flat: np.ndarray) -> np.ndarray:
    """[z, vec(R), z (x) vec(R)] -- 8 + 9 + 72 = 89 columns.

    The outer product is the whole point: it lets the map's action on z depend
    on the frame, which a model linear in [z, R] alone cannot do (R^2 0.43 vs
    0.61 measured).
    """
    z_raw = np.atleast_2d(np.asarray(z_raw, float))
    r_flat = np.atleast_2d(np.asarray(r_flat, float))
    outer = (z_raw[:, :, None] * r_flat[:, None, :]).reshape(len(z_raw), -1)
    return np.hstack([z_raw, r_flat, outer])


class FrameMap:
    """Ridge-fitted bilinear z_raw -> z_can map with an exact Jacobian.

    Because the model is bilinear in (z, R), dz_can/dz_raw depends on R but
    NOT on z, so the Jacobian is exact rather than a local approximation and
    is read straight off the coefficients.
    """

    def __init__(self, z_raw, r_flat, z_can, alpha: float = 1.0):
        from sklearn.linear_model import Ridge
        X = frame_features(z_raw, r_flat)
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-9
        m = Ridge(alpha=alpha).fit((X - self.mu) / self.sd, np.asarray(z_can))
        self.W, self.b = m.coef_, m.intercept_          # (8, 89), (8,)
        self.nz, self.nr = z_raw.shape[1], r_flat.shape[1]

    def __call__(self, z_raw, r_flat):
        X = (frame_features(z_raw, r_flat) - self.mu) / self.sd
        return X @ self.W.T + self.b

    def jac(self, r_flat) -> np.ndarray:
        """(8, 8) J with J[:, j] = d z_can / d z_raw[j] at this frame.

        Analytic. Feature j is z_j itself; feature nz + nr + j*nr + l is
        z_j * r_l; everything else is constant in z. Each coefficient is
        divided by that feature's scale because the fit saw standardised
        features.
        """
        r = np.asarray(r_flat, float).ravel()
        Ws = self.W / self.sd                            # undo standardisation
        lin = Ws[:, :self.nz]                            # (8, nz)
        off = self.nz + self.nr
        cross = Ws[:, off:].reshape(len(Ws), self.nz, self.nr)
        return lin + cross @ r                           # (8, nz)

    def pull_back(self, d_can: np.ndarray, r_flat,
                  mode: str = "adjoint") -> np.ndarray:
        """A canonical-frame direction, expressed in the raw frame.

        `adjoint` uses J^T, which is what works; `inverse` uses pinv(J), kept
        because it is the textbook choice and measurably worse, so the
        comparison is worth being able to run.
        """
        J = self.jac(r_flat)
        v = (J.T @ d_can if mode == "adjoint"
             else np.linalg.pinv(J) @ d_can)
        n = np.linalg.norm(v)
        return v / n if n > 0 else v


def fit_frame_map(table, alpha: float = 1.0, n_splits: int = 5,
                  report: bool = False) -> "FrameMap":
    """Fit on a paired table with raw*, can* and R** columns.

    With `report`, also cross-validates GROUPED BY PROTEIN, because residues
    from one protein share a structure and a random split would let the map
    memorise it. The honest number is the grouped one.
    """
    RC = [f"R{a}{b}" for a in range(3) for b in range(3)]
    zr = table[RAW].to_numpy(float)
    rm = table[RC].to_numpy(float)
    zc = table[CAN].to_numpy(float)
    if report:
        from sklearn.model_selection import GroupKFold
        r2 = []
        for tr, te in GroupKFold(n_splits).split(zr, groups=table.pid):
            pred = FrameMap(zr[tr], rm[tr], zc[tr], alpha)(zr[te], rm[te])
            ss = ((zc[te] - pred) ** 2).sum()
            r2.append(1 - ss / ((zc[te] - zc[te].mean(0)) ** 2).sum())
        print(f"  frame map: grouped-by-protein CV R2 = {np.mean(r2):.3f} "
              f"over {n_splits} folds, {table.pid.nunique()} proteins")
    return FrameMap(zr, rm, zc, alpha)


def residue_frame_flat(X, i: int) -> np.ndarray:
    """vec(R) for one residue, from its own N/CA/C. Free -- no encoder."""
    from .canonical import backbone_frame
    from .constants import ATOM37_INDEX
    iN, iCA, iC = (ATOM37_INDEX[a] for a in ("N", "CA", "C"))
    return backbone_frame(X[i, iN], X[i, iCA], X[i, iC]).reshape(-1)


# ------------------------------------------- honest accounting of a chi1 hit
# "Reached the intended rotamer bin" is the weakest thing worth reporting and
# the easiest to pass. Three stronger criteria, measured against real
# structures rather than against taste:
#
#   in the well   chi1 near the rotamer's centre, not just over the bin line.
#                 Edits land within 15 deg of a bin boundary 40-60x more often
#                 than real residues do (0.042 vs 0.0007), and dose-0 decodes
#                 never do, so the edit causes it.
#   clean bonds   no side-chain bond far off its real mean. The threshold is
#                 calibrated on the DECODER'S OWN unedited output, so it asks
#                 "no worse than this decoder manages unedited", not "perfect".
#   clean angles  likewise for bond angles.
#
# Measured, the gap between the loosest and the strictest reading is large --
# 0.915 to 0.538 -- and it is invisible to CA-CB length and to the 1.0-2.1 A
# bond window, both of which stay flat. Report the strict number.

def rotamer_well_distance(chi1: float) -> float:
    """Degrees from chi1 to the nearest Dunbrack well centre (+60/180/-60)."""
    if not np.isfinite(chi1):
        return np.nan
    d = [abs((chi1 - c + 180.0) % 360.0 - 180.0) for c in (60.0, 180.0, -60.0)]
    return float(min(d))


def sidechain_geometry_reference(coords, mask, resnames,
                                 max_bond: float = 1.9) -> dict:
    """Learn side-chain bond and angle means from real structures.

    Topology is inferred by distance rather than hard-coded, because the only
    thing that matters is which atom pairs are actually bonded in real
    residues of each type; a hard-coded table would be one more place to make
    a typo that silently changes the reference.

    Returns {aa3: {"bonds": {(i, j): mean}, "angles": {(i, j, k): mean}}}.
    """
    from .constants import ATOM37_INDEX
    iCA = ATOM37_INDEX["CA"]
    bl: dict = {}
    an: dict = {}
    for aa in set(np.asarray(resnames, dtype=object)):
        rows = np.flatnonzero(np.asarray(resnames, dtype=object) == aa)
        if len(rows) < 20:
            continue
        slots = [j for j in SIDECHAIN_SLOTS
                 if mask[rows, j].mean() > 0.9]
        slots = [iCA] + [j for j in slots if j != iCA]
        pairs: dict = {}
        for a in range(len(slots)):
            for b in range(a + 1, len(slots)):
                ja, jb = slots[a], slots[b]
                ok = mask[rows, ja] & mask[rows, jb]
                if ok.sum() < 20:
                    continue
                d = np.linalg.norm(coords[rows[ok], ja] - coords[rows[ok], jb],
                                   axis=-1)
                if np.median(d) <= max_bond:
                    pairs[(ja, jb)] = float(np.mean(d))
        bl[aa] = pairs
        # an angle is two bonds sharing an atom
        adj: dict = {}
        for (ja, jb) in pairs:
            adj.setdefault(ja, []).append(jb)
            adj.setdefault(jb, []).append(ja)
        tri: dict = {}
        for c, nb in adj.items():
            for x in range(len(nb)):
                for y in range(x + 1, len(nb)):
                    ja, jb = nb[x], nb[y]
                    ok = mask[rows, ja] & mask[rows, c] & mask[rows, jb]
                    if ok.sum() < 20:
                        continue
                    v1 = coords[rows[ok], ja] - coords[rows[ok], c]
                    v2 = coords[rows[ok], jb] - coords[rows[ok], c]
                    cs = ((v1 * v2).sum(-1)
                          / (np.linalg.norm(v1, axis=-1)
                             * np.linalg.norm(v2, axis=-1)))
                    tri[(ja, c, jb)] = float(
                        np.degrees(np.arccos(np.clip(cs, -1, 1))).mean())
        an[aa] = tri
    return {aa: dict(bonds=bl.get(aa, {}), angles=an.get(aa, {}))
            for aa in bl}


def geometry_violation(ref: dict, coords, mask, resname_i: str, i: int,
                       bond_tol: float = 0.10,
                       angle_tol: float = 10.0) -> tuple[float, float]:
    """(worst bond deviation in A, worst angle deviation in deg) for residue i.

    NaN where the reference has nothing to say, so a missing reference reads
    as unknown rather than as clean.
    """
    r = ref.get(resname_i)
    if r is None:
        return np.nan, np.nan
    wb = wa = 0.0
    seen = False
    for (ja, jb), m in r["bonds"].items():
        if mask[i, ja] and mask[i, jb]:
            seen = True
            wb = max(wb, abs(float(np.linalg.norm(coords[i, ja]
                                                  - coords[i, jb])) - m))
    for (ja, c, jb), m in r["angles"].items():
        if mask[i, ja] and mask[i, c] and mask[i, jb]:
            seen = True
            v1, v2 = coords[i, ja] - coords[i, c], coords[i, jb] - coords[i, c]
            n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
            if n1 > 0 and n2 > 0:
                ang = np.degrees(np.arccos(
                    np.clip(float(v1 @ v2) / (n1 * n2), -1, 1)))
                wa = max(wa, abs(ang - m))
    return (wb, wa) if seen else (np.nan, np.nan)


def conditional_hit(new_state, target, src_state) -> tuple[int, int]:
    """(reached the intended bin, left the source bin) counts.

    The matched-random null mostly measures "a random direction does not move
    chi1 at all", which flatters the direction arm: most of its margin is
    movement, not aim. Conditioning on having left the source bin puts chance
    at 0.50 between the two remaining bins and asks the sharper question --
    given that chi1 moved, did it move to the bin we ASKED for? Measured, the
    direction arm answers yes 0.993 of the time against 0.369 for a random
    direction, which is a far stronger claim than the unconditional rates.
    """
    ns = np.asarray(new_state, dtype=object)
    tg = np.asarray(target, dtype=object)
    ss = np.asarray(src_state, dtype=object)
    moved = (ns != ss) & (ns != "")
    return int((moved & (ns == tg)).sum()), int(moved.sum())


# --------------------------------------------------- scoring chi1 honestly
# A subtle bug lived here for a while and it biased every null arm in the
# claim's favour, so the fix is worth explaining rather than just applying.
#
# chi1 was computed with the residue's ORIGINAL amino-acid type. When an edit
# changes the decoded type -- which large random edits do constantly and the
# fitted direction almost never does -- the old type's chi1 atoms are not in
# the decoded structure, chi_angles returns NaN, rotamer_state returns "",
# and the row is scored a MISS BY CONSTRUCTION. Not because chi1 failed to
# move, but because it was measured on atoms that were never decoded. 21% of
# the isotropic null's rows and 33% of a shuffled-label null's were being
# auto-failed this way, against 0% of the fitted arm's.
#
# Neither scoring is right on its own: on the original type the null is
# punished for something that is not a miss, and on the decoded type a
# residue that turned into something else gets credit for the new thing's
# rotamer. So both are returned, plus the conjunction that is the number to
# lead with -- the intended rotamer AND still the same residue.

def score_chi1(coords, mask, aatype_new, resnames_old, i: int,
               target: str) -> dict:
    """chi1 and rotamer state of residue i, scored both ways.

    `orig` uses the residue's original type, `dec` the type the decoder
    actually produced. They differ only when the edit changed the identity,
    and that is exactly the case where the difference matters.
    """
    from .constants import AA3
    from .features import chi_angles, rotamer_state

    old = np.asarray(resnames_old, dtype=object)
    new = old.copy()
    new[i] = AA3[int(aatype_new[i])] if int(aatype_new[i]) < len(AA3) else old[i]
    out = {}
    for tag, rn in (("orig", old), ("dec", new)):
        chi = chi_angles(coords, mask, rn)[i, 0]
        st = rotamer_state(np.array([chi]))[0]
        out[f"chi1_{tag}"] = float(chi)
        out[f"state_{tag}"] = st
        out[f"hit_{tag}"] = bool(st == target)
    out["identity_ok"] = bool(new[i] == old[i])
    # the headline: reached the intended rotamer AND is still the same residue
    out["hit_strict"] = bool(out["hit_dec"] and out["identity_ok"])
    return out


def rotamer_prior_floor(train, cells, aa_col: str = "aa3",
                        rot_col: str = "rotamer") -> float:
    """P(target rotamer | residue type), averaged over the cells measured.

    The floor a null has to clear to be interesting at all: just resampling a
    residue's rotamer from its own type's natural distribution reaches the
    target this often. Measured at 0.391, which is well ABOVE the isotropic
    random-direction null of 0.089 -- because a large random latent edit
    destroys the side chain rather than reassigning its rotamer, so it lands
    in no bin at all. Quoting only the random-direction null therefore
    understates the floor by about 4x and has to be said out loud.
    """
    p = (train.groupby([aa_col, rot_col]).size()
         / train.groupby(aa_col).size()).to_dict()
    vals = [p.get((aa, tgt), 0.0) for aa, tgt in cells]
    return float(np.mean(vals)) if vals else np.nan


def shuffled_directions(train, cols=CAN, seed: int = 0,
                        min_per_state: int = 40) -> dict:
    """The same estimator, on within-type PERMUTED rotamer labels.

    The honest null for "we fitted a direction and it worked": run the
    identical pipeline on labels that cannot carry rotamer information. Under
    a uniform permutation E[mu_dst - mu_src] = 0 exactly, so nothing of the
    true direction is retained in expectation -- but the refit inherits the
    POOLED covariance, which does contain the between-rotamer separation.
    That makes it a much stronger null than an isotropic draw: measured,
    |cos| with the true direction is 0.500 against 0.292 for isotropic, and
    its own dose unit comes out 2.6x larger.
    """
    rng = np.random.default_rng(seed)
    sh = train.copy()
    sh["rotamer"] = (sh.groupby("aa3")["rotamer"]
                     .transform(lambda g: rng.permutation(g.to_numpy())))
    return fit_chi1_directions(sh, cols, min_per_state)
