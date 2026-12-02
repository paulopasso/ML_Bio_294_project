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

from .constants import AA3, AA_INDEX, ATOM37_INDEX, CHI_ATOMS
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
                   pick: str = "random") -> list[tuple[int, int, int]]:
    """Greedy cheapest-first plan moving surplus types to deficit types.

    Returns [(residue index, source type, target type), ...].

    Cost is the latent island distance |mu_B - mu_A|, so the plan spends its
    budget on the edits the latent geometry makes cheapest. The number of moves
    is floored at the integer matched mass, which puts a floor of roughly 0.05
    on the TVD this can reach -- that floor is the right thing to compare the
    result against, not zero.

    `pick` chooses WHICH surplus residue of a type gets moved. The scratch
    implementation took the lowest index, which is a positional confound: the
    N-terminus would be edited preferentially, and the N-terminus is also less
    crowded. "random" removes it. Kept as an option so the confound can be
    measured rather than merely avoided.
    """
    rng = np.random.default_rng(0) if rng is None else rng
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
            i = cands[0]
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
