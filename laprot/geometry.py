"""Geometry of the latent code: how information is arranged, not just whether
it is present.

Reconstruction at ~0.1 A with perfect sequence recovery means the 8-d latent
*must* contain residue identity and side-chain conformation -- that is an
information-theoretic consequence, not a finding. The open question is how
8 numbers are organised to hold them, which is what this module measures.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .labels import defined

LATENT_COLS = [f"z{k}" for k in range(8)]
SCALE_COLS = [f"ls{k}" for k in range(8)]


def latent_capacity(df: pd.DataFrame) -> pd.DataFrame:
    """Per-dimension usage: posterior precision and KL cost against N(0, I).

    With a KL weight of 1e-4 the posterior is nearly deterministic, so a
    dimension whose posterior sigma approaches 1 has collapsed to the prior and
    carries almost nothing. KL is the per-dimension rate in nats/residue.
    """
    mu = df[LATENT_COLS].to_numpy(float)
    sigma = np.exp(df[SCALE_COLS].to_numpy(float))
    kl = 0.5 * (sigma ** 2 + mu ** 2 - 1.0 - 2.0 * np.log(sigma)).mean(0)
    # rms_sigma is sqrt(E[sigma^2]), which is the NOISE POWER. mean_sigma is
    # E[sigma], and Jensen makes it strictly smaller -- by up to 3.3x in
    # squared terms on this model. Anything that treats the posterior as a
    # noisy channel (pose_cost.py, the capacity column) has to use rms_sigma;
    # mean_sigma is kept only because the published snr column is defined with
    # it. See scripts/audit.py:channel_capacity.
    rms = np.sqrt((sigma ** 2).mean(0))
    return pd.DataFrame(dict(
        dim=range(len(LATENT_COLS)),
        std_mu=mu.std(0),
        mean_sigma=sigma.mean(0),
        rms_sigma=rms,
        snr=mu.std(0) / sigma.mean(0),
        kl_nats=kl,
        bits=kl / np.log(2),
        capacity_bits=0.5 * np.log2(1.0 + mu.var(0) / rms ** 2),
    ))


def variance_decomposition(df: pd.DataFrame, by: str = "aa3") -> pd.DataFrame:
    """Fraction of each latent dimension's variance that lies BETWEEN groups.

    eta^2 close to 1 means the dimension is spent almost entirely on `by`
    (residue identity); the remainder is the budget left for everything else,
    including conformation. This single number frames the whole analysis.
    """
    mu = df[LATENT_COLS].to_numpy(float)
    g = df[by].to_numpy()
    grand = mu.mean(0)
    ss_tot = ((mu - grand) ** 2).sum(0)
    ss_between = np.zeros(mu.shape[1])
    for lvl in pd.unique(g):
        m = g == lvl
        ss_between += m.sum() * (mu[m].mean(0) - grand) ** 2
    return pd.DataFrame(dict(
        dim=range(mu.shape[1]),
        eta2_between=ss_between / ss_tot,
        eta2_within=1.0 - ss_between / ss_tot,
    ))


def class_direction(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Unit direction in latent space separating two classes (logistic weights)."""
    sc = StandardScaler().fit(X)
    w = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(X), y).coef_[0]
    # express the direction in the raw latent basis
    w = w / np.where(sc.scale_ == 0, 1.0, sc.scale_)
    n = np.linalg.norm(w)
    return w / n if n > 0 else w


def rotamer_transfer(df: pd.DataFrame, states=("t", "m"), min_count=120) -> pd.DataFrame:
    """Does a chi1 rotamer direction fitted in one residue type work in another?

    Fits the `states[0]` vs `states[1]` direction inside each residue type, then
    scores every other type by projecting its latents on that direction (AUROC).
    A near-diagonal matrix means the code is conditional on residue identity --
    the same geometric move means different things in different types.
    """
    sub = df[df.rotamer.isin(states)]
    types, dirs, data = [], {}, {}
    for aa in sorted(sub.aa3.unique()):
        d = sub[sub.aa3 == aa]
        if len(d) < min_count or d.rotamer.nunique() < 2:
            continue
        X = d[LATENT_COLS].to_numpy(float)
        y = (d.rotamer.to_numpy() == states[0]).astype(int)
        if min(y.sum(), len(y) - y.sum()) < 25:
            continue
        types.append(aa)
        dirs[aa] = class_direction(X, y)
        data[aa] = (X, y)

    M = pd.DataFrame(index=types, columns=types, dtype=float)
    for src in types:
        for tgt in types:
            X, y = data[tgt]
            M.loc[src, tgt] = roc_auc_score(y, X @ dirs[src])
    M.index.name = "fitted_on"
    M.columns.name = "evaluated_on"
    return M


def direction_alignment(df: pd.DataFrame, states=("t", "m"), min_count=120) -> pd.DataFrame:
    """Pairwise cosine similarity between per-residue-type rotamer directions."""
    sub = df[df.rotamer.isin(states)]
    dirs = {}
    for aa in sorted(sub.aa3.unique()):
        d = sub[sub.aa3 == aa]
        y = (d.rotamer.to_numpy() == states[0]).astype(int)
        if len(d) < min_count or min(y.sum(), len(y) - y.sum()) < 25:
            continue
        dirs[aa] = class_direction(d[LATENT_COLS].to_numpy(float), y)
    keys = list(dirs)
    return pd.DataFrame([[float(dirs[a] @ dirs[b]) for b in keys] for a in keys],
                        index=keys, columns=keys)


def dimension_importance(df, target, n_repeats=8, max_rows=40000, seed=0) -> pd.DataFrame:
    """Which latent dimensions carry a property, by permutation importance.

    A gradient-boosted readout is fitted on one set of proteins and scored on
    held-out proteins; each dimension is then shuffled in turn. Pairs with
    `variance_decomposition` to say whether the dimensions that carry
    conformation are the same ones that carry identity.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.inspection import permutation_importance

    d = df[defined(df[target])]
    rng = np.random.default_rng(seed)
    if len(d) > max_rows:
        d = d.iloc[rng.choice(len(d), max_rows, replace=False)]

    pids = pd.unique(d.pid)
    test_pids = set(rng.choice(pids, max(1, len(pids) // 5), replace=False))
    te = d.pid.isin(test_pids).to_numpy()

    X = d[LATENT_COLS].to_numpy(float)
    y = d[target].to_numpy()
    clf = HistGradientBoostingClassifier(max_iter=200, random_state=seed)
    clf.fit(X[~te], y[~te])
    imp = permutation_importance(clf, X[te], y[te], n_repeats=n_repeats,
                                 random_state=seed, scoring="accuracy")
    return pd.DataFrame(dict(
        dim=range(len(LATENT_COLS)),
        importance=imp.importances_mean,
        std=imp.importances_std,
    )).assign(held_out_accuracy=clf.score(X[te], y[te]))


def neighbourhood_purity(df, label: str, k: int = 50, within_type: bool = False,
                         max_rows: int = 30000, seed: int = 0) -> pd.DataFrame:
    """Do residues sharing a property sit near each other in latent space?

    For each residue, the fraction of its k nearest latent neighbours carrying
    the same label, against the rate expected if labels were scattered at
    random. Lift > 1 means the property genuinely structures the space.

    `within_type=True` searches for neighbours only inside the same residue
    type, which asks the question that matters once identity is known: given
    the island, does the property organise position within it?
    """
    from sklearn.neighbors import NearestNeighbors

    d = df[defined(df[label])]
    rng = np.random.default_rng(seed)
    if len(d) > max_rows:
        d = d.iloc[np.sort(rng.choice(len(d), max_rows, replace=False))]

    groups = [("all", d)] if not within_type else list(d.groupby("aa3"))
    rows = []
    for name, g in groups:
        if len(g) < k + 5 or g[label].nunique() < 2:
            continue
        Z = StandardScaler().fit_transform(g[LATENT_COLS].to_numpy(float))
        y = g[label].to_numpy()
        nn = NearestNeighbors(n_neighbors=k + 1).fit(Z)
        idx = nn.kneighbors(Z, return_distance=False)[:, 1:]
        purity = (y[idx] == y[:, None]).mean()
        # chance = probability two residues drawn at random share a label
        p = pd.Series(y).value_counts(normalize=True).to_numpy()
        chance = float((p ** 2).sum())
        rows.append(dict(group=name, n=len(g), purity=float(purity),
                         chance=chance, lift=float(purity) / chance))
    return pd.DataFrame(rows)
