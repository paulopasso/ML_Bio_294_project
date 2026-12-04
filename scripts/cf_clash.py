"""Full-structure clash and contact counts, vectorised, no blind spots.

The first Phase B attempt penalised a STRIDED subset of residues (every 4th)
as a "cheap proxy". That left 74% of the structure unpenalised, and the greedy
rotamer search found the hole: it drove surf_ratio to 1.4 (natural is ~0.6)
while the reported clash metric went from 0.034 to 0.99. The run was invalid.

The lesson is specific: a search objective must be evaluated on the SAME
quantity the report will show, over the WHOLE structure. These functions do
that, and they match `a4_projection.geom`'s definitions exactly:

    clash = #{atom pairs < 2.2 A, |i-j| > 1} / 2 / L
    near  = #{atom pairs < 3.0 A, |i-j| > 1} / 2 / L
"""
import numpy as np


def atom_table(X, am):
    """-> (coords of present atoms, their residue index)."""
    ri = np.repeat(np.arange(len(am)), am.sum(1))
    return X[am], ri


def clash_near(X, am, cut_clash=2.2, cut_near=3.0):
    """Both counts in one pass, over every atom pair in the structure."""
    P, ri = atom_table(np.asarray(X, float), np.asarray(am, bool))
    L = len(am)
    if len(P) < 2:
        return 0.0, 0.0
    D = np.linalg.norm(P[:, None] - P[None], axis=-1)
    adj = np.abs(ri[:, None] - ri[None]) <= 1
    np.fill_diagonal(D, 1e9)
    bad = (~adj) & (D < cut_clash)
    nr = (~adj) & (D < cut_near)
    return float(bad.sum() / 2 / L), float(nr.sum() / 2 / L)


def clash_only(X, am, cut=2.2):
    return clash_near(X, am, cut_clash=cut, cut_near=cut)[0]
