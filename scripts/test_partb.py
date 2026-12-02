#!/usr/bin/env python
"""Part B unit tests: the new statistics and readouts against known answers.

Same standard as `test_metrics.py`. Every case here has an answer that is
either arithmetic (a participation ratio of an isotropic spectrum is the
dimension), an identity that must hold exactly (between- plus within-scatter is
the total covariance), or a value computed by an independent code path (the
shadow chi1 of a leucine's CG slot must equal what the per-type chi machinery
returns for that same leucine).

The last kind is the one that matters most. `shadow.shadow_chi` reads slot CG
for every residue without knowing any residue's type; `laprot.features.chi_angles`
looks up CHI_ATOMS per type. They share no code, so agreeing on a real leucine
from 1UBQ establishes that the shadow readout is reading the angle it claims to.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from laprot.constants import ATOM37_INDEX as AI
from latentrot import budget as B
from latentrot import law as LW
from latentrot import payload as P
from latentrot import shadow as S
from latentrot import symmetry as SY

FAILED = []


def check(name, got, want, tol=1e-6):
    if isinstance(want, bool) or isinstance(want, str) or want is None:
        ok = got == want
    elif isinstance(want, (int, np.integer)) and not isinstance(want, bool):
        ok = int(got) == int(want)
    elif not np.isfinite(want):
        # inf is a real expected value here --- "identity never breaks" and
        # "the target is never reached" are findings, not missing data --- so
        # an exact match on the infinity (and its sign) is the right test.
        ok = (not np.isfinite(got)) and float(got) == float(want)
    else:
        ok = np.isfinite(got) and abs(float(got) - float(want)) <= tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: got {got!r}, want {want!r}")
    if not ok:
        FAILED.append(name)


def check_true(name, cond):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
    if not cond:
        FAILED.append(name)


# =================================================== T9: effective rank
print("effective rank")
check("PR of isotropic 8-dim spectrum", B.participation_ratio(np.ones(8)), 8.0)
check("PR of rank-one spectrum", B.participation_ratio([5.0, 0, 0, 0]), 1.0)
# two equal eigenvalues and six zeros -> exactly 2
check("PR of rank-two spectrum", B.participation_ratio([3.0, 3.0] + [0] * 6), 2.0)
# (4+1)^2 / (16+1) = 25/17
check("PR of [4,1]", B.participation_ratio([4.0, 1.0]), 25.0 / 17.0)
check("95% count, one dominant", B.variance_count([0.99, 0.01], 0.95), 1)
check("95% count, flat 10", B.variance_count(np.ones(10), 0.95), 10)
check("PR clips negative eigenvalues", B.participation_ratio([4.0, -1e-9]), 1.0)

print("scatter decomposition")
rng = np.random.default_rng(0)
# two well-separated isotropic clouds in 3-d
A = rng.normal(0, 1.0, (400, 3))
Bc = rng.normal(0, 1.0, (400, 3)) + np.array([10.0, 0, 0])
Z = np.vstack([A, Bc])
lab = np.array(["a"] * 400 + ["b"] * 400)
sc = B.scatter(Z, lab)
Sb = np.array(sc["S_b"])
Sw = np.array(sc["S_w"])
tot = np.cov(Z, rowvar=False, bias=True)
check("S_b + S_w == total covariance", float(np.abs(Sb + Sw - tot).max()), 0.0, 1e-9)
check("frac_between + frac_within == 1",
      sc["frac_between"] + sc["frac_within"], 1.0, 1e-9)
# separation 10 along x, unit within-variance -> between-trace ~ 25
check("between-class trace ~ (d/2)^2", float(np.trace(Sb)), 25.0, 0.6)
check("S_b is rank one for two classes", B.variance_count(
    np.linalg.eigvalsh(Sb)[::-1], 0.999), 1)

print("fiber dimension and the chi-count regression")
# construct types whose within-class clouds have participation ratio = chi count
# (plus one), so the regression must recover a slope of exactly 1.
from latentrot.constants import N_CHI_TOTAL
Zs, ts = [], []
for aa, nchi in [("GLY", 0), ("ALA", 0), ("SER", 1), ("LEU", 2),
                 ("MET", 3), ("LYS", 4)]:
    k = nchi + 1
    v = np.zeros(8)
    v[:k] = 1.0
    X = rng.normal(0, 1.0, (3000, 8)) * v
    Zs.append(X + rng.normal(0, 5, 8))
    ts += [aa] * 3000
fib = B.fiber_dimension(np.vstack(Zs), np.array(ts))
check("GLY fiber_dim ~ 1", fib["GLY"]["fiber_dim"], 1.0, 0.1)
check("LYS fiber_dim ~ 5", fib["LYS"]["fiber_dim"], 5.0, 0.2)
reg = B.chi_count_regression(fib, n_perm=2000, seed=0)
check("regression slope ~ 1", reg["slope"], 1.0, 0.05)
check("regression r2 ~ 1", reg["r2"], 1.0, 0.01)
check_true("regression permutation p is small", reg["perm_p"] < 0.01)
check("regression verdict", reg["verdict"], "consistent with fibering")
check_true("PRO excluded even when absent", reg["excluded"] == [])

print("mutual information")
# a label determined by the bin -> MI equals the label entropy (1 bit)
x = np.arange(4000) % 2
y = np.where(x == 0, "a", "b")
mi = B.mutual_information(x, y)
check("MI of a deterministic binary label", mi["mi_bits"], 1.0, 0.01)
check("label entropy of a balanced binary label", mi["label_entropy_bits"], 1.0, 1e-9)
check("normalised MI is 1 when deterministic", mi["normalised"], 1.0, 0.01)
# independent -> ~0 after bias correction, and strictly less than raw
xi = rng.integers(0, 12, 20000)
yi = rng.integers(0, 20, 20000)
mi2 = B.mutual_information(xi, yi)
check_true("MI of independent variables is near zero", mi2["mi_bits"] < 0.02)
check_true("bias correction reduces the estimate",
           mi2["mi_bits"] < mi2["mi_bits_raw"])
check("quantile_bins gives equal occupancy",
      int(np.bincount(B.quantile_bins(rng.normal(0, 1, 1200), 12)).max()), 100, 0)

print("centroid distances")
# with identity within-covariance, Mahalanobis == Euclidean
cen = np.array([[0.0] * 8, [3.0] + [0.0] * 7, [0.0, 4.0] + [0.0] * 6])
Zc = np.vstack([rng.normal(0, 1, (900, 8)) + c for c in cen])
tc = np.array(["X"] * 900 + ["Y"] * 900 + ["Z"] * 900)
cd = B.centroid_distances(Zc, tc)
D = np.array(cd["distance"])
E = np.array(cd["euclidean"])
check("Mahalanobis == Euclidean under unit pooled covariance",
      float(np.abs(D - E).max()), 0.0, 0.08)
check("distance matrix is symmetric", float(np.abs(D - D.T).max()), 0.0, 1e-9)
check("distance diagonal is zero", float(np.abs(np.diag(D)).max()), 0.0, 1e-9)

print("nearest-neighbour agreement")
# X's nearest centroid is Y (3.0) over Z (4.0); the confusion says Y too
nn = B.nearest_neighbour_agreement(cd, {"X": {"Y": 10, "Z": 1}}, top_k=2)
check("top-1 agreement when geometry matches confusion", nn["top1_agreement"], 1.0)
nn2 = B.nearest_neighbour_agreement(cd, {"X": {"Z": 10, "Y": 1}}, top_k=2)
check("top-1 fails when it should", nn2["top1_agreement"], 0.0)
check("top-k still catches it", nn2["topk_agreement"], 1.0)

print("payload accounting")
# latent built as 2 * one-hot(class) + noise: the class block must explain most
cls = rng.integers(0, 4, 4000)
oh = B.onehot(cls)
Zp = oh @ rng.normal(0, 3, (4, 8)) + rng.normal(0, 0.1, (4000, 8))
grp = rng.integers(0, 10, 4000)
pa = B.payload_accounting(Zp, grp, {"class": oh, "noise": rng.normal(0, 1, (4000, 2))},
                          order=["class", "noise"])
check_true("class block explains nearly all of the latent",
           pa["cumulative"][0]["payload_r2"] > 0.99)
check_true("a pure-noise block adds nothing",
           abs(pa["cumulative"][1]["marginal"]) < 0.01)
check("onehot has one hit per row", float(B.onehot(cls).sum(1).min()), 1.0)

# =================================================== T8: shadow readout
print("shadow chi against the independent per-type path")
from latentrot import dataset as D
from laprot.features import chi_angles
st = D.load_chain(D.download_pdb("1UBQ", "data/pdb"))
coords, mask, resname = st["coords"], st["mask"], st["resname"]
sh = S.shadow_chi(np.nan_to_num(coords))
chi = chi_angles(coords, mask, resname)
leu = [i for i in range(len(resname)) if resname[i] == "LEU"
       and mask[i, AI["CG"]] and mask[i, AI["CB"]]]
check_true("1UBQ has leucines to test", len(leu) >= 5)
d1 = max(abs(float(sh["chi1"]["CG"][i]) - float(chi[i, 0])) for i in leu)
check("shadow chi1 (CG slot) == per-type chi1 for LEU", d1, 0.0, 1e-9)
d2 = max(abs(float(sh["chi2"]["CG-CD1"][i]) - float(chi[i, 1])) for i in leu)
check("shadow chi2 (CG-CD1) == per-type chi2 for LEU", d2, 0.0, 1e-9)
val = [i for i in range(len(resname)) if resname[i] == "VAL" and mask[i, AI["CG1"]]]
d3 = max(abs(float(sh["chi1"]["CG1"][i]) - float(chi[i, 0])) for i in val)
check("shadow chi1 (CG1 slot) == per-type chi1 for VAL", d3, 0.0, 1e-9)
# the CG slot of a VAL is a shadow: it is NOT the same angle as CG1
check_true("a VAL's CG shadow differs from its real CG1 chi1",
           abs(float(SY.__dict__ and sh["chi1"]["CG"][val[0]])
               - float(chi[val[0], 0])) > 1.0)

print("shadow radii and the gamma diagnostic")
rad = S.gamma_radii(np.nan_to_num(coords))
# a real leucine's CB-CG bond is ~1.52 A
check("native LEU CB-CG radius", float(np.mean([rad["CG"][i] for i in leu])),
      1.52, 0.05)
diag = S.radius_diagnostic({k: v[leu] for k, v in rad.items()})
check_true("CG vs SG is resolvable", diag["pairs"]["CG|SG"]["resolvable"])
check_true("CG vs CG1 is NOT resolvable",
           not diag["pairs"]["CG|CG1"]["resolvable"])

print("agreement statistics")
# four slots all reporting the same angle -> zero spread, verdict type-agnostic
same = {f"s{k}": np.full(50, 37.0) for k in range(4)}
ag = S.agreement(same)
check("circular SD of identical angles", ag["median_circ_sd"], 0.0, 1e-9)
check("verdict for perfect agreement", ag["verdict"], "type-agnostic")
check("fraction below the line", ag["frac_below_line"], 1.0)
# two slots 180 deg apart -> maximal disagreement
opp = {"a": np.zeros(50), "b": np.full(50, 180.0)}
ag2 = S.agreement(opp)
check("verdict for anti-aligned slots", ag2["verdict"], "type-conditional")
check_true("anti-aligned spread is large", ag2["median_circ_sd"] > 100)
off = S.pairwise_slot_offsets({"a": np.linspace(-170, 170, 200),
                               "b": np.linspace(-170, 170, 200) + 30.0})
check("constant offset is recovered", off["a|b"]["circ_mean"], -30.0, 1e-6)
check("constant offset has zero spread", off["a|b"]["circ_sd"], 0.0, 1e-6)

# =================================================== T12: symmetry
print("symmetry swaps")
phe = [i for i in range(len(resname)) if resname[i] == "PHE"][0]
pairs = SY.SYMMETRIC_SWAPS["PHE"]
check_true("1UBQ PHE is swappable", SY.swappable(mask, phe, pairs))
c2, m2 = SY.apply_swap(coords, mask, phe, pairs)
check("swap moves CD1 to CD2's position",
      float(np.abs(c2[phe, AI["CD1"]] - coords[phe, AI["CD2"]]).max()), 0.0, 1e-12)
c3, _ = SY.apply_swap(c2, m2, phe, pairs)
check("swapping twice is the identity",
      float(np.abs(c3 - coords)[np.isfinite(coords)].max()), 0.0, 1e-12)
check("swap touches no other residue",
      float(np.abs(np.nan_to_num(c2)[:phe] - np.nan_to_num(coords)[:phe]).max()),
      0.0, 1e-12)
check("displacement of an identical latent is zero",
      SY.displacement(np.ones(8), np.ones(8))["swap_displacement"], 0.0)
check("displacement is relative to ||z||",
      SY.displacement(np.array([3.0, 4.0] + [0] * 6),
                      np.array([3.0, 4.0 + 5.0] + [0] * 6))["swap_displacement"],
      1.0)
check("prochiral swaps are not listed as symmetric",
      "LEU" in SY.SYMMETRIC_SWAPS, False)
check_true("LEU is listed as a prochiral positive control",
           any(k == "asymmetric_prochiral" for k, _ in SY.swap_kinds("LEU")))
check_true("GLY has no swaps", SY.swap_kinds("GLY") == [])

print("degenerate chi folding")
check("PHE chi2 of 170 folds to -10",
      float(SY.canonicalise_chi("PHE", np.array([[60.0, 170.0, 0, 0]]))[0, 1]),
      -10.0, 1e-9)
check("folding PHE chi2 is idempotent",
      float(SY.canonicalise_chi("PHE", SY.canonicalise_chi(
          "PHE", np.array([[60.0, 170.0, 0, 0]])))[0, 1]), -10.0, 1e-9)
check("folding is a no-op for LEU",
      float(SY.canonicalise_chi("LEU", np.array([[60.0, 170.0, 0, 0]]))[0, 1]),
      170.0, 1e-9)
check("LEU rotamer change is never a degenerate relabel",
      SY.degenerate_equivalent("LEU", "mt", "tp", [-65, 175, 0, 0],
                               [-177, 65, 0, 0]), False)
check("PHE +170/-10 IS a degenerate relabel",
      SY.degenerate_equivalent("PHE", "m-85", "m-85b", [-85, 170, 0, 0],
                               [-85, -10, 0, 0]), True)

print("variance along a direction")
v = np.zeros(8)
v[0] = 1.0
Zv = rng.normal(0, 1, (5000, 8))
Zv[:, 0] *= 3.0
va = SY.variance_along(Zv, v)
# var along x is 9, total is 9 + 7 = 16
check("fraction of variance along x", va["fraction"], 9.0 / 16.0, 0.03)
check("isotropic expectation is 1/8", va["isotropic_expectation"], 0.125)

# =================================================== T10: the law
print("the steerability law")
check("alpha_break is margin over |gradient|", LW.alpha_break(16.0, -4.0), 4.0)
check("a margin-increasing gradient never breaks",
      LW.alpha_break(16.0, +4.0), float("inf"))
check("a zero gradient never breaks", LW.alpha_break(16.0, 0.0), float("inf"))
lw = LW.law(2.0, 4.0)
check("steerable when reach < break", lw["predicted_steerable"], True)
check("law ratio", lw["ratio"], 0.5)
check("not steerable when reach > break",
      LW.law(6.0, 4.0)["predicted_steerable"], False)
ar = LW.alpha_reach(np.array([[0.0]] * 50 + [[4.0]] * 50),
                    np.array(["a"] * 50 + ["b"] * 50), "a", "b",
                    np.array([1.0]), 2.0)
check("alpha_reach is gap over scale", ar["alpha_reach"], 2.0)
check("alpha_reach_half is half of it", ar["alpha_reach_half"], 1.0)

print("observed break and reach interpolation")
import pandas as pd
# retention 1.0 at alpha 2, 0.0 at alpha 4 -> crosses 0.5 at exactly 3
df = pd.DataFrame(dict(alpha=[0.0, 2.0, 4.0],
                       identity_kept=[1.0, 1.0, 0.0],
                       reached_target=[0.0, 0.0, 1.0]))
check("observed_break interpolates to the midpoint",
      LW.observed_break(df), 3.0, 1e-9)
check("observed_reach interpolates to the midpoint",
      LW.observed_reach(df), 3.0, 1e-9)
never = pd.DataFrame(dict(alpha=[1.0, 2.0], identity_kept=[1.0, 1.0],
                          reached_target=[0.0, 0.0]))
check("identity that never breaks gives inf",
      LW.observed_break(never), float("inf"))
check("a target never reached gives inf",
      LW.observed_reach(never), float("inf"))
cal = LW.calibrate([dict(alpha_break_pred=x, alpha_break_obs=2 * x + 1)
                    for x in (1.0, 2.0, 3.0, 4.0)])
check("calibration recovers the slope", cal["slope"], 2.0, 1e-9)
check("calibration recovers the intercept", cal["intercept"], 1.0, 1e-9)
check("calibration r2 of an exact line", cal["r2"], 1.0, 1e-9)
sc2 = LW.score([dict(alpha_break_pred=x, alpha_break_obs=2 * x + 1)
                for x in (5.0, 6.0)], cal=cal)
check("out-of-sample r2 about the 1:1 line after calibration",
      sc2["r2_about_identity"], 1.0, 1e-6)

# =================================================== T11: payload
print("payload shares")
check("share is 1 when the ablation costs everything", P.share(1.0, 3.0, 3.0), 1.0)
check("share is 0 when the ablation costs nothing", P.share(1.0, 1.0, 3.0), 0.0)
check("share is a half at the midpoint", P.share(1.0, 2.0, 3.0), 0.5)
check_true("share is NaN when destroying the latent does not hurt",
           not np.isfinite(P.share(1.0, 1.0, 1.0)))
cp = P.circular_probe(np.repeat(np.arange(400)[:, None], 8, 1) % 7,
                      (np.arange(400) % 7) * 40.0, np.arange(400) % 8)
check_true("a recoverable angle beats the circular-mean baseline", cp["skill"] > 0.5)
noise = rng.normal(0, 1, (400, 8))
cp2 = P.circular_probe(noise, rng.uniform(-180, 180, 400), np.arange(400) % 8)
check_true("an unrecoverable angle has no skill", cp2["skill"] < 0.15)
res = P.marginal_resampler(np.array([[5.0] * 8] * 20))
check("marginal resampler draws from the column", float(res(0, 1)[0]), 5.0)

print()
if FAILED:
    print(f"FAILED ({len(FAILED)}): " + ", ".join(FAILED))
    raise SystemExit(1)
print("all Part B unit tests passed")
