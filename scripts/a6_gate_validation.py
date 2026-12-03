#!/usr/bin/env python
"""AGENT 6 / do validity gates V1, V2 and V4 reject REAL proteins?

V3 and V6 both failed the same way: calibrated against generated output rather
than against real structures, so they rejected natural proteins and biased
against any arm moving toward nature. V1, V2 and V4 have not been tested that
way. This does it, independently of Agent 5.

  V1  CA-CA consecutive distance: mean in [3.75, 3.85], sd <= 0.10 A
  V2  non-bonded heavy-atom pairs < 2.2 A per residue, excluding |i-j| <= 1
  V4  mean RSA in [0.20, 0.45]

For each gate: the fraction of real proteins rejected, the CAUSE of each
rejection (genuine pathology vs miscalibration), and a corrected bound with
its calibration data.

Two specific suspicions, stated before measuring:
  S1 V1 will fail on crystals for the SAME reason V6 did -- an unobserved loop
     puts two sequential CA atoms 10+ A apart in file order, and one such
     junction drags both the mean and the sd while every real peptide bond in
     the structure is ideal. If so the fix is a break cut, not a wider bound.
  S2 V2 counts DISULFIDE bonds as clashes. An SG-SG bond is 2.05 A and its
     residues are far apart in sequence, so it passes the |i-j| <= 1 filter
     and lands under the 2.2 A cut. Every disulfide-bonded crystal structure
     therefore carries a false clash.

And a question rather than a suspicion: does V4 discriminate anything that
V1-V3 do not already catch? Answered with a pathology battery whose correct
verdicts are known in advance.

    .venv/bin/python scripts/a6_gate_validation.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import a6_lib as L  # noqa: E402

RES = Path("results")
BREAK = 4.5          # a CA-CA step above this is a chain break, not a bond
CLASH = 2.2


def ca_trace(st):
    return np.array([at["CA"] for at in st["atoms"]], float)


def heavy(st):
    """(natoms,3) coords and (natoms,) residue index and atom names."""
    xyz, ri, nm = [], [], []
    for i, at in enumerate(st["atoms"]):
        for a, p in at.items():
            xyz.append(p); ri.append(i); nm.append(a)
    return np.array(xyz, float), np.array(ri), np.array(nm, dtype=object)


def gate_metrics(st):
    ca = ca_trace(st)
    d = np.linalg.norm(np.diff(ca, axis=0), axis=-1)
    ok = d <= BREAK
    X, ri, nm = heavy(st)
    D = np.linalg.norm(X[:, None] - X[None], axis=-1)
    np.fill_diagonal(D, 9e9)
    adj = np.abs(ri[:, None] - ri[None]) <= 1
    close = (D < CLASH) & ~adj
    # which of those are plausible SG-SG disulfides?
    issg = (nm == "SG")
    sgsg = close & issg[:, None] & issg[None]
    n = len(st["names"])
    out = dict(
        L=n, n_breaks=int((~ok).sum()), max_step=float(d.max()),
        ca_mean=float(d.mean()), ca_sd=float(d.std()),
        ca_mean_nb=float(d[ok].mean()), ca_sd_nb=float(d[ok].std()),
        clash=float(close.sum() / 2 / n),
        clash_nosg=float((close & ~sgsg).sum() / 2 / n),
        n_disulf=int(sgsg.sum() / 2),
        clash28=float((((D < 2.8) & ~adj)).sum() / 2 / n),
        clash30=float((((D < 3.0) & ~adj)).sum() / 2 / n),
        rg_norm=float(np.sqrt(((ca - ca.mean(0)) ** 2).sum(1).mean()) / n ** 0.38),
    )
    out["mean_rsa"] = float(L.rsa_of(st)[1].mean())
    return out


def collect():
    rows = []
    for arm, src, pl in (("crystal", "data/crystal", None),
                         ("afdb", "data/structures", 80.0)):
        n = 0
        for p in sorted(Path(src).glob("*.pdb")):
            if n >= 90:
                break
            st = L.read_pdb(p)
            if st is None or not 40 <= len(st["names"]) <= 320:
                continue
            if pl is not None:
                b = [float(l[60:66]) for l in p.read_text().splitlines()
                     if l.startswith("ATOM") and l[12:16].strip() == "CA"]
                if not b or np.mean(b) < pl:
                    continue
            rows.append(dict(arm=arm, tag=p.stem, **gate_metrics(st)))
            n += 1
            if n % 30 == 0:
                print(f"  {arm} {n}", flush=True)
    from laprot import knob
    for s in knob.load_bank(RES / "knob_samples.npz"):
        rows.append(dict(arm="generated", tag=s["tag"],
                         **gate_metrics(L.from_atom37(s["X"], s["aa"]))))
    return pd.DataFrame(rows)


def main() -> None:
    out = RES / "a6_gate_validation.parquet"
    if out.exists():
        df = pd.read_parquet(out)
        print(f"reusing {out}: {len(df)} proteins")
    else:
        df = collect()
        df.to_parquet(out, index=False)
        print(f"\nwrote {out}: {len(df)} proteins")
    nat = df[df.arm != "generated"]

    print("\n" + "=" * 74)
    print("V1  CA-CA consecutive: mean in [3.75, 3.85], sd <= 0.10 A")
    print("=" * 74)
    for arm, g in df.groupby("arm"):
        v1m = g.ca_mean.between(3.75, 3.85)
        v1s = g.ca_sd <= 0.10
        print(f"  {arm:10s} n={len(g):3d}  AS WRITTEN, per protein: "
              f"reject {100*(~(v1m & v1s)).mean():5.1f}%  "
              f"(mean out {100*(~v1m).mean():5.1f}%, sd out {100*(~v1s).mean():5.1f}%)")
        print(f"             arm-mean ca_mean {g.ca_mean.mean():.4f} "
              f"sd {g.ca_sd.mean():.4f} -> arm-level "
              f"{'PASS' if 3.75 <= g.ca_mean.mean() <= 3.85 and g.ca_sd.mean() <= 0.10 else 'FAIL'}")
    print("\n  CAUSE: chain breaks. Excluding steps > 4.5 A (a break, not a bond):")
    for arm, g in df.groupby("arm"):
        v = g.ca_mean_nb.between(3.75, 3.85) & (g.ca_sd_nb <= 0.10)
        print(f"  {arm:10s} reject {100*(~v).mean():5.1f}%   "
              f"ca_mean_nb {g.ca_mean_nb.mean():.4f} sd_nb {g.ca_sd_nb.mean():.4f}  "
              f"proteins with >=1 break: {100*(g.n_breaks>0).mean():5.1f}%  "
              f"max step seen {g.max_step.max():6.1f} A")
    bad = nat[~(nat.ca_mean.between(3.75, 3.85) & (nat.ca_sd <= 0.10))]
    print(f"\n  the {len(bad)} real proteins V1 rejects as written, worst 8 "
          f"by max CA-CA step:")
    for _, r in bad.nlargest(8, "max_step").iterrows():
        print(f"    {r.tag:12s} {r.arm:8s} L={int(r.L):3d} breaks={int(r.n_breaks)} "
              f"max step {r.max_step:6.2f} A | as written mean {r.ca_mean:.3f} "
              f"sd {r.ca_sd:.3f} | break-excluded mean {r.ca_mean_nb:.3f} "
              f"sd {r.ca_sd_nb:.3f}")
    q = nat.ca_mean_nb
    print(f"\n  CALIBRATION on real proteins, break-excluded: ca_mean "
          f"p0.5={q.quantile(.005):.4f} p1={q.quantile(.01):.4f} "
          f"p50={q.median():.4f} p99={q.quantile(.99):.4f} "
          f"p99.5={q.quantile(.995):.4f}  min {q.min():.4f} max {q.max():.4f}")
    s = nat.ca_sd_nb
    print(f"  {'':44s} ca_sd  p50={s.median():.4f} p95={s.quantile(.95):.4f} "
          f"p99={s.quantile(.99):.4f}  max {s.max():.4f}")

    print("\n" + "=" * 74)
    print("V2  clashes <= 0.10 per residue, heavy atoms < 2.2 A, |i-j| > 1")
    print("=" * 74)
    for arm, g in df.groupby("arm"):
        print(f"  {arm:10s} per-protein reject {100*(g.clash>0.10).mean():5.1f}%"
              f"   arm mean {g.clash.mean():.4f}  p95 {g.clash.quantile(.95):.4f}"
              f"  max {g.clash.max():.4f}")
    print("\n  S2: are those 'clashes' disulfide bonds?")
    for arm, g in df.groupby("arm"):
        tot = g.clash.sum(); sg = (g.clash - g.clash_nosg).sum()
        print(f"  {arm:10s} proteins with >=1 SG-SG pair under 2.2 A: "
              f"{100*(g.n_disulf>0).mean():5.1f}%   total SG-SG pairs "
              f"{int(g.n_disulf.sum()):4d}   share of all counted clashes "
              f"{100*sg/max(tot,1e-9):5.1f}%")
    print("\n  V2 after excluding SG-SG pairs:")
    for arm, g in df.groupby("arm"):
        print(f"  {arm:10s} reject {100*(g.clash_nosg>0.10).mean():5.1f}%   "
              f"arm mean {g.clash_nosg.mean():.4f}")
    print("\n  is 2.2 A measuring steric overlap at all?  (C-C vdW contact "
          "is ~3.4 A)")
    for arm, g in df.groupby("arm"):
        print(f"  {arm:10s} per-residue pairs <2.2 A {g.clash.mean():.4f}   "
              f"<2.8 A {g.clash28.mean():.4f}   <3.0 A {g.clash30.mean():.4f}")

    print("\n" + "=" * 74)
    print("V4  mean RSA in [0.20, 0.45]")
    print("=" * 74)
    for arm, g in df.groupby("arm"):
        print(f"  {arm:10s} per-protein reject {100*(~g.mean_rsa.between(0.20,0.45)).mean():5.1f}%"
              f"  (below {100*(g.mean_rsa<0.20).mean():4.1f}%, above "
              f"{100*(g.mean_rsa>0.45).mean():4.1f}%)   arm mean "
              f"{g.mean_rsa.mean():.4f}  range [{g.mean_rsa.min():.3f}, "
              f"{g.mean_rsa.max():.3f}]")
    print("\n  mean RSA is a surface-to-volume ratio, so it depends on CHAIN "
          "LENGTH:")
    for arm, g in df.groupby("arm"):
        print(f"  {arm:10s} Pearson(L, mean RSA) = "
              f"{np.corrcoef(g.L, g.mean_rsa)[0,1]:+.3f}   "
              f"Pearson(Rg/L^0.38, mean RSA) = "
              f"{np.corrcoef(g.rg_norm, g.mean_rsa)[0,1]:+.3f}")
    sm = nat[nat.L <= 80]; lg = nat[nat.L >= 200]
    print(f"  real proteins L<=80  (n={len(sm)}): mean RSA {sm.mean_rsa.mean():.4f}"
          f"  reject {100*(~sm.mean_rsa.between(0.20,0.45)).mean():.1f}%")
    print(f"  real proteins L>=200 (n={len(lg)}): mean RSA {lg.mean_rsa.mean():.4f}"
          f"  reject {100*(~lg.mean_rsa.between(0.20,0.45)).mean():.1f}%")
    r = nat.mean_rsa
    print(f"  CALIBRATION on real proteins: p0.5={r.quantile(.005):.4f} "
          f"p1={r.quantile(.01):.4f} p50={r.median():.4f} "
          f"p99={r.quantile(.99):.4f} p99.5={r.quantile(.995):.4f}")

    print("\n" + "=" * 74)
    print("Does V4 catch anything V1-V3 miss?  Pathology battery, correct")
    print("verdicts fixed in advance (all five MUST be rejected by SOMETHING)")
    print("=" * 74)
    sts = []
    for p in sorted(Path("data/crystal").glob("*.pdb"))[:12]:
        st = L.read_pdb(p)
        if st is not None and 60 <= len(st["names"]) <= 200:
            sts.append(st)
        if len(sts) >= 6:
            break
    rng = np.random.default_rng(0)

    def scale(st, f):
        c = np.mean([v for at in st["atoms"] for v in at.values()], axis=0)
        return dict(st, atoms=[{k: tuple(c + f * (np.array(v) - c))
                                for k, v in at.items()} for at in st["atoms"]])

    def jitter(st, s):
        return dict(st, atoms=[{k: tuple(np.array(v) + rng.normal(0, s, 3))
                                for k, v in at.items()} for at in st["atoms"]])

    def reverse_ca(st):
        """Same atoms, residue ORDER reversed: a non-protein connectivity."""
        return dict(st, names=st["names"][::-1], atoms=st["atoms"][::-1])

    cases = [("native (must PASS)", lambda s: s),
             ("inflated 1.5x", lambda s: scale(s, 1.5)),
             ("collapsed 0.75x", lambda s: scale(s, 0.75)),
             ("coords jittered 1.5 A", lambda s: jitter(s, 1.5)),
             ("residue order shuffled", lambda s: dict(
                 s, names=s["names"][rng.permutation(len(s["names"]))],
                 atoms=[s["atoms"][i] for i in
                        rng.permutation(len(s["atoms"]))])),
             ("chain reversed", reverse_ca)]
    print(f"  {'case':26s} {'V1':>6s} {'V2':>6s} {'V3':>6s} {'V4':>6s} "
          f"{'caught by':>24s}")
    rows = []
    for nm, fn in cases:
        v = {k: 0 for k in "1234"}
        for st in sts:
            m = gate_metrics(fn(st))
            if not (3.75 <= m["ca_mean_nb"] <= 3.85 and m["ca_sd_nb"] <= 0.10):
                v["1"] += 1
            if m["clash_nosg"] > 0.10:
                v["2"] += 1
            if not 1.90 <= m["rg_norm"] <= 3.00:
                v["3"] += 1
            if not 0.20 <= m["mean_rsa"] <= 0.45:
                v["4"] += 1
        hit = [g for g in "1234" if v[g] > len(sts) // 2]
        print(f"  {nm:26s} " + " ".join(f"{v[g]:2d}/{len(sts):<3d}"
                                        for g in "1234")
              + f" {('V' + ', V'.join(hit)) if hit else 'NOTHING':>24s}")
        rows.append(dict(case=nm, **{f"V{g}": v[g] for g in "1234"},
                         n=len(sts)))
    pd.DataFrame(rows).to_parquet(RES / "a6_gate_battery.parquet", index=False)
    print(f"\nwrote {RES / 'a6_gate_battery.parquet'}")


if __name__ == "__main__":
    main()
