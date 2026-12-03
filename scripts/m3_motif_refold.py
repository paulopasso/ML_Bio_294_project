#!/usr/bin/env python
"""The pre-registered success criterion for LD4 motif scaffolding.

Implements La-Proteina's own criterion (arXiv:2507.09466 v2, Appendix F.3)
and its stricter refolded variant (Appendix F.4), per PREREG-motif.md:

  C1  motif sequence recovery  == 100%
  C2  motif CA RMSD            <  1.0 A
  C3  motif all-atom RMSD      <  2.0 A
  C4  whole-protein all-atom scRMSD < 2.0 A

All four conjunctive, per sample. C2/C3 are computed TWICE -- on the
generated backbone ("direct", Table 3) and on the ESMFold structure
("refolded", Table 5). C4 is identical in both, so the refolded protocol
costs NO extra folding: one ESMFold call per sample either way.

THREE THINGS THIS CRITERION IS NOT, each a live confusion in this project:

* **ProteinMPNN plays no part.** Upstream's motif success uses the model's
  OWN co-generated sequence (Appendix D.1 co-designability). So there is no
  sequence-sampling budget to match and no best-of-8. Our LD1-era arms used
  MPNN; those numbers are a different quantity under a different name.
* **No scTM and no pLDDT gate.** The paper uses neither for motif success
  ("our co-designability filter does not use a pLDDT cutoff"). This
  project's U1/U2 gates do not apply here. pLDDT is recorded, not gated.
* **all-atom RMSD is the gate, not CA scRMSD.** `a2_refold.designability`
  returns CA-only scRMSD, which is upstream's separate *designability*
  metric. `allatom_rmsd` is the co-designability one. Conflating them is the
  error this script exists to avoid.

Atom correspondence is only meaningful because the folded and generated
sequences are IDENTICAL by construction -- we fold the model's own sequence
-- so atom37 slot k denotes the same atom on both sides. That assumption is
asserted, not trusted.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import motif_env                                              # noqa: E402
motif_env.setup()

import a2_refold as R                                         # noqa: E402

OUT = REPO / "results" / "motif"
C2_CUT, C3_CUT, C4_CUT = 1.0, 2.0, 2.0


def one_letter(aat):
    from transformers.models.esm.openfold_utils import residue_constants as rc
    a = np.clip(np.asarray(aat).astype(int), 0, 20)
    return "".join(rc.restypes[i] if i < 20 else "X" for i in a)


def motif_rmsds(coords, cmask, xmot, mmask, midx):
    """(ca, all_atom) motif RMSD of `coords` against the motif target.

    `cmask` is the atom mask of `coords`. Upstream intersects the structure's
    atom mask with the motif mask (evaluate.py:270, designability.py:463);
    without that, a slot absent from the structure is compared against a
    zero-filled coordinate and silently inflates the RMSD.
    """
    from proteinfoundation.metrics.designability import rmsd_metric
    import torch
    m = torch.from_numpy(np.asarray(mmask) & np.asarray(cmask)).bool()
    c = torch.from_numpy(np.asarray(coords, dtype=np.float32))
    t = torch.from_numpy(np.asarray(xmot, dtype=np.float32))
    out = {}
    for name, mode in (("ca", "ca"), ("aa", "all_atom")):
        need = [1] if mode == "ca" else None
        if need is not None and int(m[:, need][midx].sum()) == 0:
            raise RuntimeError(f"mode={mode} selects zero atoms")
        v = float(rmsd_metric(c, t, mask_atom_37=m, mode=mode, align=True,
                              residue_indices=list(midx)))
        if not np.isfinite(v):
            raise RuntimeError(f"mode={mode} gave non-finite RMSD {v!r}")
        out[name] = v
    return out["ca"], out["aa"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="m1_*.npz")
    ap.add_argument("--out", default="results/m3_motif_success.parquet")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-lock", action="store_true")
    a = ap.parse_args()

    files = sorted(OUT.glob(a.glob))
    if not files:
        raise SystemExit(f"no files matching {OUT}/{a.glob}")

    slot = None if a.no_lock else R.acquire_lock(agent_id="m3", slots=("a",))
    try:
        R.load_model()
        rows = []
        done = 0
        for f in files:
            z = dict(np.load(f, allow_pickle=True))
            prov = {}
            if "_provenance" in z:
                try:
                    prov = eval(z["_provenance"][0])
                except Exception:
                    prov = {}
            keys = sorted({k.rsplit("|", 1)[0] for k in z if "|coords" in k})
            for k in keys:
                if a.limit is not None and done >= a.limit:
                    break
                gen = z[f"{k}|coords"].astype(np.float64)        # (L,37,3) ANG
                aat = z[f"{k}|aatype"]
                xmot = z[f"{k}|x_motif"].astype(np.float64) * 10.0   # nm->ANG
                mmask = z[f"{k}|motif_mask"].astype(bool)
                midx = z[f"{k}|motif_idx"].tolist()
                smot = z[f"{k}|seq_motif"]
                gmask = R.ref_atom37_mask(aat)
                seq = one_letter(aat)

                # ---- C1 motif sequence recovery -----------------------
                rec = float(np.mean(np.asarray(aat)[midx]
                                    == np.asarray(smot)[midx]))

                # ---- C2/C3 DIRECT, on the generated backbone ----------
                d_ca, d_aa = motif_rmsds(gen, gmask, xmot, mmask, midx)

                # ---- fold the model's OWN sequence --------------------
                pr = R.refold(seq)
                pc = np.asarray(pr["atom_coords"], dtype=np.float64)
                pm = np.asarray(pr["atom_mask"], dtype=bool)
                ao = list(pr["atom_order"])
                from transformers.models.esm.openfold_utils import (
                    residue_constants as rc)
                assert ao == list(rc.atom_types), (
                    "ESMFold atom order is not atom37; motif slots would be "
                    f"misindexed (got {ao[:5]}...)")
                assert len(seq) == pc.shape[0] == gen.shape[0], (
                    "length mismatch between generated and folded structure")

                # ---- C2/C3 REFOLDED, on the ESMFold structure ---------
                r_ca, r_aa = motif_rmsds(pc, pm, xmot, mmask, midx)

                # ---- C4 whole-protein all-atom scRMSD ----------------
                sc, nsc = R.allatom_rmsd(pc, pm, gen, gmask)

                c1 = rec == 1.0
                c4 = sc is not None and sc < C4_CUT
                rows.append(dict(
                    file=f.name, key=k, task=prov.get("task"),
                    arm=prov.get("arm"), seed=prov.get("seed"),
                    L=int(z[f"{k}|L"]), n_motif_res=len(midx),
                    motif_seq_rec=rec,
                    motif_ca_direct=d_ca, motif_aa_direct=d_aa,
                    motif_ca_refold=r_ca, motif_aa_refold=r_aa,
                    scrmsd_allatom=sc, n_scrmsd_atoms=nsc,
                    plddt_mean=float(pr["plddt_mean"]),
                    seconds=float(pr["seconds"]),
                    C1=c1, C4=c4,
                    success_direct=bool(c1 and d_ca < C2_CUT
                                        and d_aa < C3_CUT and c4),
                    success_refold=bool(c1 and r_ca < C2_CUT
                                        and r_aa < C3_CUT and c4),
                ))
                done += 1
                r0 = rows[-1]
                print(f"[m3] {r0['task']} {r0['arm']} {k.rsplit('|',1)[-1]} "
                      f"L={r0['L']} rec={rec:.2f} "
                      f"direct ca/aa {d_ca:.3f}/{d_aa:.3f}  "
                      f"refold ca/aa {r_ca:.3f}/{r_aa:.3f}  "
                      f"scRMSD {sc if sc is None else round(sc,3)}  "
                      f"-> D={r0['success_direct']} R={r0['success_refold']} "
                      f"({r0['seconds']:.0f}s)", flush=True)
    finally:
        if slot is not None:
            R.release_lock(slot)

    d = pd.DataFrame(rows)
    dest = REPO / a.out
    if dest.exists():
        old = pd.read_parquet(dest)
        d = pd.concat([old, d], ignore_index=True).drop_duplicates(
            ["file", "key"], keep="last")
    d.to_parquet(dest, index=False)
    print(f"\nwrote {dest}  ({len(d)} rows)\n")
    g = d.groupby(["task", "arm"]).agg(
        n=("key", "size"),
        seq_rec=("motif_seq_rec", "mean"),
        ca_refold=("motif_ca_refold", "median"),
        aa_refold=("motif_aa_refold", "median"),
        scrmsd=("scrmsd_allatom", "median"),
        succ_direct=("success_direct", "mean"),
        succ_refold=("success_refold", "mean"))
    print("PRE-REGISTERED CRITERION (primary = success_refold)")
    print(g.to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
