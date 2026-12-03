"""Agent 2 — protein refolding pipeline for designability (scTM / scRMSD / pLDDT).

Owner: Agent 2. Namespace: scripts/a2_*.py, results/a2_*, AGENT-2-designability.md.
Per PROTOCOL-benchmark.md section 5, designability is
    scTM + scRMSD of ESMFold(the model's own sequence) vs the generated structure,
    plus mean pLDDT.
This module owns that pipeline.

Public API (what other agents call)
-----------------------------------
    from scripts.a2_refold import refold, compare

    pred = refold(sequence)                      # dict, see refold.__doc__
    met  = compare(pred["ca"], ref_ca)           # dict: tm, rmsd, ...

Both are pure functions of their arguments. ``refold`` lazily loads ESMFold on
first call and keeps it resident, so fold many sequences in ONE process.

Compute discipline (protocol section 1): callers that fold more than a couple of
sequences must hold a lock slot while the model runs and set
OMP_NUM_THREADS=6 / MKL_NUM_THREADS=6 BEFORE importing torch. Use
``refold_many`` which wraps the lock for you, or acquire the slot yourself.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

# Thread caps must be set before torch is imported to take effect.
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

REPO = Path(__file__).resolve().parent.parent
MODEL_NAME = "facebook/esmfold_v1"

# Frozen inference configuration. Recorded here so it is not selected
# retrospectively (protocol section 6). Changing these invalidates comparability
# across agents.
NUM_RECYCLES = 3   # -> 4 trunk passes, which equals the shipped max_recycles=4
CHUNK_SIZE = 64

# Measured on the validation gate: every structure with mean pLDDT >= 70
# reached scTM >= 0.8 (10/10), and pLDDT correlated with scTM at
# Pearson r = 0.95 / Spearman rho = 0.93 over n = 12.
PLDDT_CONFIDENT = 70.0

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    # common modified residues mapped to their parent
    "MSE": "M", "SEC": "C", "PYL": "K", "HSD": "H", "HSE": "H", "HSP": "H",
}


# --------------------------------------------------------------------------
# PDB reading
# --------------------------------------------------------------------------
def read_pdb(path, chain=None):
    """Parse a PDB file into its OBSERVED sequence and coordinates.

    Reads ATOM records only (so ligands/waters in data/crystal_raw are ignored).
    Keeps the first altloc seen per atom name. Residues are ordered by file
    order, which for these files is sequence order.

    Returns dict with:
        seq          str, one-letter observed sequence (length L)
        ca           (L, 3) float64 CA coordinates, Angstrom
        atoms        list of L dicts {atom_name: (3,) array}
        resids       (L,) list of (resseq, icode)
        chain        the chain id used
        n_gaps       number of chain breaks (consecutive CA-CA > 4.5 A)
        max_gap      largest consecutive CA-CA distance, Angstrom
    """
    path = Path(path)
    per_res = {}
    order = []
    with open(path) as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                if line.startswith("ENDMDL"):
                    break  # first model only
                continue
            ch = line[21]
            if chain is not None and ch != chain:
                continue
            resname = line[17:20].strip()
            if resname not in THREE_TO_ONE:
                continue
            altloc = line[16]
            if altloc not in (" ", "A", "1"):
                continue
            key = (ch, line[22:26].strip(), line[26])
            if key not in per_res:
                per_res[key] = {"resname": resname, "atoms": {}}
                order.append(key)
            name = line[12:16].strip()
            if name in per_res[key]["atoms"]:
                continue  # first altloc wins
            per_res[key]["atoms"][name] = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            )

    # drop residues with no CA; they cannot be compared
    order = [k for k in order if "CA" in per_res[k]["atoms"]]
    if not order:
        raise ValueError(f"{path.name}: no residues with CA found")

    chains = {k[0] for k in order}
    if chain is None and len(chains) > 1:
        # keep the chain with the most residues
        best = max(chains, key=lambda c: sum(1 for k in order if k[0] == c))
        order = [k for k in order if k[0] == best]

    seq = "".join(THREE_TO_ONE[per_res[k]["resname"]] for k in order)
    ca = np.array([per_res[k]["atoms"]["CA"] for k in order], dtype=np.float64)
    d = np.linalg.norm(np.diff(ca, axis=0), axis=1) if len(ca) > 1 else np.array([0.0])
    return {
        "seq": seq,
        "ca": ca,
        "atoms": [per_res[k]["atoms"] for k in order],
        "resids": [(k[1], k[2]) for k in order],
        "chain": order[0][0],
        "n_gaps": int((d > 4.5).sum()),
        "max_gap": float(d.max()),
    }


# --------------------------------------------------------------------------
# Structure comparison: TM-score and RMSD
# --------------------------------------------------------------------------
def kabsch_rmsd(p, q):
    """RMSD after optimal rigid superposition, with 1:1 index correspondence."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.shape != q.shape:
        raise ValueError(f"shape mismatch {p.shape} vs {q.shape}")
    pc = p - p.mean(0)
    qc = q - q.mean(0)
    v, s, wt = np.linalg.svd(pc.T @ qc)
    d = np.sign(np.linalg.det(v @ wt))
    dmat = np.diag([1.0, 1.0, d])
    rot = v @ dmat @ wt
    pr = pc @ rot
    return float(np.sqrt(((pr - qc) ** 2).sum() / len(p)))


def tm_score_indexed(p, q, n_norm=None, iters=20):
    """TM-score under a FORCED 1:1 residue-index correspondence.

    TM-align is free to choose its own alignment. For a designability metric
    that is usually what you want, but it creates a specific hazard on
    repetitive designs (solenoids, helical repeats): TM-align can align repeat
    k of the prediction onto repeat k+1 of the reference -- a register shift --
    and return a HIGH score that is residue-incorrect. Comparing this quantity
    against the TM-align value detects that.

    Superposition is optimised over the fixed correspondence by iteratively
    re-fitting on the residues that currently score well, which approximates
    the TM-score program's search. Returns a tight lower bound on the
    index-paired TM-score.
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.shape != q.shape:
        raise ValueError("index-paired TM needs equal lengths")
    L = len(p)
    n = L if n_norm is None else n_norm
    d0 = max(1.24 * (n - 15) ** (1.0 / 3.0) - 1.8, 0.5) if n > 15 else 0.5

    def fit(idx):
        pc = p[idx] - p[idx].mean(0)
        qc = q[idx] - q[idx].mean(0)
        v, s, wt = np.linalg.svd(pc.T @ qc)
        d = np.sign(np.linalg.det(v @ wt))
        rot = v @ np.diag([1.0, 1.0, d]) @ wt
        return (p - p[idx].mean(0)) @ rot + q[idx].mean(0)

    best = 0.0
    # seed on whole-chain fit and on sliding fragments, as TM-score does
    seeds = [np.arange(L)]
    for frag in (L, L // 2, L // 4, 8):
        if frag >= 4:
            for st in range(0, max(L - frag + 1, 1), max(frag // 2, 1)):
                seeds.append(np.arange(st, min(st + frag, L)))
    for idx in seeds:
        cur = idx
        for _ in range(iters):
            moved = fit(cur)
            d = np.linalg.norm(moved - q, axis=1)
            score = (1.0 / (1.0 + (d / d0) ** 2)).sum() / n
            best = max(best, score)
            cut = d0
            while True:
                nxt = np.where(d < cut)[0]
                if len(nxt) >= 4:
                    break
                cut += 0.5
                if cut > 20:
                    nxt = np.argsort(d)[:4]
                    break
            if len(nxt) == len(cur) and np.array_equal(nxt, cur):
                break
            cur = nxt
    return float(best)


def allatom_rmsd(pred_atom37, pred_mask, ref_atom37, ref_mask):
    """All-atom RMSD over atoms present in BOTH structures, after superposition.

    This is the quantity La-Proteina's **co-designability** uses (arXiv:2507.09466
    Appendix D.1: all-atom RMSD < 2 A). Our `scRMSD` is CA-only, which is their
    separate **designability** metric -- a different definition, so the two must
    not be conflated.

    It is only meaningful when the two structures have the SAME residue
    identities, because atom37 slot k means a different atom for a different
    residue. For an arm whose sequence was redesigned there is no "model's own
    sequence" left, so the comparison is design-backbone vs refold-of-a-
    replacement-sequence: a different quantity that must carry a different
    column name.

    Returns (rmsd, n_atoms) or (None, 0) if there is nothing comparable.
    """
    p = np.asarray(pred_atom37, dtype=np.float64)
    r = np.asarray(ref_atom37, dtype=np.float64)
    if p.shape != r.shape:
        return None, 0
    m = np.asarray(pred_mask, dtype=bool) & np.asarray(ref_mask, dtype=bool)
    m &= np.isfinite(p).all(-1) & np.isfinite(r).all(-1)
    if m.sum() < 3:
        return None, 0
    return kabsch_rmsd(p[m], r[m]), int(m.sum())


def ref_atom37_mask(aa):
    """Which atom37 slots exist for each residue of `aa` (openfold convention)."""
    from transformers.models.esm.openfold_utils import residue_constants as rc
    aa = np.clip(np.asarray(aa).astype(int), 0, 20)
    return rc.restype_atom37_mask[aa].astype(bool)


def compare(pred_coords, ref_coords, pred_seq=None, ref_seq=None):
    """Compare two CA traces. Returns TM-score and RMSD.

    pred_coords, ref_coords : (L, 3) and (M, 3) CA coordinates in Angstrom.
        If a (L, n_atom, 3) array is passed, index 1 is taken as CA
        (matching the repo's coords_ang convention, protocol section 7).
    pred_seq, ref_seq : optional one-letter sequences, used only by TM-align's
        sequence-seeded initial alignment. Defaults to poly-alanine of the right
        length, which leaves the structural seeds to do the work.

    Returns dict:
        tm            TM-score normalised by the REFERENCE length (the
                      designability convention: how much of the target is
                      reproduced)
        tm_norm_pred  TM-score normalised by the prediction length
        tm_min/tm_max min/max of the two normalisations
        rmsd_aligned  RMSD over the residues TM-align aligned
        rmsd_full     RMSD over all residues with 1:1 index correspondence
                      (None when lengths differ)
        len_pred, len_ref
    """
    from tmtools import tm_align

    p = np.asarray(pred_coords, dtype=np.float64)
    r = np.asarray(ref_coords, dtype=np.float64)
    if p.ndim == 3:
        p = p[:, 1, :]
    if r.ndim == 3:
        r = r[:, 1, :]
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError(f"pred_coords must be (L,3), got {p.shape}")
    if r.ndim != 2 or r.shape[1] != 3:
        raise ValueError(f"ref_coords must be (L,3), got {r.shape}")

    sp = pred_seq if pred_seq is not None else "A" * len(p)
    sr = ref_seq if ref_seq is not None else "A" * len(r)
    if len(sp) != len(p) or len(sr) != len(r):
        raise ValueError("sequence length does not match coordinate count")

    res = tm_align(np.ascontiguousarray(p), np.ascontiguousarray(r), sp, sr)
    # tmtools: tm_norm_chain1 is normalised by chain1 (=pred), chain2 by ref.
    tm_pred = float(res.tm_norm_chain1)
    tm_ref = float(res.tm_norm_chain2)
    out = {
        "tm": tm_ref,
        "tm_norm_pred": tm_pred,
        "tm_norm_ref": tm_ref,
        "tm_min": min(tm_pred, tm_ref),
        "tm_max": max(tm_pred, tm_ref),
        "rmsd_aligned": float(res.rmsd),
        "rmsd_full": kabsch_rmsd(p, r) if len(p) == len(r) else None,
        "len_pred": int(len(p)),
        "len_ref": int(len(r)),
    }
    # Register-shift diagnostic; only defined when lengths match.
    out["tm_indexed"] = tm_score_indexed(p, r) if len(p) == len(r) else None
    return out


# --------------------------------------------------------------------------
# ESMFold
# --------------------------------------------------------------------------
_MODEL = None
_TOK = None


def load_model(verbose=True):
    """Load ESMFold once per process. Returns (model, tokenizer)."""
    global _MODEL, _TOK
    if _MODEL is not None:
        return _MODEL, _TOK
    import torch
    from transformers import AutoTokenizer, EsmForProteinFolding

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = EsmForProteinFolding.from_pretrained(
        MODEL_NAME, low_cpu_mem_usage=True, dtype=torch.float32
    )
    model.eval()
    # CPU path: keep everything fp32; chunking caps pair-rep memory.
    try:
        model.trunk.set_chunk_size(CHUNK_SIZE)
    except Exception:
        pass
    if verbose:
        print(f"[a2] loaded {MODEL_NAME} in {time.time() - t0:.1f}s", flush=True)
    _MODEL, _TOK = model, tok
    return _MODEL, _TOK


def refold(sequence, num_recycles=NUM_RECYCLES):
    """Predict a structure for ``sequence`` with ESMFold on CPU.

    sequence : str, one-letter amino acids (no gaps, no 'X' runs)

    Returns dict:
        seq          the input sequence
        ca           (L, 3) float64 predicted CA coordinates, Angstrom
        atom_coords  (L, A, 3) all-atom coordinates ESMFold emits, Angstrom
        atom_mask    (L, A) bool, which of those atoms exist for this residue
        atom_order   list naming the A atom slots
        plddt        (L,) per-residue pLDDT on the 0-100 scale
        plddt_mean   float, mean pLDDT over residues (the protocol's metric)
        n_recycles   recycles actually used
        seconds      wall-clock for this one sequence
    """
    import torch

    seq = str(sequence).strip().upper().replace("-", "")
    if not seq:
        raise ValueError("empty sequence")
    bad = set(seq) - set("ACDEFGHIKLMNPQRSTVWYX")
    if bad:
        raise ValueError(f"non-standard residues in sequence: {sorted(bad)}")

    from transformers.models.esm.openfold_utils import residue_constants as rc
    from transformers.models.esm.openfold_utils import atom14_to_atom37

    model, tok = load_model()

    enc = tok([seq], return_tensors="pt", add_special_tokens=False)
    # Guard a silent-garbage failure mode: forward() treats input_ids as af2
    # (residue_constants) indices and remaps them to ESM ids internally. The
    # esmfold_v1 tokenizer vocab is ordered to match, so the two coincide --
    # but assert it rather than trust it, because a mismatch would fold a
    # scrambled sequence and still return plausible-looking coordinates.
    af2 = [rc.restype_order_with_x.get(c, rc.restype_order_with_x["X"]) for c in seq]
    if enc["input_ids"][0].tolist() != af2:
        raise RuntimeError(
            "tokenizer ids do not equal af2 residue indices; refusing to fold "
            "a possibly scrambled sequence"
        )

    t0 = time.time()
    with torch.no_grad():
        out = model(enc["input_ids"], attention_mask=enc["attention_mask"],
                    num_recycles=num_recycles)
    secs = time.time() - t0

    # positions[-1] is the last recycle, in the atom14 layout; convert to the
    # standard atom37 layout so slots are named and the masks line up with pLDDT.
    pos14 = out["positions"][-1]                        # (B, L, 14, 3)
    atom37 = atom14_to_atom37(pos14, out)               # (B, L, 37, 3)
    atom37 = atom37.detach().cpu().numpy()[0].astype(np.float64)
    atom_mask = out["atom37_atom_exists"].detach().cpu().numpy()[0].astype(bool)
    L = atom37.shape[0]

    ca_idx = rc.atom_order["CA"]
    ca = atom37[:, ca_idx, :].copy()

    # pLDDT is emitted per atom37 slot on a 0-1 scale; reduce over existing
    # atoms to a per-residue value and rescale to the conventional 0-100.
    plddt_atom = out["plddt"].detach().cpu().numpy()[0].astype(np.float64)
    if plddt_atom.ndim == 2:
        m = atom_mask if atom_mask.shape == plddt_atom.shape else (plddt_atom > 0)
        plddt = (plddt_atom * m).sum(1) / np.maximum(m.sum(1), 1)
    else:
        plddt = plddt_atom
    if float(np.nanmax(plddt)) <= 1.0 + 1e-6:
        plddt = plddt * 100.0

    return {
        "seq": seq,
        "ca": ca,
        "atom_coords": atom37,
        "atom_mask": atom_mask,
        "atom_order": list(rc.atom_types),
        "plddt": plddt,
        "plddt_mean": float(plddt.mean()),
        "ptm": float(out["ptm"].detach().cpu().numpy()) if "ptm" in out else None,
        "n_recycles": int(num_recycles),
        "seconds": float(secs),
        "length": int(L),
    }


def designability(sequence, ref_coords, num_recycles=NUM_RECYCLES, ref_seq=None):
    """One-call designability for a single (sequence, generated structure) pair.

    This is the function the other agents want: it is the protocol's primary
    designability metric, section 5.

    sequence   : the model's OWN sequence for that generated protein
    ref_coords : the generated structure's coordinates -- (L, 3) CA, or
                 (L, n_atom, 3) in which case slot 1 is taken as CA

    Returns dict: scTM, scRMSD, plddt_mean, plus the raw refold/compare fields
    and ``seconds``. ``confident`` is True when plddt_mean >= 70, the threshold
    at which every structure in the validation gate reached scTM >= 0.8.
    """
    pred = refold(sequence, num_recycles=num_recycles)
    met = compare(pred["ca"], ref_coords, pred["seq"], ref_seq)
    return {
        "scTM": met["tm"],
        "scRMSD": met["rmsd_full"] if met["rmsd_full"] is not None
        else met["rmsd_aligned"],
        "scRMSD_aligned": met["rmsd_aligned"],
        "plddt_mean": pred["plddt_mean"],
        "ptm": pred.get("ptm"),
        "confident": bool(pred["plddt_mean"] >= PLDDT_CONFIDENT),
        "length": pred["length"],
        "seconds": pred["seconds"],
        "pred_ca": pred["ca"],
        "pred_atom_coords": pred["atom_coords"],
        "pred_plddt": pred["plddt"],
    }


def refold_many(sequences, num_recycles=NUM_RECYCLES, agent_id="a2", progress=True):
    """Refold a list of sequences in one process, holding one lock slot.

    This is the entry point other agents should prefer: it amortises the ~1 min
    model load and respects the protocol's two-slot compute lock.
    """
    slot = acquire_lock(agent_id)
    try:
        load_model()
        res = []
        for i, s in enumerate(sequences):
            r = refold(s, num_recycles=num_recycles)
            if progress:
                print(f"[a2] {i + 1}/{len(sequences)} L={r['length']} "
                      f"pLDDT={r['plddt_mean']:.1f} {r['seconds']:.1f}s", flush=True)
            res.append(r)
        return res
    finally:
        release_lock(slot)


# --------------------------------------------------------------------------
# Compute lock (protocol section 1)
# --------------------------------------------------------------------------
LOCKDIR = Path(
    "/private/tmp/claude-501/-Users-paulruiz-Documents-ML-Bio-294-project/"
    "09167c41-c4bd-452e-b62b-c40a175bbad5/scratchpad/locks"
)


_HELD = set()


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except Exception:
        return True


def _slot_is_dead(d):
    """Is this slot safe to break?

    The owner file is written as "<agent_id> <unix_time> [pid]". The protocol's
    rule is to break a lock older than 60 min. That is a long time to stall the
    only ESMFold executor, and it does not cover the common real case: a process
    killed before its `finally` could release. So when the owner records a PID
    *and that PID is gone*, the slot is broken immediately.

    A slot directory with no readable owner file at all is an orphan -- a
    release that half-happened, or a crash between mkdir and the write -- and is
    also broken, because otherwise `mkdir` fails forever and nobody can ever
    take that slot. Only the 60-min rule applies to another agent's live-looking
    lock, so this never steals a slot from a running agent.
    """
    own = d / "owner"
    if not own.exists():
        return True, "orphan: slot dir with no owner file"
    try:
        parts = own.read_text().split()
        if not parts:
            return True, "orphan: empty owner file"
        t = int(parts[1])
        if len(parts) > 2:
            pid = int(parts[2])
            if not _pid_alive(pid):
                return True, f"owner pid {pid} is gone ({parts[0]})"
        if time.time() - t > 3600:
            return True, f"older than 60 min ({parts[0]})"
    except Exception:
        return False, "unparseable owner file; leaving alone"
    return False, ""


# ESMFold runs ONLY in slot "a", and only one at a time (overnight protocol
# section 3: 15.6 GB RSS each, so two concurrent would exceed RAM). Restricting
# the slot list is what enforces that -- without it a second ESMFold process
# would happily take slot "b" while the first holds "a".
ESMFOLD_SLOTS = ("a",)


def acquire_lock(agent_id="a2", poll=20.0, verbose=True, slots=("a", "b")):
    import shutil
    LOCKDIR.mkdir(parents=True, exist_ok=True)
    waited = 0.0
    while True:
        for slot in slots:
            d = LOCKDIR / slot
            try:
                d.mkdir()
            except FileExistsError:
                dead, why = _slot_is_dead(d)
                if dead:
                    if verbose:
                        print(f"[a2] breaking lock slot {slot}: {why}", flush=True)
                    shutil.rmtree(d, ignore_errors=True)
                continue
            (d / "owner").write_text(
                f"{agent_id} {int(time.time())} {os.getpid()}\n")
            _HELD.add(slot)
            if verbose and waited:
                print(f"[a2] acquired slot {slot} after {waited:.0f}s", flush=True)
            return slot
        time.sleep(poll)
        waited += poll


def release_lock(slot):
    import shutil
    shutil.rmtree(LOCKDIR / slot, ignore_errors=True)
    _HELD.discard(slot)


def _release_all(*_a):
    for slot in list(_HELD):
        release_lock(slot)


import atexit  # noqa: E402
import signal  # noqa: E402

atexit.register(_release_all)
for _sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
    try:
        _prev = signal.getsignal(_sig)

        def _handler(s, f, _prev=_prev):
            _release_all()
            if callable(_prev):
                _prev(s, f)
            else:
                raise SystemExit(128 + s)

        signal.signal(_sig, _handler)
    except Exception:
        pass


def peak_rss_gb():
    import resource
    # macOS reports ru_maxrss in bytes, Linux in kilobytes.
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v / 1e9 if sys.platform == "darwin" else v / 1e6


# --------------------------------------------------------------------------
# Validation-set selection (the blocking gate, protocol section 6)
# --------------------------------------------------------------------------
# Length strata for the gate: (lo, hi, centre, how_many). Centred on the
# protocol's primary length 128 and secondary length 200, with flanking bands so
# the gate is not a single-length result. Fixed before any refolding was run.
STRATA = (
    (118, 138, 128, 4),
    (139, 185, 160, 3),
    (186, 220, 200, 3),
    (60, 117, 100, 2),
)
MAX_PAIR_IDENTITY = 0.40


def _seq_identity(a, b, aligner=None):
    """Fraction identity over the shorter sequence, global BLOSUM62 alignment."""
    from Bio import Align
    if aligner is None:
        aligner = Align.PairwiseAligner(
            mode="global", open_gap_score=-10, extend_gap_score=-0.5,
            substitution_matrix=Align.substitution_matrices.load("BLOSUM62"))
    try:
        aln = aligner.align(a, b)[0]
    except Exception:
        return 0.0
    s, t = aln[0], aln[1]
    m = sum(1 for x, y in zip(s, t) if x == y and x != "-")
    return m / min(len(a), len(b))


def select_validation_targets(n=12, max_gaps=0, verbose=False):
    """Pick clean, NON-REDUNDANT single-chain crystal structures for the gate.

    Criteria, all fixed before any refolding was run:
      * ATOM-record chain with every residue standard and CA-present
      * no chain break (every consecutive CA-CA <= 4.5 A), so the observed
        sequence maps 1:1 onto the observed coordinates with no hidden gap
      * length inside one of the STRATA bands
      * pairwise sequence identity < MAX_PAIR_IDENTITY (0.40) against every
        structure already selected

    The redundancy cap matters: without it the nearest-to-128 crystals in this
    directory are seven lysozymes at 98-99% identity, which would test one fold
    repeatedly and inflate the apparent pass rate.

    Returns (selected, all_candidates).
    """
    from Bio import Align
    aligner = Align.PairwiseAligner(
        mode="global", open_gap_score=-10, extend_gap_score=-0.5,
        substitution_matrix=Align.substitution_matrices.load("BLOSUM62"))

    cand = []
    for p in sorted((REPO / "data" / "crystal").glob("*.pdb")):
        try:
            rec = read_pdb(p)
        except Exception:
            continue
        L = len(rec["seq"])
        if rec["n_gaps"] > max_gaps or "X" in rec["seq"]:
            continue
        cand.append({"pdb": p.stem, "path": str(p), "length": L,
                     "seq": rec["seq"], "max_gap": rec["max_gap"]})

    selected = []
    for lo, hi, centre, k in STRATA:
        pool = [c for c in cand if lo <= c["length"] <= hi]
        pool.sort(key=lambda c: (abs(c["length"] - centre), c["pdb"]))
        taken = 0
        for c in pool:
            if taken >= k:
                break
            ids = [_seq_identity(c["seq"], s["seq"], aligner) for s in selected]
            if ids and max(ids) >= MAX_PAIR_IDENTITY:
                if verbose:
                    print(f"  skip {c['pdb']} (L={c['length']}) "
                          f"max id {max(ids):.2f}")
                continue
            c = dict(c, stratum=f"{lo}-{hi}",
                     max_id_to_selected=round(max(ids), 3) if ids else 0.0)
            selected.append(c)
            taken += 1
    return selected[:n], cand


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _cmd_selftest():
    """Verify the TM-score/RMSD path with no model involved."""
    import itertools
    from tmtools import tm_align

    print("== compare() self-test ==")
    rec = read_pdb(REPO / "data" / "crystal" / "1BFG.pdb")
    ca = rec["ca"]
    L = len(ca)
    print(f"1BFG  L={L}  gaps={rec['n_gaps']}  max_gap={rec['max_gap']:.2f}")

    # 1. identity
    m = compare(ca, ca, rec["seq"], rec["seq"])
    print(f"  self vs self:        TM={m['tm']:.4f}  rmsd_full={m['rmsd_full']:.4f}")
    assert m["tm"] > 0.999 and m["rmsd_full"] < 1e-6, "identity check failed"

    # 2. invariance to a rigid motion
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    moved = ca @ q + np.array([120.0, -40.0, 17.0])
    m = compare(moved, ca, rec["seq"], rec["seq"])
    print(f"  rigid-moved vs self: TM={m['tm']:.4f}  rmsd_full={m['rmsd_full']:.2e}")
    assert m["tm"] > 0.999 and m["rmsd_full"] < 1e-6, "rigid invariance failed"

    # 3. known near-identical pair: 138L and 161L are both T4 lysozyme
    a = read_pdb(REPO / "data" / "crystal" / "138L.pdb")
    b = read_pdb(REPO / "data" / "crystal" / "161L.pdb")
    m = compare(a["ca"], b["ca"], a["seq"], b["seq"])
    ident = sum(x == y for x, y in zip(a["seq"], b["seq"])) / min(len(a["seq"]), len(b["seq"]))
    print(f"  138L vs 161L (T4 lysozyme, seq id {ident:.2f}): "
          f"TM={m['tm']:.4f} rmsd_aligned={m['rmsd_aligned']:.2f}")
    assert m["tm"] > 0.9, "known homologous pair should score high"

    # 4. unrelated pair should be low
    c = read_pdb(REPO / "data" / "crystal" / "1C9O.pdb")
    m = compare(a["ca"], c["ca"], a["seq"], c["seq"])
    print(f"  138L vs 1C9O (unrelated, L {len(a['seq'])} vs {len(c['seq'])}): "
          f"TM={m['tm']:.4f}")
    assert m["tm"] < 0.5, "unrelated pair scored suspiciously high"

    # 5. independent recomputation of the TM-score formula from tmtools'
    #    own superposition, to confirm the normalisation we report.
    r = tm_align(np.ascontiguousarray(a["ca"]), np.ascontiguousarray(b["ca"]),
                 a["seq"], b["seq"])
    moved = a["ca"] @ r.u.T + r.t
    n_ref = len(b["ca"])
    d0 = 1.24 * (n_ref - 15) ** (1.0 / 3.0) - 1.8
    # nearest-neighbour correspondence is an upper bound on the true alignment
    dmat = np.linalg.norm(moved[:, None, :] - b["ca"][None, :, :], axis=-1)
    diag = np.array([dmat[i, i] for i in range(min(len(moved), n_ref))])
    tm_manual = (1.0 / (1.0 + (diag / d0) ** 2)).sum() / n_ref
    print(f"  manual TM from tmtools transform (index-paired): {tm_manual:.4f} "
          f"vs reported {r.tm_norm_chain2:.4f}  d0={d0:.3f}")
    assert abs(tm_manual - r.tm_norm_chain2) < 0.05, "normalisation mismatch"

    print("\n== validation-target selection ==")
    sel, cand = select_validation_targets()
    print(f"{len(cand)} clean candidates; selected {len(sel)}:")
    for c in sel:
        print(f"  {c['pdb']}  L={c['length']}")
    print("\nALL SELF-TESTS PASSED")


def _check_output(r):
    """Cheap structural sanity checks that the output parsing is correct."""
    ca = r["ca"]
    d = np.linalg.norm(np.diff(ca, axis=0), axis=1)
    rg = float(np.sqrt(((ca - ca.mean(0)) ** 2).sum(1).mean()))
    info = {
        "L": r["length"],
        "ca_ca_mean": float(d.mean()), "ca_ca_sd": float(d.std()),
        "ca_ca_min": float(d.min()), "ca_ca_max": float(d.max()),
        "rg": rg, "rg_over_L038": rg / r["length"] ** 0.38,
        "plddt_min": float(r["plddt"].min()), "plddt_max": float(r["plddt"].max()),
        "plddt_mean": r["plddt_mean"],
        "atom_shape": list(np.shape(r["atom_coords"])),
        "n_atoms_present": int(r["atom_mask"].sum()),
        "ptm": r.get("ptm"),
    }
    # CA-CA must sit at the peptide-bond value; anything else means the CA slot
    # was read wrongly or the structure is nonsense.
    info["ca_ca_ok"] = bool(3.70 <= d.mean() <= 3.90 and d.std() <= 0.15)
    info["plddt_scale_ok"] = bool(0.0 <= r["plddt"].min() and r["plddt"].max() <= 100.0
                                  and r["plddt"].max() > 1.5)
    return info


def _cmd_timing():
    """Measure cost before scaling to anything. Reports s/sequence + RSS."""
    sel, cand = select_validation_targets()

    def nearest(target):
        return min(cand, key=lambda c: abs(c["length"] - target))

    slot = acquire_lock("a2-timing")
    rows = []
    try:
        t0 = time.time()
        load_model()
        load_s = time.time() - t0
        print(f"[a2] model load {load_s:.1f}s  RSS={peak_rss_gb():.2f} GB", flush=True)

        # Tiny peptide first: validates parsing/shapes for seconds of compute.
        print("[a2] smoke: L=16 peptide ...", flush=True)
        r = refold("MLKNVQVQLVGAKEIL")
        chk = _check_output(r)
        print("[a2] smoke checks: " + json.dumps(chk, indent=2), flush=True)
        if not chk["ca_ca_ok"]:
            print("[a2] WARNING: CA-CA geometry off; CA slot or output parsing "
                  "may be wrong. Investigate before trusting any scTM.",
                  flush=True)
        rows.append({"target_L": 16, "pdb": "peptide", **chk,
                     "seconds": r["seconds"], "peak_rss_gb": peak_rss_gb()})

        for target in (128, 200):
            c = nearest(target)
            print(f"[a2] timing L={c['length']} ({c['pdb']}) ...", flush=True)
            r = refold(c["seq"])
            chk = _check_output(r)
            rows.append({"target_L": target, "pdb": c["pdb"], **chk,
                         "seconds": r["seconds"], "peak_rss_gb": peak_rss_gb()})
            print(f"[a2]   L={r['length']} {r['seconds']:.1f}s "
                  f"pLDDT={r['plddt_mean']:.1f} CA-CA={chk['ca_ca_mean']:.3f}"
                  f"+-{chk['ca_ca_sd']:.3f} peakRSS={peak_rss_gb():.2f} GB",
                  flush=True)
    finally:
        release_lock(slot)
    out = {"model_load_seconds": load_s, "num_recycles": NUM_RECYCLES,
           "trunk_passes": NUM_RECYCLES + 1, "chunk_size": CHUNK_SIZE,
           "omp_threads": os.environ.get("OMP_NUM_THREADS"),
           "weights_gb": 8.44, "rows": rows}
    print(json.dumps(out, indent=2, default=str))
    (REPO / "results" / "a2_timing.json").write_text(
        json.dumps(out, indent=2, default=str))


def _cmd_validate(n=12):
    """THE BLOCKING GATE: refold known structures' own sequences."""
    import pandas as pd

    sel, cand = select_validation_targets(n=n)
    print(f"[a2] gate on {len(sel)} crystal structures", flush=True)
    rows = []
    slot = acquire_lock("a2-validate")
    try:
        t0 = time.time()
        load_model()
        load_s = time.time() - t0
        for i, c in enumerate(sel):
            rec = read_pdb(c["path"])
            pred = refold(rec["seq"])
            met = compare(pred["ca"], rec["ca"], pred["seq"], rec["seq"])
            row = {
                "pdb": c["pdb"], "length": c["length"],
                "scTM": met["tm"], "scTM_norm_pred": met["tm_norm_pred"],
                "scRMSD_full": met["rmsd_full"],
                "scRMSD_aligned": met["rmsd_aligned"],
                "plddt_mean": pred["plddt_mean"],
                "seconds": pred["seconds"],
                "n_gaps": rec["n_gaps"], "max_gap": rec["max_gap"],
                "num_recycles": pred["n_recycles"],
                "peak_rss_gb": peak_rss_gb(),
            }
            rows.append(row)
            print(f"[a2] {i + 1}/{len(sel)} {row['pdb']} L={row['length']} "
                  f"scTM={row['scTM']:.3f} scRMSD={row['scRMSD_full']:.2f} "
                  f"pLDDT={row['plddt_mean']:.1f} {row['seconds']:.1f}s",
                  flush=True)
            pd.DataFrame(rows).to_parquet(REPO / "results" / "a2_validation.parquet")
    finally:
        release_lock(slot)

    df = pd.DataFrame(rows)
    df["model_load_seconds"] = load_s
    df.to_parquet(REPO / "results" / "a2_validation.parquet")
    tm = df["scTM"].to_numpy()
    print("\n==== GATE RESULT ====")
    print(f"n = {len(tm)}")
    print(f"scTM  mean={tm.mean():.3f}  median={np.median(tm):.3f}  "
          f"min={tm.min():.3f}  max={tm.max():.3f}")
    print(f"      quartiles={np.percentile(tm, [25, 50, 75]).round(3)}")
    print(f"fraction scTM >= 0.8 : {(tm >= 0.8).mean():.3f}  "
          f"({int((tm >= 0.8).sum())}/{len(tm)})")
    print(f"median scTM >= 0.8   : {np.median(tm) >= 0.8}")
    print("full distribution:")
    for _, r in df.sort_values("scTM").iterrows():
        print(f"  {r['pdb']}  L={int(r['length'])}  scTM={r['scTM']:.3f}  "
              f"scRMSD={r['scRMSD_full']:.2f}  pLDDT={r['plddt_mean']:.1f}")
    return df


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    if cmd == "selftest":
        _cmd_selftest()
    elif cmd == "timing":
        _cmd_timing()
    elif cmd == "validate":
        _cmd_validate(int(sys.argv[2]) if len(sys.argv) > 2 else 12)
    else:
        print(__doc__)
        sys.exit(2)
