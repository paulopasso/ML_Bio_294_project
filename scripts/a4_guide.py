#!/usr/bin/env python
"""AGENT 4: training-free physical guidance inside LD1's Euler integration.

THE MECHANISM. `laprot.flow.FlowSampler.sample` installs a hook that fires
after every Euler step with the live state. That is enough to perturb the
state, but not enough to guide it *correctly*: a mid-trajectory x_t is not a
sample, and decoding it is off-distribution (established earlier on this
branch). Guidance must act on the model's PREDICTED CLEAN sample x_1.

x_1 is already computed upstream. `full_simulation` calls
`nn_out_to_clean_sample_prediction` before `simulation_step`, and that writes
`nn_out[mode]["x_1"]` IN PLACE into the same dict that is then passed to
`simulation_step`. So wrapping `simulation_step` one layer BELOW laprot's own
wrapper exposes x_1 (and t, dt, x_t) to the hook, with no edit to laprot/:

    FlowSampler.sample's wrapper  ->  our wrapper  ->  real simulation_step
                                       (captures nn_out)

THE UPDATE. With E the physical objective evaluated on the decoded x_1, we use
the standard training-free (reconstruction-guidance / DPS) approximation

    dE/dx_t  ~=  dE/dx_1 ,

i.e. we take the gradient at the clean prediction and apply it to the state,
treating dx_1/dx_t as the identity. This is an approximation: the exact
Jacobian would need a backward pass through the flow network, which runs under
`torch.no_grad()` inside `full_simulation` and would cost a network backward
per step. The approximation is stated here, not hidden.

The step is gradient-direction-only, scaled relative to the state's own RMS,
so `alpha` has the same meaning at every t and every length:

    x <- x - alpha * rms(x) * g / rms(g)

WHAT IS AND IS NOT DIFFERENTIABLE (measured, see AGENT-4-guidance.md):
  * all-atom coordinates w.r.t. z and w.r.t. Ca: yes, verified against
    laprot's finite-difference Jacobian to cos sim 1.000000.
  * residue IDENTITY: effectively no. `aatype` is an argmax, and the decoder's
    sequence logits are saturated -- top1-top2 margin ~16 logits, softmax
    max-prob = 1.000000 at every residue -- so a softmax-based objective has a
    gradient of norm ~1e-5 and does literally nothing. The only usable handle
    is the raw LOGIT MARGIN, which is unsaturated; whether it can flip an
    identity within a tolerable latent displacement is measured separately.
  * the atom mask is indexed by the argmax identity, so it enters the
    objective as a CONSTANT (detached) multiplier. Atom-displacement terms are
    therefore blind to identity change by construction.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from laprot.constants import AA3, ATOM37, ATOM37_INDEX

iN, iCA, iC, iCB, iO = (ATOM37_INDEX[a] for a in ("N", "CA", "C", "CB", "O"))
HYD3 = {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO", "CYS"}
HYD_MASK = torch.tensor([a in HYD3 for a in AA3])
BACKBONE = (iN, iCA, iC, iO)
SIDECHAIN = tuple(k for k in range(37) if k not in BACKBONE)


# --------------------------------------------------------------- capture ----
class CleanPred:
    """Captures what `simulation_step` is called with, so the hook can read the
    predicted clean sample instead of the noisy state."""

    def __init__(self):
        self.kw = None
        self._orig = None
        self._fm = None

    def install(self, fm):
        self._fm, self._orig = fm, fm.simulation_step
        cap = self

        def wrapped(*a, **kw):
            assert not a, "simulation_step is called with kwargs upstream"
            cap.kw = kw
            return cap._orig(**kw)

        fm.simulation_step = wrapped
        return self

    def restore(self):
        if self._fm is not None:
            self._fm.simulation_step = self._orig
            self._fm, self._orig = None, None

    # --- views on the captured call
    @property
    def t(self) -> float:
        return float(self.kw["t"]["local_latents"][0])

    @property
    def dt(self) -> float:
        return float(self.kw["dt"]["local_latents"])

    def x1(self, mode: str) -> torch.Tensor:
        """The model's predicted clean sample for one data mode."""
        nn = self.kw["nn_out"][mode]
        if "x_1" not in nn:
            raise RuntimeError(f"no clean prediction in nn_out[{mode}]: "
                               f"{list(nn)}")
        return nn["x_1"]


# ------------------------------------------------------------- objective ----
def _pdist(a, b):
    return torch.cdist(a, b)


def soft_neighbour_count(cb, r0=10.0, tau=1.5):
    """Differentiable burial surrogate: smooth count of CB within r0 Angstrom."""
    d = _pdist(cb, cb)
    w = torch.sigmoid((r0 - d) / tau)
    return w.sum(-1) - torch.sigmoid(torch.tensor(r0 / tau))


class PhysicalObjective:
    """E(x_1) = w_rep * E_rep + w_hyd * E_hyd + w_mar * E_mar.

    All terms act on the decoded predicted-clean structure, in Angstrom.

      E_rep  steric repulsion. Flat-bottom quadratic on heavy-atom pairs
             closer than `d0`, excluding |i-j| <= 1 (bonded neighbours) and
             intra-residue pairs. This is the term the protocol's clash metric
             measures, so it is the one that can repair the quality that high
             sampling noise costs.
      E_hyd  hydrophobic clustering: pulls EXPOSED hydrophobic residues' CB
             together. Identity is taken from the argmax and DETACHED, so this
             term moves geometry only -- it can tighten patches among the
             hydrophobics the model already chose, and cannot create new ones.
             Burial is a differentiable neighbour-count surrogate.
      E_mar  logit margin toward hydrophobic at surrogate-exposed positions.
             The only differentiable handle on identity. Reported separately
             because the logits are saturated and it is expected to be weak.
    """

    def __init__(self, w_rep=1.0, w_hyd=0.0, w_mar=0.0, w_place=0.0, d0=3.4,
                 r_hyd=8.0, n_bury=18.0, bury_tau=4.0, r_pack=6.0,
                 pack_tau=1.0, n_target=12.0):
        self.w = dict(rep=w_rep, hyd=w_hyd, mar=w_mar, place=w_place)
        self.d0, self.r_hyd = d0, r_hyd
        self.n_bury, self.bury_tau = n_bury, bury_tau
        self.r_pack, self.pack_tau, self.n_target = r_pack, pack_tau, n_target

    def __call__(self, coords_ang, logits, atom_mask):
        """coords (B,L,37,3) A; logits (B,L,20); atom_mask (B,L,37) bool."""
        B, L = coords_ang.shape[0], coords_ang.shape[1]
        am = atom_mask.detach()
        terms = {}
        E = coords_ang.new_zeros(())

        cb_present = am[..., iCB]
        cb = torch.where(cb_present[..., None], coords_ang[..., iCB, :],
                         coords_ang[..., iCA, :])

        if self.w["rep"]:
            e = coords_ang.new_zeros(())
            for b in range(B):
                m = am[b]                                   # (L,37)
                pts = coords_ang[b][m]                       # (nat,3)
                ri = torch.arange(L, device=m.device).repeat_interleave(m.sum(1))
                d = _pdist(pts, pts)
                sep = (ri[:, None] - ri[None]).abs()
                valid = sep >= 2
                viol = torch.clamp(self.d0 - d, min=0.0) * valid
                e = e + (viol ** 2).sum() / 2.0 / L / B
            terms["rep"] = float(e)
            E = E + self.w["rep"] * e

        if self.w["hyd"] or self.w["mar"]:
            aa = logits.detach().argmax(-1)                  # (B,L)
            hyd = HYD_MASK.to(aa.device)[aa].float()         # (B,L) constant
            nb = soft_neighbour_count(cb)                    # (B,L) differentiable
            expo = torch.sigmoid((self.n_bury - nb) / self.bury_tau)

        if self.w["hyd"]:
            e = coords_ang.new_zeros(())
            for b in range(B):
                wgt = (hyd[b] * expo[b])
                d = _pdist(cb[b], cb[b])
                pull = torch.sigmoid((self.r_hyd - d) / 2.0)
                pair = wgt[:, None] * wgt[None]
                off = 1.0 - torch.eye(L, device=d.device)
                e = e - (pair * pull * off).sum() / 2.0 / L / B
            terms["hyd"] = float(e)
            E = E + self.w["hyd"] * e

        if self.w["mar"]:
            lg = logits
            mh = torch.logsumexp(lg[..., HYD_MASK.to(lg.device)], -1)
            mp = torch.logsumexp(lg[..., ~HYD_MASK.to(lg.device)], -1)
            e = -((mh - mp) * expo.detach()).sum() / L / B
            terms["mar"] = float(e)
            E = E + self.w["mar"] * e

        if self.w["place"]:
            # SIDE-CHAIN PLACEMENT. Agent 6 (protocol 9b) finds ~60% of the
            # surface deficit is placement, not identity: LD1's polar residues
            # reach RSA > 0.5 at 0.542 (crystal 0.524) but its hydrophobics
            # only at 0.193 (crystal 0.386). The hydrophobics it does place
            # are turned INTO burial.
            #
            # This term is the one part of the objective the saturation
            # argument does NOT cover. Identity comes from `logit_linear`, a
            # 20-way classifier saturated by ~16 logits. Placement comes from
            # `struct_linear`, a linear regression head onto 37x3 coordinates
            # with no saturating nonlinearity at all -- and its gradient was
            # already measured large (norm 7.8e3) and exact (cos sim 1.000000
            # against finite differences).
            #
            # Burial surrogate: a smooth count of OTHER residues' heavy atoms
            # within `r_pack` of a residue's side-chain centroid. Penalised
            # with a softplus above `n_target`, so residues that are already
            # exposed contribute no gradient and the term cannot inflate the
            # protein to win. Identity enters detached, as always.
            aa_p = logits.detach().argmax(-1)
            hyd_p = HYD_MASK.to(aa_p.device)[aa_p].float()
            sc_idx = torch.tensor(SIDECHAIN, device=coords_ang.device)
            scm = am[..., sc_idx].float()
            nsc = scm.sum(-1, keepdim=True)
            cen = ((coords_ang[..., sc_idx, :] * scm[..., None]).sum(-2)
                   / nsc.clamp(min=1.0))
            cen = torch.where(nsc > 0, cen, coords_ang[..., iCA, :])
            e = coords_ang.new_zeros(())
            nb_all = []
            for b in range(B):
                m = am[b]
                pts = coords_ang[b][m]
                ri = torch.arange(L, device=m.device).repeat_interleave(m.sum(1))
                d = torch.cdist(cen[b], pts)
                w = torch.sigmoid((self.r_pack - d) / self.pack_tau)
                own = (torch.arange(L, device=m.device)[:, None]
                       - ri[None]).abs() <= 1
                nb = (w * ~own).sum(-1)
                nb_all.append(nb.detach())
                h = hyd_p[b]
                e = e + ((torch.nn.functional.softplus(nb - self.n_target) * h)
                         .sum() / h.sum().clamp(min=1.0)) / B
            terms["place"] = float(e)
            terms["nb_hyd_med"] = float(torch.cat(
                [n[hyd_p[b] > 0] for b, n in enumerate(nb_all)]).median())
            E = E + self.w["place"] * e

        return E, terms


# ------------------------------------------------------------------ hook ----
def decode_grad(ae, z, ca_nm):
    """Differentiable decode -> (coords_ang, seq_logits, atom_mask)."""
    B, L = z.shape[0], z.shape[1]
    mask = torch.ones(B, L, dtype=torch.bool)
    out = ae.model.decoder({"z_latent": z, "ca_coors_nm": ca_nm,
                            "residue_mask": mask, "mask": mask})
    return out["coors_nm"] * 10.0, out["seq_logits"], out["atom_mask"]


class GuidanceHook:
    """The hook passed to `FlowSampler.sample`.

    Parameters
    ----------
    cap        the CleanPred capture installed on the same flow matcher
    obj        a PhysicalObjective
    alpha_z    relative step size on the latent (0 disables)
    alpha_ca   relative step size on the Ca trace, nm (0 disables)
    window     (t_lo, t_hi) guidance is applied only while t is in this range
    every      guide every k-th step inside the window
    """

    def __init__(self, ae, cap, obj, alpha_z=0.0, alpha_ca=0.0,
                 window=(0.0, 1.0), every=1):
        self.ae, self.cap, self.obj = ae, cap, obj
        self.alpha_z, self.alpha_ca = alpha_z, alpha_ca
        self.window, self.every = window, every
        self.log = []

    def __call__(self, step, x):
        t = self.cap.t
        lo, hi = self.window
        if not (lo <= t <= hi) or (step % self.every):
            return None
        if self.alpha_z == 0.0 and self.alpha_ca == 0.0:
            return None

        z1 = self.cap.x1("local_latents").detach()
        ca1 = self.cap.x1("bb_ca").detach()
        with torch.enable_grad():
            zg = z1.clone().requires_grad_(self.alpha_z != 0.0)
            cg = ca1.clone().requires_grad_(self.alpha_ca != 0.0)
            coords, logits, am = decode_grad(self.ae, zg, cg)
            E, terms = self.obj(coords, logits, am)
            E.backward()

        rec = dict(step=step, t=t, E=float(E), **{f"E_{k}": v
                                                  for k, v in terms.items()})
        for key, grad_t, alpha in (("local_latents", zg.grad, self.alpha_z),
                                   ("bb_ca", cg.grad, self.alpha_ca)):
            if alpha == 0.0 or grad_t is None:
                continue
            g = grad_t
            cur = x[key]
            gr = g.flatten(1).norm(dim=1) / np.sqrt(g[0].numel())
            xr = cur.detach().flatten(1).norm(dim=1) / np.sqrt(cur[0].numel())
            scale = (alpha * xr / (gr + 1e-12)).view(-1, *([1] * (g.dim() - 1)))
            delta = -scale * g
            x[key] = cur + delta
            rec[f"gnorm_{key}"] = float(gr.mean())
            rec[f"dnorm_{key}"] = float(delta.flatten(1).norm(dim=1).mean())
        self.log.append(rec)
        return None


def make_sampler(ld, ae_ckpt, nsteps=400, sc_scale_noise=None):
    from laprot.flow import FlowSampler
    fs = FlowSampler(ld, ae_ckpt, nsteps=nsteps)
    if sc_scale_noise is not None:
        p = fs.model.inf_cfg.model.local_latents.simulation_step_params
        p.sc_scale_noise = sc_scale_noise
        assert float(p.sc_scale_noise) == sc_scale_noise
    return fs


# ------------------------------------------------------- closed-form proj ---
# WHY A PROJECTION CAN BE EXACT AND FREE HERE.
#
# The decoder config has `abs_coors: False`, so the decoder's forward does
#
#     coors_a37_nm[..., CA, :] = 0 ;  coors_a37_nm += ca_coors_nm[:, :, None, :]
#
# i.e. every atom of residue i is (a decoder-predicted offset) + CA_i. So for a
# FIXED latent, translating CA_i translates the whole of residue i rigidly, with
# Jacobian exactly the identity -- no decoder backward pass, no re-encoding, and
# no damage to the residue's internal bond lengths or angles. A steric
# correction computed in coordinate space can therefore be written straight
# onto `bb_ca`, which is the one state variable the decoder passes through
# unchanged.
#
# The price, stated up front: a projection on `bb_ca` can move the backbone
# but cannot touch residue identity or the side-chain internal geometry, both
# of which live in `local_latents` and have no closed-form inverse (that would
# need the encoder). Earlier work on this branch attributes ~57% of the surface
# deficit to the backbone and ~43% to identity assignment, so this operator
# addresses the larger half and provably cannot address the smaller one.


# Atom37 slots whose element is N or O, i.e. possible hydrogen-bond partners.
POLAR37 = torch.tensor([a[0] in ("N", "O") and a != "OXT" for a in ATOM37])


def _pad_atoms(coords_ang, atom_mask, A=14):
    """(B,L,37,3) + mask -> padded heavy atoms, mask, and a polar flag.

    The polar flag is what lets the steric term tell a clash from a hydrogen
    bond; see `residue_shortfall`.
    """
    B, L = coords_ang.shape[:2]
    out = coords_ang.new_zeros(B, L, A, 3)
    msk = torch.zeros(B, L, A, dtype=torch.bool, device=coords_ang.device)
    pol = torch.zeros(B, L, A, dtype=torch.bool, device=coords_ang.device)
    p37 = POLAR37.to(coords_ang.device)
    for b in range(B):
        for i in range(L):
            k = torch.nonzero(atom_mask[b, i], as_tuple=True)[0][:A]
            out[b, i, :len(k)] = coords_ang[b, i, k]
            msk[b, i, :len(k)] = True
            pol[b, i, :len(k)] = p37[k]
    return out, msk, pol


def residue_shortfall(pad, msk, pol, tau=3.4, tau_polar=2.6):
    """Required inter-residue separation, element-aware. (L,L) in Angstrom.

    WHY THIS IS NOT A SINGLE THRESHOLD, and it is a correction to this
    agent's first version. The protocol defines a clash as a heavy-atom pair
    below **2.2 A**. A hydrogen bond sits at **2.8-3.2 A**. A single steric
    threshold of 3.4 A therefore does not distinguish the two: it treats every
    hydrogen bond in the structure as an overlap to be pushed apart. Measured
    by Agent 5 on the uncorrected operator: 92.7% of H-bonded pairs targeted,
    15.1% broken, -21.6% H-bonds overall against FASPR's -4.7%.

    The physics the first version ignored is that the contact distance depends
    on the elements. Carbon-carbon van der Waals contact is ~3.4-3.7 A, but an
    N/O-to-N/O hydrogen-bonded contact is *supposed* to be 2.8-3.2 A. So polar
    pairs get `tau_polar` = 2.6 A, which sits BELOW the hydrogen-bond range and
    leaves real hydrogen bonds alone while still catching genuine overlaps.

    Returns the maximum shortfall over atom pairs for each residue pair, which
    is the separation the projection has to deliver.
    """
    L, A = pad.shape[0], pad.shape[1]
    f = pad.reshape(L * A, 3)
    m = msk.reshape(-1)
    pp = pol.reshape(-1)
    d = torch.cdist(f, f)
    thr = torch.where(pp[:, None] & pp[None], torch.full_like(d, tau_polar),
                      torch.full_like(d, tau))
    short = torch.clamp(thr - d, min=0.0)
    short = short * (m[:, None] & m[None])
    return short.reshape(L, A, L, A).amax(dim=(1, 3))


def residue_min_dist(pad, msk):   # kept: used by the diagnostics
    """Minimum heavy-atom distance between every residue pair. (L,L)."""
    L, A = pad.shape[0], pad.shape[1]
    f = pad.reshape(L * A, 3)
    d = torch.cdist(f, f)
    d = d.masked_fill(~(msk.reshape(-1)[:, None] & msk.reshape(-1)[None]),
                      float("inf"))
    return d.reshape(L, A, L, A).amin(dim=(1, 3))


def project_ca(ca_ang, dres=None, tau=3.4, ca_tau=4.5, bond=3.81,
               iters=3, damp=0.5, chain_iters=16, off_c=None, off_n=None,
               cn_bond=1.329, cn_iters=4, short_mat=True):
    """Closed-form steric + chain projection of a Ca trace, in Angstrom.

    Pure geometry: no network call of any kind. Two standard operators applied
    alternately, Gauss-Seidel style.

      1. STERIC PUSH. For every residue pair with |i-j| >= 2 whose clearance
         is below `tau`, separate the two residues along the Ca-Ca axis by the
         shortfall, half each. `dres` is the all-atom residue-residue minimum
         distance when available (one decoder FORWARD, no backward); when it
         is None the Ca-Ca distance itself is used with threshold `ca_tau`,
         and then the operator needs no decode at all.
         Equal and opposite, so the centroid is preserved exactly.

      2. CHAIN RESTORATION. Reset consecutive Ca-Ca distances to `bond`
         (3.81 A, the centre of the protocol's V1 band), half each. This is
         what keeps step 1 from stretching the chain.

      3. PEPTIDE BOND RESTORATION, and it is not optional. Constraining
         Ca-Ca alone is NECESSARY BUT NOT SUFFICIENT: a rigid translation
         keeps each residue's internal geometry exactly, but C(i) and
         N(i+1) sit off the Ca-Ca axis, so restoring the Ca-Ca *distance*
         while changing its *direction* still pulls the peptide bond apart.
         Measured without this step, 68% of peptide bonds end up more than
         0.1 A from ideal (see AGENT-4-guidance.md). With `off_c` and `off_n`
         -- the decoder's C and N offsets from Ca, which are constant under a
         rigid translation -- the C(i)-N(i+1) distance is just another
         distance constraint on the Ca variables and projects the same way.

    Returns the corrected trace; the caller applies the displacement.
    """
    x = ca_ang.clone()
    L = x.shape[0]
    ii, jj = torch.triu_indices(L, L, offset=2)
    for _ in range(iters):
        d_ca = torch.cdist(x, x)
        if dres is None:
            gap = d_ca[ii, jj]
            short = torch.clamp(ca_tau - gap, min=0.0)
        elif short_mat:
            # `dres` already holds the required separation per residue pair,
            # element-aware (see residue_shortfall)
            short = dres[ii, jj]
        else:
            short = torch.clamp(tau - dres[ii, jj], min=0.0)
        sel = short > 0
        if sel.any():
            a, b, s = ii[sel], jj[sel], short[sel]
            u = x[b] - x[a]
            u = u / (u.norm(dim=-1, keepdim=True) + 1e-8)
            shift = 0.5 * damp * s[:, None] * u
            acc = torch.zeros_like(x)
            acc.index_add_(0, a, -shift)
            acc.index_add_(0, b, shift)
            x = x + acc
        # The two chain constraints are INTERLEAVED, not run in sequence.
        # Run in sequence, whichever goes last wins and the other drifts: with
        # 4 Ca-Ca sweeps followed by 4 C-N sweeps the peptide bond came out
        # perfect (sd 0.005) but Ca-Ca left the V1 band (3.862, sd 0.130).
        # Alternating lets the Gauss-Seidel iteration find a point that
        # satisfies both.
        for _ in range(chain_iters):
            for tgt, oa, ob in ((bond, None, None),
                                (cn_bond, off_c, off_n)):
                if oa is None and tgt == cn_bond:
                    continue
                a = x[:-1] if oa is None else x[:-1] + oa[:-1]
                b = x[1:] if ob is None else x[1:] + ob[1:]
                v = b - a
                n = v.norm(dim=-1, keepdim=True) + 1e-8
                corr = 0.5 * (n - tgt) * v / n
                acc = torch.zeros_like(x)
                acc[:-1] += corr
                acc[1:] -= corr
                x = x + acc
    return x - x.mean(0, keepdim=True) + ca_ang.mean(0, keepdim=True)


class ProjectionHook:
    """Closed-form projection applied to the predicted clean Ca trace.

    `mode`:
      "ca"    Ca-Ca sterics only. NO decoder call at all -- pure geometry on
              an (n, L, 3) tensor, so the overhead is essentially zero.
      "atom"  all-atom sterics: one decoder FORWARD per guided step to get the
              residue-residue minimum heavy-atom distances. No backward pass.

    The correction is computed on the predicted clean sample x_1 and the
    resulting DISPLACEMENT is applied to the live state, scaled by `beta`:
    beta = 1 applies it in full. This is the same placement as the gradient
    update, so the two arms differ only in how the displacement is obtained.
    """

    def __init__(self, cap, mode="ca", beta=1.0, window=(0.15, 1.0), every=1,
                 ae=None, tau=3.4, ca_tau=4.5, bond=3.81, iters=3, damp=0.5,
                 chain_iters=16, clamp_ang=0.5, tau_polar=2.6):
        assert mode in ("ca", "atom")
        if mode == "atom":
            assert ae is not None, "mode='atom' needs the autoencoder"
        self.cap, self.mode, self.beta, self.ae = cap, mode, beta, ae
        self.window, self.every, self.clamp_ang = window, every, clamp_ang
        self.tau_polar = tau_polar
        self.kw = dict(tau=tau, ca_tau=ca_tau, bond=bond, iters=iters,
                       damp=damp, chain_iters=chain_iters)
        self.log = []

    def __call__(self, step, x):
        t = self.cap.t
        lo, hi = self.window
        if not (lo <= t <= hi) or (step % self.every) or self.beta == 0.0:
            return None
        ca1_nm = self.cap.x1("bb_ca").detach()           # (B, L, 3) nm
        ca1 = ca1_nm * 10.0                              # Angstrom
        dres = None
        if self.mode == "atom":
            with torch.no_grad():
                z1 = self.cap.x1("local_latents").detach()
                coords, _, am = decode_grad(self.ae, z1, ca1_nm)
        new = ca1.clone()
        viol = 0.0
        for b in range(ca1.shape[0]):
            if self.mode == "atom":
                pad, msk, pol = _pad_atoms(coords[b:b + 1], am[b:b + 1])
                dres = residue_shortfall(pad[0], msk[0], pol[0],
                                         tau=self.kw["tau"],
                                         tau_polar=self.tau_polar)
                viol += float((dres.triu(2) > 0).sum())
                ex = dict(off_c=coords[b][:, iC] - ca1[b],
                          off_n=coords[b][:, iN] - ca1[b])
            else:
                ex = {}
            new[b] = project_ca(ca1[b], dres, **self.kw, **ex)
        raw = (new - ca1) * self.beta                    # Angstrom
        raw_max = float(raw.norm(dim=-1).max())
        # DECLARED SAFEGUARD, part of the frozen config, not tuned. A steric
        # correction has no business moving a Ca by more than `clamp_ang` in
        # one of ~245 integration steps, and an early clean prediction that is
        # still poor can otherwise demand a displacement of tens of Angstrom
        # (measured: 150 A at a deliberately coarse 6-step schedule). Without
        # the clamp a single bad step could wreck the trajectory and confound
        # the pre-registered test of whether the correction persists.
        if self.clamp_ang is not None:
            n = raw.norm(dim=-1, keepdim=True)
            raw = raw * torch.clamp(self.clamp_ang / (n + 1e-8), max=1.0)
        delta_nm = raw * 0.1
        x["bb_ca"] = x["bb_ca"] + delta_nm
        self.log.append(dict(
            step=step, t=t, mode=self.mode,
            dnorm_bb_ca=float(delta_nm.flatten(1).norm(dim=1).mean()),
            max_shift_ang=float(raw.norm(dim=-1).max()),
            raw_max_shift_ang=raw_max, clamped=float(raw_max > self.clamp_ang),
            n_viol=viol / ca1.shape[0]))
        return None
