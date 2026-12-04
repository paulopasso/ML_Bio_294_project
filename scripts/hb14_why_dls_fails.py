"""Phase C mechanism: WHY does DLS produce no physical change downstream?

Both arms take the same relative LATENT step (guard 2). If DLS moves the
latents as far as J^T but moves the atoms far less, then DLS is spending its
step budget in directions the decoder barely responds to -- the low-gain
(small-singular-value) subspace that damping deliberately re-weights toward.

That is the reverse of what helped in the chi1 knob task. There the target was
a prescribed direction in canonical space and damping suppressed null-space
blow-up. Here the gradient g = J^T e is ALREADY in the right dual space, and
left-multiplying by (J^T J + lam^2 I)^-1 rotates the step toward low-gain
directions, which costs physical displacement per unit latent step.

Pure linear algebra on the real decoder Jacobians: no decoding beyond the 16
central-difference decodes needed to build them.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import warnings; warnings.filterwarnings("ignore")

from a4_guide import PhysicalObjective, decode_grad          # noqa: E402
from hb11_place_dls import block_jacobians, direction, BANK, AE  # noqa: E402
from laprot.encoder import Autoencoder                        # noqa: E402

rng = np.random.default_rng(3)
bank = dict(np.load(BANK, allow_pickle=True))
Z, CA = bank["hinoise_s0_z"], bank["hinoise_s0_ca"]
ae = Autoencoder(AE)
obj = PhysicalObjective(w_rep=1.0, w_place=1.0)

rows = []
for b in range(4):
    z, ca = Z[b].astype(float), CA[b].astype(float)
    zt = torch.tensor(z[None], dtype=torch.float32).requires_grad_(True)
    cat = torch.tensor(ca[None], dtype=torch.float32)
    with torch.enable_grad():
        coords, lg, am = decode_grad(ae, zt, cat)
        E, _ = obj(coords, lg, am)
        E.backward()
    g = zt.grad[0].numpy()
    J = block_jacobians(ae, z, ca)
    for arm in ("JT", "DLS", "Jp", "rand"):
        d = direction(arm, g, J, rng)
        # the relative-step rule: every arm is rescaled to the same latent rms
        d = d / (np.linalg.norm(d) / np.sqrt(d.size))
        # physical displacement this unit-latent step actually produces
        phys = np.linalg.norm(np.einsum("ipk,ik->ip", J, d))
        # and how much of it goes DOWNHILL on the objective
        desc = float(np.sum(g * d)) / (np.linalg.norm(g) * np.linalg.norm(d))
        rows.append(dict(sample=b, arm=arm, phys_per_latent=phys,
                         cos_with_gradient=desc))

df = __import__("pandas").DataFrame(rows)
t = df.groupby("arm")[["phys_per_latent", "cos_with_gradient"]].mean()
t["phys_rel_to_JT"] = t.phys_per_latent / t.loc["JT", "phys_per_latent"]
print("=== why DLS does nothing downstream ===")
print("physical displacement produced per unit of latent step, and the")
print("cosine between the step and the true objective gradient:\n")
print(t.round(4).to_string())
print("\n(all arms take the SAME latent step by construction; a small")
print(" phys_per_latent means the step is spent in directions the decoder")
print(" barely responds to)")
json.dump(t.round(4).to_dict("index"),
          open("results/hb/hb14_why.json", "w"), indent=2)
print("\nwrote results/hb/hb14_why.json")
