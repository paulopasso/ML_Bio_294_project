"""Wrapper around La-Proteina's latent flow model (LD1), for CPU sampling.

Everything else in this project interprets the AUTOENCODER: what `z` contains,
how it is arranged, what it costs. That leaves the central claim of section 1b
one step short. We measure that ~59% of the code's bits describe the global
frame, and infer that the generative model must therefore spend capacity
modelling pose -- but the autoencoder alone cannot show that, because the
latent distribution it induces is not the distribution the flow model learns
to sample. This wrapper closes that gap by sampling LD1 directly.

The upstream entry point (`proteinfoundation/generate.py`) cannot be used
here: `setup()` hard-asserts `torch.cuda.is_available()`, because its default
pipeline runs ESMFold for designability. We only need the latents, so this
replicates the body of `Proteina.predict_step` and returns the raw
`gen_samples` dict -- which carries `local_latents` (the generated z) and
`bb_ca` (the generated Ca trace) before any formatting.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import partial
from pathlib import Path

import torch

from .encoder import REPO, _add_paths

CONFIGS = REPO / "configs"


@contextmanager
def _full_unpickle():
    """Force `weights_only=False` for nested checkpoint loads.

    `Proteina.load_autoencoder` calls `AutoEncoder.load_from_checkpoint(...)`
    without `weights_only=False`, so under torch >= 2.6 it hits the restricted
    unpickler and dies on the `omegaconf.DictConfig` that Lightning stored in
    `hyper_parameters`. We cannot pass the flag through, so it is forced here
    for the duration of model construction only. The file's integrity is
    established by its SHA-256 instead, which is the check that actually
    matters (see README).
    """
    orig = torch.load

    def patched(*a, **kw):
        kw["weights_only"] = False
        return orig(*a, **kw)

    torch.load = patched
    try:
        yield
    finally:
        torch.load = orig


class FlowSampler:
    """LD1 (unconditional, no triangular updates, up to 512 residues).

    LD1 is the model that pairs with AE1, which is the autoencoder every other
    result in this project uses -- so the latents it generates live in exactly
    the same 8-d space as the encoded latents we have been analysing.
    """

    def __init__(self, ld_ckpt: str | Path, ae_ckpt: str | Path,
                 device: str = "cpu", nsteps: int | None = None,
                 config_name: str = "inference_ucond_notri"):
        _add_paths()
        import hydra
        from proteinfoundation.proteina import Proteina

        with hydra.initialize_config_dir(str(CONFIGS), version_base=hydra.__version__):
            cfg = hydra.compose(config_name=config_name)
        if nsteps is not None:
            cfg.generation.args.nsteps = nsteps
        self.cfg = cfg
        self.device = device

        store = Path(ld_ckpt).resolve().parent / "_ld_tmp"
        with _full_unpickle():
            self.model = Proteina.load_from_checkpoint(
                str(ld_ckpt), map_location=device, strict=False,
                autoencoder_ckpt_path=str(ae_ckpt), store_dir=str(store))
        self.model.configure_inference(cfg.generation, nn_ag=None)
        self.model.eval().to(device)
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def sample(self, nres: int, nsamples: int, seed: int | None = None,
               hook=None, extra_batch: dict | None = None) -> dict:
        """Generate `nsamples` proteins of length `nres`.

        Returns the raw flow-matching output, so the generated latent is
        available directly rather than only through decoded coordinates:
          z        (nsamples, nres, 8)   generated local latents
          ca_nm    (nsamples, nres, 3)   generated Ca trace, nanometres
          coords_ang, aatype, mask       the decoded all-atom structure

        `hook`, if given, is called as ``hook(step, x)`` after every
        integration step, where `step` is the 0-based index of the step just
        taken and `x` is the live state dict (``local_latents``, ``bb_ca``,
        ...). It may modify `x` in place, or return a replacement dict. This
        is the only way to intervene *inside* the trajectory: upstream's
        `full_simulation` takes no callback, so the hook is installed by
        wrapping the flow matcher's bound `simulation_step` for the duration
        of this call and restoring it afterwards, in a finally block, so a
        raised exception cannot leave the model patched.

        Steps are counted by call, which is exact because `full_simulation`
        calls `simulation_step` exactly once per step and nothing else on this
        object does.

        `extra_batch`, if given, is merged into the batch dict handed to the
        flow matcher. This is what MOTIF CONDITIONING needs, and it is the
        only supported way to reach it from here: upstream builds these keys
        in `GenDataset.__getitem__` (datasets/gen_dataset.py:405-428), which
        is unreachable because `generate.py:setup()` hard-asserts CUDA. The
        six keys a motif model expects are

            motif_mask       (bs, nres, 37)     bool
            x_motif          (bs, nres, 37, 3)  float, MOTIF-CENTERED
            seq_motif_mask   (bs, nres)         bool
            seq_motif        (bs, nres)         long, residue types
            mask             (bs, nres)         bool

        plus `nres`/`nsamples`, which are built here as before. Two
        requirements that are easy to get wrong and silently degrade results:

        * `x_motif` must be centered on the motif's own centroid and then
          multiplied by the mask, exactly as upstream does
          (gen_dataset.py:255-260). Absolute PDB coordinates are wrong.
        * the motif configs set `center_every_step: False`, unlike the
          unconditional ones, because per-step zero-CoM projection is
          incompatible with absolute motif placement. Construct this sampler
          with `config_name="inference_motif_idx_aa"` so that comes from the
          config rather than being patched in by hand.

        Nothing is validated here beyond key names: the model's own feature
        factory will raise if a tensor has the wrong shape, and silently
        mis-centered coordinates cannot be detected from shapes alone.
        """
        import lightning as L
        if seed is not None:
            L.seed_everything(seed, verbose=False)

        m = self.model
        inf = m.inf_cfg
        batch = {"nres": torch.tensor([nres]), "nsamples": torch.tensor([nsamples])}
        if extra_batch:
            unknown = set(extra_batch) & {"nres", "nsamples"}
            if unknown:
                raise ValueError(f"extra_batch may not override {sorted(unknown)}")
            batch.update({k: (v.to(self.device) if torch.is_tensor(v) else v)
                          for k, v in extra_batch.items()})

        fn = partial(m.predict_for_sampling, n_recycle=inf.get("n_recycle", 0))

        original_step = m.fm.simulation_step
        if hook is not None:
            counter = {"i": 0}

            def stepped(*a, **kw):
                x_new = original_step(*a, **kw)
                i = counter["i"]
                counter["i"] += 1
                replaced = hook(i, x_new)
                return x_new if replaced is None else replaced

            m.fm.simulation_step = stepped
        try:
            gen, extra = m.fm.full_simulation(
            batch=batch, predict_for_sampling=fn,
            nsteps=inf.args.nsteps, nsamples=nsamples, n=nres,
            self_cond=inf.args.self_cond, sampling_model_args=inf.model,
            device=self.device,
            save_trajectory_every=0,
            guidance_w=inf.args.get("guidance_w", 1.0),
                ag_ratio=inf.args.get("ag_ratio", 0.0),
            )
        finally:
            m.fm.simulation_step = original_step
        prots = m.sample_formatting(x=gen, extra_info=extra,
                                   ret_mode="coors37_n_aatype")
        out = {
            "z": gen["local_latents"].float().cpu().numpy(),
            "ca_nm": gen["bb_ca"].float().cpu().numpy(),
            "coords_ang": prots["coors"].float().cpu().numpy(),
            "aatype": prots["residue_type"].cpu().numpy(),
            "mask": prots["mask"].bool().cpu().numpy(),
        }
        return out
