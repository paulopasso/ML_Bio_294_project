# Literature and novelty: atomistic dependency recovery

Reviewed alongside the cheap diagnostics, per the brief's §14.

## What is already established, and therefore not ours to claim

**Side-chain interdependence.** Well established, and modelled generatively
since at least BASILISK (Harder et al., *BMC Bioinformatics* 2010), a dynamic
Bayesian network over side-chain conformational space evaluated by KL
divergence with and without backbone dependency, including pairwise histograms.
Backbone-dependent rotamer libraries (Dunbrack) are older still. We cannot
claim to have discovered that neighbouring side chains are correlated.

**Fixed-backbone packing.** Rosetta packing, PIPPack, DiffPack (torsional
diffusion, autoregressive over residues — an explicit mechanism for
inter-residue dependence), FlowPacker, OPUS-Rota5. ROTAS provides a
rotamer-dependent atomic statistical potential for exactly this assessment
problem.

**Aggregate-posterior / prior-hole mismatch in latent generative models.** The
general phenomenon — that a decoder reconstructs better than the generative
prior samples — is a standard VAE result, with an established family of fixes:
flexible or learned priors, post-hoc density estimation on the aggregate
posterior, KDE-based aggregate-posterior matching, distribution-matching VAEs,
and second-stage latent diffusion priors. Diffusion and flow models are
specifically argued to mitigate prior holes by construction. So "latent
distribution calibration" is not a novel method, and neither is the
observation that reconstruction can outrun sampling.

**Reward-guided latent search over this exact model.** Proteina-Complexa
performs inference-time reward-guided search over La-Proteina's latent
generator (beam search, Feynman–Kac steering, no differentiability required).
Any guided-latent-search contribution from this project must be positioned
against it, not offered as new.

**Covariance / copula correction, graph corrections, repeated encoding, flow
re-noising.** All pre-existing technique families. The brief is explicit that
none may be claimed as fundamentally new, and we do not.

## What would have been new, and whether we got it

The available contribution was never a method. It was a *measurement*: locating
a conditional-dependency failure in a **partially latent** atomistic protein
generator, separating representation from sampling, and establishing the
mechanism.

We did not get it. §4 of `FINDINGS` sets out why: the joint-dependency claim
could not be separated from the already-documented marginal deficit at these
sample sizes, and every verified latent-distribution measure came out matching.
What remains is a set of corrections to prior claims — useful to this project,
not a contribution to the literature.

One narrow methodological point may be worth keeping: **comparing a generative
arm against an autoencoder reconstruction of the very structures used as the
reference is an invalid baseline**, because the reconstruction's sampling noise
cancels against the reference's. Our arm beat its own permutation floor by
0.52, which is impossible for an independent sample, and the artefact was large
enough to manufacture a 0.79 "headroom" that collapses to ~0.1 when the
reference is held out. Reconstruction-as-reference is a common construction in
this literature, so the warning has some general value. It is a cautionary note,
not a paper.

## Sources

- BASILISK: https://bmcbioinformatics.biomedcentral.com/articles/10.1186/1471-2105-11-306
- ROTAS: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4262145/
- OPUS-Rota5: https://www.biorxiv.org/content/10.1101/2023.10.17.562673.full.pdf
- Challenges in deep generative protein design: https://arxiv.org/pdf/2411.18568
- Matching aggregate posteriors in the VAE: https://arxiv.org/pdf/2311.07693
- Distribution Matching VAE: https://arxiv.org/pdf/2512.07778
- From variational to deterministic autoencoders: https://arxiv.org/pdf/1903.12436
- Problematic global optima of VAEs: https://arxiv.org/pdf/2003.07756
