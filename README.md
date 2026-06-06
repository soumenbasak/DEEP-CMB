# tauttosnet_EBmap_minimal

Two notebooks for inferring the tensor-to-scalar ratio $r$ from
simulated CMB B-mode maps at NSIDE=16.

- `proposal_pipeline_cnn.ipynb` — CNN only.
- `proposal_pipeline_cnn_vs_lh.ipynb` — CNN plus Hamimeche–Lewis
  likelihood, on the same train/test split.

Both notebooks set `np.random.seed(786)` in the setup cell for
reproducibility, and read the simulator configuration (NSIDE, lensing
flag, tau) directly from the `cmb` object that the simulator returns.

## Files

```
README.md
proposal_pipeline_cnn.ipynb           CNN only
proposal_pipeline_cnn_vs_lh.ipynb     CNN + HL likelihood comparison
pipeline.py                           CNN/HL runners + build_X
cmbb_v2.py                            CAMB + HEALPix simulator
net.py                                HEALPix CNN architecture
likelihood.py                         RLikelihood base class
likelihood_hl.py                      Hamimeche-Lewis likelihood
config.py                             path configuration
Data/beam_coswin_ns16.fits            simulator beam
DB/                                   CAMB cache (filled on first run)
outputs/                              PDF/PNG and .npz output
```

## Dependencies

```bash
pip install camb healpy tqdm scipy scikit-learn tensorflow numpy matplotlib
pip install git+https://github.com/ai4cmb/nnhealpix.git
```

`nnhealpix` is only on GitHub, not PyPI.

## Running

Open either notebook and Restart & Run All. At NSIM=10000 the run
takes roughly half an hour on CPU, a few minutes on GPU. Drop NSIM
to 2000 in the Simulations cell for a quick test.

Outputs land in `outputs/`:
- `CNN_residuals.{pdf,png}` (Version 1) or `CNN_vs_LH.{pdf,png}` (Version 2)
- `cnn_data.npz` (Version 1) or `cnn_vs_lh_data.npz` (Version 2)

The .npz files exist so the replot section at the bottom of each
notebook can regenerate the figure without rerunning training.

## Replotting

Each notebook ends with three cells: load, parameters, regenerate.
After the first full run, just edit the parameters cell and re-run
the regenerate cell to iterate on colors, bins, labels, figure size,
etc. The load cell handles both the same-kernel case (uses the
in-memory results) and the fresh-kernel case (reads from the .npz).
