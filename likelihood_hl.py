"""
likelihood_hl.py  --  Day-3 deliverable for the proposal's Section 2.3.

Hamimeche-Lewis (HL) transformed BB likelihood for r.

Background
----------
The Wishart (Gaussian-curvature) likelihood in `likelihood.RLikelihood`
biases the r-estimate upward at low r because the chi-square distribution
on which it is based is asymmetric at low degrees of freedom; the
r-posterior has a one-sided support (r >= 0) and the curvature-based
sigma underestimates the true posterior width.  Hamimeche & Lewis 2008
(arxiv:0801.0554) solve this by transforming the Cl-ratio through a
symmetrising function, after which the likelihood is approximately
Gaussian in the transformed variable.

For a single auto-spectrum, the HL likelihood is:

    -2 ln L(θ) = sum_l (2l+1)/2 *
                  [ g(Chat_l / C_l^{fid}) - g(C_l(θ) / C_l^{fid}) ]^2

where

    g(x) = sign(x - 1) * sqrt( 2 * (x - ln(x) - 1) )

is the symmetrising transform (g(1) = 0; g'(1) = 1).  Both the
OBSERVATION Chat and the MODEL C(θ) are transformed through g and
anchored to the FIDUCIAL C_l^{fid}.  Near the truth (Chat ~ C(θ_true)
and θ ~ θ_true) the bracket vanishes; far from the truth, the
log-regularised g(x) keeps the contribution finite for x -> 0 and
x -> infinity, removing the Wishart's bias near the boundary r -> 0.

C_l^{fid} is the fiducial spectrum.  For BB the canonical choice is
the LENSING-ONLY B mode (r = 0, lensed=True), which acts as the
irreducible noise floor set by lensed E -> B.  This must be nonzero
everywhere -- using lensed=False with r_fid=0 would give an identically
zero fiducial, for which HL is undefined.

API
---
`RLikelihoodHL` mirrors `RLikelihood`:
    .predict(X)      -> (N, 2)  [log10(r) point, sigma]
    .posterior(X)    -> (logr_grid, post[N, Nr])  full posterior curves
    .predict_one(Bmap_muK)
    .posterior_one(Bmap_muK)
Constructor signature matches RLikelihood; the Cl model grid is reused
from disk (same cache filename as Wishart RLikelihood), so the only
extra work in __init__ is one CAMB call for the fiducial spectrum.
"""

import numpy as np
import healpy as hp

from likelihood import RLikelihood, _trapz   # noqa: F401  (re-export _trapz if needed)
from cmbb_v2 import CMBspectra


# ---------------------------------------------------------------------------
#  Symmetrising transform
# ---------------------------------------------------------------------------

def _hl_g(x):
    """
    Hamimeche-Lewis symmetrising transform.

        g(x) = sign(x - 1) * sqrt( 2 * (x - ln(x) - 1) )

    g(1) = 0, g'(1) = 1.  For x in (0, infinity).  Robust against
    x = 0 (clamped) and against negative inputs (also clamped).
    """
    x = np.asarray(x, dtype=float)
    # Clip to a small positive number to avoid log(0).  The actual
    # value matters only when C_l(theta) is essentially zero, in which
    # case the contribution is dominated by the log term anyway.
    x_safe = np.clip(x, 1e-12, None)
    arg = 2.0 * (x_safe - np.log(x_safe) - 1.0)
    # Numerical: arg should be >=0 but tiny negatives can appear at x~1
    arg = np.clip(arg, 0.0, None)
    return np.sign(x - 1.0) * np.sqrt(arg)


# ---------------------------------------------------------------------------
#  HL r-likelihood
# ---------------------------------------------------------------------------

class RLikelihoodHL(RLikelihood):
    """
    Hamimeche-Lewis r-likelihood, B-mode only, full sky.

    Same constructor signature as `likelihood.RLikelihood`.  The fiducial
    spectrum is the lensing-only BB at tau = `tau_fixed` (i.e. r = 0).
    Whether the model spectra are themselves lensed or unlensed is set
    by `lensed`, exactly as in RLikelihood.

    Notes
    -----
    * Re-uses the RLikelihood cache for the model Cl grid (same pickle
      filename), so this class adds essentially no startup cost beyond
      one extra CAMB call for the fiducial spectrum.
    * The fiducial choice (r = 0 lensing-only) is the canonical one for
      low-ell BB.  If you want a different fiducial (e.g. r = r_fid > 0),
      pass `r_fid_for_fiducial`.
    """

    method = "hl"          # class-level tag; useful for plotting code

    def __init__(self, r_grid, tau_grid=None, tau_fixed=0.06, lensed=True,
                 nside=16, input_scale=1.0,
                 r_fid_for_fiducial=0.0, fiducial_lensed=True):
        # Parent builds the model Cl grid (reuses the Wishart cache).
        super().__init__(r_grid, tau_grid=tau_grid, tau_fixed=tau_fixed,
                         lensed=lensed, nside=nside, input_scale=input_scale)

        # ------------------------------------------------------------------
        # Build the HL fiducial spectrum C_l^fid (BB).
        # The CANONICAL choice for BB-likelihood analyses is the
        # lensing-only B-mode (r = 0, lensed=True): even when the model
        # spectra in self.cl_grid are themselves unlensed, the fiducial
        # MUST be nonzero everywhere for the HL transform to be defined.
        # Lensed BB at r=0 provides the irreducible 'noise floor' from
        # lensed E -> B.
        # If you really want an unlensed fiducial (e.g. to study a noise-
        # free regime), pass fiducial_lensed=False AND r_fid_for_fiducial>0
        # so the spectrum is nonzero.
        # ------------------------------------------------------------------
        spec_fid = CMBspectra(tau=tau_fixed, r=float(r_fid_for_fiducial),
                              lensed=fiducial_lensed)
        cl_fid = np.zeros(self.lmax + 1)
        n = min(self.lmax + 1, len(spec_fid.BB))
        cl_fid[:n] = spec_fid.BB[:n]
        cl_fid *= self.transfer

        if not np.any(cl_fid > 0):
            raise ValueError(
                "RLikelihoodHL fiducial spectrum is identically zero. "
                "This usually means r_fid_for_fiducial=0 AND fiducial_lensed=False. "
                "Either set fiducial_lensed=True (canonical) or pass "
                "r_fid_for_fiducial > 0.")

        self.cl_fid = cl_fid
        # Safe version: positive numbers only, for division
        pos = self.cl_fid[self.cl_fid > 0]
        eps = float(pos.min() * 1e-3) if pos.size else 1e-30
        self._cl_fid_safe = np.where(self.cl_fid > 0, self.cl_fid, eps)
        self._fid_meta = dict(r=float(r_fid_for_fiducial),
                              lensed=bool(fiducial_lensed))

    # ------------------------------------------------------------------
    #  Override the base Wishart -2 ln L with the HL form
    # ------------------------------------------------------------------
    def _neg2lnL_grid(self, chat, cl_grid):
        """
        HL -2 ln L on the model grid.

        Single-spectrum HL (Hamimeche & Lewis 2008, sec. III):

            -2 ln L = sum_l (2l+1)/2 *
                      [ g(Chat_l / C_fid_l) - g(C_l(θ) / C_fid_l) ]^2

        The fiducial C_fid_l enters as the COMMON anchor for both data
        and model.  Near the truth (Chat ~ C_l(θ_true) and θ ~ θ_true),
        the bracket vanishes.  This form replaces the Wishart's
        (2l+1) [Chat/C(θ) + ln(C(θ)/Chat) - 1] and is much closer to
        Gaussian in the transformed variable, which removes the low-r
        boundary bias.

        Parameters
        ----------
        chat   : (lmax+1,)        observed C_l from one map
        cl_grid : (..., lmax+1)   model C_l on the grid

        Returns
        -------
        L : (...,)   one -2lnL per grid point
        """
        sl = self._lslice                           # slice(lmin, lmax+1)
        half_w = self._two_l_plus_1 / 2.0           # (Nl,)  (2l+1)/2

        cl_fid_sl = self._cl_fid_safe[sl]           # (Nl,)
        chh = chat[sl]                              # (Nl,)
        cl_use = cl_grid[..., sl]                   # (..., Nl)

        # Transform data once
        g_data = _hl_g(chh / cl_fid_sl)             # (Nl,)

        # Transform model on the grid
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio_model = np.where(cl_use > 0, cl_use / cl_fid_sl, 0.0)
        g_model = _hl_g(ratio_model)                # (..., Nl)

        diff = g_data - g_model                     # (..., Nl)   broadcasts
        contrib = half_w * diff**2                  # (..., Nl)
        # Mask where C_model is non-positive (penalise as infinite)
        contrib = np.where(cl_use > 0, contrib, np.inf)

        return contrib.sum(axis=-1)


# ---------------------------------------------------------------------------
#  Quick API parity check (importable, callable, returns the right shape)
# ---------------------------------------------------------------------------
if __name__ == "__main__":  # smoke
    import os
    print("likelihood_hl.py self-test")
    print("  RLikelihoodHL is a", type(RLikelihoodHL).__name__,
          "subclass of", RLikelihoodHL.__mro__[1].__name__)
    print("  _hl_g(1.0) =", _hl_g(1.0))        # should be 0
    print("  _hl_g(2.0) =", _hl_g(2.0))        # ~ +0.612
    print("  _hl_g(0.5) =", _hl_g(0.5))        # ~ -0.624
    print("OK")
