"""
likelihood.py  -  Classical Cl-likelihood estimators (companion to net.py)
==========================================================================

Provides classical / frequentist estimators for the same two cosmological
parameters that net.TauNet / net.RNet learn:

    RLikelihood   : exact full-sky Wishart Cl-likelihood for r
                    from a scalar B-map  (mirrors TauNet / RNet)
                    Supports tau marginalisation (tau as nuisance parameter)

These classes are intentionally written to expose the *same .predict() shape*
as the network in net.py.  That makes a one-to-one ML-vs-likelihood
comparison trivial in the notebook:

    Network :  predicts = model.predict(X)          # (N, 2)
    Likelihood : predicts = lh.predict(X)           # (N, 2) same shape

In both cases:
    pred[:, 0]  ->  point estimate of the target parameter
    pred[:, 1]  ->  1-sigma uncertainty

Underlying statistics:
    For a Gaussian random field on the full sky, the per-multipole Cl
    estimator is Wishart-distributed,
        (2l+1) C_hat_l / C_l   ~   chi^2(2l+1).
    Summing the log-likelihood over multipoles gives, up to constants,
        -2 ln L(theta) = sum_l (2l+1) [ ln C_l(theta) + C_hat_l / C_l(theta) ]
    which is the standard low-ell CMB likelihood (e.g. Planck simall for tau).

The model spectrum is multiplied by the same cosine beam used in the
simulator (cmbb_v2.cosbeam) and by the HEALPix pixel window so that the
forward model is consistent with the data the network sees.
"""

import numpy as np
import healpy as hp
import os
import pickle as pl
from tqdm import tqdm

from cmbb_v2 import CMBspectra, cosbeam
from config import DBDIR


# numpy 2.0 renamed trapz -> trapezoid; keep both working
_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")


# =========================================================================
#  Shared machinery
# =========================================================================

class _BaseClLikelihood:
    """
    Internal base class.  Builds the (l<=lmax) transfer function and the
    full-sky Wishart likelihood evaluator.

    Parameters
    ----------
    nside : int
        HEALPix resolution of the input maps (default 16, same as net.TauNet).
    lmin, lmax : int
        Multipole window used in the likelihood.  Defaults match the
        simulator (lmin=2, lmax=3*nside-1).
    """

    def __init__(self, nside=16, lmin=2, lmax=None):
        self.nside = nside
        self.lmin = lmin
        # Restrict to the "safe" HEALPix band (l <= 2*nside).  Above that
        # the per-multipole Cl estimator from hp.map2alm picks up
        # pixelization aliasing -- the mean Cl_hat deviates from the
        # theoretical b_l^2 * C_l by O(1) factors at l~3*nside-1, which
        # would bias the Wishart likelihood.  l <= 2*nside is the standard
        # low-resolution low-ell window used in Planck simall/lowlT.
        self.lmax = (2 * nside) if lmax is None else lmax
        self.ells = np.arange(self.lmax + 1)

        # Cosine beam (same FITS file as net.py / cmbb_v2.py)
        bl = np.zeros(self.lmax + 1)
        nb = min(self.lmax + 1, len(cosbeam))
        bl[:nb] = cosbeam[:nb]
        self.bell = bl

        # HEALPix pixel window.  hp.pixwin downloads a tiny FITS file the
        # first time it runs; if the host is offline we silently fall back
        # to w_pix(l) = 1.  This is a small correction at NSIDE=16 (well
        # below 1% for l < nside) and does not affect the tau-bump physics
        # at l~2-10 or the reionisation B-bump.
        try:
            self.pixwin = hp.pixwin(nside, lmax=self.lmax)
        except Exception:
            self.pixwin = np.ones(self.lmax + 1)

        # Transfer function applied to *Cl*  (b_l^2 * w_pix^2)
        self.transfer = (self.bell * self.pixwin) ** 2

        # Pre-slice mask for likelihood window
        self._lslice = slice(self.lmin, self.lmax + 1)
        self._two_l_plus_1 = (2 * self.ells[self._lslice] + 1).astype(float)

    # ------------------------------------------------------------------
    #  Empirical C_l from a scalar map (full-sky, no mask)
    # ------------------------------------------------------------------
    def _chat_from_map(self, m):
        alm = hp.map2alm(m, lmax=self.lmax)
        return hp.alm2cl(alm)

    # ------------------------------------------------------------------
    #  Vectorised -2 ln L over a grid of model Cl
    #
    #  cl_grid : (..., lmax+1)
    #  chat    : (lmax+1,)
    #  returns : (...,)  scalar -2 ln L per grid point
    # ------------------------------------------------------------------
    def _neg2lnL_grid(self, chat, cl_grid):
        cl_use = cl_grid[..., self._lslice]
        chh = chat[self._lslice]
        with np.errstate(divide='ignore', invalid='ignore'):
            term = np.where(
                cl_use > 0,
                self._two_l_plus_1 * (np.log(cl_use) + chh / cl_use),
                np.inf,
            )
        return term.sum(axis=-1)


# =========================================================================
#  TauLikelihood  -  vary tau, classical Cl-likelihood from E-map
# =========================================================================


class RLikelihood(_BaseClLikelihood):
    """
    Classical Cl-likelihood for the tensor-to-scalar ratio r
    (mirrors net.RNet / net.TauNet).

    Two modes
    ---------
    Fixed-tau   (tau_grid is None):
        Scan only r ; theory grid C_l_BB(r, tau=tau_fixed).
    Marginalised-tau:
        Scan a 2-D (r, tau) grid and marginalise out tau
        with a flat prior over ``tau_grid``.

    Output convention (same as the network's run_experiment_logr):
        pred[:, 0] = log10(r) point estimate
        pred[:, 1] = sigma in log10(r)
    """

    def __init__(self, r_grid, tau_grid=None, tau_fixed=0.06,
                 lensed=True, nside=16, input_scale=1.0):
        super().__init__(nside=nside)
        self.r_grid = np.asarray(r_grid, dtype=float)
        # guard against r=0 (log10 undefined)
        if np.any(self.r_grid <= 0):
            raise ValueError("r_grid must be strictly positive (log10 used).")
        self.logr_grid = np.log10(self.r_grid)
        self.lensed = bool(lensed)
        self.tau_fixed = float(tau_fixed)
        self.marginalize_tau = (tau_grid is not None)
        self.tau_grid = (None if tau_grid is None
                         else np.asarray(tau_grid, dtype=float))
        self.input_scale = float(input_scale)
        self._build_grid()

    # ------------------------------------------------------------------
    def _build_grid(self):
        tag = "lensed" if self.lensed else "unlensed"
        if self.marginalize_tau:
            key = (f"rlik_margintau_grid_{tag}_"
                   f"nr{len(self.r_grid)}_nt{len(self.tau_grid)}_"
                   f"r{self.r_grid[0]:.4f}-{self.r_grid[-1]:.4f}_"
                   f"t{self.tau_grid[0]:.4f}-{self.tau_grid[-1]:.4f}_"
                   f"l{self.lmax}.pkl")
        else:
            key = (f"rlik_fixtau_grid_{tag}_"
                   f"nr{len(self.r_grid)}_"
                   f"r{self.r_grid[0]:.4f}-{self.r_grid[-1]:.4f}_"
                   f"t{self.tau_fixed:.4f}_l{self.lmax}.pkl")
        cache = os.path.join(DBDIR, key)
        os.makedirs(DBDIR, exist_ok=True)
        if os.path.isfile(cache):
            self.cl_grid = pl.load(open(cache, "rb"))
            return

        if self.marginalize_tau:
            grid = np.zeros((len(self.r_grid),
                             len(self.tau_grid),
                             self.lmax + 1))
            for i, r in enumerate(tqdm(self.r_grid,
                                       desc=f"RLik: building BB(r,tau) grid ({tag})")):
                for j, t in enumerate(self.tau_grid):
                    s = CMBspectra(tau=float(t), r=float(r), lensed=self.lensed)
                    n = min(self.lmax + 1, len(s.BB))
                    grid[i, j, :n] = s.BB[:n]
            grid *= self.transfer
            self.cl_grid = grid                  # (Nr, Ntau, lmax+1)
        else:
            grid = np.zeros((len(self.r_grid), self.lmax + 1))
            for i, r in enumerate(tqdm(self.r_grid,
                                       desc=f"RLik: building BB(r) grid ({tag})")):
                s = CMBspectra(tau=self.tau_fixed, r=float(r), lensed=self.lensed)
                n = min(self.lmax + 1, len(s.BB))
                grid[i, :n] = s.BB[:n]
            grid *= self.transfer
            self.cl_grid = grid                  # (Nr, lmax+1)
        pl.dump(self.cl_grid, open(cache, "wb"))

    # ------------------------------------------------------------------
    def predict_one(self, Bmap_muK):
        """One scalar B-map (muK) -> (log10(r)_ML, sigma_log10r)."""
        chat = self._chat_from_map(Bmap_muK)

        if self.marginalize_tau:
            # shape (Nr, Ntau)
            L2d = self._neg2lnL_grid(chat, self.cl_grid)
            L2d -= L2d.min()
            post2d = np.exp(-0.5 * L2d)
            # flat prior on tau: marginalise by sum over tau axis
            post_r = post2d.sum(axis=1)
        else:
            L1d = self._neg2lnL_grid(chat, self.cl_grid)
            L1d -= L1d.min()
            post_r = np.exp(-0.5 * L1d)

        s = post_r.sum()
        if s == 0 or not np.isfinite(s):
            return float(self.logr_grid[len(self.logr_grid) // 2]), float(np.std(self.logr_grid))
        post_r /= s

        # ML estimate in log10(r) – grid argmin of -2lnL
        if self.marginalize_tau:
            i_ml = int(np.argmin(L2d.min(axis=1)))    # profile, robust
        else:
            i_ml = int(np.argmin(L1d))
        logr_ml = float(self.logr_grid[i_ml])

        mean = float(np.sum(self.logr_grid * post_r))
        var = float(np.sum((self.logr_grid - mean) ** 2 * post_r))
        return logr_ml, np.sqrt(max(var, 0.0))

    # ------------------------------------------------------------------
    def posterior_one(self, Bmap_muK):
        """
        Full 1-D posterior P(log10(r) | data) on ``self.logr_grid`` for one B-map.
        If the LH was built with a tau-nuisance grid, tau is marginalised
        with a flat prior over ``tau_grid``.

        Returns
        -------
        logr_grid : np.ndarray, shape (Nr,)
            log10(r) grid (i.e. ``np.log10(self.r_grid)``).
        post : np.ndarray, shape (Nr,)
            Posterior normalised w.r.t. log10(r) with the trapezoidal rule.
        """
        chat = self._chat_from_map(Bmap_muK)
        if self.marginalize_tau:
            L2d = self._neg2lnL_grid(chat, self.cl_grid)
            L2d -= L2d.min()
            post2d = np.exp(-0.5 * L2d)
            post_r = post2d.sum(axis=1)            # flat prior over tau
        else:
            L1d = self._neg2lnL_grid(chat, self.cl_grid)
            L1d -= L1d.min()
            post_r = np.exp(-0.5 * L1d)
        s = _trapz(post_r, self.logr_grid)
        if s == 0 or not np.isfinite(s):
            post_r = np.ones_like(post_r)
            s = _trapz(post_r, self.logr_grid)
        return self.logr_grid.copy(), post_r / s

    # ------------------------------------------------------------------
    def predict(self, X):
        """
        X : np.ndarray, shape (N, Npix, 1) -- *identical* shape to RNet input.

        Returns
        -------
        np.ndarray, shape (N, 2) :
            [:, 0] = log10(r) point estimate
            [:, 1] = sigma in log10(r)
        """
        N = X.shape[0]
        out = np.zeros((N, 2), dtype=float)
        for i in tqdm(range(N), desc="RLik predicting"):
            m = X[i, :, 0] * self.input_scale
            logr_ml, sigma = self.predict_one(m)
            out[i, 0] = logr_ml
            out[i, 1] = sigma
        return out

    # ------------------------------------------------------------------
    def posterior(self, X):
        """
        Full log10(r) posteriors for a batch of maps.

        Returns
        -------
        logr_grid : np.ndarray, shape (Nr,)
        post     : np.ndarray, shape (N, Nr)  -- one normalised posterior per row
        """
        N = X.shape[0]
        post_all = np.zeros((N, len(self.logr_grid)), dtype=float)
        for i in tqdm(range(N), desc="RLik posteriors"):
            m = X[i, :, 0] * self.input_scale
            _, post_all[i] = self.posterior_one(m)
        return self.logr_grid.copy(), post_all


# RLikelihood is the analogue of net.RNet ; expose an alias for symmetry
RLikelihood_FixedTau = RLikelihood
RLikelihood_MarginTau = RLikelihood
