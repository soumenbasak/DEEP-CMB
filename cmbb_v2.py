"""
cmbb_v2.py  –  CMB polarization simulator (lensed / unlensed comparison)
=========================================================================

Generates CMB Q/U maps from CAMB spectra, then reconstructs scalar E-map
and B-map via healpy.map2alm_spin.

The key switch is ``lensed``:

    lensed=False  →  unlensed scalar spectra  (+ tensor if r > 0)
    lensed=True   →  lensed   scalar spectra  (+ tensor if r > 0)

Two map classes (one per target parameter, same as collaborator style):

    CMBmapTau  –  varies tau,  r = 0       →  E-map for CNN
    CMBmapR    –  varies r,    tau fixed    →  B-map for CNN

Each class can be instantiated in lensed or unlensed mode, producing
independent cache directories so both datasets coexist cleanly.

Follows the coding conventions of the collaborator taunet/cmbb.py
(caching, deterministic seeds, beam handling, etc.)
"""

import numpy as np
import matplotlib.pyplot as plt
from tqdm import *
import camb
import healpy as hp
import os
import pickle as pl
from typing import Union
import warnings
import hashlib
from config import DBDIR, DATADIR


# ── beam window function (same FITS file as collaborator code) ───────────
cosbeam = hp.read_cl(os.path.join(DATADIR, 'beam_coswin_ns16.fits'))[0]


def cli(cl):
    """Safe inverse of a power spectrum."""
    ret = np.zeros_like(cl)
    ret[np.where(cl > 0)] = 1.0 / cl[np.where(cl > 0)]
    return ret


# =========================================================================
#  CMBspectra  –  theoretical power spectra from CAMB
# =========================================================================

class CMBspectra:
    """
    Compute and cache CMB power spectra for given (tau, r, lensed).

    Parameters
    ----------
    H0, ombh2, omch2, ns, mnu : float
        Fixed cosmological parameters (collaborator defaults).
    tau : float
        Reionization optical depth.
    r : float
        Tensor-to-scalar ratio (0 = no tensors).
    lensed : bool
        True  → use ``get_lensed_scalar_cls``   (lensing included)
        False → use ``get_unlensed_scalar_cls``  (no lensing)
    """

    def __init__(
        self,
        H0=67.32,
        ombh2=0.02237,
        omch2=0.1201,
        ns=0.9651,
        mnu=0.06,
        tau=0.06,
        r=0.0,
        lensed=True,
    ) -> None:
        tag = "lensed" if lensed else "unlensed"
        self.libdir = os.path.join(DBDIR, f"spectra_v2_{tag}")
        os.makedirs(self.libdir, exist_ok=True)

        self.tau = float(tau)
        self.r = float(r)
        self.lensed = lensed

        tag_tau = str(self.tau).replace('.', 'p')
        tag_r = str(self.r).replace('.', 'p')
        fname = os.path.join(self.libdir, f"tau_{tag_tau}_r_{tag_r}.pkl")

        if not os.path.isfile(fname):
            pars = camb.CAMBparams()
            pars.set_cosmology(H0=H0, ombh2=ombh2, omch2=omch2, mnu=mnu, tau=self.tau)
            pars.InitPower.set_params(ns=ns, r=self.r)
            pars.set_for_lmax(284, lens_potential_accuracy=0)

            if self.r > 0:
                pars.WantTensors = True

            results = camb.get_results(pars)

            # ── scalar spectra (lensed or unlensed) ──────────────────
            if self.lensed:
                scalar_cls = results.get_lensed_scalar_cls(CMB_unit="muK", raw_cl=True)
            else:
                scalar_cls = results.get_unlensed_scalar_cls(CMB_unit="muK", raw_cl=True)

            # ── tensor spectra (only when r > 0) ────────────────────
            if self.r > 0:
                tensor_cls = results.get_tensor_cls(CMB_unit="muK", raw_cl=True)
            else:
                tensor_cls = np.zeros_like(scalar_cls)

            # align lengths (tensor array may be shorter)
            lmin = min(len(scalar_cls), len(tensor_cls))
            scalar_cls = scalar_cls[:lmin]
            tensor_cls = tensor_cls[:lmin]

            # total = scalar + tensor
            #   CAMB column order:  0=TT  1=EE  2=BB  3=TE
            total_cls = scalar_cls.copy()
            total_cls[:, 0] += tensor_cls[:, 0]   # TT
            total_cls[:, 1] += tensor_cls[:, 1]   # EE
            total_cls[:, 2] += tensor_cls[:, 2]   # BB
            total_cls[:, 3] += tensor_cls[:, 3]   # TE

            cache = {
                "scalar_cls": scalar_cls,
                "tensor_cls": tensor_cls,
                "total_cls": total_cls,
            }
            pl.dump(cache, open(fname, "wb"))
        else:
            cache = pl.load(open(fname, "rb"))

        self.scalar_cls = cache["scalar_cls"]
        self.tensor_cls = cache["tensor_cls"]
        self.total_cls = cache["total_cls"]

        self.EE = self.total_cls[:, 1]           # scalar (+ tensor) EE
        self.BB = self.total_cls[:, 2]           # scalar (+ tensor) BB
        self.BB_scalar = self.scalar_cls[:, 2]   # scalar-only BB
        self.ell = np.arange(len(self.EE))

    def save_power(self, libdir, retfile=False):
        tag_tau = str(self.tau).replace('.', 'p')
        tag_r = str(self.r).replace('.', 'p')
        tag = "lensed" if self.lensed else "unlensed"
        fname = os.path.join(libdir, f"{tag}_cls_tau_{tag_tau}_r_{tag_r}.dat")
        if not os.path.isfile(fname):
            np.savetxt(fname, self.total_cls)
        if retfile:
            return fname


# ── hashing utility (same as collaborator code) ─────────────────────────

def hash_float_array(arr):
    sorted_arr = np.sort(arr)
    tuple_arr = tuple(sorted_arr)
    hash_object = hashlib.sha256(str(tuple_arr).encode())
    hash_hex = hash_object.hexdigest()
    return hash_hex


# =========================================================================
#  CMBmapTau  –  vary tau (r = 0)  →  Q/U  →  E-map
# =========================================================================

class CMBmapTau:
    """
    Generate Q/U maps with varying tau (r fixed to 0), then reconstruct
    E-mode scalar maps for CNN input.

    Parameters
    ----------
    tau : float or np.ndarray
        Optical depth (single value or grid).
    nsim : int
        Number of simulations.
    lensed : bool
        True  → lensed scalar spectra (EE modified, BB > 0 from lensing)
        False → unlensed scalar spectra (pure scalar EE, BB = 0)
    verbose : bool
        Print progress messages.
    """

    def __init__(
        self,
        tau: Union[float, np.ndarray],
        nsim: int = 1,
        lensed: bool = True,
        verbose: bool = False,
    ):
        self.nsim = nsim
        self.verbose = verbose
        self.lensed = lensed
        self.r_fixed = 0.0

        if isinstance(tau, float):
            self.tau = np.array([tau])
        elif isinstance(tau, np.ndarray):
            self.tau = tau
        else:
            raise ValueError("tau must be float or numpy array")

        self.tau_len = len(self.tau)
        hex_key = hash_float_array(self.tau)
        tag = "lensed" if lensed else "unlensed"
        db_postfix = f'{nsim}' + hex_key[:16]
        self.libdir = os.path.join(DBDIR, f"CMB_tau_EB_{tag}", db_postfix)
        os.makedirs(self.libdir, exist_ok=True)

        self.tau_dis = self.tau_distribution()
        self.NSIDE = 16
        self.lmax = 3 * self.NSIDE - 1
        self.seeds = 261092 + np.arange(nsim)

    def tau_distribution(self):
        fname = os.path.join(self.libdir, "tau_dist.pkl")
        if os.path.isfile(fname):
            return pl.load(open(fname, "rb"))
        else:
            if self.tau_len == 1:
                tau_dist = self.tau
            else:
                tau_dist = []
                for _ in tqdm(range(self.nsim), desc="Generating tau distribution", colour='red', mininterval=2):
                    tau_dist.append(np.random.choice(self.tau))
                tau_dist = np.array(tau_dist)
            pl.dump(tau_dist, open(fname, "wb"))
            return tau_dist

    def get_tau(self, i):
        if self.tau_len == 1:
            tau = self.tau[0]
        else:
            tau = self.tau_dis[i]
        return float(tau)

    def EE(self, i):
        tau = self.get_tau(i)
        if self.verbose:
            print(f"EE for tau={tau}, lensed={self.lensed}")
        return CMBspectra(tau=tau, r=self.r_fixed, lensed=self.lensed).EE

    def BB(self, i):
        tau = self.get_tau(i)
        if self.verbose:
            print(f"BB for tau={tau}, lensed={self.lensed}")
        return CMBspectra(tau=tau, r=self.r_fixed, lensed=self.lensed).BB

    def __QU__(self, i):
        ee = self.EE(i)
        bb = self.BB(i)

        almE = hp.synalm(ee, lmax=100, new=True)

        # BB can be zero (unlensed, r=0); synalm handles that fine
        almB = hp.synalm(bb, lmax=100, new=True)

        hp.almxfl(almE, cosbeam, inplace=True)
        hp.almxfl(almB, cosbeam, inplace=True)

        dummy = np.zeros_like(almE)
        TQU = hp.alm2map([dummy, almE, almB], self.NSIDE)
        QU = TQU[1:].copy()
        del (almE, almB, dummy, TQU)
        return QU

    def QU(self, idx=None):
        if idx is None:
            idx = 0
        elif idx >= self.nsim:
            raise ValueError(f"set nsim to a higher value, curently set to {self.nsim}")

        if self.verbose:
            print(f"Setting seed to {self.seeds[idx]}")

        fname = os.path.join(self.libdir, f"QU_{idx:06d}.pkl")
        if os.path.isfile(fname):
            try:
                return pl.load(open(fname, "rb"))
            except:
                np.random.seed(self.seeds[idx])
                QU = self.__QU__(idx)
                pl.dump(QU, open(fname, "wb"))
                return QU
        else:
            np.random.seed(self.seeds[idx])
            QU = self.__QU__(idx)
            pl.dump(QU, open(fname, "wb"))
            return QU

    def Emap(self, idx=None):
        """Reconstruct E-mode scalar map from Q/U."""
        QU = self.QU(idx=idx)
        almE, almB = hp.map2alm_spin(QU, 2, lmax=self.lmax)
        return hp.alm2map(almE, self.NSIDE)

    def Bmap(self, idx=None):
        """Reconstruct B-mode scalar map from Q/U (diagnostic)."""
        QU = self.QU(idx=idx)
        almE, almB = hp.map2alm_spin(QU, 2, lmax=self.lmax)
        return hp.alm2map(almB, self.NSIDE)

    def Emode(self, idx=None):
        QU = self.QU(idx=idx)
        return hp.map2alm_spin(QU, 2, lmax=self.lmax)[0]

    def Bmode(self, idx=None):
        QU = self.QU(idx=idx)
        return hp.map2alm_spin(QU, 2, lmax=self.lmax)[1]


# =========================================================================
#  CMBmapR  –  vary r (tau fixed)  →  Q/U  →  B-map
# =========================================================================

class CMBmapR:
    """
    Generate Q/U maps with varying r (tau fixed), then reconstruct
    B-mode scalar maps for CNN input.

    Parameters
    ----------
    r : float or np.ndarray
        Tensor-to-scalar ratio (single value or grid).
    tau_fixed : float
        Fixed optical depth for all simulations.
    nsim : int
        Number of simulations.
    lensed : bool
        True  → BB = lensed-scalar BB  +  tensor BB
        False → BB = tensor BB only  (no lensing contamination)
    verbose : bool
        Print progress messages.
    """

    def __init__(
        self,
        r: Union[float, np.ndarray],
        tau_fixed: float = 0.06,
        nsim: int = 1,
        lensed: bool = True,
        verbose: bool = False,
    ):
        self.nsim = nsim
        self.verbose = verbose
        self.lensed = lensed
        self.tau_fixed = float(tau_fixed)

        if isinstance(r, float):
            self.r = np.array([r], dtype=float)
        elif isinstance(r, np.ndarray):
            self.r = r.astype(float)
        else:
            raise ValueError("r must be float or numpy array")

        self.r_len = len(self.r)
        hex_key = hash_float_array(self.r)
        tag = "lensed" if lensed else "unlensed"
        db_postfix = f'{nsim}' + hex_key[:16]
        self.libdir = os.path.join(DBDIR, f"CMB_r_EB_{tag}", db_postfix)
        os.makedirs(self.libdir, exist_ok=True)

        self.r_dis = self.r_distribution()
        self.NSIDE = 16
        self.lmax = 3 * self.NSIDE - 1
        self.seeds = 261092 + np.arange(nsim)

    def r_distribution(self):
        fname = os.path.join(self.libdir, "r_dist.pkl")
        if os.path.isfile(fname):
            return pl.load(open(fname, "rb"))
        else:
            if self.r_len == 1:
                r_dist = self.r
            else:
                r_dist = []
                for _ in tqdm(range(self.nsim), desc="Generating r distribution", colour='blue', mininterval=2):
                    r_dist.append(np.random.choice(self.r))
                r_dist = np.array(r_dist, dtype=float)
            pl.dump(r_dist, open(fname, "wb"))
            return r_dist

    def get_r(self, i):
        if self.r_len == 1:
            rval = self.r[0]
        else:
            rval = self.r_dis[i]
        return float(rval)

    def EE(self, i):
        rval = self.get_r(i)
        if self.verbose:
            print(f"EE for r={rval}, lensed={self.lensed}")
        return CMBspectra(tau=self.tau_fixed, r=rval, lensed=self.lensed).EE

    def BB(self, i):
        rval = self.get_r(i)
        if self.verbose:
            print(f"BB for r={rval}, lensed={self.lensed}")
        return CMBspectra(tau=self.tau_fixed, r=rval, lensed=self.lensed).BB

    def __QU__(self, i):
        ee = self.EE(i)
        bb = self.BB(i)

        almE = hp.synalm(ee, lmax=100, new=True)
        almB = hp.synalm(bb, lmax=100, new=True)

        hp.almxfl(almE, cosbeam, inplace=True)
        hp.almxfl(almB, cosbeam, inplace=True)

        dummy = np.zeros_like(almE)
        TQU = hp.alm2map([dummy, almE, almB], self.NSIDE)
        QU = TQU[1:].copy()
        del (almE, almB, dummy, TQU)
        return QU

    def QU(self, idx=None):
        if idx is None:
            idx = 0
        elif idx >= self.nsim:
            raise ValueError(f"set nsim to a higher value, curently set to {self.nsim}")

        if self.verbose:
            print(f"Setting seed to {self.seeds[idx]}")

        fname = os.path.join(self.libdir, f"QU_{idx:06d}.pkl")
        if os.path.isfile(fname):
            try:
                return pl.load(open(fname, "rb"))
            except:
                np.random.seed(self.seeds[idx])
                QU = self.__QU__(idx)
                pl.dump(QU, open(fname, "wb"))
                return QU
        else:
            np.random.seed(self.seeds[idx])
            QU = self.__QU__(idx)
            pl.dump(QU, open(fname, "wb"))
            return QU

    def Bmap(self, idx=None):
        """Reconstruct B-mode scalar map from Q/U."""
        QU = self.QU(idx=idx)
        almE, almB = hp.map2alm_spin(QU, 2, lmax=self.lmax)
        return hp.alm2map(almB, self.NSIDE)

    def Emap(self, idx=None):
        """Reconstruct E-mode scalar map from Q/U (diagnostic)."""
        QU = self.QU(idx=idx)
        almE, almB = hp.map2alm_spin(QU, 2, lmax=self.lmax)
        return hp.alm2map(almE, self.NSIDE)

    def Emode(self, idx=None):
        QU = self.QU(idx=idx)
        return hp.map2alm_spin(QU, 2, lmax=self.lmax)[0]

    def Bmode(self, idx=None):
        QU = self.QU(idx=idx)
        return hp.map2alm_spin(QU, 2, lmax=self.lmax)[1]


# =========================================================================
#  CMBmapR_MarginTau  -  vary r AND tau jointly  ->  Q/U  ->  B-map
#  (Option 2: marginalize over tau when estimating r)
# =========================================================================

class CMBmapR_MarginTau:
    """
    Generate Q/U maps with varying *both* r and tau, then reconstruct
    B-mode scalar maps for CNN input.

    The CNN target is still r only.  Tau acts as a nuisance parameter:
    it varies across simulations, so the network must learn to predict r
    despite the tau-induced amplitude variation.

    Parameters
    ----------
    r : float or np.ndarray
        Tensor-to-scalar ratio (single value or grid).
    tau : float or np.ndarray
        Optical depth (single value or grid -- the nuisance range).
    nsim : int
        Number of simulations.
    lensed : bool
        True  -> BB = lensed-scalar BB  +  tensor BB
        False -> BB = tensor BB only
    verbose : bool
        Print progress messages.
    """

    def __init__(
        self,
        r: Union[float, np.ndarray],
        tau: Union[float, np.ndarray],
        nsim: int = 1,
        lensed: bool = True,
        verbose: bool = False,
    ):
        self.nsim = nsim
        self.verbose = verbose
        self.lensed = lensed

        if isinstance(r, float):
            self.r = np.array([r], dtype=float)
        elif isinstance(r, np.ndarray):
            self.r = r.astype(float)
        else:
            raise ValueError("r must be float or numpy array")

        if isinstance(tau, float):
            self.tau = np.array([tau])
        elif isinstance(tau, np.ndarray):
            self.tau = tau
        else:
            raise ValueError("tau must be float or numpy array")

        self.r_len = len(self.r)
        self.tau_len = len(self.tau)

        r_key = hash_float_array(self.r)
        tau_key = hash_float_array(self.tau)
        combo_key = hashlib.sha256((r_key + tau_key).encode()).hexdigest()

        tag = "lensed" if lensed else "unlensed"
        db_postfix = f'{nsim}' + combo_key[:16]
        self.libdir = os.path.join(DBDIR, f"CMB_r_margintau_EB_{tag}", db_postfix)
        os.makedirs(self.libdir, exist_ok=True)

        self.r_dis = self._r_distribution()
        self.tau_dis = self._tau_distribution()
        self.NSIDE = 16
        self.lmax = 3 * self.NSIDE - 1
        self.seeds = 261092 + np.arange(nsim)

    def _r_distribution(self):
        fname = os.path.join(self.libdir, "r_dist.pkl")
        if os.path.isfile(fname):
            return pl.load(open(fname, "rb"))
        else:
            if self.r_len == 1:
                r_dist = np.full(self.nsim, self.r[0])
            else:
                r_dist = []
                for _ in tqdm(range(self.nsim), desc="Generating r distribution (margintau)", colour='blue', mininterval=2):
                    r_dist.append(np.random.choice(self.r))
                r_dist = np.array(r_dist, dtype=float)
            pl.dump(r_dist, open(fname, "wb"))
            return r_dist

    def r_distribution(self):
        return self.r_dis

    def _tau_distribution(self):
        fname = os.path.join(self.libdir, "tau_dist.pkl")
        if os.path.isfile(fname):
            return pl.load(open(fname, "rb"))
        else:
            if self.tau_len == 1:
                tau_dist = np.full(self.nsim, self.tau[0])
            else:
                tau_dist = []
                for _ in tqdm(range(self.nsim), desc="Generating tau distribution (nuisance)", colour='red', mininterval=2):
                    tau_dist.append(np.random.choice(self.tau))
                tau_dist = np.array(tau_dist, dtype=float)
            pl.dump(tau_dist, open(fname, "wb"))
            return tau_dist

    def tau_distribution(self):
        return self.tau_dis

    def get_r(self, i):
        return float(self.r_dis[i])

    def get_tau(self, i):
        return float(self.tau_dis[i])

    def EE(self, i):
        rval = self.get_r(i)
        tval = self.get_tau(i)
        if self.verbose:
            print(f"EE for tau={tval}, r={rval}, lensed={self.lensed}")
        return CMBspectra(tau=tval, r=rval, lensed=self.lensed).EE

    def BB(self, i):
        rval = self.get_r(i)
        tval = self.get_tau(i)
        if self.verbose:
            print(f"BB for tau={tval}, r={rval}, lensed={self.lensed}")
        return CMBspectra(tau=tval, r=rval, lensed=self.lensed).BB

    def __QU__(self, i):
        ee = self.EE(i)
        bb = self.BB(i)
        almE = hp.synalm(ee, lmax=100, new=True)
        almB = hp.synalm(bb, lmax=100, new=True)
        hp.almxfl(almE, cosbeam, inplace=True)
        hp.almxfl(almB, cosbeam, inplace=True)
        dummy = np.zeros_like(almE)
        TQU = hp.alm2map([dummy, almE, almB], self.NSIDE)
        QU = TQU[1:].copy()
        del (almE, almB, dummy, TQU)
        return QU

    def QU(self, idx=None):
        if idx is None:
            idx = 0
        elif idx >= self.nsim:
            raise ValueError(f"set nsim to a higher value, curently set to {self.nsim}")
        if self.verbose:
            print(f"Setting seed to {self.seeds[idx]}")
        fname = os.path.join(self.libdir, f"QU_{idx:06d}.pkl")
        if os.path.isfile(fname):
            try:
                return pl.load(open(fname, "rb"))
            except:
                np.random.seed(self.seeds[idx])
                QU = self.__QU__(idx)
                pl.dump(QU, open(fname, "wb"))
                return QU
        else:
            np.random.seed(self.seeds[idx])
            QU = self.__QU__(idx)
            pl.dump(QU, open(fname, "wb"))
            return QU

    def Bmap(self, idx=None):
        QU = self.QU(idx=idx)
        almE, almB = hp.map2alm_spin(QU, 2, lmax=self.lmax)
        return hp.alm2map(almB, self.NSIDE)

    def Emap(self, idx=None):
        QU = self.QU(idx=idx)
        almE, almB = hp.map2alm_spin(QU, 2, lmax=self.lmax)
        return hp.alm2map(almE, self.NSIDE)

    def Emode(self, idx=None):
        QU = self.QU(idx=idx)
        return hp.map2alm_spin(QU, 2, lmax=self.lmax)[0]

    def Bmode(self, idx=None):
        QU = self.QU(idx=idx)
        return hp.map2alm_spin(QU, 2, lmax=self.lmax)[1]
