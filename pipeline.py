"""
CNN and HL-likelihood runners on the same train/test split.
"""

import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split

import net
from likelihood_hl import RLikelihoodHL


def build_X(cmb, map_func, nsim, desc='build X'):
    maps = [map_func(i) * 1e-6 for i in tqdm(range(nsim), desc=desc)]
    return np.array(maps)[:, :, np.newaxis]


def run_cnn(X, r_labels, nside, test_size=0.2, random_state=42):
    """Train the HEALPix CNN on log10(r) and evaluate on the test set."""
    log_labels = np.log10(r_labels)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, log_labels, test_size=test_size, random_state=random_state)

    model = net.TauNet(nside=nside, nmaps=1)
    history = model.compile_and_fit(X_tr, y_tr, X_te, y_te)
    pred = model.predict(X_te)

    diffs = pred[:, 0] - y_te.flatten()
    print(f"  CNN: std={diffs.std():.4f}  bias={diffs.mean():+.4f}")

    return dict(
        predicts_log=pred,
        ys_test_log=y_te,
        diffs_log=diffs,
        stds_log=float(diffs.std()),
        sigma_mean=float(np.abs(pred[:, 1]).mean()),
        history=history,
    )


def run_hl(X, r_labels, r_grid, cmb,
           test_size=0.2, random_state=42):
    """
    Hamimeche-Lewis r-likelihood on the same test split.
    Reads tau_fixed and lensed flag from the cmb object so the caller
    doesn't have to pass them again.
    """
    log_labels = np.log10(r_labels)
    _, X_te, _, y_te = train_test_split(
        X, log_labels, test_size=test_size, random_state=random_state)

    lh = RLikelihoodHL(
        r_grid=r_grid,
        tau_fixed=cmb.tau_fixed,
        lensed=cmb.lensed,
        nside=cmb.NSIDE,
        input_scale=1e6,
    )
    pred = lh.predict(X_te)
    diffs = pred[:, 0] - y_te.flatten()
    print(f"  HL : std={diffs.std():.4f}  bias={diffs.mean():+.4f}")

    return dict(
        predicts_log=pred,
        ys_test_log=y_te,
        diffs_log=diffs,
        stds_log=float(diffs.std()),
        sigma_mean=float(np.abs(pred[:, 1]).mean()),
    )
