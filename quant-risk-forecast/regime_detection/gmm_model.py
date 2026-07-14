"""
Gaussian Mixture Model wrapper for regime detection.

Baseline alternative to the HMM. Uses ``sklearn.mixture.GaussianMixture``
to discover latent market regimes.
"""

import logging
from typing import Tuple

import numpy as np
from sklearn.mixture import GaussianMixture

from regime_detection import config

logger = logging.getLogger("quant_risk.regime.gmm_model")


def fit_gmm(
    X: np.ndarray,
    n_regimes: int = None,
    n_iter: int = None,
    covariance_type: str = None,
    random_state: int = None,
) -> Tuple[GaussianMixture, np.ndarray, np.ndarray]:
    """
    Fit a Gaussian Mixture Model to the regime-feature matrix.

    Args:
        X: Feature matrix of shape ``(n_samples, n_features)``.
        n_regimes: Number of mixture components. Defaults to ``config.N_REGIMES``.
        n_iter: Maximum EM iterations. Defaults to ``config.N_ITER``.
        covariance_type: ``"full"``, ``"tied"``, ``"diag"``, or ``"spherical"``.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of:
            - ``model``: Fitted ``GaussianMixture`` instance.
            - ``labels``: Cluster-assignment array of shape ``(n_samples,)``.
            - ``posteriors``: Posterior probabilities of shape
              ``(n_samples, n_regimes)``.
    """
    n_regimes = n_regimes or config.N_REGIMES
    n_iter = n_iter or config.N_ITER
    covariance_type = covariance_type or config.GMM_COVARIANCE_TYPE
    random_state = random_state if random_state is not None else config.RANDOM_STATE

    logger.info(
        f"Fitting GaussianMixture: n_components={n_regimes}, "
        f"covariance_type={covariance_type}, max_iter={n_iter}"
    )

    model = GaussianMixture(
        n_components=n_regimes,
        covariance_type=covariance_type,
        max_iter=n_iter,
        random_state=random_state,
        verbose=0,
    )
    model.fit(X)

    labels = model.predict(X)
    posteriors = model.predict_proba(X)

    logger.info(
        f"GMM converged: {model.converged_} "
        f"(iterations: {model.n_iter_})"
    )

    return model, labels, posteriors
