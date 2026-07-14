"""
Hidden Markov Model wrapper for regime detection.

Uses ``hmmlearn.GaussianHMM`` to discover latent market regimes from
the regime-feature matrix.
"""

import logging
from typing import Tuple

import numpy as np
from hmmlearn.hmm import GaussianHMM

from regime_detection import config

logger = logging.getLogger("quant_risk.regime.hmm_model")


def fit_hmm(
    X: np.ndarray,
    n_regimes: int = None,
    n_iter: int = None,
    covariance_type: str = None,
    random_state: int = None,
) -> Tuple[GaussianHMM, np.ndarray, np.ndarray]:
    """
    Fit a Gaussian HMM to the regime-feature matrix.

    Args:
        X: Feature matrix of shape ``(n_samples, n_features)``.
        n_regimes: Number of hidden states. Defaults to ``config.N_REGIMES``.
        n_iter: Maximum EM iterations. Defaults to ``config.N_ITER``.
        covariance_type: ``"full"``, ``"tied"``, ``"diag"``, or ``"spherical"``.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of:
            - ``model``: Fitted ``GaussianHMM`` instance.
            - ``labels``: State-sequence array of shape ``(n_samples,)``.
            - ``posteriors``: Posterior probabilities of shape
              ``(n_samples, n_regimes)``.
    """
    n_regimes = n_regimes or config.N_REGIMES
    n_iter = n_iter or config.N_ITER
    covariance_type = covariance_type or config.HMM_COVARIANCE_TYPE
    random_state = random_state if random_state is not None else config.RANDOM_STATE

    logger.info(
        f"Fitting GaussianHMM: n_components={n_regimes}, "
        f"covariance_type={covariance_type}, n_iter={n_iter}"
    )

    model = GaussianHMM(
        n_components=n_regimes,
        covariance_type=covariance_type,
        n_iter=n_iter,
        random_state=random_state,
        verbose=False,
    )
    model.fit(X)

    labels = model.predict(X)
    posteriors = model.predict_proba(X)

    logger.info(
        f"HMM converged: {model.monitor_.converged} "
        f"(iterations: {model.monitor_.iter})"
    )

    return model, labels, posteriors
