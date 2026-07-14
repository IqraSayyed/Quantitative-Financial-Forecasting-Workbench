"""
Clustering dispatcher.

Selects and trains either HMM or GMM based on the configured algorithm,
providing a unified interface for the pipeline.
"""

import logging
from typing import Any, Tuple

import numpy as np

from regime_detection import config
from regime_detection.hmm_model import fit_hmm
from regime_detection.gmm_model import fit_gmm

logger = logging.getLogger("quant_risk.regime.clustering")


def train_and_select_model(
    X: np.ndarray,
    algorithm: str = None,
    candidates: list = None,
) -> Tuple[Any, np.ndarray, np.ndarray, dict]:
    """
    Train multiple regime models and select the optimal one using BIC/AIC.

    Args:
        X: Scaled feature matrix of shape ``(n_samples, n_features)``.
        algorithm: ``"hmm"`` or ``"gmm"``. Defaults to ``config.ALGORITHM``.
        candidates: List of n_regimes to test. Defaults to config.REGIME_CANDIDATES.

    Returns:
        Tuple of:
            - ``model``: Best fitted model instance.
            - ``labels``: Regime labels from the best model.
            - ``posteriors``: Posterior probabilities from the best model.
            - ``report``: Dictionary with metrics for all candidate models.
    """
    algorithm = (algorithm or config.ALGORITHM).lower()
    candidates = candidates or config.REGIME_CANDIDATES
    
    logger.info(f"Evaluating {algorithm.upper()} for n_regimes in {candidates}")
    
    n_samples, n_features = X.shape
    best_model = None
    best_bic = float('inf')
    best_labels = None
    best_posteriors = None
    
    report = {
        "algorithm": algorithm,
        "n_samples": n_samples,
        "n_features": n_features,
        "metrics": []
    }
    
    for n in candidates:
        try:
            if algorithm == "hmm":
                model, labels, posteriors = fit_hmm(X, n_regimes=n)
                log_likelihood = model.score(X)
                # Compute n_params for HMM with full covariance
                # Transitions: n*(n-1), Means: n*d, Covs: n*d*(d+1)/2, Start_probs: n-1
                n_params = (
                    n * (n - 1) + 
                    n * n_features + 
                    n * n_features * (n_features + 1) / 2 + 
                    n - 1
                )
            elif algorithm == "gmm":
                model, labels, posteriors = fit_gmm(X, n_regimes=n)
                log_likelihood = model.score(X) * n_samples # gmm.score returns per-sample average log likelihood
                n_params = model._n_parameters()
            else:
                raise ValueError(f"Unknown algorithm: {algorithm!r}")
            
            aic = -2 * log_likelihood + 2 * n_params
            bic = -2 * log_likelihood + n_params * np.log(n_samples)
            
            report["metrics"].append({
                "n_regimes": n,
                "log_likelihood": float(log_likelihood),
                "aic": float(aic),
                "bic": float(bic),
                "n_params": int(n_params)
            })
            
            logger.info(f"  n={n}: Log-Likelihood={log_likelihood:.2f}, AIC={aic:.2f}, BIC={bic:.2f}")
            
            # Select by lowest BIC (penalizes complexity more than AIC)
            if bic < best_bic:
                best_bic = bic
                best_model = model
                best_labels = labels
                best_posteriors = posteriors
                
        except Exception as e:
            logger.error(f"  Failed to fit n_regimes={n}: {e}")
            
    if best_model is None:
        raise RuntimeError("All candidate models failed to converge.")
        
    best_n = best_model.n_components
    logger.info(f"Selected optimal {algorithm.upper()} with n_regimes={best_n} (BIC={best_bic:.2f})")
    
    # Store the best n_regimes back into config dynamically so downstream code uses it
    config.N_REGIMES = best_n
    report["best_n_regimes"] = best_n
    
    return best_model, best_labels, best_posteriors, report
