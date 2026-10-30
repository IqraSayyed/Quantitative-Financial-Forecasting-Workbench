"""
Regime Analysis Service for Quant Risk Forecast Platform.

Wraps the leakage-free v2 Hidden Markov Model
(``models/regime_service.py``) and exposes *descriptive* market-regime
analytics for the API.

Design notes
------------
* The HMM is an independent descriptive service. It never selects, routes or
  parameterises a forecasting model.
* State probabilities at time ``t`` are produced by causal forward filtering
  ``P(S_t | X_{1:t})``; observations after ``t`` are never used. The historical
  timeline is therefore a filtered (real-time) classification, not a smoothed
  one.
* Feature vectors are rebuilt per day from a trailing window of observed daily
  returns only. No future observations enter a feature.
* The v2 artifacts were trained on 2004-05-31 .. 2020-12-29, so regimes computed
  for the served 2020-2024 snapshot are out-of-sample; this is surfaced as a
  warning rather than hidden.
* Two of the seven model features (``vix_percentile`` and
  ``cross_asset_corr``) are proxies because the snapshot carries no per-window
  VIX or cross-asset correlation panel. That limitation is reported explicitly.
"""

import json
import logging
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from config.settings import PROJECT_ROOT
from schemas.regimes import (
    RegimeAnalysis,
    RegimeProbabilities,
    RegimeState,
    RegimeTimelineSpan,
    RegimeType,
    TransitionMatrix,
)
from services.market_data_service import (
    AssetNotFoundError,
    InsufficientDataError,
    market_data_service,
)

logger = logging.getLogger("quant_risk.services.regimes")

REGIME_DIR = os.path.join(PROJECT_ROOT, "models", "regime")
REGIME_METADATA_PATH = os.path.join(REGIME_DIR, "regime_metadata_v2.json")

# Trailing window (trading days) used to build one feature vector.
FEATURE_WINDOW = 20
# Minimum history required before a regime can be evaluated at all.
MIN_OBSERVATIONS = 60
# Maximum number of timeline spans returned to the client.
MAX_TIMELINE_SPANS = 40
# Most recent observations analysed, to keep a request bounded on multi-decade
# histories. The filtered timeline is explicitly labelled with this window.
REGIME_MAX_OBSERVATIONS = 2000

# Aggregation of the 4 latent states into the 3 headline regimes.
# 0 = Low-Volatility Bull / Expansion, 2 = Baseline Market Drift (both upward
# drifting, low-to-moderate volatility), 1 = Elevated Volatility / Correction,
# 3 = Acute Crisis / Crash.
REGIME_STATE_GROUPS: Dict[RegimeType, Tuple[int, ...]] = {
    "Bull": (0, 2),
    "Bear": (1,),
    "Crisis": (3,),
}
STATE_TO_REGIME: Dict[int, RegimeType] = {
    state: regime for regime, states in REGIME_STATE_GROUPS.items() for state in states
}

# Fallback labels used only if the artifact statistics lack an entry.
DEFAULT_STATE_LABELS: Dict[int, str] = {
    0: "Low-Volatility Bull / Expansion",
    1: "Elevated Volatility / Correction",
    2: "Baseline Market Drift",
    3: "Acute Crisis / Crash",
}


class RegimeServiceUnavailable(RuntimeError):
    """Raised when the HMM artifacts or dependencies are not usable."""


class RegimeService:
    """Descriptive HMM regime analytics backed by the v2 artifact."""

    def __init__(self) -> None:
        self._hmm_service = None
        self._unavailable_reason: Optional[str] = None
        self._metadata: Dict[str, object] = {}
        self._load()

    # ------------------------------------------------------------------
    # Artifact loading
    # ------------------------------------------------------------------

    def _load(self) -> None:
        try:
            # Importing the module constructs its global service; artefacts are
            # small (kilobytes) and loading them performs no network I/O.
            from models.regime_service import RegimeService as V2RegimeService

            self._hmm_service = V2RegimeService(use_v2=True)
            if not getattr(self._hmm_service, "is_v2", False):
                self._unavailable_reason = (
                    "The leakage-free v2 HMM artifacts are missing; only the legacy "
                    "6-state artifact exists, which this service does not serve."
                )
                self._hmm_service = None
                return
            logger.info(
                "Regime service ready (v2, %s states).",
                self._hmm_service.model.n_components,
            )
        except Exception as exc:  # noqa: BLE001 - optional service
            self._unavailable_reason = f"HMM artifacts unavailable: {exc}"
            logger.warning(self._unavailable_reason)
            self._hmm_service = None
            return

        if os.path.exists(REGIME_METADATA_PATH):
            try:
                with open(REGIME_METADATA_PATH, "r", encoding="utf-8") as handle:
                    self._metadata = json.load(handle)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not read regime metadata: %s", exc)

    @property
    def is_ready(self) -> bool:
        return self._hmm_service is not None

    @property
    def unavailable_reason(self) -> Optional[str]:
        return self._unavailable_reason

    @property
    def model_version(self) -> Optional[str]:
        version = self._metadata.get("version")
        return str(version) if version else None

    @property
    def training_period(self) -> Optional[str]:
        start = self._metadata.get("training_period")
        return str(start) if start else None

    def _state_metadata(self) -> Tuple[Dict[int, str], Dict[int, str], Dict[int, Dict]]:
        stats = getattr(self._hmm_service, "stats", {}) or {}
        raw_labels = stats.get("economic_labels", {})
        raw_descriptions = stats.get("state_descriptions", {})
        raw_stats = stats.get("regimes", {})
        labels = {
            int(k): str(v) for k, v in raw_labels.items() if str(k).isdigit()
        }
        descriptions = {
            int(k): str(v) for k, v in raw_descriptions.items() if str(k).isdigit()
        }
        state_stats = {
            int(k): v for k, v in raw_stats.items() if str(k).isdigit()
        }
        return labels, descriptions, state_stats

    # ------------------------------------------------------------------
    # Feature construction
    # ------------------------------------------------------------------

    @staticmethod
    def _feature_row(window_returns: np.ndarray) -> List[float]:
        """Build the 7 model features from a trailing window of daily returns."""
        avg_ret = float(np.mean(window_returns))
        vol = float(np.std(window_returns) * np.sqrt(252.0))
        cumulative = np.cumprod(1.0 + window_returns)
        peak = np.maximum.accumulate(cumulative)
        max_dd = float(np.min(cumulative / peak - 1.0))
        vix_pct = float(min(max(vol / 0.50, 0.05), 0.95))  # proxy, documented
        trend = float(avg_ret / max(vol, 1e-4))
        breadth = float(np.mean(window_returns > 0.0))
        cross_asset_corr = 0.5  # constant training-time value, documented
        return [avg_ret, vol, max_dd, vix_pct, trend, breadth, cross_asset_corr]

    def _forward_filter(self, features: np.ndarray) -> np.ndarray:
        """Vectorised causal forward filter P(S_t | X_{1:t}).

        This is the same recursion as ``models.regime_service.RegimeService
        .forward_filter`` (alpha_t propto emission_t * (alpha_{t-1} @ A)),
        evaluated in log space in a single matrix product per step so that a
        multi-year sequence returns in milliseconds.
        """
        scaler = getattr(self._hmm_service, "scaler", None)
        model = getattr(self._hmm_service, "model", None)
        if scaler is None or model is None:
            raise RegimeServiceUnavailable("HMM model/scaler is not loaded.")

        scaled = scaler.transform(features)
        log_emissions = model._compute_log_likelihood(scaled)
        log_transmat = np.log(np.maximum(model.transmat_, 1e-300))

        n_steps, n_states = log_emissions.shape
        log_alpha = np.empty((n_steps, n_states), dtype=np.float64)
        log_alpha[0] = np.log(np.maximum(model.startprob_, 1e-300)) + log_emissions[0]
        log_alpha[0] -= logsumexp(log_alpha[0])

        for step in range(1, n_steps):
            predicted = logsumexp(log_alpha[step - 1][:, None] + log_transmat, axis=0)
            log_alpha[step] = predicted + log_emissions[step]
            log_alpha[step] -= logsumexp(log_alpha[step])

        probabilities = np.exp(log_alpha)
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    def _build_feature_sequence(
        self, df: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Causal per-day features and the observation dates they describe."""
        closes = df["close"].to_numpy(dtype=np.float64)
        dates = df["date"].to_numpy()
        returns = np.diff(closes) / closes[:-1]  # length N-1, aligned to closes[1:]

        features: List[List[float]] = []
        feature_dates: List[str] = []
        for ret_index in range(FEATURE_WINDOW - 1, len(returns)):
            window = returns[ret_index - FEATURE_WINDOW + 1: ret_index + 1]
            if not np.all(np.isfinite(window)):
                continue
            features.append(self._feature_row(window))
            feature_dates.append(str(dates[ret_index + 1]))

        return np.asarray(features, dtype=np.float64), np.asarray(feature_dates)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze_regime(self, symbol: str) -> RegimeAnalysis:
        clean_symbol = symbol.strip().upper()
        if not market_data_service.is_asset_supported(clean_symbol):
            raise AssetNotFoundError(
                f"Asset '{clean_symbol}' is not in the supported asset universe."
            )
        if not self.is_ready:
            raise RegimeServiceUnavailable(
                self._unavailable_reason or "HMM regime service is unavailable."
            )

        full_df = market_data_service.get_historical_df(clean_symbol)
        if len(full_df) < MIN_OBSERVATIONS:
            raise InsufficientDataError(
                f"Asset '{clean_symbol}' has {len(full_df)} observations; at least "
                f"{MIN_OBSERVATIONS} are required for regime analysis."
            )

        df = full_df.iloc[-REGIME_MAX_OBSERVATIONS:].reset_index(drop=True)
        features, feature_dates = self._build_feature_sequence(df)
        if len(features) == 0:
            raise InsufficientDataError(
                f"Could not build a feature sequence for '{clean_symbol}'."
            )

        filtered = self._forward_filter(features)
        current = filtered[-1]
        n_states = int(current.shape[0])

        labels, descriptions, state_stats = self._state_metadata()

        probabilities = {regime: 0.0 for regime in ("Bull", "Bear", "Crisis")}
        for state in range(n_states):
            regime = STATE_TO_REGIME.get(state)
            if regime is not None:
                probabilities[regime] += float(current[state])
        total = sum(probabilities.values()) or 1.0
        probabilities = {k: v / total for k, v in probabilities.items()}

        current_regime: RegimeType = max(probabilities, key=probabilities.get)  # type: ignore[arg-type]
        dominant_state = int(np.argmax(current))

        states_payload: List[RegimeState] = []
        for state in range(n_states):
            stats = state_stats.get(state, {})
            states_payload.append(
                RegimeState(
                    id=state,
                    label=labels.get(state, DEFAULT_STATE_LABELS.get(state, f"State {state}")),
                    description=descriptions.get(
                        state, DEFAULT_STATE_LABELS.get(state, f"Latent state {state}")
                    ),
                    probability=round(float(current[state]), 4),
                    meanVolatility=(
                        round(float(stats["avg_volatility"]), 4)
                        if "avg_volatility" in stats
                        else None
                    ),
                    meanDrawdown=(
                        round(float(stats["avg_drawdown"]), 4)
                        if "avg_drawdown" in stats
                        else None
                    ),
                )
            )

        timeline, truncated = self._build_timeline(df, feature_dates, filtered)
        transition = self._aggregate_transition_matrix()

        duration_days = timeline[-1].durationDays if timeline else 0
        data_timestamp = f"{str(df['date'].iloc[-1])} Daily Close"

        warnings: List[str] = [
            "Regime labels are descriptive latent-state classifications, not trading "
            "signals or guarantees of future market behaviour.",
            "Probabilities are causal filtered posteriors P(S_t | X_1..X_t); no future "
            "observations are used.",
            f"The analysis window covers at most the most recent "
            f"{REGIME_MAX_OBSERVATIONS} observations ({len(df)} available).",
            "The three headline regimes aggregate four latent states: "
            "Bull={0,2}, Bear={1}, Crisis={3}.",
            "The vixPercentile feature is a volatility proxy (vol/0.50 clamped) and "
            "crossAssetCorr is a constant 0.5, matching the artifact's training inputs.",
        ]
        if self.training_period:
            warnings.append(
                f"The HMM was trained on {self.training_period}; regimes for the served "
                f"{df['date'].iloc[0]}..{df['date'].iloc[-1]} window are out-of-sample "
                "and may be less reliable than in-sample behaviour."
            )

        saturated = float(np.mean(filtered.max(axis=1) > 0.999))
        if saturated > 0.90 or float(current.max()) > 0.99:
            warnings.append(
                "Filtered posteriors are saturated (confidence near 1.0) for this "
                "asset, which indicates the feature vector lies outside the model's "
                "training distribution. Treat the probabilities as low-information "
                "and rely on the reported state characteristics instead."
            )
        try:
            _, data_warnings = market_data_service.validate_window(clean_symbol, lookback=120)
            warnings.extend(data_warnings)
        except Exception:  # noqa: BLE001 - data warnings are advisory only
            pass

        return RegimeAnalysis(
            asset=clean_symbol,
            currentRegime=current_regime,
            currentStateId=dominant_state,
            currentStateLabel=labels.get(
                dominant_state, DEFAULT_STATE_LABELS.get(dominant_state, f"State {dominant_state}")
            ),
            confidence=round(float(current[dominant_state]), 4),
            probabilities=RegimeProbabilities(
                bull=round(probabilities["Bull"], 4),
                bear=round(probabilities["Bear"], 4),
                crisis=round(probabilities["Crisis"], 4),
            ),
            states=states_payload,
            durationDays=duration_days,
            historicalTimeline=timeline,
            timelineTruncated=truncated,
            transitionMatrix=transition,
            modelType="4-state Gaussian HMM (causal forward filtering)",
            modelVersion=self.model_version,
            isLeakageFree=True,
            trainingPeriod=self.training_period,
            evaluationWindowObservations=int(len(features)),
            lastUpdated=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            dataTimestamp=data_timestamp,
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    # Derived structures
    # ------------------------------------------------------------------

    def _build_timeline(
        self,
        df: pd.DataFrame,
        feature_dates: np.ndarray,
        filtered: np.ndarray,
    ) -> Tuple[List[RegimeTimelineSpan], bool]:
        """Segment filtered per-day state labels into contiguous regime spans."""
        state_series = np.argmax(filtered, axis=1)
        date_index = {str(d): i for i, d in enumerate(df["date"].tolist())}
        closes = df["close"].to_numpy(dtype=np.float64)

        spans: List[RegimeTimelineSpan] = []
        start_pos = 0
        for pos in range(1, len(state_series) + 1):
            if pos < len(state_series) and state_series[pos] == state_series[start_pos]:
                continue

            state_id = int(state_series[start_pos])
            regime = STATE_TO_REGIME.get(state_id, "Unverified")
            start_date = str(feature_dates[start_pos])
            end_date = str(feature_dates[pos - 1])

            start_idx = date_index.get(start_date)
            end_idx = date_index.get(end_date)
            if start_idx is None or end_idx is None:
                start_pos = pos
                continue

            span_closes = closes[start_idx: end_idx + 1]
            span_returns = (
                np.diff(span_closes) / span_closes[:-1]
                if len(span_closes) > 1
                else np.array([0.0])
            )
            annualized_return = (
                float(np.mean(span_returns) * 252.0) if len(span_returns) else 0.0
            )
            annualized_vol = (
                float(np.std(span_returns, ddof=1) * np.sqrt(252.0))
                if len(span_returns) > 1
                else 0.0
            )

            spans.append(
                RegimeTimelineSpan(
                    id=f"span-{len(spans) + 1}",
                    startDate=start_date,
                    endDate=end_date,
                    regime=regime,
                    stateId=state_id,
                    durationDays=int(end_idx - start_idx + 1),
                    meanAnnualizedReturn=round(annualized_return, 4),
                    volatilityAnnualized=round(annualized_vol, 4),
                )
            )
            start_pos = pos

        truncated = len(spans) > MAX_TIMELINE_SPANS
        returned = spans[-MAX_TIMELINE_SPANS:] if truncated else spans
        # Re-number after truncation so ids stay unique and ordered.
        for index, span in enumerate(returned, start=1):
            span.id = f"span-{index}"
        return returned, truncated

    def _aggregate_transition_matrix(self) -> TransitionMatrix:
        """Aggregate the 4-state transition matrix into the 3 headline regimes."""
        model = getattr(self._hmm_service, "model", None)
        full = np.asarray(getattr(model, "transmat_", None), dtype=np.float64)
        order: List[RegimeType] = ["Bull", "Bear", "Crisis"]

        if full.ndim != 2 or full.shape[0] < 4:
            return TransitionMatrix(
                labels=order,
                matrix=[[0.0, 0.0, 0.0] for _ in order],
            )

        aggregated = np.zeros((3, 3), dtype=np.float64)
        for i, source in enumerate(order):
            source_states = REGIME_STATE_GROUPS[source]
            for j, target in enumerate(order):
                target_states = REGIME_STATE_GROUPS[target]
                block = full[np.ix_(source_states, target_states)]
                aggregated[i, j] = float(np.mean(np.sum(block, axis=1)))

        row_sums = aggregated.sum(axis=1, keepdims=True)
        aggregated = np.divide(
            aggregated,
            row_sums,
            out=np.full_like(aggregated, 1.0 / 3.0),
            where=row_sums > 0,
        )
        return TransitionMatrix(
            labels=order,
            matrix=[[round(float(value), 4) for value in row] for row in aggregated],
        )


# Global singleton instance. Loading the small HMM artifacts performs no network
# I/O and is safe at import; failure is recorded instead of raised so that the
# rest of the API (health, forecast, risk) keeps working.
regime_service = RegimeService()
