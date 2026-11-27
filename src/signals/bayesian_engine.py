"""
Sequential Bayesian Signal Processing Engine

Real-time belief updating using log-space arithmetic for numerical stability.
Reference: QR-PM-2026-0041 §5 — "The trader who updates fastest and most accurately wins. Period."
"""

import logging
import math
import time
from dataclasses import dataclass, field
from enum import Enum
from numbers import Real

import numpy as np


def valid_number(value, low=None, high=None) -> bool:
    """Accept real finite numbers, never bool, strings, null or NaN."""
    return (isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
            and math.isfinite(value)
            and (low is None or value >= low)
            and (high is None or value <= high))


logger = logging.getLogger(__name__)


class SignalType(str, Enum):
    """Types of signals that can update beliefs."""

    NEWS_SENTIMENT = "news_sentiment"
    HISTORICAL_BASE_RATE = "historical_base_rate"
    MARKET_MOMENTUM = "market_momentum"
    EXPERT_FORECAST = "expert_forecast"
    SOCIAL_SENTIMENT = "social_sentiment"


@dataclass
class Signal:
    """A single observation/signal for Bayesian updating."""

    signal_type: SignalType
    likelihood_yes: float  # P(D|H=YES) — how likely this data if outcome is YES
    likelihood_no: float  # P(D|H=NO) — how likely this data if outcome is NO
    confidence: float = 1.0  # 0-1 weight for this signal's reliability
    timestamp: float = field(default_factory=time.time)
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        for name in ("confidence", "likelihood_yes", "likelihood_no"):
            if not valid_number(getattr(self, name), 0, 1):
                raise ValueError(f"Invalid {name}")
        if self.likelihood_yes == self.likelihood_no == 0:
            raise ValueError("Both likelihoods cannot be zero")
        if not valid_number(self.timestamp, 0):
            raise ValueError("Invalid timestamp")

    @property
    def log_likelihood_ratio(self) -> float:
        """Log likelihood ratio: log(P(D|YES)) - log(P(D|NO))"""
        return np.log(self.likelihood_yes + 1e-15) - np.log(self.likelihood_no + 1e-15)


@dataclass
class BeliefState:
    """Current belief state for a market."""

    market_id: str
    log_prior_yes: float  # log P(H=YES)
    log_prior_no: float  # log P(H=NO)
    log_posterior_yes: float  # log P(H=YES|D1,...,Dt)
    log_posterior_no: float  # log P(H=NO|D1,...,Dt)
    n_updates: int = 0
    update_history: list[dict] = field(default_factory=list)
    last_update_ms: float = 0.0  # latency of last update
    model_prediction: bool = False
    prediction_timestamp: float = 0.0
    prediction_expires_at: float = 0.0
    prediction_confidence: float = 0.0
    prediction_valid: bool = False

    @property
    def p_yes(self) -> float:
        """Posterior probability of YES outcome."""
        # Softmax of [log_posterior_yes, log_posterior_no]
        max_log = max(self.log_posterior_yes, self.log_posterior_no)
        exp_yes = np.exp(self.log_posterior_yes - max_log)
        exp_no = np.exp(self.log_posterior_no - max_log)
        return float(exp_yes / (exp_yes + exp_no))

    @property
    def p_no(self) -> float:
        """Posterior probability of NO outcome."""
        return 1.0 - self.p_yes

    @property
    def p_hat(self) -> float:
        """Absolute forecasts are not clipped; legacy likelihood beliefs retain their cap.

        This is diagnostic, not a freshness gate: use get_fresh_prediction first.
        """
        if self.model_prediction:
            return self.p_yes
        return float(np.clip(self.p_yes, 0.05, 0.95))


class BayesianEngine:
    """Sequential Bayesian updater for prediction market beliefs.

    Uses log-space arithmetic to prevent numerical underflow when
    accumulating many small likelihoods:

        log P(H|D1,...,Dt) = log P(H) + sum(log P(Dk|H)) - log Z

    Latency target: <50ms per update cycle.
    """

    def __init__(self, prior_weight: float = 0.7, min_observations: int = 3):
        """
        Args:
            prior_weight: Weight given to market price as prior (0-1).
                          Higher = more anchored to market consensus.
            min_observations: Minimum signals before trading is allowed.
        """
        if not valid_number(prior_weight, 0, 1):
            raise ValueError("Invalid prior_weight")
        self.prior_weight = prior_weight
        self.min_observations = min_observations
        self._beliefs: dict[str, BeliefState] = {}

    def init_belief(self, market_id: str, market_price: float) -> BeliefState:
        """Initialize belief state from current market price.

        The market price serves as our prior. We can optionally blend
        with a uniform prior using prior_weight.

        Args:
            market_id: Market identifier
            market_price: Current YES price on Polymarket (0-1)

        Returns:
            Initialized belief state
        """
        if not valid_number(market_price, 0, 1):
            raise ValueError("Invalid market_price")
        # Blend market price with uniform prior
        p_prior = self.prior_weight * market_price + (1 - self.prior_weight) * 0.5
        p_prior = np.clip(p_prior, 0.001, 0.999)  # avoid log(0)

        log_yes = np.log(p_prior)
        log_no = np.log(1.0 - p_prior)

        belief = BeliefState(
            market_id=market_id,
            log_prior_yes=log_yes,
            log_prior_no=log_no,
            log_posterior_yes=log_yes,
            log_posterior_no=log_no,
        )
        self._beliefs[market_id] = belief
        logger.info(
            f"Initialized belief for {market_id}: "
            f"market_price={market_price:.4f}, prior={p_prior:.4f}"
        )
        return belief

    def update(self, market_id: str, signal: Signal) -> BeliefState:
        """Apply a single Bayesian update with a new signal.

        P(H|D) ∝ P(D|H) * P(H)

        In log space:
            log P(H|D) = log P(H) + log P(D|H)  (unnormalized)

        Normalization is applied via log-sum-exp.

        Args:
            market_id: Market identifier
            signal: New signal observation

        Returns:
            Updated belief state
        """
        if market_id not in self._beliefs:
            raise KeyError(
                f"No belief initialized for {market_id}. Call init_belief() first."
            )

        signal.__post_init__()  # Revalidate mutable callers.
        if signal.metadata.get("source") == "llm_analysis":
            raise ValueError("Absolute LLM probabilities are not likelihoods")
        if self._beliefs[market_id].model_prediction:
            raise ValueError("Do not mix likelihood updates with absolute forecasts; reset first")
        t_start = time.perf_counter_ns()
        belief = self._beliefs[market_id]

        # Weight likelihood by signal confidence
        weighted_ll_yes = signal.confidence * np.log(signal.likelihood_yes + 1e-15)
        weighted_ll_no = signal.confidence * np.log(signal.likelihood_no + 1e-15)

        # Bayesian update in log space (unnormalized)
        log_yes_new = belief.log_posterior_yes + weighted_ll_yes
        log_no_new = belief.log_posterior_no + weighted_ll_no

        # Normalize via log-sum-exp
        log_z = _log_sum_exp_pair(log_yes_new, log_no_new)
        belief.log_posterior_yes = log_yes_new - log_z
        belief.log_posterior_no = log_no_new - log_z

        belief.n_updates += 1
        elapsed_ms = (time.perf_counter_ns() - t_start) / 1e6
        belief.last_update_ms = elapsed_ms

        belief.update_history.append(
            {
                "signal_type": signal.signal_type.value,
                "llr": signal.log_likelihood_ratio,
                "confidence": signal.confidence,
                "p_yes_after": belief.p_yes,
                "elapsed_ms": elapsed_ms,
                "timestamp": signal.timestamp,
            }
        )

        logger.debug(
            f"Updated {market_id} with {signal.signal_type.value}: "
            f"p_yes={belief.p_yes:.4f} ({elapsed_ms:.2f}ms)"
        )

        return belief

    def batch_update(self, market_id: str, signals: list[Signal]) -> BeliefState:
        """Apply multiple signals sequentially.

        log P(H|D1,...,Dt) = log P(H) + sum_k(log P(Dk|H)) - log Z
        """
        for signal in signals:
            self.update(market_id, signal)
        return self._beliefs[market_id]

    def set_absolute_prediction(
        self, market_id: str, probability: float, confidence: float,
        *, timestamp: float, expires_at: float, market_price: float | None = None,
        model_weight: float = 1.0,
    ) -> BeliefState:
        """Replace, NEVER compound an absolute P(YES) forecast.

        Optional linear pooling is model_weight*p + (1-model_weight)*current
        market_price, not the previous posterior. Confidence gates trading; it
        is not a likelihood. Invalid input invalidates old model eligibility.
        Call invalidate_prediction(id) on abstention; call get_fresh_prediction
        immediately before BOTH model entry and model-driven exits.
        """
        self.invalidate_prediction(market_id)
        now = time.time()
        if not all((valid_number(probability, 0, 1), valid_number(confidence, 0, 1),
                    valid_number(model_weight, 0, 1), valid_number(timestamp, 0, now),
                    valid_number(expires_at, now))):
            raise ValueError("Invalid or stale absolute prediction")
        if expires_at <= now or expires_at <= timestamp:
            raise ValueError("Expired absolute prediction")
        if market_price is not None and not valid_number(market_price, 0, 1):
            raise ValueError("Invalid market price")
        if model_weight < 1 and market_price is None:
            raise ValueError("Pooling requires current market_price")
        p = probability if model_weight == 1 else model_weight * probability + (1-model_weight) * market_price
        belief = self.init_belief(market_id, market_price if market_price is not None else probability)
        # Endpoints are valid absolute forecasts; log-space needs finite bounds.
        p = float(np.clip(p, 1e-15, 1-1e-15))
        belief.log_posterior_yes = float(np.log(p))
        belief.log_posterior_no = float(np.log1p(-p))
        belief.model_prediction = True
        belief.prediction_timestamp = timestamp
        belief.prediction_expires_at = expires_at
        belief.prediction_confidence = confidence
        belief.prediction_valid = confidence > 0
        belief.n_updates = 1  # one forecast, not independent repeated observations
        return belief

    def invalidate_prediction(self, market_id: str) -> None:
        """Fail closed on abstention/failure, without manufacturing a neutral signal."""
        belief = self._beliefs.get(market_id)
        if belief is not None:
            belief.model_prediction = True
            belief.prediction_valid = False
            belief.prediction_confidence = 0.0

    def get_fresh_prediction(self, market_id: str, min_confidence: float = 0.5) -> BeliefState | None:
        """Only eligible model beliefs; get_belief is diagnostic, NOT a trade gate."""
        belief = self._beliefs.get(market_id)
        now = time.time()
        if (not valid_number(min_confidence, 0, 1) or belief is None
                or not belief.model_prediction or not belief.prediction_valid
                or not valid_number(belief.prediction_timestamp, 0, now)
                or not valid_number(belief.prediction_expires_at, now)
                or belief.prediction_expires_at <= now
                or not valid_number(belief.prediction_confidence, min_confidence, 1)
                or not valid_number(belief.p_yes, 0, 1)):
            return None
        return belief

    def get_belief(self, market_id: str) -> BeliefState | None:
        """Get current belief state for a market."""
        return self._beliefs.get(market_id)

    def is_tradeable(self, market_id: str) -> bool:
        """Check if we have enough observations to trade."""
        belief = self._beliefs.get(market_id)
        if belief is None:
            return False
        if belief.model_prediction:
            return self.get_fresh_prediction(market_id) is not None
        return belief.n_updates >= self.min_observations

    def reset(self, market_id: str) -> None:
        """Reset beliefs for a market."""
        if market_id in self._beliefs:
            del self._beliefs[market_id]


def _log_sum_exp_pair(a: float, b: float) -> float:
    """Numerically stable log(exp(a) + exp(b))."""
    max_val = max(a, b)
    return max_val + np.log(np.exp(a - max_val) + np.exp(b - max_val))
