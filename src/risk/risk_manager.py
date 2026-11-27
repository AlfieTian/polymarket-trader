"""
Risk Management Module

Pre-trade and portfolio-level risk controls:
- Max exposure per market
- Max portfolio exposure
- Daily loss limit (halt trading if exceeded)
- Concentration check
- Per-market cumulative loss limit (blocks re-entry after too much loss in one market)
"""

import json
import logging
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

_TRADE_HISTORY_FILE = Path(__file__).parent.parent.parent / "logs" / "trade_history.json"
_RISK_STATE_FILE = Path(__file__).parent.parent.parent / "logs" / "risk_state.json"

# The per-market cumulative-loss limit only counts losses from trades closed
# within this rolling window — otherwise a market that lost money once is
# banned for the entire life of the trade-history file.
_LOSS_WINDOW_DAYS = 7.0


def _load_market_realized_losses(window_days: float = _LOSS_WINDOW_DAYS, history_file=None) -> dict[str, float]:
    """Read trade_history.json and sum *recent* realized losses per market_id.

    Returns dict[market_id, total_loss_usdc] — losses as positive numbers.
    Only counts negative-PnL trades closed within the last `window_days`
    (wins are ignored — this is a loss-only re-entry guardrail). Trades with
    no `closed_at` timestamp (pre-dating timestamping) are counted regardless.
    """
    history_file = Path(history_file) if history_file is not None else _TRADE_HISTORY_FILE
    if not history_file.exists():
        return {}
    try:
        trades: list[dict] = json.loads(history_file.read_text())
        cutoff = time.time() - window_days * 86400
        losses: dict[str, float] = {}
        for t in trades:
            closed_at = float(t.get("closed_at", 0.0) or 0.0)
            if closed_at and closed_at < cutoff:
                continue  # outside the rolling window
            pnl = t.get("realized_pnl", 0.0) or 0.0
            if pnl < 0:
                mid = t.get("market_id", "")
                if mid:
                    losses[mid] = losses.get(mid, 0.0) + abs(pnl)
        return losses
    except Exception as e:
        logger.debug(f"Failed to load trade history for loss check: {e}")
        return {}


@dataclass
class RiskCheckResult:
    """Result of a pre-trade risk check."""

    approved: bool
    reason: str = ""
    market_exposure: float = 0.0
    portfolio_exposure: float = 0.0
    daily_pnl: float = 0.0


class RiskManager:
    """Portfolio-level risk management.

    Enforces:
    1. Max exposure per market (USDC)
    2. Max total portfolio exposure (USDC)
    3. Max daily loss limit (halt trading)
    4. Concentration limit (no single market > X% of portfolio)
    """

    def __init__(
        self,
        max_position_usdc: float = 100.0,
        max_portfolio_usdc: float = 1000.0,
        max_daily_loss_usdc: float = 200.0,
        max_market_concentration: float = 0.3,
        max_loss_per_market_usdc: float = 0.0,  # 0 = disabled
        state_file=None,
        history_file=None,
    ):
        self.state_file = Path(state_file) if state_file is not None else _RISK_STATE_FILE
        self.history_file = Path(history_file) if history_file is not None else _TRADE_HISTORY_FILE
        self.max_position_usdc = max_position_usdc
        self.max_portfolio_usdc = max_portfolio_usdc
        self.max_daily_loss_usdc = max_daily_loss_usdc
        self.max_market_concentration = max_market_concentration
        self.max_loss_per_market_usdc = max_loss_per_market_usdc

        self._positions: dict[str, float] = {}  # market_id → USDC exposure
        self._daily_pnl: float = 0.0
        self._daily_reset_date: str = ""
        self._halted: bool = False
        self._state_error = False
        self._load_state()
        self._check_daily_reset()

    @property
    def total_exposure(self) -> float:
        return sum(self._positions.values())

    @property
    def is_halted(self) -> bool:
        return self._halted

    def _check_daily_reset(self) -> None:
        """Reset daily PnL at day boundary."""
        if self._state_error:
            return
        today = time.strftime("%Y-%m-%d")
        if today != self._daily_reset_date:
            self._daily_pnl = 0.0
            self._daily_reset_date = today
            self._halted = False
            self._save_state()
            logger.info(f"Daily PnL reset for {today}")

    def _load_state(self) -> None:
        """Restore daily risk state so restarts do not clear daily limits."""
        if not self.state_file.exists():
            return
        try:
            data = json.loads(self.state_file.read_text())
            self._daily_pnl = float(data.get("daily_pnl", 0.0) or 0.0)
            self._daily_reset_date = str(data.get("daily_reset_date", "") or "")
            self._halted = bool(data.get("halted", False))
            # Restore the per-market exposure map so validate_trade enforces
            # portfolio/concentration limits even before the trader reconciles.
            self._positions = {
                str(k): float(v)
                for k, v in (data.get("positions", {}) or {}).items()
            }
            logger.info(
                f"📂 Restored risk state: date={self._daily_reset_date or 'n/a'} "
                f"daily_pnl=${self._daily_pnl:+.2f} halted={self._halted} "
                f"exposure=${self.total_exposure:.2f}"
            )
        except Exception as e:
            self._halted = True
            self._state_error = True
            logger.error(f"Could not restore risk state; entries halted: {e}")

    def _save_state(self) -> None:
        """Persist daily risk state so crashes/restarts preserve trading halts."""
        if self._state_error:
            return  # Preserve corrupt evidence; require explicit operator recovery.
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(
                {
                    "daily_pnl": round(self._daily_pnl, 6),
                    "daily_reset_date": self._daily_reset_date,
                    "halted": self._halted,
                    "positions": {k: round(v, 6) for k, v in self._positions.items()},
                },
                indent=2,
            )
            tmp_path = self.state_file.with_suffix(".tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                f.write(payload)
            os.replace(tmp_path, self.state_file)
        except Exception as e:
            self._halted = True
            self._state_error = True
            raise RuntimeError("Risk state persistence failed; entries halted") from e

    def record_pnl(self, amount: float) -> None:
        """Record realized PnL (positive = profit, negative = loss)."""
        self._check_daily_reset()
        self._daily_pnl += amount

        if self._daily_pnl <= -self.max_daily_loss_usdc:
            self._halted = True
            logger.warning(
                f"🚨 TRADING HALTED — Daily loss ${abs(self._daily_pnl):.2f} "
                f"exceeds limit ${self.max_daily_loss_usdc:.2f}"
            )
        self._save_state()

    def validate_trade(
        self,
        market_id: str,
        size_usdc: float,
        direction: str = "BUY",
    ) -> RiskCheckResult:
        """Pre-trade risk validation.

        Args:
            market_id: Market identifier
            size_usdc: Proposed trade size in USDC
            direction: "BUY" or "SELL"

        Returns:
            RiskCheckResult with approval status
        """
        self._check_daily_reset()

        if not math.isfinite(size_usdc) or size_usdc <= 0:
            return RiskCheckResult(approved=False, reason="Invalid nonfinite/nonpositive order cost")
        if direction.upper() == "SELL":
            return RiskCheckResult(approved=True, reason="Risk-reducing exit allowed")
        if direction.upper() != "BUY":
            return RiskCheckResult(approved=False, reason="Unknown order direction")
        # Check 1: Trading halt
        if self._halted:
            return RiskCheckResult(
                approved=False,
                reason=f"Trading halted — daily loss ${abs(self._daily_pnl):.2f} "
                f">= limit ${self.max_daily_loss_usdc:.2f}",
                daily_pnl=self._daily_pnl,
            )

        current_market_exposure = self._positions.get(market_id, 0.0)
        new_market_exposure = current_market_exposure + size_usdc
        new_portfolio_exposure = self.total_exposure + size_usdc

        # Check 2: Per-market cumulative loss limit
        if self.max_loss_per_market_usdc > 0:
            market_losses = _load_market_realized_losses(history_file=self.history_file)
            cumulative_loss = market_losses.get(market_id, 0.0)
            if cumulative_loss >= self.max_loss_per_market_usdc:
                return RiskCheckResult(
                    approved=False,
                    reason=(
                        f"Market {market_id} cumulative loss ${cumulative_loss:.2f} "
                        f">= limit ${self.max_loss_per_market_usdc:.2f} — blocked"
                    ),
                    daily_pnl=self._daily_pnl,
                )

        # Check 3: Per-market exposure
        if new_market_exposure > self.max_position_usdc:
            return RiskCheckResult(
                approved=False,
                reason=f"Market exposure ${new_market_exposure:.2f} would exceed "
                f"limit ${self.max_position_usdc:.2f}",
                market_exposure=current_market_exposure,
                portfolio_exposure=self.total_exposure,
            )

        # Check 4: Portfolio exposure
        if new_portfolio_exposure > self.max_portfolio_usdc:
            return RiskCheckResult(
                approved=False,
                reason=f"Portfolio exposure ${new_portfolio_exposure:.2f} would exceed "
                f"limit ${self.max_portfolio_usdc:.2f}",
                market_exposure=current_market_exposure,
                portfolio_exposure=self.total_exposure,
            )

        # Check 5: Concentration (use max_portfolio_usdc as denominator to avoid
        # rejecting the very first trade when portfolio exposure is 0)
        reference_portfolio = max(new_portfolio_exposure, self.max_portfolio_usdc)
        if reference_portfolio > 0:
            concentration = new_market_exposure / reference_portfolio
            if concentration > self.max_market_concentration:
                return RiskCheckResult(
                    approved=False,
                    reason=f"Market concentration {concentration:.1%} would exceed "
                    f"limit {self.max_market_concentration:.1%}",
                    market_exposure=current_market_exposure,
                    portfolio_exposure=self.total_exposure,
                )

        return RiskCheckResult(
            approved=True,
            market_exposure=new_market_exposure,
            portfolio_exposure=new_portfolio_exposure,
            daily_pnl=self._daily_pnl,
        )

    def record_position(self, market_id: str, size_usdc: float) -> None:
        """Record a new or increased position."""
        self._positions[market_id] = self._positions.get(market_id, 0.0) + size_usdc
        self._save_state()
        logger.info(
            f"Position recorded: {market_id} +${size_usdc:.2f} "
            f"(total market: ${self._positions[market_id]:.2f}, "
            f"portfolio: ${self.total_exposure:.2f})"
        )

    def set_position(self, market_id: str, size_usdc: float) -> None:
        """Set the tracked exposure for a market to an exact amount."""
        if size_usdc <= 0:
            self.close_position(market_id)
            return
        old_size = self._positions.get(market_id, 0.0)
        self._positions[market_id] = size_usdc
        self._save_state()
        logger.info(
            f"Position updated: {market_id} ${old_size:.2f}→${size_usdc:.2f} "
            f"(portfolio: ${self.total_exposure:.2f})"
        )

    def close_position(self, market_id: str) -> None:
        """Remove a market from position tracking."""
        removed = self._positions.pop(market_id, 0)
        if removed:
            self._save_state()
            logger.info(f"Position closed: {market_id} (was ${removed:.2f})")

    def reset_positions(self) -> None:
        """Rebuild exposure tracking from persisted/open positions after restart."""
        self._positions.clear()
        self._save_state()
