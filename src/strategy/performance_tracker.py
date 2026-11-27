"""
Performance Tracker + Adaptive Strategy Adjuster

Records closed-trade observations. Legacy records may be estimated rather than
execution-verified; automatic parameter tuning is disabled until a verified
ledger and out-of-sample calibration are available.
"""

import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

EVAL_EVERY = 5          # evaluate every N closed trades
ROLLING_WINDOW = 20     # use last N trades for metrics
HISTORY_FILE = Path(__file__).parent.parent.parent / "logs" / "trade_history.json"

# Safety clamps
KELLY_MIN, KELLY_MAX = 0.10, 0.50
EDGE_MIN,  EDGE_MAX  = 0.03, 0.15
POS_MIN,   POS_MAX   = 2.0,  15.0


@dataclass
class ClosedTrade:
    market_id: str
    side: str
    entry_price: float
    exit_price: float
    size_usdc: float
    realized_pnl: float       # Units given by accounting_currency, if known
    realized_pnl_pct: float   # fraction
    exit_reason: str
    closed_at: float = 0.0
    verification: str = "unverified"
    order_id: str = ""
    trade_ids: list[str] | None = None
    transaction_hash: str = ""
    fees_usdc: float | None = None
    accounting_currency: str | None = None
    verification_scope: str | None = None
    evidence_ref: str | None = None

    def __post_init__(self):
        if self.closed_at == 0.0:
            self.closed_at = time.time()

    @property
    def is_win(self) -> bool:
        return self.realized_pnl > 0


class PerformanceTracker:
    def __init__(self, history_file=None):
        self.history_file = Path(history_file) if history_file is not None else HISTORY_FILE
        self._history: list[ClosedTrade] = []
        self._load()

    # ─── Persistence ──────────────────────────────────────────
    def _load(self):
        try:
            if self.history_file.exists():
                data = json.loads(self.history_file.read_text())
                self._history = [ClosedTrade(**t) for t in data]
                logger.info(f"📂 Loaded {len(self._history)} historical trades")
        except Exception as e:
            raise RuntimeError("Trade history unreadable; refusing to overwrite it") from e

    def _save(self):
        try:
            self.history_file.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps([asdict(t) for t in self._history], indent=2)
            tmp_path = self.history_file.with_suffix(".tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                f.write(payload)
            # Atomic replace to avoid partial writes on crash
            os.replace(tmp_path, self.history_file)
        except Exception as e:
            raise RuntimeError("Trade history persistence failed") from e

    # ─── Recording ────────────────────────────────────────────
    def record_close(self, trade: ClosedTrade):
        self._history.append(trade)
        self._save()
        result = "✅ WIN" if trade.is_win else "❌ LOSS"
        logger.info(
            f"📊 Trade closed [{result}] {trade.market_id} {trade.side} | "
            f"P&L: {trade.realized_pnl:+.2f} {trade.accounting_currency or 'unspecified currency'} "
            f"({trade.realized_pnl_pct:+.1%}) | Scope: {trade.verification_scope or 'unspecified'} | "
            f"Reason: {trade.exit_reason}"
        )

    # ─── Metrics ──────────────────────────────────────────────
    def rolling_metrics(self, window: int = ROLLING_WINDOW) -> dict:
        verified = [t for t in self._history if t.verification == "verified"
                    and (t.trade_ids or t.transaction_hash) and t.fees_usdc is not None]
        recent = verified[-window:]
        if not recent:
            return {}

        wins = sum(1 for t in recent if t.is_win)
        total_pnl = sum(t.realized_pnl for t in recent)
        pnls = [t.realized_pnl for t in recent]
        avg_pnl = total_pnl / len(recent)

        import statistics
        std = statistics.stdev(pnls) if len(pnls) > 1 else 1.0
        sharpe = avg_pnl / std if std > 0 else 0.0

        return {
            "n_trades":    len(recent),
            "win_rate":    wins / len(recent),
            "total_pnl":   round(total_pnl, 3),
            "avg_pnl":     round(avg_pnl, 3),
            "sharpe":      round(sharpe, 2),
        }

    @property
    def total_closed(self) -> int:
        return len(self._history)

    def should_evaluate(self) -> bool:
        """True every EVAL_EVERY new trades."""
        return self.total_closed > 0 and self.total_closed % EVAL_EVERY == 0

    # ─── Adaptive Adjustment ──────────────────────────────────
    def suggest_adjustments(self, current: dict) -> dict | None:
        # Historical records include inferred closes and cleanup events. Until a
        # verified fill-ledger calibration is available, never auto-expand risk.
        return None

    # Automatic parameter tuning intentionally removed. It must not be
    # re-enabled until execution-verified, out-of-sample calibration exists.
