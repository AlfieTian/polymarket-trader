#!/usr/bin/env python3
"""
Polymarket Trader — Main Entry Point

Async loop:
  Fetch markets → Bayesian update (LLM news signals) → Detect edge →
  Kelly sizing → Risk check → Execute BUY → Track positions → Execute SELL on exit
"""

import asyncio
import json
import logging
import math
import os
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml
from dotenv import load_dotenv
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

sys.path.insert(0, str(Path(__file__).parent.parent))


from src.data.news_feed import NewsFeed
from src.data.polymarket_client import PolymarketClient
from src.execution.clob_executor import CLOBExecutor, OrderSide, OrderStatus
from src.execution.position_manager import Position, PositionManager
from src.execution.redeemer import Redeemer
from src.risk.risk_manager import RiskManager
from src.signals.bayesian_engine import BayesianEngine
from src.strategy.edge_detector import EdgeDetector
from src.strategy.kelly_sizer import KellySizer
from src.strategy.performance_tracker import ClosedTrade, PerformanceTracker

console = Console()
logger = logging.getLogger("trader")


def _atomic_write_json(path: Path, obj) -> None:
    """Write JSON via a temp file + atomic rename so a crash mid-write cannot
    corrupt the file (a corrupt cooldown/pending file is silently treated as
    empty on load, which would wipe active cooldowns)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(obj, indent=2))
    os.replace(tmp_path, path)


def load_config(path: str = "config.yaml") -> dict:
    config_path = Path(__file__).parent.parent / path
    with open(config_path) as f:
        return yaml.safe_load(f)


def setup_logging(config: dict) -> None:
    from logging.handlers import RotatingFileHandler
    log_config = config.get("logging", {})
    level = getattr(logging, log_config.get("level", "INFO"))
    log_file = log_config.get("file", "logs/trader.log")
    log_path = Path(__file__).parent.parent / log_file
    if config.get("polymarket", {}).get("dry_run", True):
        log_path = Path(__file__).parent.parent / "logs" / "dry-run" / Path(log_file).name
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # Rotate at 20 MB, keep 5 backups → max ~100 MB log storage
    file_handler = RotatingFileHandler(log_path, maxBytes=20 * 1024 * 1024, backupCount=5)
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[
            RichHandler(console=console, rich_tracebacks=True),
            file_handler,
        ],
    )


class Trader:
    def __init__(self, config: dict):
        from src.execution.net_reconciliation import StateDirectoryLock
        directory = Path(config.get("trading", {}).get("state_dir") or
                         (Path(__file__).parent.parent / "logs"))
        if config.get("polymarket", {}).get("dry_run", True):
            directory /= "dry-run"
        self._state_lock = StateDirectoryLock(directory)
        try:
            self._initialize(config)
        except BaseException:
            self._state_lock.close()
            raise

    def close_state_lock(self):
        """Release only after ALL state writers have stopped; not a stop signal."""
        lock = getattr(self, '_state_lock', None)
        if lock is not None:
            lock.close()

    def _initialize(self, config: dict):
        self.config = config
        pm_cfg = config.get("polymarket", {})
        strat_cfg = config.get("strategy", {})
        bay_cfg = config.get("bayesian", {})
        risk_cfg = config.get("risk", {})
        pos_cfg = config.get("position", {})

        self.dry_run = pm_cfg.get("dry_run", True)
        self._state_dir = Path(config.get("trading", {}).get("state_dir") or (Path(__file__).parent.parent / "logs"))
        if self.dry_run:
            self._state_dir /= "dry-run"
        from src.execution.net_reconciliation import recover
        # Roll forward durable journal BEFORE constructors can reset/write risk.
        recover(self._state_dir)
        self._net_task = None
        self._net_next_attempt = 0.0
        self._net_cursor_file = self._state_dir / 'net_reconciliation_cursor.json'
        self._net_last_order_id = (json.loads(self._net_cursor_file.read_text()).get('order_id', '')
                                   if self._net_cursor_file.exists() else '')
        self._unreconciled_file = self._state_dir / "unreconciled.json"
        self._unreconciled = (json.loads(self._unreconciled_file.read_text())
                              if self._unreconciled_file.exists() else [])
        self._cycle_balance = 0.0
        self._valid_predictions = {}
        self._llm_task = None

        self.client = PolymarketClient(dry_run=self.dry_run)

        self.executor = CLOBExecutor(
            clob_url="https://clob.polymarket.com",
            private_key=os.getenv("POLYMARKET_PRIVATE_KEY", ""),
            api_key=os.getenv("POLYMARKET_API_KEY", ""),
            api_secret=os.getenv("POLYMARKET_API_SECRET", ""),
            api_passphrase=os.getenv("POLYMARKET_API_PASSPHRASE", ""),
            wallet_address=os.getenv("POLYMARKET_WALLET_ADDRESS", ""),
            dry_run=self.dry_run,
            max_position_usdc=strat_cfg.get("max_position_usdc", 100),
        )

        self.bayesian = BayesianEngine(
            prior_weight=bay_cfg.get("prior_weight", 0.95),
            min_observations=bay_cfg.get("min_observations", 3),
        )

        self.edge_detector = EdgeDetector(
            min_edge=strat_cfg.get("min_edge", 0.03),
        )

        self.kelly = KellySizer(
            kelly_fraction=strat_cfg.get("kelly_fraction", 0.25),
            max_position_usdc=strat_cfg.get("max_position_usdc", 100),
            max_portfolio_usdc=strat_cfg.get("max_portfolio_usdc", 1000),
        )

        self.risk = RiskManager(
            state_file=self._state_dir / "risk_state.json",
            history_file=self._state_dir / "trade_history.json",
            max_position_usdc=strat_cfg.get("max_position_usdc", 100),
            max_portfolio_usdc=strat_cfg.get("max_portfolio_usdc", 1000),
            max_daily_loss_usdc=risk_cfg.get("max_daily_loss_usdc", 200),
            max_market_concentration=risk_cfg.get("max_market_concentration", 0.3),
            max_loss_per_market_usdc=risk_cfg.get("max_loss_per_market_usdc", 0.0),
        )

        self.positions = PositionManager(
            profit_target_pct=pos_cfg.get("profit_target_pct", 0.08),
            stop_loss_pct=pos_cfg.get("stop_loss_pct", 0.15),
            pre_resolution_hours=pos_cfg.get("pre_resolution_hours", 2.0),
            min_edge_to_hold=pos_cfg.get("min_edge_to_hold", 0.02),
            exit_max_retries=pos_cfg.get("exit_max_retries", 5),
            exit_price_step=pos_cfg.get("exit_price_step", 0.01),
            near_ceiling_price=pos_cfg.get("near_ceiling_price", 0.98),
            state_file=self._state_dir / "positions_state.json",
        )

        self.redeemer = Redeemer(
            dry_run=self.dry_run,
            private_key=os.getenv("POLYMARKET_PRIVATE_KEY", ""),
            wallet_address=os.getenv("POLYMARKET_WALLET_ADDRESS", ""),
        )
        self._redeem_interval_cycles = 20  # check redemption every 20 cycles (~5 min)
        self._cycle_count = 0

        self.news_feed = NewsFeed()
        self.loop_interval = config.get("trading", {}).get("loop_interval_s", 60)
        self._running = False

        # ── Force-close cooldown ────────────────────────────────────────────
        # Prevents re-entering a market after force-close; persists across restarts.
        self._cooldown_file = self._state_dir / "force_close_cooldown.json"
        self._force_close_cooldown: dict[str, float] = self._load_cooldown()
        self._cooldown_hours = pos_cfg.get("force_close_cooldown_hours", 24)
        # ────────────────────────────────────────────────────────────────────

        # ── General exit cooldown ───────────────────────────────────────────
        # After ANY close (profit/loss/edge-reversal), block re-entry for N hours.
        self._exit_cooldown_file = self._state_dir / "exit_cooldown.json"
        self._exit_cooldown: dict[str, float] = self._load_exit_cooldown()
        self._exit_cooldown_hours = pos_cfg.get("exit_cooldown_hours", 4)
        # ────────────────────────────────────────────────────────────────────

        # ── LLM confidence threshold ────────────────────────────────────────
        # Only trade when LLM confidence meets minimum (avoids default p̂ bets)
        self._min_llm_confidence = bay_cfg.get("min_confidence", 0.5)
        # ────────────────────────────────────────────────────────────────────

        # Adaptive strategy
        self.perf = PerformanceTracker(history_file=self._state_dir / "trade_history.json")
        self._strat_cfg = strat_cfg  # live reference for adaptive updates

        # ── Pending orders (limit orders awaiting fill) ──────────────────────
        self._pending_orders_file = self._state_dir / "pending_orders.json"
        self._pending_orders: list[dict] = self._load_pending_orders()
        self._pending_order_max_age_s = config.get("trading", {}).get("pending_order_max_age_s", 300)  # 5 min default
        # ────────────────────────────────────────────────────────────────────

        # ── On-chain reconciliation interval ─────────────────────────────────
        self._reconcile_interval_cycles = config.get("trading", {}).get("reconcile_interval_cycles", 10)
        self._wallet_address = os.getenv("POLYMARKET_WALLET_ADDRESS", "")
        # ────────────────────────────────────────────────────────────────────

        self._resync_portfolio_trackers()

    # ── Cooldown helpers ────────────────────────────────────────────────────

    def _load_cooldown(self) -> dict[str, float]:
        if self._cooldown_file.exists():
            try:
                return json.loads(self._cooldown_file.read_text())
            except Exception:
                pass
        return {}

    def _save_cooldown(self) -> None:
        _atomic_write_json(self._cooldown_file, self._force_close_cooldown)

    def _add_cooldown(self, market_id: str) -> None:
        self._force_close_cooldown[market_id] = time.time()
        self._save_cooldown()
        logger.info(f"🚫 {market_id} added to force-close cooldown ({self._cooldown_hours}h)")

    def _in_cooldown(self, market_id: str) -> bool:
        ts = self._force_close_cooldown.get(market_id)
        if ts is None:
            return False
        elapsed_hours = (time.time() - ts) / 3600
        if elapsed_hours >= self._cooldown_hours:
            del self._force_close_cooldown[market_id]
            self._save_cooldown()
            return False
        return True

    # ── General exit cooldown helpers ────────────────────────────────────────

    def _load_exit_cooldown(self) -> dict[str, float]:
        if self._exit_cooldown_file.exists():
            try:
                return json.loads(self._exit_cooldown_file.read_text())
            except Exception:
                pass
        return {}

    def _save_exit_cooldown(self) -> None:
        _atomic_write_json(self._exit_cooldown_file, self._exit_cooldown)

    def _add_exit_cooldown(self, market_id: str) -> None:
        self._exit_cooldown[market_id] = time.time()
        self._save_exit_cooldown()
        logger.info(f"⏳ {market_id} exit-cooldown started ({self._exit_cooldown_hours}h)")

    def _in_exit_cooldown(self, market_id: str) -> bool:
        ts = self._exit_cooldown.get(market_id)
        if ts is None:
            return False
        elapsed_hours = (time.time() - ts) / 3600
        if elapsed_hours >= self._exit_cooldown_hours:
            del self._exit_cooldown[market_id]
            self._save_exit_cooldown()
            return False
        return True

    # ── Pending order helpers ─────────────────────────────────────────────

    def _load_pending_orders(self) -> list[dict]:
        if self._pending_orders_file.exists():
            try:
                return json.loads(self._pending_orders_file.read_text())
            except Exception as exc:
                raise RuntimeError("Pending order state unreadable") from exc
        return []

    def _save_pending_orders(self) -> None:
        _atomic_write_json(self._pending_orders_file, self._pending_orders)

    @staticmethod
    def _normalize_entry_order(size_usdc: float, entry_price: float, min_shares: float = 5.0) -> tuple[float, float]:
        """Floor to share precision; skip minima that exceed the Kelly budget."""
        if not all(math.isfinite(v) for v in (size_usdc, entry_price, min_shares)) or not 0 < entry_price < 1 or size_usdc <= 0:
            return 0.0, 0.0
        from decimal import Decimal, ROUND_FLOOR
        shares = float((Decimal(str(size_usdc)) / Decimal(str(entry_price))).quantize(Decimal('0.01'), rounding=ROUND_FLOOR))
        cost = shares * entry_price
        if shares < min_shares or cost < 1 or cost > size_usdc + 1e-9:
            return 0.0, 0.0
        return shares, cost

    def _add_pending_order(self, order_id: str, opp, market, token_id: str, entry_price: float, shares: float) -> None:
        self._pending_orders.append({
            "order_id": order_id,
            "market_id": opp.market_id,
            "condition_id": market.condition_id,
            "token_id": token_id,
            "side": opp.side,
            "entry_price": entry_price,
            "size": shares,
            "p_hat": opp.p_hat,
            "market_price": opp.market_price,
            "end_date": market.end_date,
            "created_at": time.time(),
            "recorded_filled_size": 0.0,
        })
        self._save_pending_orders()
        logger.info(f"📋 Pending order saved: {opp.market_id} {opp.side} order_id={order_id}")

    def _mark_unreconciled(self, kind: str, **details) -> None:
        event = {"kind": kind, **details}
        if not any(all(e.get(k) == v for k, v in event.items()) for e in self._unreconciled):
            self._unreconciled.append({**event, "timestamp": time.time()})
            _atomic_write_json(self._unreconciled_file, self._unreconciled)
        logger.error("Trading blocked: unreconciled %s", event)

    def _pending_reserve(self) -> float:
        return sum(max(0.0, po["size"] - po.get("recorded_filled_size", 0.0))
                   * (po["entry_price"] + po.get("fee_per_share", 0)) for po in self._pending_orders
                   if po.get("order_side", "BUY") == "BUY")

    def _apply_order_snapshot(self, po, order) -> bool:
        """Apply cumulative fills exactly once; never infer a fill from status.

        A write-ahead marker makes an interrupted cross-file accounting update
        fail closed on restart, rather than replaying an ambiguous fill.
        """
        if po.get("applying"):
            self._mark_unreconciled("interrupted_fill", order_id=po["order_id"])
            return False
        total = float(order.filled_size or 0)
        recorded = float(po.get("recorded_filled_size", 0))
        if recorded and "recorded_filled_notional" not in po:
            self._mark_unreconciled("legacy_fill_cursor", order_id=po["order_id"])
            return False
        avg = float(order.filled_avg_price or 0)
        if not math.isfinite(total) or total < recorded or total > po["size"] + 1e-6:
            self._mark_unreconciled("invalid_fill_cursor", order_id=po["order_id"])
            return False
        delta = total - recorded
        if delta > 1e-8:
            if not math.isfinite(avg) or not 0 < avg <= 1:
                self._mark_unreconciled("missing_fill_price", order_id=po["order_id"])
                return False
            notional = total * avg
            incremental = notional - po.get("recorded_filled_notional", 0.0)
            price = incremental / delta
            if not 0 < price <= 1:
                self._mark_unreconciled("invalid_fill_notional", order_id=po["order_id"])
                return False
            # A missing-price event can clear ONLY after full confirmed fill evidence.
            if getattr(order, "fill_evidence", {}).get("confirmed"):
                self._unreconciled = [e for e in self._unreconciled if not (
                    e.get("kind") == "missing_fill_price" and e.get("order_id") == po["order_id"])]
                _atomic_write_json(self._unreconciled_file, self._unreconciled)
                po["fill_evidence"] = order.fill_evidence
            po["applying"] = {"size": total, "notional": notional}
            self._save_pending_orders()
            if po.get("order_side", "BUY") == "BUY":
                self.positions.add_position(Position(
                    market_id=po["market_id"], condition_id=po["condition_id"],
                    token_id=po["token_id"], side=po["side"], entry_price=price,
                    size=delta, size_usdc=incremental, p_hat_at_entry=po["p_hat"],
                    market_price_at_entry=po["market_price"], end_date=po.get("end_date", ""),
                    event_id=po.get("event_id", "")))
            else:
                pos = self.positions.get_position(po["market_id"])
                if pos is None or delta > pos.size + 1e-6:
                    self._mark_unreconciled("sell_exceeds_position", order_id=po["order_id"])
                    return False
                cost = pos.size_usdc * delta / pos.size
                pnl = incremental - cost
                # Gross cashflow is not verified net PnL; fee/basis evidence may be missing.
                self._mark_unreconciled("net_pnl_unverified", order_id=po["order_id"])
                self._record_close(ClosedTrade(
                    market_id=pos.market_id, side=pos.side, entry_price=pos.entry_price,
                    exit_price=price, size_usdc=cost, realized_pnl=pnl,
                    realized_pnl_pct=pnl / cost if cost else 0,
                    exit_reason=po.get("reason", "pending_sell"),
                    verification="gross_execution_only" if po.get("fill_evidence") else "unverified",
                    order_id=po["order_id"],
                    trade_ids=[t["trade_id"] for t in po.get("fill_evidence", {}).get("provenance", {}).get("trades", [])]))
                pos.size -= delta
                pos.size_usdc -= cost
                if pos.size <= 1e-8:
                    self.positions.close_position(pos.market_id)
                    self._add_exit_cooldown(pos.market_id)
                else:
                    self.positions._save_state()
            po["recorded_filled_size"] = total
            po["recorded_filled_notional"] = notional
            po.pop("applying", None)
            self._save_pending_orders()
            self._recently_confirmed_tokens.add(po["token_id"])
        # FAILED is uncertain (transport failure can follow accepted submission).
        if order.status == OrderStatus.FAILED:
            return False
        if order.status == OrderStatus.FILLED:
            return total >= po["size"] - 1e-8
        if order.status == OrderStatus.CANCELLED:
            if not getattr(order, "fill_quantity_known", False):
                return False
            # Query again after a settlement window to collect cancel/fill races.
            first = po.setdefault("terminal_seen_at", time.time())
            return time.time() - first >= 60
        po.pop("terminal_seen_at", None)
        return False

    def _archive_order(self, po, order) -> None:
        """Durably retain execution provenance before removing a terminal cursor."""
        path = self._state_dir / "order_archive.json"
        archive = json.loads(path.read_text()) if path.exists() else {}
        if not isinstance(archive, dict):
            raise RuntimeError("Invalid order archive; refusing to discard pending evidence")
        archive[po["order_id"]] = {**po, "terminal_status": order.status.value,
                                   "archived_at": time.time()}
        _atomic_write_json(path, archive)

    def _check_pending_orders(self) -> None:
        from src.execution.clob_executor import Order
        self._recently_confirmed_tokens = set()
        for po in list(self._pending_orders):
            try:
                if not po.get("order_id"):
                    self._mark_unreconciled("submission_unknown", market_id=po["market_id"])
                    continue
                order = Order(order_id=po["order_id"], token_id=po["token_id"],
                              side=OrderSide(po.get("order_side", "BUY")),
                              price=po["entry_price"], size=po["size"])
                order = self.executor.refresh_order_status(order)
                done = self._apply_order_snapshot(po, order)
                if not done and order.is_active and time.time() - po["created_at"] > self._pending_order_max_age_s:
                    self.executor.cancel_order(order.order_id)
                    # Cancellation ACK is NOT a final fill report.
                    order = self.executor.refresh_order_status(order)
                    done = self._apply_order_snapshot(po, order)
                if done:
                    self._archive_order(po, order)
                    self._pending_orders.remove(po)
            except Exception:
                logger.exception("Pending order retained after refresh/accounting failure")
            self._save_pending_orders()
        self._resync_portfolio_trackers()

    # ── Periodic on-chain reconciliation ─────────────────────────────────

    async def _ensure_position_prices(
        self, prices: dict[str, float], market_map: dict
    ) -> None:
        """Fetch current prices for open positions missing from the market discovery results.

        Without this, positions in low-volume or delisted markets never get exit checks
        because their market_id isn't in the prices dict.
        """
        missing = [
            pos for pos in self.positions.open_positions
            if pos.market_id not in prices
        ]
        if not missing:
            return

        logger.info(
            f"🔍 Fetching prices for {len(missing)} position(s) not in market discovery"
        )
        for pos in missing:
            try:
                market = await self.client.get_market(pos.market_id)
                if market is None:
                    # Fallback: try by token_id (conditionId filter is broken on Gamma API)
                    market = await self.client.get_market_by_token(pos.token_id)
                if market:
                    prices[market.id] = market.yes_price
                    # Also add to market_map so _execute_exit can find token_id etc.
                    market_map[market.id] = market
                    # If market_id in position differs from fetched id, add both keys
                    if pos.market_id != market.id:
                        prices[pos.market_id] = market.yes_price
                        market_map[pos.market_id] = market
                    logger.info(
                        f"  📈 {pos.market_id}: YES={market.yes_price:.3f} "
                        f"(pos {pos.side} entry=${pos.entry_price:.3f})"
                    )
                else:
                    logger.warning(f"  ⚠️ Could not fetch price for position {pos.market_id}")
            except Exception as e:
                logger.warning(f"  ⚠️ Price fetch failed for {pos.market_id}: {e}")

    def _clear_balance_quarantine(self, pos, balance) -> None:
        if (balance is None or not math.isfinite(balance) or abs(balance - pos.size) > 0.01
                or any(p["token_id"] == pos.token_id for p in self._pending_orders)):
            return
        kinds = {"balance_unavailable", "balance_mismatch", "startup_balance_mismatch", "exit_balance_mismatch"}
        cleared = [e for e in self._unreconciled if e.get("market_id") == pos.market_id and e.get("kind") in kinds]
        if cleared:
            path = self._state_dir / "reconciliation_resolutions.json"
            records = json.loads(path.read_text()) if path.exists() else []
            records.append({"events": cleared, "balance": balance, "timestamp": time.time()})
            _atomic_write_json(path, records)
            self._unreconciled = [e for e in self._unreconciled if e not in cleared]
            _atomic_write_json(self._unreconciled_file, self._unreconciled)

    async def _periodic_onchain_reconcile(self) -> None:
        if self.dry_run or not self._wallet_address:
            return
        for pos in self.positions.open_positions:
            balance = await asyncio.to_thread(self.executor._onchain_token_balance, pos.token_id)
            if balance is None or not math.isfinite(balance):
                self._mark_unreconciled("balance_unavailable", market_id=pos.market_id)
            elif abs(balance - pos.size) > 0.01:
                self._mark_unreconciled("balance_mismatch", market_id=pos.market_id,
                                        token_id=pos.token_id, expected=pos.size, observed=balance)
            else:
                self._clear_balance_quarantine(pos, balance)
        try:
            remote = await self.client.get_wallet_positions(self._wallet_address)
            tracked = {p.token_id for p in self.positions.open_positions}
            tracked |= {p["token_id"] for p in self._pending_orders}
            for item in remote:
                if item.get("asset") not in tracked:
                    self._mark_unreconciled("untracked_wallet_position", token_id=item.get("asset"))
            # A complete successful inventory resolves transport failure only.
            # Unknown holdings and accounting quarantines remain untouched.
            resolved = [e for e in self._unreconciled if e.get("kind") == "wallet_inventory_unavailable"]
            if resolved:
                path = self._state_dir / "reconciliation_resolutions.json"
                records = json.loads(path.read_text()) if path.exists() else []
                records.append({"events": resolved, "timestamp": time.time(),
                                "source": "data_api_v2_complete_inventory"})
                _atomic_write_json(path, records)
                self._unreconciled = [e for e in self._unreconciled if e not in resolved]
                _atomic_write_json(self._unreconciled_file, self._unreconciled)
        except Exception:
            self._mark_unreconciled("wallet_inventory_unavailable")

    def _resync_portfolio_trackers(self) -> None:
        """Rebuild in-memory exposure trackers from persisted open positions."""
        self.risk.reset_positions()
        self.kelly.reset_positions()
        restored = self.positions.open_positions
        if restored:
            logger.info(
                f"🔄 Syncing {len(restored)} persisted positions → RiskManager & KellySizer"
            )
        for pos in restored:
            self.risk.record_position(pos.market_id, pos.size_usdc)
            self.kelly.record_position(pos.market_id, pos.size_usdc)
        for po in self._pending_orders:
            if po.get("order_side", "BUY") == "BUY":
                reserved = max(0, po["size"] - po.get("recorded_filled_size", 0)) * (po["entry_price"] + po.get("fee_per_share", 0))
                self.risk.record_position(po["market_id"], reserved)
                self.kelly.record_position(po["market_id"], reserved)

    def _set_portfolio_exposure(self, market_id: str, size_usdc: float) -> None:
        """Keep RiskManager and KellySizer aligned with the current position size."""
        self.risk.set_position(market_id, size_usdc)
        self.kelly.set_position(market_id, size_usdc)

    def _reconcile_startup_state(self) -> None:
        self._check_pending_orders()
        # Never delete positions just because their date passed or balance vanished.
        if not self.dry_run:
            known = {po.get("order_id") for po in self._pending_orders}
            try:
                for remote in self.executor.get_live_orders():
                    oid = remote.get("id") or remote.get("orderID") or remote.get("order_id")
                    if oid not in known:
                        self._mark_unreconciled("untracked_remote_order", order_id=oid)
            except Exception:
                self._mark_unreconciled("remote_order_inventory_unavailable")
            for pos in self.positions.open_positions:
                balance = self.executor._onchain_token_balance(pos.token_id)
                if balance is None or not math.isfinite(balance) or abs(balance - pos.size) > 0.01:
                    self._mark_unreconciled("startup_balance_mismatch", market_id=pos.market_id)
        self._resync_portfolio_trackers()

    def _fresh_prediction(self, market):
        analysis = getattr(self.news_feed, "_llm_cache", {}).get(market.id)
        if analysis is None:
            return None
        try:
            ttl = min(float(getattr(self.news_feed, "_cache_ttl", 1800)),
                      float(self.config.get("bayesian", {}).get("max_prediction_age_s", 1800)))
            age = time.time() - float(analysis.timestamp)
            p = float(analysis.estimated_probability)
            confidence = float(analysis.confidence)
            if not (0 <= age <= ttl and 0 < p < 1 and self._min_llm_confidence <= confidence <= 1):
                return None
            if getattr(analysis, "valid", True) is False:
                return None
            if hasattr(analysis, "is_fresh") and not analysis.is_fresh(self._min_llm_confidence):
                return None
            if getattr(analysis, "market_id", market.id) != market.id:
                return None
            weight = float(self.config.get("bayesian", {}).get("prior_weight", 0.95))
            if not 0 <= weight <= 1:
                return None
            # Replacement mixture with CURRENT market prior. No repeated
            # likelihood accumulation from the same cached LLM probability.
            return weight * market.yes_price + (1 - weight) * p, confidence
        except (ValueError, TypeError, AttributeError):
            return None

    async def _refresh_predictions(self, markets):
        semaphore = asyncio.Semaphore(4)
        async def fetch(market):
            async with semaphore:
                try:
                    analysis = await asyncio.wait_for(self.news_feed.get_prediction(market), timeout=20)
                    if analysis is None:
                        self.news_feed._llm_cache.pop(market.id, None)
                except (Exception, asyncio.CancelledError):
                    self.news_feed._llm_cache.pop(market.id, None)
                    logger.warning("Prediction unavailable for %s", market.id)
        await asyncio.gather(*(fetch(m) for m in markets))

    async def _available_balance(self) -> float:
        if self.dry_run:
            return max(0, float(self.config.get("trading", {}).get("dry_run_bankroll", 1000))
                       - self.positions.total_exposure_usdc)
        try:
            value = await asyncio.to_thread(self.executor._onchain_usdc_balance, fail_closed=True)
            if value is None or not math.isfinite(value) or value < 0:
                return 0.0
            return value
        except Exception:
            return 0.0

    def _reload_net_accounting(self):
        self.perf._load()
        self.risk._load_state()
        self._unreconciled = json.loads(self._unreconciled_file.read_text())

    def _poll_net_reconciliation(self):
        """Network worker only produces evidence; all writes at cycle boundary.

        At most one read-only worker and one attempt per five minutes. A hung
        worker is never replaced with another thread. Dry-run creates none.
        """
        if getattr(self, 'dry_run', True):
            return
        from src.execution.net_reconciliation import collect, commit, read_state, recover, JOURNAL
        if (self._state_dir / JOURNAL).exists():
            recover(self._state_dir)
            self._reload_net_accounting()
        task = getattr(self, '_net_task', None)
        if task is not None:
            if not task.done():
                return
            self._net_task = None
            try:
                result = task.result()
            except Exception:
                logger.warning('Net reconciliation deferred: incomplete/ambiguous evidence or read failure')
                result = None
            if result:
                self._net_last_order_id = result['order_id']
                # Persist rotation and safe reason even when accounting stays quarantined.
                _atomic_write_json(self._state_dir / 'net_reconciliation_cursor.json',
                                   {k: result[k] for k in ('order_id', 'reason')})
                logger.info('Net reconciliation result: %s', result['reason'])
            if result and result['proposal']:
                before, after, evidence = result['proposal']
                # Never clear a pre-existing risk halt. Enforce loss threshold in
                # the SAME durable journal as the PnL update and quarantine.
                risk = after['risk_state.json']
                if risk.get('daily_pnl', 0) <= -self.risk.max_daily_loss_usdc:
                    risk['halted'] = True
                if commit(self._state_dir, before, after, evidence):
                    self._reload_net_accounting()
                    logger.info('Single-lot collateral net reconciliation committed')
        if time.monotonic() < getattr(self, '_net_next_attempt', 0):
            return
        if not any(e.get('kind') == 'net_pnl_unverified' for e in self._unreconciled):
            return
        self._net_next_attempt = time.monotonic() + 300
        credentials = {key: getattr(self.executor, key, '') for key in
                       ('private_key', 'api_key', 'api_secret', 'api_passphrase')}
        if not all(credentials.values()) or not self._wallet_address:
            return
        snapshot = read_state(self._state_dir)
        self._net_task = asyncio.create_task(asyncio.to_thread(
            collect, snapshot, self._wallet_address, credentials,
            getattr(self, '_net_last_order_id', '')))

    async def run_cycle(self) -> None:
        self._poll_net_reconciliation()
        # Calendar rollover must run even when no signal reaches validate_trade.
        self.risk._check_daily_reset()
        self._cycle_count += 1
        await asyncio.to_thread(self._check_pending_orders)
        # Discovery is bounded; failures still permit per-position fast-path pricing.
        try:
            markets = await asyncio.wait_for(self.client.get_markets(limit=100, min_volume=1000), timeout=10)
        except Exception:
            markets = []
        market_map = {m.id: m for m in markets}
        prices = {m.id: m.yes_price for m in markets}
        try:
            await asyncio.wait_for(self._ensure_position_prices(prices, market_map), timeout=10)
        except asyncio.TimeoutError:
            logger.warning("Position price refresh timed out")
        for sig in self.positions.check_exits(prices, {}, skip_edge_reversal=True):
            await self._execute_exit(sig.position, sig.current_price, market_map, sig.reason.value)

        tradeable = [m for m in markets if 0.10 <= m.yes_price <= 0.90]
        # At most ONE background prediction batch; it cannot hold up fast exits.
        # No awaiting the LLM batch here and no unbounded queue across cycles.
        if self._llm_task is None or self._llm_task.done():
            if self._llm_task is not None and not self._llm_task.cancelled():
                self._llm_task.exception()
            self._llm_task = asyncio.create_task(self._refresh_predictions(tradeable))
        self._valid_predictions = {}
        scan_data = []
        for market in tradeable:
            prediction = self._fresh_prediction(market)
            if prediction is None:
                continue
            self._valid_predictions[market.id] = prediction
            p_hat, confidence = prediction
            try:
                end = datetime.fromisoformat(market.end_date.replace("Z", "+00:00"))
                hours = (end - datetime.now(timezone.utc)).total_seconds() / 3600
            except (ValueError, TypeError, AttributeError):
                continue
            scan_data.append(dict(market_id=market.id, question=market.question,
                                  p_hat=p_hat, market_price_yes=market.yes_price,
                                  volume_24h=market.volume_24h, confidence=confidence,
                                  time_to_resolution_hours=hours))
        predictions = {mid: pred[0] for mid, pred in self._valid_predictions.items()}
        for sig in self.positions.check_exits(prices, predictions):
            await self._execute_exit(sig.position, sig.current_price, market_map, sig.reason.value)

        self._cycle_balance = await self._available_balance()  # one RPC per cycle
        if not self._entries_blocked():
            for opp in self.edge_detector.scan_markets(scan_data):
                if self._entries_blocked():
                    break
                if (self.positions.get_position(opp.market_id)
                        or any(po["market_id"] == opp.market_id for po in self._pending_orders)
                        or self._in_cooldown(opp.market_id) or self._in_exit_cooldown(opp.market_id)):
                    continue
                bankroll = min(self.kelly.remaining_capacity,
                               max(0, self._cycle_balance - self._pending_reserve()))
                size = self.kelly.calculate(
                    market_id=opp.market_id, side=opp.side, p_hat=opp.p_hat,
                    market_price=market_map[opp.market_id].yes_price, bankroll=bankroll)
                if size.position_usdc > 0:
                    await self._execute_entry(opp, size.position_usdc, market_map)
        if not self.dry_run and self._cycle_count % self._redeem_interval_cycles == 0:
            await self._check_redemptions()
        if not self.dry_run and self._cycle_count % self._reconcile_interval_cycles == 0:
            await self._periodic_onchain_reconcile()

    def _entries_blocked(self) -> bool:
        return (not self._running or bool(self._unreconciled)
                or not self.config.get("trading", {}).get("allow_new_entries", True)
                or (self._state_dir / "STOP").exists()
                or (Path(__file__).parent.parent / "STOP").exists())

    @staticmethod
    def _event_key(market) -> str:
        # Until discovery carries event metadata, unknown events share one cap.
        return str(getattr(market, "event_id", "") or "unknown-event")

    def _event_exposure(self, key: str) -> float:
        total = sum(p.size_usdc for p in self.positions.open_positions
                    if (p.event_id or "unknown-event") == key)
        return total + sum(max(0, p["size"] - p.get("recorded_filled_size", 0)) * (p["entry_price"] + p.get("fee_per_share", 0))
                           for p in self._pending_orders
                           if p.get("order_side", "BUY") == "BUY"
                           and (p.get("event_id") or "unknown-event") == key)

    async def _submit_tracked_order(self, po: dict) -> None:
        if not self._running:
            return
        # Reject invalid/minimum-size orders BEFORE persisting a submission intent.
        # A purely local rejection must not become an orphan pending order.
        try:
            spec = await asyncio.to_thread(self.executor.prepare_order,
                po["token_id"], OrderSide(po["order_side"]), po["entry_price"],
                po["size"], po["condition_id"])
            if isinstance(spec, dict):
                if spec["size"] > po["size"] + 1e-9:
                    raise ValueError("Preflight enlarged order")
                po.update(entry_price=spec["price"], size=spec["size"])
        except ValueError as exc:
            logger.warning("Order preflight rejected before submission: %s", exc)
            return
        if not self._running:
            return
        # Persist intent before any submission. An ambiguous failure is retained
        # and blocks re-entry; never silently retry a potentially accepted order.
        po.update(order_id="", created_at=time.time(), recorded_filled_size=0.0,
                  recorded_filled_notional=0.0)
        self._pending_orders.append(po)
        self._save_pending_orders()
        self._resync_portfolio_trackers()
        try:
            order = await asyncio.to_thread(
                self.executor.place_order, token_id=po["token_id"],
                side=OrderSide(po["order_side"]), price=po["entry_price"],
                size=po["size"], condition_id=po["condition_id"])
            if (order.status == OrderStatus.FAILED
                    and getattr(order, "submission_state", "unknown") in {"not_submitted", "rejected"}
                    and not order.order_id):
                # The executor proves no remote order exists; retry is safe next cycle.
                self._pending_orders.remove(po)
                return
            po["order_id"] = order.order_id
            self._save_pending_orders()
            self._recently_confirmed_tokens = set()
            if self._apply_order_snapshot(po, order):
                self._archive_order(po, order)
                self._pending_orders.remove(po)
            if not order.order_id or order.status == OrderStatus.FAILED:
                self._mark_unreconciled("submission_failed_or_unknown", market_id=po["market_id"],
                                        order_id=order.order_id)
        except Exception:
            self._mark_unreconciled("submission_unknown", market_id=po["market_id"])
            logger.exception("Order submission retained for reconciliation")
        finally:
            self._save_pending_orders()
            self._resync_portfolio_trackers()

    async def _fee_rate_bps(self, token_id):
        fee_fn = getattr(self.executor, "get_fee_rate_bps", None)
        if fee_fn is not None:
            return await asyncio.to_thread(fee_fn, token_id)
        # Public, read-only CLOB endpoint. Missing/malformed metadata is unknown,
        # never silently zero fees.
        import httpx
        async with httpx.AsyncClient(timeout=5) as client:
            response = await client.get("https://clob.polymarket.com/fee-rate",
                                        params={"token_id": token_id})
            response.raise_for_status()
            return response.json().get("base_fee")

    async def _execute_entry(self, opp, size_usdc: float, market_map: dict) -> None:
        if self._entries_blocked() or opp.market_id not in self._valid_predictions:
            return
        market = market_map.get(opp.market_id)
        if not market or not market.end_date:
            return
        try:
            end = datetime.fromisoformat(market.end_date.replace("Z", "+00:00"))
            hours = (end - datetime.now(timezone.utc)).total_seconds() / 3600
            buffer = max(self.positions.pre_resolution_hours + 2.0,
                         self.config.get("position", {}).get("min_entry_hours", 4.0))
            if hours <= buffer:
                return
        except (ValueError, TypeError):
            return
        token_id = market.yes_token_id if opp.side == "YES" else market.no_token_id
        try:
            book = await asyncio.wait_for(self.client.get_orderbook(token_id), timeout=5)
            if not book.asks or not 0 <= time.time() - book.timestamp <= 10:
                return
            levels = sorted(book.asks, key=lambda x: float(x.price))
            entry_price = float(levels[0].price)
            if not 0 < entry_price < self.positions.near_ceiling_price:
                return
            meta = await asyncio.to_thread(self.executor.fetch_market_meta, market.condition_id)
            tick = float(meta.get("tick_size", 0)) if meta else 0
            if not math.isfinite(tick) or not 0 < tick < 1:
                return
            entry_price = round(math.ceil((entry_price - 1e-12) / tick) * tick, 8)
            if not 0 < entry_price < self.positions.near_ceiling_price:
                return
            shares, cost = self._normalize_entry_order(size_usdc, entry_price, float(meta.get("min_order_size", 5)))
            if shares <= 0 or cost <= 0:
                return
            # Use only executable depth at the exact order limit; do not infer
            # liquidity from Gamma volume, mid-price, or the opposite token.
            depth = sum(float(x.size) for x in levels if float(x.price) <= entry_price)
            if not math.isfinite(depth) or depth < shares:
                return
            fee_bps = await self._fee_rate_bps(token_id)
            if fee_bps is None or not math.isfinite(float(fee_bps)) or float(fee_bps) < 0:
                return
            fee = float(fee_bps) / 10000  # conservative absolute per-share bound
            # Revalidate expiry after book/fee I/O, not just at cycle start.
            refreshed = self._fresh_prediction(market)
            if refreshed is None:
                return
            p_hat, confidence = refreshed
            probability = p_hat if opp.side == "YES" else 1 - p_hat
            if probability - entry_price - fee < self.edge_detector.min_edge:
                return
            budget = cost + shares * fee
            available = max(0, self._cycle_balance - self._pending_reserve())
            event_id = self._event_key(market)
            event_cap = self.config.get("risk", {}).get("max_event_exposure_usdc", self.kelly.max_position_usdc)
            if (budget > size_usdc + 1e-9
                    or budget > min(available, self.kelly.remaining_capacity)
                    or self._event_exposure(event_id) + budget > event_cap
                    or not self.risk.validate_trade(opp.market_id, budget).approved):
                return
            # Recheck stop immediately before the submission await (no LLM gap).
            if self._entries_blocked():
                return
            await self._submit_tracked_order(dict(
                market_id=opp.market_id, condition_id=market.condition_id,
                token_id=token_id, side=opp.side, order_side="BUY", event_id=event_id,
                entry_price=entry_price, size=shares, p_hat=p_hat, fee_per_share=fee,
                market_price=market.yes_price, end_date=market.end_date))
            # Cache is an upper bound; new commitments also consume this cycle's cash.
            self._cycle_balance = max(0, self._cycle_balance - budget)
        except Exception:
            logger.exception("Entry preflight failed closed for %s", opp.market_id)

    async def _execute_exit(self, pos: Position, current_price: float, market_map: dict, reason: str) -> None:
        if any(e.get("kind") in {"untracked_remote_order", "remote_order_inventory_unavailable"}
               for e in self._unreconciled):
            return  # Unknown remote BUY/SELL may still change this token's balance.
        if self.positions.get_position(pos.market_id) is None:
            return
        if any(p["token_id"] == pos.token_id for p in self._pending_orders):
            return  # one outstanding order per token; no overlapping SELLs
        if any(e.get("market_id") == pos.market_id for e in self._unreconciled):
            return
        if not self.dry_run:
            resolution = await asyncio.to_thread(self.redeemer.is_resolved, pos.condition_id)
            if resolution is not None:
                return
            balance = await asyncio.to_thread(self.executor._onchain_token_balance, pos.token_id)
            if balance is None or not math.isfinite(balance) or abs(balance - pos.size) > 0.01:
                self._mark_unreconciled("exit_balance_mismatch", market_id=pos.market_id)
                return
        try:
            book = await asyncio.wait_for(self.client.get_orderbook(pos.token_id), timeout=5)
            if not book.bids or not 0 <= time.time() - book.timestamp <= 10:
                return
            bids = sorted(book.bids, key=lambda x: float(x.price), reverse=True)
            price = float(bids[0].price)
            depth = sum(float(x.size) for x in bids if float(x.price) >= price)
            if not 0 < price < 1 or not math.isfinite(depth) or depth <= 0:
                return
            size = min(pos.size, depth)
            await self._submit_tracked_order(dict(
                market_id=pos.market_id, condition_id=pos.condition_id,
                token_id=pos.token_id, side=pos.side, order_side="SELL",
                entry_price=price, size=size, reason=reason, event_id=pos.event_id))
        except Exception:
            logger.exception("Exit book unavailable; position retained")

    def _record_close(self, trade: ClosedTrade) -> None:
        """Record a closed trade and run adaptive parameter tuning when due.

        Used by every close path — CLOB exit, partial exit, out-of-band
        reconcile and on-chain resolution — so tuning fires consistently on
        the EVAL_EVERY cadence regardless of how a trade closed.
        """
        self.perf.record_close(trade)

        # Adaptive strategy adjustment (every EVAL_EVERY trades)
        if (self.config.get("strategy", {}).get("auto_tune", False)
                and not self._unreconciled and self.perf.should_evaluate()):
            current_params = {
                "kelly_fraction":    self._strat_cfg.get("kelly_fraction", 0.25),
                "min_edge":          self._strat_cfg.get("min_edge", 0.05),
                "max_position_usdc": self._strat_cfg.get("max_position_usdc", 5.0),
            }
            new_params = self.perf.suggest_adjustments(current_params)
            if new_params:
                self._strat_cfg.update(new_params)
                self.kelly.kelly_fraction  = new_params["kelly_fraction"]
                self.kelly.max_position_usdc = new_params["max_position_usdc"]
                self.edge_detector.min_edge = new_params["min_edge"]
                logger.info("✅ Strategy parameters updated in-memory")

    async def _check_redemptions(self) -> None:
        if not self.dry_run and not self.config.get("trading", {}).get("auto_redeem", False):
            return  # Receipt-attributed net accounting required before automatic redemption.
        if self.dry_run:
            return
        for pos in list(self.positions.open_positions):
            if any(e.get("market_id") == pos.market_id for e in self._unreconciled):
                continue
            if not pos.condition_id or any(p["token_id"] == pos.token_id for p in self._pending_orders):
                continue
            resolution = await asyncio.to_thread(self.redeemer.is_resolved, pos.condition_id)
            if resolution is None:
                continue
            # Resolution plus zero balance does not prove who sold/redeemed at
            # what price. Require measured redemption proceeds; no face-value guess.
            balance = await asyncio.to_thread(self.executor._onchain_token_balance, pos.token_id)
            if balance is None or not math.isfinite(balance) or abs(balance - pos.size) > 0.01:
                self._mark_unreconciled("redemption_balance_mismatch", market_id=pos.market_id)
                continue
            payout = resolution["payout_yes"] if pos.side == "YES" else resolution["payout_no"]
            evidence = {}
            if payout == 0:
                proceeds = 0.0  # verified worthless outcome, not an inferred sale
            else:
                info = await asyncio.to_thread(self.redeemer._lookup_neg_risk_info, pos.condition_id, pos.token_id)
                self._mark_unreconciled("redemption_intent", market_id=pos.market_id, condition_id=pos.condition_id)
                proceeds = await asyncio.to_thread(self.redeemer.redeem, pos.condition_id,
                                                   bool(info and info.get("neg_risk")), pos.token_id, pos.side)
                evidence = getattr(self.redeemer, "last_redemption_evidence", None)
                if isinstance(evidence, dict):
                    _atomic_write_json(self._state_dir / ("redemption-" + pos.condition_id + ".json"), evidence)
                if (not isinstance(evidence, dict) or evidence.get("status") != "confirmed"
                        or evidence.get("condition_id", "").lower() != pos.condition_id.lower()):
                    self._mark_unreconciled("redemption_proceeds_unverified", market_id=pos.market_id)
                    continue
                if proceeds is None or not math.isfinite(proceeds) or proceeds <= 0:
                    self._mark_unreconciled("redemption_proceeds_unverified", market_id=pos.market_id)
                    continue
            pnl = proceeds - pos.size_usdc
            self._record_close(ClosedTrade(
                market_id=pos.market_id, side=pos.side, entry_price=pos.entry_price,
                exit_price=proceeds / pos.size, size_usdc=pos.size_usdc,
                realized_pnl=pnl, realized_pnl_pct=pnl / pos.size_usdc if pos.size_usdc else 0,
                exit_reason="resolution",
                verification="receipt_gross_only" if payout else "resolved_zero",
                transaction_hash=evidence.get("tx_hash", "") if payout else ""))
            self._mark_unreconciled("net_redemption_pnl_unverified", condition_id=pos.condition_id)
            self.positions.close_position(pos.market_id)
            self._unreconciled = [e for e in self._unreconciled if not (
                e.get("kind") == "redemption_intent" and e.get("market_id") == pos.market_id)]
            _atomic_write_json(self._unreconciled_file, self._unreconciled)
            self._add_exit_cooldown(pos.market_id)
            self._resync_portfolio_trackers()

    def _print_entry(self, opp, entry_price, shares, size_usdc, order) -> None:
        table = Table(title="📈 Entry", show_header=False, box=None)
        table.add_row("Market", opp.market_question[:55])
        table.add_row("Side", f"BUY {opp.side}")
        table.add_row("Edge", f"{opp.edge:+.4f} ({opp.edge_pct})")
        table.add_row("p̂ / market", f"{opp.p_hat:.4f} / {opp.market_price:.4f}")
        table.add_row("Entry price", f"${entry_price:.3f}")
        table.add_row("Shares", f"{shares:.2f}")
        table.add_row("Size", f"${size_usdc:.2f} USDC")
        table.add_row("Mode", "🔵 DRY RUN" if self.dry_run else "🟢 LIVE")
        console.print(table)

    async def run(self) -> None:
        try:
            await self._run_locked()
        finally:
            # Cancellation of to_thread does not stop its worker. Drain writers
            # before unlocking, including startup/order work still in flight.
            await asyncio.get_running_loop().shutdown_default_executor()
            self.close_state_lock()

    async def _run_locked(self) -> None:
        self._running = True
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, self._shutdown)

        try:
            await asyncio.to_thread(self._reconcile_startup_state)

            console.print("\n[bold green]🚀 Polymarket Trader[/bold green]")
            console.print(f"  Mode:      {'🔵 MOCK' if self.client.mock else '🟢 LIVE DATA'}")
            console.print(f"  Dry run:   {self.dry_run} {'(no real orders)' if self.dry_run else '⚡ REAL ORDERS'}")
            console.print(f"  Kelly:     {self.kelly.kelly_fraction}x")
            console.print(f"  Min edge:  {self.edge_detector.min_edge}")
            console.print(f"  Interval:  {self.loop_interval}s")
            console.print(f"  Exit:      profit +{self.positions.profit_target_pct:.0%} / "
                          f"stop -{self.positions.stop_loss_pct:.0%} / "
                          f"{self.positions.pre_resolution_hours:.0f}h before resolution\n")

            while self._running:
                try:
                    await self.run_cycle()
                except Exception as e:
                    logger.error(f"Cycle error: {e}", exc_info=True)
                if self._running:
                    await asyncio.sleep(self.loop_interval)
        finally:
            self._running = False
            if self._llm_task:
                self._llm_task.cancel()
            # Persisted orders remain tracked through cancellation and restart.
            for po in self._pending_orders:
                if po.get("order_id"):
                    await asyncio.to_thread(self.executor.cancel_order, po["order_id"])
            await asyncio.to_thread(self._check_pending_orders)
            await self.client.close()
            console.print("[bold red]🛑 Stopped[/bold red]")

    def _shutdown(self):
        logger.info("Shutdown signal received")
        self._running = False


def main():
    load_dotenv(Path(__file__).parent.parent / ".env")
    config = load_config()
    setup_logging(config)
    trader = Trader(config)
    asyncio.run(trader.run())


if __name__ == "__main__":
    main()
