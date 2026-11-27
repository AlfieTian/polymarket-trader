"""Pending-order regression tests against the fail-closed trading contract.

Use real, restartable position/journal files; only external services and exposure
trackers are faked. Each former reconciliation/exit/cycle scenario remains covered.
"""

import asyncio
import json
import time
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import pytest

from scripts.run_trader import Trader
from src.execution.clob_executor import Order, OrderSide, OrderStatus
from src.execution.position_manager import Position, PositionManager


class _Exposure:
    def _check_daily_reset(self):
        pass  # Calendar behavior is covered with real RiskManager in test_cycle_rollover.
    """Stateful exposure double: resync must preserve actual cost and reserves."""

    def __init__(self):
        self.positions = {}
        self.record_pnl = Mock()
        self.validate_trade = Mock(return_value=NS(approved=True, reason=""))
        self.kelly_fraction = 0.25
        self.max_position_usdc = 10.0
        self.remaining_capacity = 10.0
        self.calculate = Mock(return_value=NS(position_usdc=2.0))

    def reset_positions(self):
        self.positions.clear()

    def record_position(self, market_id, size_usdc):
        self.positions[market_id] = self.positions.get(market_id, 0.0) + size_usdc

    def set_position(self, market_id, size_usdc):
        self.positions[market_id] = size_usdc

    def close_position(self, market_id):
        self.positions.pop(market_id, None)


@pytest.fixture
def trader(tmp_path):
    t = Trader.__new__(Trader)
    t.config = {"strategy": {}, "bayesian": {"prior_weight": 0.0},
                "trading": {"dry_run_bankroll": 10.0}}
    t._strat_cfg = t.config["strategy"]
    t.dry_run = False
    t._state_dir = tmp_path
    t._unreconciled_file = tmp_path / "unreconciled.json"
    t._unreconciled = []
    t._pending_orders_file = tmp_path / "pending.json"
    t._pending_orders = []
    t._pending_order_max_age_s = 10_000
    t._recently_confirmed_tokens = set()
    t.positions = PositionManager(state_file=tmp_path / "positions.json")
    t.risk = _Exposure()
    t.kelly = _Exposure()
    t.perf = Mock(spec=["record_close", "should_evaluate", "suggest_adjustments"])
    t.perf.should_evaluate.return_value = False
    t.executor = Mock(spec=["place_order", "refresh_order_status", "cancel_order",
                            "_onchain_token_balance", "_onchain_usdc_balance",
                            "fetch_market_meta", "sell_approval_missing",
                            "get_fee_rate_bps", "prepare_order"])
    t.executor.prepare_order.side_effect = lambda token, side, price, size, condition: {'price':price,'size':size}
    t.executor._onchain_token_balance.return_value = 10.0
    t.executor.fetch_market_meta.return_value = {"tick_size": "0.01", "neg_risk": False}
    t.executor.sell_approval_missing.return_value = False
    t.executor.get_fee_rate_bps.return_value = 0
    t.client = NS(get_wallet_positions=AsyncMock(return_value=[]),
                  get_orderbook=AsyncMock(side_effect=lambda _: NS(
                      bids=[NS(price=0.70, size=100)],
                      asks=[NS(price=0.90, size=100)], timestamp=time.time())))
    t.redeemer = Mock(spec=["is_resolved", "get_token_balance", "redeem",
                           "_lookup_neg_risk_info"])
    t.redeemer.is_resolved.return_value = None
    t.redeemer._lookup_neg_risk_info.return_value = None
    t._wallet_address = "0xabc"
    t._running = True
    t._valid_predictions = {}
    t._min_llm_confidence = 0.5
    t._llm_task = None
    t._cycle_count = 0
    t._cycle_balance = 10.0
    t._redeem_interval_cycles = 99
    t._reconcile_interval_cycles = 99
    t._add_cooldown = Mock()
    t._add_exit_cooldown = Mock()
    t._in_cooldown = Mock(return_value=False)
    t._in_exit_cooldown = Mock(return_value=False)
    t.edge_detector = NS(min_edge=0.05)
    t.news_feed = NS(_llm_cache={}, _cache_ttl=1800,
                     get_prediction=AsyncMock(return_value=None))
    return t


def _position(trader, condition_id="c1", side="YES"):
    pos = Position("m1", condition_id, "t1", side, 0.5, 10.0, 5.0, 0.55, 0.5)
    trader.positions.add_position(pos)
    trader._resync_portfolio_trackers()
    return pos


def _fill(status, size, price, side=OrderSide.SELL):
    return Order("o1", "t1", side, 0.70, 10.0, status, size, price)


def _restored(trader):
    return PositionManager(state_file=trader.positions.state_file).get_position("m1")


def _assert_retained_without_pnl(trader, kind):
    assert trader.positions.get_position("m1").size == 10.0
    assert _restored(trader).size_usdc == 5.0
    assert trader.risk.positions == {"m1": 5.0}
    assert trader.kelly.positions == {"m1": 5.0}
    trader.risk.record_pnl.assert_not_called()
    trader.perf.record_close.assert_not_called()
    trader._add_exit_cooldown.assert_not_called()
    assert trader._entries_blocked()
    events = json.loads(trader._unreconciled_file.read_text())
    expected = ['redemption_intent', kind] if kind == 'redemption_proceeds_unverified' else [kind]
    assert [event["kind"] for event in events] == expected


def test_check_pending_orders_only_records_incremental_partial_fills(trader):
    trader._pending_orders = [dict(
        order_id="o1", market_id="m1", condition_id="c1", token_id="t1",
        side="YES", order_side="BUY", entry_price=0.6, size=10.0,
        p_hat=0.62, market_price=0.6, end_date="", created_at=time.time(),
        recorded_filled_size=0.0, recorded_filled_notional=0.0)]
    trader.executor.refresh_order_status.side_effect = [
        _fill(OrderStatus.PARTIALLY_FILLED, size, 0.6, OrderSide.BUY)
        for size in (4.0, 4.0, 7.0)]

    for expected_size in (4.0, 4.0, 7.0):
        trader._check_pending_orders()
        assert _restored(trader).size == expected_size
        assert trader.positions.get_position("m1").size == expected_size

    pending = json.loads(trader._pending_orders_file.read_text())[0]
    assert pending["size"] == 10.0  # Original submitted quantity is immutable.
    assert pending["recorded_filled_size"] == 7.0
    assert pending["recorded_filled_notional"] == pytest.approx(4.2)
    assert "applying" not in pending
    assert trader._pending_reserve() == pytest.approx(1.8)
    assert trader.risk.positions["m1"] == pytest.approx(6.0)
    assert trader.kelly.positions["m1"] == pytest.approx(6.0)
    trader.risk.record_pnl.assert_not_called()
    assert trader._unreconciled == []


def test_execute_exit_partial_fill_updates_remaining_exposure(trader):
    pos = _position(trader)
    trader.executor.place_order.return_value = _fill(OrderStatus.PARTIALLY_FILLED, 4.0, 0.72)
    asyncio.run(trader._execute_exit(pos, 0.80, {}, "profit_target"))

    assert pos.size == 6.0
    assert _restored(trader).size_usdc == 3.0
    assert trader.risk.positions == {"m1": 3.0}
    assert trader.kelly.positions == {"m1": 3.0}
    trader.risk.record_pnl.assert_not_called()  # Gross proceeds are not net PnL
    trade = trader.perf.record_close.call_args.args[0]
    assert trade.exit_reason == "profit_target"
    assert trade.realized_pnl == pytest.approx(0.88)
    assert trade.size_usdc == pytest.approx(2.0)
    pending = json.loads(trader._pending_orders_file.read_text())[0]
    assert pending["size"] == 10.0
    assert pending["order_side"] == "SELL"
    assert pending["recorded_filled_size"] == 4.0
    assert trader._pending_reserve() == 0.0
    # Repeated snapshots and exit checks cannot sell twice or book PnL twice.
    trader.executor.refresh_order_status.return_value = _fill(OrderStatus.PARTIALLY_FILLED, 4.0, 0.72)
    trader._check_pending_orders()
    asyncio.run(trader._execute_exit(pos, 0.80, {}, "profit_target"))
    trader.executor.place_order.assert_called_once()
    trader.perf.record_close.assert_called_once()
    trader.risk.record_pnl.assert_not_called()


def test_execute_exit_partial_fill_does_not_auto_tune_by_default(trader):
    """Evaluation eligibility alone must never alter configured trading limits."""
    pos = _position(trader)
    trader.perf.should_evaluate.return_value = True
    trader.perf.suggest_adjustments.return_value = {
        "kelly_fraction": 0.30, "min_edge": 0.04, "max_position_usdc": 7.0}
    trader.executor.place_order.return_value = _fill(OrderStatus.PARTIALLY_FILLED, 4.0, 0.72)
    asyncio.run(trader._execute_exit(pos, 0.80, {}, "profit_target"))

    trader.perf.record_close.assert_called_once()
    trader.perf.suggest_adjustments.assert_not_called()
    assert trader.kelly.kelly_fraction == 0.25
    assert trader.kelly.max_position_usdc == 10.0
    assert trader.edge_detector.min_edge == 0.05
    assert trader._strat_cfg == {}
    assert _restored(trader).size == 6.0


def test_execute_exit_records_actual_fill_price_in_trade_history(trader):
    pos = _position(trader)
    trader.executor.place_order.return_value = _fill(OrderStatus.FILLED, 10.0, 0.72)
    asyncio.run(trader._execute_exit(pos, 0.80, {}, "profit_target"))

    assert _restored(trader) is None
    assert trader.positions.get_position("m1") is None
    assert trader.risk.positions == trader.kelly.positions == {}
    trader.perf.record_close.assert_called_once()
    trade = trader.perf.record_close.call_args.args[0]
    assert trade.exit_price == 0.72  # Neither the quote (0.70) nor mark (0.80).
    assert trade.size_usdc == 5.0
    trader.risk.record_pnl.assert_not_called()  # Gross proceeds are not net PnL
    assert json.loads(trader._pending_orders_file.read_text()) == []
    trader._add_exit_cooldown.assert_called_once_with("m1")


def test_execute_exit_parks_position_when_ctf_approval_missing(trader):
    """Approval failures must retain inventory and prevent repeated submissions."""
    pos = _position(trader, side="NO")
    trader.executor.sell_approval_missing.return_value = True
    trader.executor.place_order.side_effect = RuntimeError("ERC1155 approval missing")
    asyncio.run(trader._execute_exit(pos, 0.80, {}, "profit_target"))
    asyncio.run(trader._execute_exit(pos, 0.80, {}, "profit_target"))

    # Executor-side rejection is conservatively an uncertain submission. The
    # durable intent must prevent retry loops, not silently discard inventory.
    trader.executor.place_order.assert_called_once()
    assert _restored(trader).size == 10.0
    assert trader.risk.positions == trader.kelly.positions == {"m1": 5.0}
    trader.risk.record_pnl.assert_not_called()
    trader.perf.record_close.assert_not_called()
    trader._add_exit_cooldown.assert_not_called()
    assert trader._entries_blocked()
    pending = json.loads(trader._pending_orders_file.read_text())
    assert len(pending) == 1
    assert pending[0]["order_side"] == "SELL"
    assert pending[0]["recorded_filled_size"] == 0.0
    assert json.loads(trader._unreconciled_file.read_text())[0]["kind"] == "submission_unknown"


def test_periodic_reconcile_sweep_does_not_record_synthetic_realized_pnl(trader):
    pos = _position(trader, condition_id="")
    pos.update_price(0.80)
    trader.executor._onchain_token_balance.return_value = 0.0
    asyncio.run(trader._periodic_onchain_reconcile())
    asyncio.run(trader._periodic_onchain_reconcile())

    _assert_retained_without_pnl(trader, "balance_mismatch")
    trader.client.get_wallet_positions.assert_awaited_with("0xabc")
    trader.executor.place_order.assert_not_called()


@pytest.mark.parametrize("balance", [None, float("nan")])
def test_periodic_reconcile_keeps_resolved_winner_when_balance_probe_fails(trader, balance):
    _position(trader)
    trader.executor._onchain_token_balance.return_value = balance
    trader.redeemer.is_resolved.return_value = {"payout_yes": 1, "payout_no": 0}
    asyncio.run(trader._periodic_onchain_reconcile())

    _assert_retained_without_pnl(trader, "balance_unavailable")
    trader.redeemer.redeem.assert_not_called()


def test_periodic_reconcile_zero_balance_cannot_infer_partial_payout(trader):
    _position(trader)
    trader.executor._onchain_token_balance.return_value = 0.0
    trader.redeemer.is_resolved.return_value = {"denominator": 2, "payout_yes": 1, "payout_no": 1}
    trader.redeemer.get_token_balance.return_value = 0
    asyncio.run(trader._periodic_onchain_reconcile())

    _assert_retained_without_pnl(trader, "balance_mismatch")
    trader.redeemer.redeem.assert_not_called()


@pytest.mark.parametrize("balance, proceeds, error", [
    (0.0, 0.0, "redemption_balance_mismatch"),
    (10.0, 0.0, "redemption_proceeds_unverified"),
    (10.0, 4.8, None),
])
def test_check_redemptions_requires_measured_proceeds_not_partial_payout_ratio(
        trader, balance, proceeds, error):
    trader.config.setdefault('trading', {})['auto_redeem'] = True
    _position(trader)
    trader.executor._onchain_token_balance.return_value = balance
    trader.redeemer.is_resolved.return_value = {"denominator": 2, "payout_yes": 1, "payout_no": 1}
    trader.redeemer.get_token_balance.return_value = 0
    trader.redeemer.redeem.return_value = proceeds
    trader.redeemer.last_redemption_evidence = {'status':'confirmed','condition_id':'c1','tx_hash':'offline-fixture','amount':proceeds}
    asyncio.run(trader._check_redemptions())

    if error:
        _assert_retained_without_pnl(trader, error)
        if balance == 0:
            trader.redeemer.redeem.assert_not_called()
        else:
            trader.redeemer.redeem.assert_called_once()
    else:
        assert _restored(trader) is None
        assert trader.risk.positions == trader.kelly.positions == {}
        trader.redeemer.redeem.assert_called_once_with("c1", False, "t1", "YES")
        trader.risk.record_pnl.assert_not_called()  # Gross proceeds are not net PnL
        trade = trader.perf.record_close.call_args.args[0]
        assert trade.exit_price == pytest.approx(0.48)  # Not the nominal 0.50.
        assert trade.realized_pnl == pytest.approx(-0.2)
        trader._add_exit_cooldown.assert_called_once_with("m1")


def test_uncertain_redemption_not_repeated(trader):
    trader.config['trading']['auto_redeem'] = True
    _position(trader)
    trader.redeemer.is_resolved.return_value={'denominator':1,'payout_yes':1,'payout_no':0}
    trader.redeemer.last_redemption_evidence={'status':'unknown','condition_id':'c1','tx_hash':'fixture'}
    trader.redeemer.redeem.return_value=0
    asyncio.run(trader._check_redemptions())
    asyncio.run(trader._check_redemptions())
    trader.redeemer.redeem.assert_called_once()
    assert trader.positions.get_position('m1') is not None
    trader.perf.record_close.assert_not_called()


@pytest.mark.parametrize("kelly_budget, expected_orders", [(2.0, 0), (4.5, 1)])
def test_run_cycle_respects_kelly_budget_and_skips_balance_probe_in_dry_run(
        trader, kelly_budget, expected_orders):
    """Exercise real entry preflight, not an entry stub hiding minimum-size inflation."""
    trader.dry_run = True
    market = NS(id="m1", question="Example?", yes_price=0.90, volume_24h=10000,
                end_date="2099-01-01T00:00:00+00:00", condition_id="c1",
                yes_token_id="t1", no_token_id="no-1")
    opp = NS(market_id="m1", side="YES", market_price=0.90, p_hat=0.98, edge=0.08)
    analysis = NS(timestamp=time.time(), estimated_probability=0.98, confidence=1.0)
    trader.news_feed._llm_cache["m1"] = analysis
    trader.news_feed.get_prediction.return_value = analysis
    trader.client.get_markets = AsyncMock(return_value=[market])
    trader.edge_detector.scan_markets = Mock(return_value=[opp])
    trader.kelly.calculate.return_value = NS(position_usdc=kelly_budget)
    trader.executor.place_order.return_value = Order(
        "entry-1", "t1", OrderSide.BUY, 0.90, 5.0, OrderStatus.OPEN)

    async def cycle():
        await trader.run_cycle()
        if trader._llm_task is not None:
            await trader._llm_task

    asyncio.run(cycle())

    trader.executor._onchain_usdc_balance.assert_not_called()
    trader.kelly.calculate.assert_called_once()
    assert trader.kelly.calculate.call_args.kwargs["bankroll"] == 10.0
    assert trader.executor.place_order.call_count == expected_orders
    assert trader.positions.open_positions == []
    assert trader._unreconciled == []
    if expected_orders:
        trader.risk.validate_trade.assert_called_once_with("m1", pytest.approx(4.5))
        assert trader.executor.place_order.call_args.kwargs["size"] == 5.0
        assert trader._pending_reserve() == pytest.approx(4.5)
        assert trader.risk.positions == trader.kelly.positions == {"m1": 4.5}
    else:
        assert trader._pending_orders == []
        assert trader.risk.positions == trader.kelly.positions == {}
