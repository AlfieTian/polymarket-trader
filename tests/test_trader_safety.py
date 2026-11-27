"""Offline regression tests: no credentials, network or project state."""
import asyncio
import json
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock, AsyncMock

import pytest
from scripts.run_trader import Trader
from src.execution.position_manager import Position, PositionManager
from src.execution.clob_executor import Order, OrderSide, OrderStatus


def position():
    return Position('m', 'c', 't', 'YES', .4, 10, 4, .7, .4)


@pytest.fixture
def trader(tmp_path):
    t = Trader.__new__(Trader)
    t.config = {'strategy': {'max_position_usdc': 5}, 'bayesian': {'prior_weight': .5}}
    t.dry_run = True
    t._state_dir = tmp_path
    t._unreconciled_file = tmp_path / 'unreconciled.json'
    t._unreconciled = []
    t._pending_orders_file = tmp_path / 'pending.json'
    t._pending_orders = []
    t._pending_order_max_age_s = 300
    t._recently_confirmed_tokens = set()
    t.positions = PositionManager(state_file=tmp_path / 'positions.json')
    t.risk = Mock()
    t.kelly = Mock()
    t.perf = Mock()
    t.executor = Mock()
    t._add_exit_cooldown = Mock()
    t._running = True
    t._min_llm_confidence = .5
    t._valid_predictions = {}
    t.news_feed = NS(_llm_cache={}, _cache_ttl=1800)
    return t


def test_balance_quarantine_only_clears_with_evidence(trader):
    p=position()
    trader._mark_unreconciled('balance_mismatch',market_id='m')
    trader._mark_unreconciled('interrupted_fill',order_id='o')
    trader._clear_balance_quarantine(p,None)
    assert len(trader._unreconciled)==2
    trader._clear_balance_quarantine(p,10)
    assert [e['kind'] for e in trader._unreconciled]==['interrupted_fill']
    assert (trader._state_dir/'reconciliation_resolutions.json').exists()


def test_minimum_rejection_never_creates_pending(trader):
    trader.executor.prepare_order.side_effect = ValueError('below_min_order_size')
    asyncio.run(trader._submit_tracked_order(dict(token_id='t',order_side='SELL',entry_price=.5,size=.1,condition_id='c')))
    assert trader._pending_orders == []
    trader.executor.place_order.assert_not_called()


def pending(t, side='SELL'):
    po = dict(order_id='o', token_id='t', market_id='m', condition_id='c',
              side='YES', order_side=side, entry_price=.5, size=10,
              created_at=time.time(), recorded_filled_size=0.,
              recorded_filled_notional=0., p_hat=.7, market_price=.4)
    t._pending_orders.append(po)
    return po


def snapshot(status, size=0, price=0):
    return Order('o', 't', OrderSide.SELL, .5, 10, status, size, price)


def test_cancelled_zero_sell_never_closes(trader):
    trader.positions.add_position(position())
    po = pending(trader)
    assert not trader._apply_order_snapshot(po, snapshot(OrderStatus.CANCELLED))
    assert trader.positions.get_position('m').size == 10
    trader.risk.record_pnl.assert_not_called()
    trader.perf.record_close.assert_not_called()


def test_cancelled_final_fill_and_cumulative_notional(trader):
    trader.positions.add_position(position())
    po = pending(trader)
    trader._apply_order_snapshot(po, snapshot(OrderStatus.PARTIALLY_FILLED, 2, .5))
    trader._apply_order_snapshot(po, snapshot(OrderStatus.CANCELLED, 4, .6))
    assert trader.positions.get_position('m').size == 6
    assert po['size'] == 10
    assert po['recorded_filled_notional'] == pytest.approx(2.4)
    calls = trader.perf.record_close.call_args_list
    assert calls[1].args[0].exit_price == pytest.approx(.7)
    trader._apply_order_snapshot(po, snapshot(OrderStatus.CANCELLED, 4, .6))
    assert len(trader.perf.record_close.call_args_list) == 2


def test_buy_partial_keeps_original_size_and_reserve(trader):
    po = pending(trader, 'BUY')
    trader._apply_order_snapshot(po, snapshot(OrderStatus.PARTIALLY_FILLED, 3, .5))
    trader._apply_order_snapshot(po, snapshot(OrderStatus.CANCELLED, 4, .5))
    assert po['size'] == 10
    assert trader.positions.get_position('m').size == 4
    assert trader._pending_reserve() == 3
    saved = json.loads(trader._pending_orders_file.read_text())[0]
    assert saved['recorded_filled_size'] == 4


def test_missing_fill_price_blocks_without_fabrication(trader):
    trader.positions.add_position(position())
    po = pending(trader)
    assert not trader._apply_order_snapshot(po, snapshot(OrderStatus.FILLED, 10, 0))
    assert trader.positions.get_position('m').size == 10
    assert trader._entries_blocked()
    assert json.loads(trader._unreconciled_file.read_text())[0]['kind'] == 'missing_fill_price'
    trader.perf.record_close.assert_not_called()


def test_cancel_error_retains_pending(trader):
    po = pending(trader, 'BUY')
    po['created_at'] = 0
    trader.executor.refresh_order_status.return_value = snapshot(OrderStatus.OPEN)
    trader.executor.cancel_order.side_effect = RuntimeError('timeout')
    trader._check_pending_orders()
    assert trader._pending_orders == [po]
    assert json.loads(trader._pending_orders_file.read_text())


def test_failed_status_retained(trader):
    po = pending(trader)
    trader.executor.refresh_order_status.return_value = snapshot(OrderStatus.FAILED)
    trader._check_pending_orders()
    assert trader._pending_orders == [po]


def test_interrupted_fill_is_not_replayed(trader):
    po = pending(trader, 'BUY')
    po['applying'] = {'size': 3, 'notional': 1.5}
    assert not trader._apply_order_snapshot(po, snapshot(OrderStatus.PARTIALLY_FILLED, 3, .5))
    assert not trader.positions.open_positions
    assert trader._entries_blocked()


def test_no_prediction_no_edge_exit(trader):
    trader.positions.add_position(position())
    assert trader.positions.check_exits({'m': .4}, {}) == []


def test_prediction_replacement_and_expiry(trader):
    market = NS(id='m', yes_price=.4)
    a = NS(timestamp=time.time(), estimated_probability=.8, confidence=.9)
    trader.news_feed._llm_cache['m'] = a
    assert trader._fresh_prediction(market) == trader._fresh_prediction(market)
    assert trader._fresh_prediction(market)[0] == pytest.approx(.6)
    a.timestamp -= 2000
    assert trader._fresh_prediction(market) is None


def test_zero_chain_balance_does_not_realize_pnl(trader):
    trader.dry_run = False
    trader.positions.add_position(position())
    trader.redeemer = NS(is_resolved=lambda _: None)
    trader.executor._onchain_token_balance.return_value = 0
    asyncio.run(trader._execute_exit(position(), .5, {}, 'stop_loss'))
    assert trader.positions.get_position('m').size == 10
    trader.risk.record_pnl.assert_not_called()
    trader.executor.place_order.assert_not_called()
    assert trader._entries_blocked()


def test_pending_reservations_are_uncapped(trader):
    p = position()
    p.size_usdc = 20
    trader.positions.add_position(p)
    pending(trader, 'BUY')
    trader._resync_portfolio_trackers()
    assert trader.risk.record_position.call_args_list[0].args == ('m', 20)
    assert trader.risk.record_position.call_args_list[1].args == ('m', 5)


def test_dry_run_redeemer_never_called(trader):
    trader.positions.add_position(position())
    trader.redeemer = Mock()
    asyncio.run(trader._check_redemptions())
    assert not trader.redeemer.mock_calls


def test_unknown_fee_blocks_entry(trader):
    trader._valid_predictions = {'m': (.9, .9)}
    trader._fee_rate_bps = AsyncMock(return_value=None)
    trader.executor.fetch_market_meta.return_value = {'tick_size': '.01'}
    trader.client = NS(get_orderbook=AsyncMock(return_value=NS(
        asks=[NS(price=.4, size=100)], timestamp=time.time())))
    market = NS(id='m', end_date='2099-01-01T00:00:00+00:00',
                yes_token_id='t', no_token_id='n', yes_price=.4, condition_id='c')
    asyncio.run(trader._execute_entry(NS(market_id='m', side='YES'), 2, {'m': market}))
    trader.executor.place_order.assert_not_called()


def test_stop_before_entry(trader):
    trader._running = False
    asyncio.run(trader._execute_entry(NS(market_id='m'), 3, {}))
    trader.executor.place_order.assert_not_called()


def test_position_distinct_token_cannot_merge(trader):
    trader.positions.add_position(position())
    p = position()
    p.token_id = 'another'
    with pytest.raises(ValueError):
        trader.positions.add_position(p)



def test_cancelled_sell_submission_is_persisted(trader):
    trader.positions.add_position(position())
    trader.client = NS(get_orderbook=AsyncMock(return_value=NS(
        bids=[NS(price=.5, size=100)], timestamp=time.time())))
    trader.executor.place_order.return_value = snapshot(OrderStatus.CANCELLED)
    asyncio.run(trader._execute_exit(position(), .5, {}, 'profit_target'))
    assert trader.positions.get_position('m').size == 10
    assert json.loads(trader._pending_orders_file.read_text())[0]['order_side'] == 'SELL'
    trader.perf.record_close.assert_not_called()


def test_pending_fill_survives_reload(trader):
    po = pending(trader, 'BUY')
    trader._apply_order_snapshot(po, snapshot(OrderStatus.PARTIALLY_FILLED, 3, .5))
    trader._pending_orders = json.loads(trader._pending_orders_file.read_text())
    trader.positions = PositionManager(state_file=trader.positions.state_file)
    trader._apply_order_snapshot(trader._pending_orders[0], snapshot(OrderStatus.PARTIALLY_FILLED, 5, .5))
    assert trader.positions.get_position('m').size == 5


def test_initialization_uses_only_isolated_dry_run_state(tmp_path, monkeypatch):
    import scripts.run_trader as module
    import src.risk.risk_manager as risk_module
    import src.strategy.performance_tracker as perf_module
    # Restore the module constants after constructing a real trader instance.
    monkeypatch.setattr(risk_module, '_RISK_STATE_FILE', tmp_path / 'sentinel-risk')
    monkeypatch.setattr(risk_module, '_TRADE_HISTORY_FILE', tmp_path / 'sentinel-history')
    monkeypatch.setattr(perf_module, 'HISTORY_FILE', tmp_path / 'sentinel-history')
    monkeypatch.setattr(module, '__file__', str(tmp_path / 'scripts' / 'run_trader.py'))
    t = Trader({'polymarket': {'dry_run': True}})
    assert t.positions.state_file == tmp_path / 'logs/dry-run/positions_state.json'
    assert t._pending_orders_file == tmp_path / 'logs/dry-run/pending_orders.json'
    assert t.risk.state_file == tmp_path / 'logs/dry-run/risk_state.json'
    assert t.perf.history_file == tmp_path / 'logs/dry-run/trade_history.json'
    assert risk_module._RISK_STATE_FILE == tmp_path / 'sentinel-risk'
    assert perf_module.HISTORY_FILE == tmp_path / 'sentinel-history'
    t.close_state_lock()
    assert t.redeemer.dry_run
    assert not (tmp_path / 'logs/positions_state.json').exists()


def test_entry_buffer_exceeds_exit_window(trader):
    from datetime import datetime, timedelta, timezone
    trader._valid_predictions = {'m': (.9, .9)}
    market = NS(end_date=(datetime.now(timezone.utc)+timedelta(hours=3)).isoformat())
    asyncio.run(trader._execute_entry(NS(market_id='m'), 3, {'m': market}))
    trader.executor.place_order.assert_not_called()


def test_new_analysis_expiry_is_enforced(trader):
    from src.data.news_feed import LLMAnalysis
    trader.news_feed._llm_cache['m'] = LLMAnalysis('m', .8, .9, 'reason', [], expires_at=0)
    assert trader._fresh_prediction(NS(id='m', yes_price=.4)) is None
