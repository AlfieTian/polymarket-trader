"""Offline regression coverage for reconciliation review findings."""
import asyncio
import copy
import json
import subprocess
import sys

import pytest

from src.execution import net_reconciliation as n
from tests.test_net_reconciliation import lot, W, B, S, TB, prove


def source_for(monkeypatch, lot):
    s, trades, orders, receipts = lot
    class Source:
        def __init__(self, *args):
            pass
        def trades(self):
            return trades
        def order(self, oid):
            return orders[oid]
        def receipt(self, tx):
            return receipts[tx]
    monkeypatch.setattr(n, 'ReadOnlySource', Source)


def test_rotation_skips_unsupported_first_and_wraps(lot, monkeypatch):
    source_for(monkeypatch, lot)
    snapshot = lot[0]
    snapshot['unreconciled.json'].insert(0, dict(kind='net_pnl_unverified', order_id=B))
    first = n.collect(snapshot, W, {})
    assert first['order_id'] == B and first['proposal'] is None
    second = n.collect(snapshot, W, {}, first['order_id'])
    assert second['order_id'] == S and second['proposal'] is not None
    assert n.collect(snapshot, W, {}, S)['order_id'] == B


def test_safe_reason_no_exception_secrets(lot, monkeypatch):
    def broken(*args):
        raise RuntimeError('SECRET credential response')
    monkeypatch.setattr(n, 'ReadOnlySource', broken)
    result = n.collect(lot[0], W, {})
    assert result == dict(order_id=S, reason='read_failure', proposal=None)


@pytest.mark.parametrize('historical', [False, True])
def test_703257_cross_currency_or_historical_lots_remain_quarantined(lot, monkeypatch, historical):
    snapshot, trades, orders, receipts = lot
    snapshot['order_archive.json'][S]['market_id'] = '703257'
    snapshot['trade_history.json'][0]['market_id'] = '703257'
    receipts[TB][0]['logs'][0]['address'] = n.USDC_E
    if historical:
        trades.append(dict(trades[0], id='older-buy'))
    before = copy.deepcopy(snapshot)
    source_for(monkeypatch, lot)
    result = n.collect(snapshot, W, {})
    assert result['reason'] == ('historical_lots' if historical else 'unsupported_cross_currency')
    assert result['proposal'] is None
    assert snapshot == before


def test_currency_scope_evidence_roundtrip(lot, tmp_path):
    from src.strategy.performance_tracker import ClosedTrade, PerformanceTracker
    after, evidence = prove(lot)
    row = after['trade_history.json'][0]
    row['exit_reason'] = 'test'
    tracker = PerformanceTracker(history_file=tmp_path/'history.json')
    tracker.record_close(ClosedTrade(**row))
    loaded = PerformanceTracker(history_file=tracker.history_file)._history[0]
    assert loaded.accounting_currency == 'pUSD'
    assert loaded.verification_scope == n.SCOPE
    assert loaded.evidence_ref == 'net-reconciliation-' + S + '.json'
    assert loaded.fees_usdc is None
    assert tracker.rolling_metrics() == {}
    assert evidence['verification_scope'] == n.SCOPE
    legacy = ClosedTrade('m', 'YES', .5, .6, 1, .2, .2, 'test')
    assert legacy.accounting_currency is None


def test_lock_other_process_and_release(tmp_path):
    lock = n.StateDirectoryLock(tmp_path)
    script = ('import fcntl,sys; f=open(sys.argv[1],"a"); '
              'fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)')
    def attempt():
        return subprocess.run([sys.executable, '-c', script, str(tmp_path/'.trader.lock')],
                              capture_output=True).returncode
    assert attempt() != 0
    lock.close()
    assert attempt() == 0


def test_trader_locks_before_recovery_and_releases_failed_init(tmp_path, monkeypatch):
    from scripts.run_trader import Trader
    config = dict(polymarket=dict(dry_run=False), trading=dict(state_dir=str(tmp_path)))
    calls = []
    def recovery(directory):
        calls.append(directory)
        with pytest.raises(RuntimeError, match='state_directory_locked'):
            n.StateDirectoryLock(directory)
        raise ValueError('stop before clients initialize')
    monkeypatch.setattr(n, 'recover', recovery)
    held = n.StateDirectoryLock(tmp_path)
    with pytest.raises(RuntimeError, match='state_directory_locked'):
        Trader(config)
    assert calls == []
    held.close()
    with pytest.raises(ValueError):
        Trader(config)
    assert calls == [tmp_path]
    n.StateDirectoryLock(tmp_path).close()


def test_dryrun_paths_do_not_redirect_live_objects(tmp_path):
    from scripts.run_trader import Trader
    from src.risk.risk_manager import RiskManager
    from src.strategy.performance_tracker import PerformanceTracker
    live_lock = n.StateDirectoryLock(tmp_path)
    risk = RiskManager(state_file=tmp_path/'risk_state.json', history_file=tmp_path/'trade_history.json')
    perf = PerformanceTracker(history_file=tmp_path/'trade_history.json')
    trader = Trader(dict(polymarket=dict(dry_run=True), trading=dict(state_dir=str(tmp_path))))
    try:
        risk.record_pnl(-1)
        perf._save()
        assert json.loads((tmp_path/'risk_state.json').read_text())['daily_pnl'] == -1
        assert trader.risk._daily_pnl == 0
        assert perf.history_file != trader.perf.history_file
        with pytest.raises(RuntimeError, match='state_directory_locked'):
            Trader(dict(polymarket=dict(dry_run=True), trading=dict(state_dir=str(tmp_path))))
    finally:
        asyncio.run(trader.client.close())
        trader.close_state_lock()
        live_lock.close()


def test_shutdown_drains_writer_before_unlock(tmp_path, monkeypatch):
    import threading
    from scripts.run_trader import Trader
    trader = Trader.__new__(Trader)
    trader._state_lock = n.StateDirectoryLock(tmp_path)
    completed = threading.Event()
    def writer():
        with pytest.raises(RuntimeError, match='state_directory_locked'):
            n.StateDirectoryLock(tmp_path)
        completed.set()
    async def failed_run():
        asyncio.get_running_loop().run_in_executor(None, writer)
        raise ValueError('shutdown failure')
    monkeypatch.setattr(trader, '_run_locked', failed_run)
    with pytest.raises(ValueError):
        asyncio.run(trader.run())
    assert completed.is_set()
    n.StateDirectoryLock(tmp_path).close()


def test_cursor_survives_restart(tmp_path):
    from scripts.run_trader import Trader
    directory = tmp_path/'dry-run'
    n.durable_write(directory/'net_reconciliation_cursor.json',
                    dict(order_id=S, reason='historical_lots'))
    trader = Trader(dict(polymarket=dict(dry_run=True), trading=dict(state_dir=str(tmp_path))))
    try:
        assert trader._net_last_order_id == S
    finally:
        asyncio.run(trader.client.close())
        trader.close_state_lock()


def test_poll_persists_failed_candidate_cursor(tmp_path):
    from scripts.run_trader import Trader
    async def run():
        trader = Trader.__new__(Trader)
        trader.dry_run = False
        trader._state_dir = tmp_path
        trader._net_next_attempt = float('inf')
        async def result():
            return dict(order_id=S, reason='unsupported_cross_currency', proposal=None)
        trader._net_task = asyncio.create_task(result())
        await trader._net_task
        trader._poll_net_reconciliation()
        assert trader._net_last_order_id == S
        assert json.loads((tmp_path/'net_reconciliation_cursor.json').read_text()) == {
            'order_id': S, 'reason': 'unsupported_cross_currency'}
    asyncio.run(run())
