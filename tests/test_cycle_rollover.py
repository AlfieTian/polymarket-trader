import asyncio
from unittest.mock import Mock
import pytest
from scripts.run_trader import Trader
from src.risk import risk_manager as rm


def test_cycle_checks_rollover_before_network():
    t=Trader.__new__(Trader)
    t.risk=Mock()
    t._cycle_count=0
    def abort():
        t.risk._check_daily_reset.assert_called_once()
        raise RuntimeError('offline boundary')
    t._check_pending_orders=abort
    with pytest.raises(RuntimeError,match='offline boundary'):
        asyncio.run(t.run_cycle())


def test_rollover_preserves_positions_and_same_day_halt(tmp_path,monkeypatch):
    monkeypatch.setattr(rm,'_RISK_STATE_FILE',tmp_path/'risk.json')
    day=['2026-10-27']
    monkeypatch.setattr(rm.time,'strftime',lambda *args:day[0])
    r=rm.RiskManager(max_daily_loss_usdc=5)
    r.record_position('m',3)
    r.record_pnl(-6)
    r._check_daily_reset()
    assert r.is_halted
    day[0]='2026-10-28'
    r._check_daily_reset()
    assert not r.is_halted and r._daily_pnl==0 and r.total_exposure==3
