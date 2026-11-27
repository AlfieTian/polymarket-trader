import math
import pytest
from src.risk import risk_manager as rm
from src.strategy.kelly_sizer import KellySizer

@pytest.fixture
def risk(tmp_path, monkeypatch):
    monkeypatch.setattr(rm, '_RISK_STATE_FILE', tmp_path/'risk.json')
    monkeypatch.setattr(rm, '_TRADE_HISTORY_FILE', tmp_path/'history.json')
    return rm.RiskManager(max_daily_loss_usdc=5)

@pytest.mark.parametrize('cost', [math.nan, math.inf, -1, 0])
def test_invalid_order_rejected(risk, cost):
    assert not risk.validate_trade('m', cost).approved

def test_halt_allows_risk_reducing_exit(risk):
    risk.record_pnl(-6)
    assert not risk.validate_trade('m', 1).approved
    assert risk.validate_trade('m', 1, direction='SELL').approved

def test_corrupt_state_does_not_reset_halt(tmp_path, monkeypatch):
    p=tmp_path/'risk.json'; p.write_text('broken')
    monkeypatch.setattr(rm, '_RISK_STATE_FILE', p)
    r=rm.RiskManager()
    assert r.is_halted
    assert not r.validate_trade('m', 1).approved
    assert p.read_text() == 'broken'

def test_kelly_existing_position_cap():
    k=KellySizer(max_position_usdc=5)
    k.record_position('m', 4.5)
    assert k.calculate('m','YES',.9,.5,100).position_usdc <= .5

@pytest.mark.parametrize('p,price,bankroll', [(math.nan,.5,10),(.6,math.inf,10),(.6,.5,-1)])
def test_kelly_bad_inputs(p,price,bankroll):
    with pytest.raises(ValueError): KellySizer().calculate('m','YES',p,price,bankroll)
