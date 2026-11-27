import pytest
from scripts.net_ledger_proposal import propose


def inputs():
    return dict(history=[{'order_id':'o','verification':'gross_execution_only','trade_ids':['s']}],
                risk={'daily_reset_date':'2026-09-17','daily_pnl':0},
                events=[{'kind':'net_pnl_unverified','order_id':'o'},{'kind':'other'}],
                order_id='o',buy_cash='4.1',sell_cash='3.968',shares=5,fee_cash='.032',
                entry_trade_id='b',exit_trade_id='s',entry_tx='btx',exit_tx='stx',close_date='2026-09-17',entry_vwap='.82',exit_vwap='.8')


def test_proposal_pure_and_scoped():
    data=inputs(); out=propose(**data)
    assert out['risk']['daily_pnl']==pytest.approx(-.132)
    assert out['events']==[{'kind':'other'}]
    assert data['risk']['daily_pnl']==0
    assert data['history'][0]['verification']=='gross_execution_only'
    assert out['history'][0]['fees_usdc']==.032


@pytest.mark.parametrize('field,value',[('buy_cash','NaN'),('shares',0),('exit_tx',''),('close_date','2020-01-01')])
def test_invalid_evidence_rejected(field,value):
    data=inputs(); data[field]=value
    with pytest.raises(ValueError): propose(**data)


def test_repeat_rejected():
    data=inputs(); out=propose(**data); data.update(history=out['history'],risk=out['risk'],events=out['events'])
    with pytest.raises(ValueError): propose(**data)
