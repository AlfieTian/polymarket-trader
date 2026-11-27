import asyncio
import copy
import json
import time
from types import SimpleNamespace

import pytest
from src.execution import net_reconciliation as n
from scripts.reconcile_execution_receipts import CTF, SINGLE

W = '0x' + '11'*20
B, S = '0x'+'22'*32, '0x'+'33'*32
TB, TS = '0x'+'44'*32, '0x'+'55'*32
BH = '0x'+'66'*32

def topic(a):
    return '0x' + '0'*24 + a[2:]

def data(*xs):
    return '0x'+''.join(format(x, '064x') for x in xs)

@pytest.fixture
def lot():
    stamp = 1700000000
    orders, receipts, trades = {}, {}, []
    for side, oid, tx, cash, price, blocknum in [('BUY', B, TB, 4129520, '.82', 100), ('SELL', S, TS, 3968000, '.8', 200)]:
        t = dict(id=side, taker_order_id=oid, transaction_hash=tx, trader_side='TAKER',
                 maker_address=W, asset_id='7', market='condition', side=side, size='5',
                 price=price, status='CONFIRMED', maker_orders=[])
        trades.append(t)
        orders[oid] = dict(id=oid, side=side, asset_id='7', market='condition',
                           status='MATCHED', original_size='5', size_matched='5', associate_trades=[side])
        src, dst = (W, n.EXCHANGE) if side == 'BUY' else (n.EXCHANGE, W)
        words = [0,7,4100000,5000000] if side == 'BUY' else [1,7,5000000,4000000]
        logs = [dict(address=n.PUSD, topics=[n.TRANSFER, topic(src), topic(dst)], data=data(cash)),
                dict(address=CTF, topics=[SINGLE, topic(n.EXCHANGE), topic(dst), topic(src)], data=data(7,5000000)),
                dict(address=n.EXCHANGE, topics=[n.ORDER_EVENT,oid,topic(W),topic(n.EXCHANGE)],data=data(*words,99,0,0))]
        for i,l in enumerate(logs):
            l.update(logIndex=hex(i), transactionHash=tx)
        r = dict(transactionHash=tx, status='0x1', blockNumber=hex(blocknum),blockHash=BH,logs=logs)
        block = dict(hash=BH,number=hex(blocknum),transactions=[tx], timestamp=hex(stamp))
        receipts[tx] = (r,block,300)
    snapshot = {name: [] for name in n.FILES}
    snapshot['order_archive.json'] = {S:dict(order_id=S,order_side='SELL',terminal_status='FILLED',
        token_id='7',condition_id='condition',market_id='m',side='NO',size=5,recorded_filled_size=5)}
    snapshot['trade_history.json'] = [dict(order_id=S,verification='gross_execution_only',trade_ids=['SELL'],
        market_id='m',side='NO',closed_at=stamp)]
    snapshot['risk_state.json'] = dict(daily_reset_date=time.strftime('%Y-%m-%d',time.localtime(stamp)),daily_pnl=0,halted=True)
    snapshot['unreconciled.json'] = [dict(kind='net_pnl_unverified',order_id=S),dict(kind='other',order_id=S)]
    return snapshot,trades,orders,receipts

def prove(lot):
    s,t,o,r=lot
    return n.prove(s,S,t,o.__getitem__,r.__getitem__,W)

def test_cashflow_not_inferred_fees(lot):
    after,e = prove(lot)
    assert e['pnl_pusd'] == '-0.16152'
    assert after['trade_history.json'][0]['fees_usdc'] is None
    assert after['risk_state.json']['daily_pnl'] == -.16152
    assert after['risk_state.json']['halted'] is True
    assert after['unreconciled.json'] == [dict(kind='other',order_id=S)]

def test_historical_not_today(lot):
    lot[0]['risk_state.json']['daily_reset_date'] = '2099-01-01'
    assert prove(lot)[0]['risk_state.json']['daily_pnl'] == 0

@pytest.mark.parametrize('fault', ['partial','maker','extra_lot','unconfirmed','token','order','quantity','reorg','confirmations','cash_extra','other_token','chain_order','trade_ids','pending','duplicate','shared','cash_contract','receipt_status'])
def test_ambiguity_stays_blocked(lot, fault):
    s,t,o,r=lot
    receipt,block,height=r[TS]
    if fault=='partial': o[S]['original_size']='6'
    if fault=='maker': t[0]['trader_side']='MAKER'
    if fault=='extra_lot': t.append(dict(t[0],id='third'))
    if fault=='unconfirmed': t[0]['status']='MATCHED'
    if fault=='token': t[0]['asset_id']='8'
    if fault=='order': o[S]['id']=B
    if fault=='quantity': t[0]['size']='4'
    if fault=='reorg': block['hash']=B
    if fault=='confirmations': r[TS]=(receipt,block,201)
    if fault=='cash_extra': receipt['logs'].append(dict(receipt['logs'][0],logIndex='0x9'))
    if fault=='other_token': receipt['logs'][1]['data']=data(8,5000000)
    if fault=='chain_order': receipt['logs'][2]['topics'][1]=B
    if fault=='trade_ids': s['trade_history.json'][0]['trade_ids']=['wrong']
    if fault=='pending': s['pending_orders.json']=[dict(token_id='7')]
    if fault=='duplicate': t.append(dict(t[0],price='.81'))
    if fault=='shared': t.append(dict(t[0],id='other',asset_id='8',transaction_hash=TS))
    if fault=='cash_contract': receipt['logs'][0]['address']=n.USDC_E
    if fault=='receipt_status': receipt['status']='0x0'
    with pytest.raises((ValueError,KeyError)):
        prove(lot)
    assert s['unreconciled.json'][0]['kind']=='net_pnl_unverified'

@pytest.mark.parametrize('crash_at', range(1,6))
def test_journal_rollforward_idempotent(lot,tmp_path,monkeypatch,crash_at):
    before=lot[0]
    after,e=prove(lot)
    for name,value in before.items(): n.durable_write(tmp_path/name,value)
    original=n.durable_write
    calls=0
    def crash(path,value):
        nonlocal calls
        calls+=1
        original(path,value)
        if calls==crash_at: raise OSError('simulated power loss')
    monkeypatch.setattr(n,'durable_write',crash)
    with pytest.raises(OSError): n.commit(tmp_path,before,after,e)
    monkeypatch.setattr(n,'durable_write',original)
    n.recover(tmp_path)
    n.recover(tmp_path)
    assert n.read_state(tmp_path)==after
    assert not n.commit(tmp_path,before,after,e)
    with pytest.raises(ValueError):
        n.prove(after,S,lot[1],lot[2].__getitem__,lot[3].__getitem__,W)

def test_conflicting_journal_refuses_overwrite(lot,tmp_path):
    before=lot[0]; after,e=prove(lot)
    for name,value in before.items(): n.durable_write(tmp_path/name,value)
    n.durable_write(tmp_path/n.JOURNAL,dict(version=1,before=before,after=after,evidence=e))
    n.durable_write(tmp_path/'risk_state.json',dict(daily_pnl=123))
    with pytest.raises(RuntimeError): n.recover(tmp_path)
    assert json.loads((tmp_path/'risk_state.json').read_text())==dict(daily_pnl=123)

def test_dryrun_and_single_background_worker(tmp_path, monkeypatch):
    asyncio.run(_background_worker(tmp_path, monkeypatch))


async def _background_worker(tmp_path, monkeypatch):
    from scripts.run_trader import Trader
    trader=Trader.__new__(Trader)
    trader.dry_run=True
    trader._poll_net_reconciliation()  # needs no credentials/state/network
    trader.dry_run=False
    trader._state_dir=tmp_path
    trader._net_task=None
    trader._net_next_attempt=0
    trader._unreconciled=[dict(kind='net_pnl_unverified',order_id=S)]
    trader._wallet_address=W
    trader.executor=SimpleNamespace(**{k:'fake' for k in ('private_key','api_key','api_secret','api_passphrase')})
    calls=[]
    monkeypatch.setattr(n,'collect',lambda *args: calls.append(1))
    trader._poll_net_reconciliation()
    task=trader._net_task
    trader._poll_net_reconciliation()
    assert trader._net_task is task
    await task
    trader._poll_net_reconciliation()
    assert calls==[1] and trader._net_task is None
