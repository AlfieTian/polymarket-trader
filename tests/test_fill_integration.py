from src.execution.fill_ledger import hydrate_order_fill
from src.execution.clob_executor import Order, OrderSide, OrderStatus
from types import SimpleNamespace


def test_hydration_confirmed_only():
    trade={'id':'t','status':'CONFIRMED','asset_id':'asset','side':'BUY',
           'taker_order_id':'o','size':'5','price':'.4','maker_orders':[]}
    client=SimpleNamespace(get_trades=lambda params:[trade])
    data={'id':'o','asset_id':'asset','side':'BUY','size_matched':'5','associate_trades':['t']}
    result=hydrate_order_fill(client,'o',data,OrderSide.BUY,'asset',5)
    assert result and result['confirmed'] and result['filled_avg_price']==.4
    assert result['fee_usdc'] is None


def test_executor_refresh_uses_confirmed_trade_legs():
    from src.execution.clob_executor import CLOBExecutor
    trade={'id':'t','status':'CONFIRMED','asset_id':'asset','side':'BUY',
           'taker_order_id':'o','size':'5','price':'.4','maker_orders':[]}
    data={'id':'o','asset_id':'asset','side':'BUY','size_matched':'5',
          'associate_trades':['t'],'status':'MATCHED','price':'.5'}
    e=CLOBExecutor(dry_run=False)
    e._clob_client=SimpleNamespace(get_order=lambda oid:data,get_trades=lambda params:[trade])
    o=Order('o','asset',OrderSide.BUY,.5,5)
    e.refresh_order_status(o)
    assert o.filled_avg_price==.4
    assert o.fill_evidence['confirmed']
    trade['status']='MINED'
    o=Order('o','asset',OrderSide.BUY,.5,5)
    e.refresh_order_status(o)
    assert o.filled_avg_price==0
