import asyncio
import socket
from scripts.run_trader import Trader

def test_real_constructor_dry_run_isolated(tmp_path,monkeypatch):
    t=Trader({'polymarket':{'dry_run':True},'trading':{'state_dir':str(tmp_path)}})
    assert t.positions.state_file == tmp_path/'dry-run'/'positions_state.json'
    assert t.redeemer.dry_run and t.executor.dry_run
    t._reconcile_startup_state()
    assert not t.positions.open_positions
    assert t.redeemer.redeem('not-a-real-condition')==0
    async def close():
        await t.client.close()
        await t.news_feed.close()
    asyncio.run(close())


def test_management_run_one_cycle_no_submissions(tmp_path):
    from unittest.mock import AsyncMock
    t=Trader({'polymarket':{'dry_run':True},'trading':{'state_dir':str(tmp_path),'allow_new_entries':False}})
    t._llm_task=None
    async def one_cycle():
        assert t._entries_blocked()
        t._shutdown()
    t.run_cycle=one_cycle
    t.client.close=AsyncMock()
    asyncio.run(t.run())
    assert not t._running and not t._pending_orders
    t.client.close.assert_awaited_once()
