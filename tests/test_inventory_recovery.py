import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from scripts.run_trader import Trader


def test_inventory_recovery_clears_only_transport(tmp_path):
    t=Trader.__new__(Trader)
    t.dry_run=False
    t._wallet_address='wallet'
    t.positions=SimpleNamespace(open_positions=[])
    t._pending_orders=[]
    t._state_dir=tmp_path
    t._unreconciled_file=tmp_path/'unreconciled.json'
    other={'kind':'net_pnl_unverified','order_id':'x'}
    t._unreconciled=[{'kind':'wallet_inventory_unavailable'},other]
    t.client=SimpleNamespace(get_wallet_positions=AsyncMock(return_value=[]))
    asyncio.run(t._periodic_onchain_reconcile())
    assert t._unreconciled==[other]
    assert json.loads(t._unreconciled_file.read_text())==[other]
    assert (tmp_path/'reconciliation_resolutions.json').exists()
