import json
from types import SimpleNamespace
import pytest
from scripts.run_trader import Trader
from src.execution.clob_executor import OrderStatus


def test_archive_preserves_fill_provenance_idempotently(tmp_path):
    t=Trader.__new__(Trader); t._state_dir=tmp_path
    po={'order_id':'o','recorded_filled_size':5,'fill_evidence':{'confirmed':True,'fee_usdc':None}}
    order=SimpleNamespace(status=OrderStatus.FILLED)
    t._archive_order(po,order); t._archive_order(po,order)
    saved=json.loads((tmp_path/'order_archive.json').read_text())
    assert len(saved)==1 and saved['o']['fill_evidence']==po['fill_evidence']
    assert saved['o']['terminal_status']=='FILLED'


def test_corrupt_archive_not_overwritten(tmp_path):
    t=Trader.__new__(Trader); t._state_dir=tmp_path
    p=tmp_path/'order_archive.json'; p.write_text('broken')
    with pytest.raises(ValueError):
        t._archive_order({'order_id':'o'},SimpleNamespace(status=OrderStatus.FILLED))
    assert p.read_text()=='broken'
