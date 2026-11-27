from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.execution import rpc_health
from src.execution.clob_executor import CLOBExecutor, OrderSide

WALLET = '0x0000000000000000000000000000000000000001'


def candidate(chain=137, connected=True):
    w = Mock()
    w.eth.chain_id = chain
    w.is_connected.return_value = connected
    return w


def install(monkeypatch, candidates):
    factory = Mock(side_effect=candidates)
    factory.HTTPProvider = Mock(side_effect=lambda *a, **k: (a, k))
    monkeypatch.setattr(rpc_health, 'Web3', factory)
    return factory


def test_wrong_chain_rejected_and_timeouts_no_hidden_retries(monkeypatch):
    bad, good = candidate(1), candidate()
    factory = install(monkeypatch, [bad, good])
    pool = rpc_health.PolygonRPCPool(('first', 'second'))
    assert pool.connect() is good
    assert pool.active == 1
    bad.is_connected.assert_not_called()
    for call in factory.HTTPProvider.call_args_list:
        assert call.kwargs == {'request_kwargs': {'timeout': 3}, 'exception_retry_configuration': None}


def test_all_down_cooldown_then_recovery(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(rpc_health.time, 'monotonic', lambda: now[0])
    good = candidate()
    factory = install(monkeypatch, [TimeoutError(), candidate(connected=False), good])
    pool = rpc_health.PolygonRPCPool(('first', 'second'))
    with pytest.raises(ConnectionError):
        pool.connect()
    with pytest.raises(ConnectionError):
        pool.connect()
    assert factory.call_count == 2
    now[0] += 16
    assert pool.connect() is good


def test_errors_never_log_rpc_credentials(monkeypatch, caplog):
    install(monkeypatch, [RuntimeError('https://user:secret@example/key')])
    with pytest.raises(ConnectionError):
        rpc_health.PolygonRPCPool(('https://user:secret@example/key',)).connect()
    assert 'secret' not in caplog.text
    assert 'RuntimeError' in caplog.text


def test_contract_read_failover_rebinds_and_returns_balance(monkeypatch):
    executor = CLOBExecutor(wallet_address=WALLET)
    failed, good = Mock(), Mock()
    failed.functions.balanceOf.return_value.call.side_effect = TimeoutError('secret')
    good.functions.balanceOf.return_value.call.return_value = 1230000
    contracts = iter([failed, good])
    def connect():
        executor._pusd_contract = next(contracts)
        executor._usdc_e_contract = Mock()
        executor._usdc_e_contract.functions.balanceOf.return_value.call.return_value = 0
    monkeypatch.setattr(executor, '_ensure_web3', connect)
    assert executor._onchain_usdc_balance() == 1.23
    failed.functions.balanceOf.return_value.call.assert_called_once()
    good.functions.balanceOf.return_value.call.assert_called_once()


@pytest.mark.parametrize('fail_closed', [True, False])
def test_failed_balance_is_unknown_and_blocks_buy(monkeypatch, fail_closed):
    executor = CLOBExecutor(wallet_address=WALLET, dry_run=False)
    connect = Mock(side_effect=TimeoutError('credential'))
    monkeypatch.setattr(executor, '_ensure_web3', connect)
    assert executor._onchain_usdc_balance(fail_closed=fail_closed) is None
    assert connect.call_count == 2
    assert not executor.has_sufficient_balance(OrderSide.BUY, 0.5, 5)
    assert executor._onchain_token_balance('1') is None
    assert executor._onchain_ctf_approved(WALLET) is None


def test_zero_is_real_zero_and_legacy_failure_not_fatal(monkeypatch):
    executor = CLOBExecutor(wallet_address=WALLET)
    executor._pusd_contract = Mock()
    executor._pusd_contract.functions.balanceOf.return_value.call.return_value = 0
    executor._usdc_e_contract = Mock()
    executor._usdc_e_contract.functions.balanceOf.return_value.call.side_effect = TimeoutError()
    monkeypatch.setattr(executor, '_ensure_web3', lambda: None)
    assert executor._onchain_usdc_balance() == 0.0


def test_connection_timestamp_and_reset_invalidate_contracts(monkeypatch):
    executor = CLOBExecutor()
    good = candidate()
    pool = Mock()
    pool.connect.return_value = good
    monkeypatch.setattr(rpc_health, 'PolygonRPCPool', lambda: pool)
    executor._ensure_web3()
    stamp = executor._w3_checked_at
    executor._ensure_web3()
    pool.connect.assert_called_once()
    assert stamp > 0
    executor._reset_web3()
    pool.fail.assert_called_once()
    assert executor._w3 is executor._ctf_contract is executor._pusd_contract is executor._usdc_e_contract is None
