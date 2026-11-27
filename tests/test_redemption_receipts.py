"""Offline receipt fixtures only: no keys, providers, or live transactions."""
import socket
from types import SimpleNamespace

import pytest
from web3 import Web3

from src.execution.redeemer import (
    Redeemer, CTF_ADDRESS, NEG_RISK_ADAPTER, PUSD, USDC_E, CTF_ABI, NEG_RISK_ABI,
    parse_redemption_receipt,
)

WALLET = '0x' + '12' * 20
OTHER = '0x' + '34' * 20
CID = '0x' + '56' * 32
HASH = '0x' + '78' * 32


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError('network forbidden')
    monkeypatch.setattr(socket.socket, 'connect', blocked)
    monkeypatch.setattr(socket, 'create_connection', blocked)


def transfer(amount=2500000, token=PUSD, sender=CTF_ADDRESS, recipient=WALLET):
    return {'address': token, 'topics': [Web3.keccak(text='Transfer(address,address,uint256)'),
            bytes.fromhex(sender[2:]).rjust(32, b'\0'),
            bytes.fromhex(recipient[2:]).rjust(32, b'\0')],
            'data': amount.to_bytes(32, 'big'), 'logIndex': 0, 'transactionHash': HASH}


def fixture(neg=False, collateral=PUSD):
    target = NEG_RISK_ADAPTER if neg else CTF_ADDRESS
    contract = Web3().eth.contract(abi=NEG_RISK_ABI if neg else CTF_ABI)
    args = [bytes.fromhex(CID[2:]), [1000000, 0]] if neg else [collateral, bytes(32), bytes.fromhex(CID[2:]), [1, 2]]
    tx = {'hash': HASH, 'from': WALLET, 'to': target, 'chainId': 137, 'value': 0,
          'input': contract.encode_abi('redeemPositions', args=args)}
    receipt = {'transactionHash': HASH, 'status': '0x1', 'from': WALLET, 'to': target,
               'gasUsed': '0x5208', 'effectiveGasPrice': 1000000000,
               'logs': [transfer(token=collateral, sender=target)]}
    return tx, receipt


def parse(tx, receipt, neg=False):
    return parse_redemption_receipt(receipt, tx, wallet=WALLET, condition_id=CID, neg_risk=neg)


@pytest.mark.parametrize('neg,collateral', [(False, PUSD), (False, USDC_E), (True, PUSD)])
def test_success_and_native_gas(neg, collateral):
    tx, receipt = fixture(neg, collateral)
    result = parse(tx, receipt, neg)
    assert result['status'] == 'confirmed'
    assert result['amount'] == 2.5
    assert result['tx_hash'] == HASH
    assert result['gas_cost_native'] == pytest.approx(0.000021)
    assert result['gas_cost_wei'] == 21000000000000
    assert 'gas_cost_usd' not in result


@pytest.mark.parametrize('mutation', ['revert', 'hash', 'wallet', 'condition', 'target', 'calldata', 'chain'])
def test_unattributed_or_failed_receipt_never_pays(mutation):
    tx, receipt = fixture()
    if mutation == 'revert': receipt['status'] = 0
    if mutation == 'hash': receipt['transactionHash'] = '0x' + '99' * 32
    if mutation == 'wallet': tx['from'] = OTHER
    if mutation == 'condition': tx['input'] = tx['input'].replace(CID[2:], '99' * 32)
    if mutation == 'target': tx['to'] = OTHER
    if mutation == 'calldata': tx['input'] = '0x1234'
    if mutation == 'chain': tx['chainId'] = 1
    assert parse(tx, receipt)['amount'] == 0.0


@pytest.mark.parametrize('kwargs', [{'token': OTHER}, {'recipient': OTHER}, {'sender': OTHER}, {'token': USDC_E}])
def test_unrelated_transfers_are_not_income(kwargs):
    tx, receipt = fixture()
    receipt['logs'] = [transfer(**kwargs)]
    assert parse(tx, receipt)['amount'] == 0.0


def test_malformed_or_outgoing_evidence_is_unknown():
    tx, receipt = fixture()
    receipt['logs'][0]['data'] = '0x01'
    assert parse(tx, receipt)['status'] == 'unknown'
    receipt['logs'] = [transfer(), transfer(sender=WALLET, recipient=OTHER)]
    assert parse(tx, receipt)['amount'] == 0.0


def test_duplicate_logs_not_double_counted():
    tx, receipt = fixture()
    receipt['logs'] *= 2
    assert parse(tx, receipt)['amount'] == 0.0  # malformed receipt fails closed


def mock_sender(monkeypatch, *, timeout=False, send_error=False):
    redeemer = Redeemer('dummy-not-a-key', WALLET, dry_run=False)
    tx, receipt = fixture()
    raw = b'offline signed fixture'
    tx_hash = Web3.keccak(raw)
    receipt['transactionHash'] = tx_hash
    receipt['logs'][0]['transactionHash'] = tx_hash
    calls = []
    def send(raw):
        calls.append(raw)
        if send_error: raise TimeoutError('ambiguous send')
        return tx_hash
    def wait(*args, **kwargs):
        if timeout: raise TimeoutError('receipt pending')
        return receipt
    eth = SimpleNamespace(get_transaction_count=lambda *a: 0, gas_price=1,
        account=SimpleNamespace(sign_transaction=lambda *a: SimpleNamespace(raw_transaction=raw)),
        send_raw_transaction=send, wait_for_transaction_receipt=wait)
    redeemer._w3 = SimpleNamespace(eth=eth)
    redeemer._wallet = WALLET
    redeemer._ctf = SimpleNamespace(functions=SimpleNamespace(redeemPositions=lambda *a:
        SimpleNamespace(build_transaction=lambda opts: {**tx, 'data': tx['input']})))
    monkeypatch.setattr(redeemer, '_ensure_connected', lambda: True)
    monkeypatch.setattr(redeemer, '_detect_standard_collateral', lambda *a, **kw: PUSD)
    monkeypatch.setattr(redeemer, '_collateral_balance', lambda: pytest.fail('wallet delta forbidden'))
    return redeemer, calls


@pytest.mark.parametrize('timeout,send_error', [(True, False), (False, True), (False, False)])
def test_single_broadcast_and_receipt_income(monkeypatch, timeout, send_error):
    redeemer, calls = mock_sender(monkeypatch, timeout=timeout, send_error=send_error)
    assert redeemer.redeem(CID) == (0.0 if timeout or send_error else 2.5)
    assert redeemer.last_redemption_evidence['tx_hash']
    assert redeemer.redeem(CID) == 0.0
    assert len(calls) == 1


def test_multiple_logs_sum_only_attributed_income():
    tx, receipt = fixture()
    second = transfer(amount=750000)
    second['logIndex'] = 1
    unrelated = transfer(amount=99000000, sender=OTHER)
    unrelated['logIndex'] = 2
    receipt['logs'] += [second, unrelated]
    assert parse(tx, receipt)['amount'] == 3.25


@pytest.mark.parametrize('missing', ['logs', 'status', 'transactionHash'])
def test_missing_receipt_fields_are_unknown(missing):
    tx, receipt = fixture()
    del receipt[missing]
    assert parse(tx, receipt)['status'] == 'unknown'
    assert parse(tx, receipt)['amount'] == 0.0


def test_success_without_transfer_does_not_trigger_fallback(monkeypatch):
    redeemer, calls = mock_sender(monkeypatch)
    wait = redeemer.w3.eth.wait_for_transaction_receipt
    def no_logs(*a, **kw):
        receipt = wait(*a, **kw)
        receipt['logs'] = []
        return receipt
    redeemer.w3.eth.wait_for_transaction_receipt = no_logs
    assert redeemer.redeem(CID) == 0.0
    assert redeemer.last_redemption_evidence['status'] == 'unknown'
    assert redeemer.redeem(CID) == 0.0
    assert len(calls) == 1


def test_dry_run_hard_guard(monkeypatch):
    redeemer = Redeemer('not-a-key', WALLET)
    monkeypatch.setattr(redeemer, '_ensure_connected', lambda: pytest.fail('dry run connected'))
    assert redeemer.redeem(CID) == 0.0
    assert redeemer._build_and_send_redeem_tx(CID, False, '', bytes.fromhex(CID[2:])) == (False, 0.0)
