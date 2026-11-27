"""Offline mocks only. No dotenv, keys, network, broadcasts or live state."""
import importlib.util
import json
from pathlib import Path
import socket

import pytest
from web3 import Web3
from web3.exceptions import TransactionNotFound
from src.execution.redeemer import CTF_ADDRESS, CTF_ABI, NEG_RISK_ABI, NEG_RISK_ADAPTER, PUSD

SPEC = importlib.util.spec_from_file_location('redemption_recovery', Path(__file__).resolve().parents[1] / 'scripts/audit_redemption_recovery.py')
recovery = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(recovery)
WALLET = '0x' + '12' * 20
CID = '0x' + '56' * 32
HASH = '0x' + '78' * 32
BLOCK = '0x' + 'ab' * 32
OTHER = '0x' + 'cd' * 32


@pytest.fixture(autouse=True)
def hard_offline(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('network or broadcast forbidden')
    monkeypatch.setattr(socket, 'create_connection', forbidden)
    monkeypatch.setattr(socket.socket, 'connect', forbidden)
    from web3.eth import Eth
    monkeypatch.setattr(Eth, 'send_raw_transaction', forbidden)
    monkeypatch.setattr(Eth, 'send_transaction', forbidden)
    # Even an accidental .env read must fail, not just use empty environment vars.
    original = Path.open
    def guarded(path, *args, **kwargs):
        assert path.name != '.env'
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', guarded)


class RPC:
    def __init__(self, neg=False):
        target = NEG_RISK_ADAPTER if neg else CTF_ADDRESS
        contract = Web3().eth.contract(abi=NEG_RISK_ABI if neg else CTF_ABI)
        args = [bytes.fromhex(CID[2:]), [1000000, 0]] if neg else [PUSD, bytes(32), bytes.fromhex(CID[2:]), [1, 2]]
        self.tx = {'hash': HASH, 'from': WALLET, 'to': target, 'chainId': 137, 'value': 0,
                   'input': contract.encode_abi('redeemPositions', args=args), 'blockNumber': 100, 'blockHash': BLOCK}
        self.receipt = {'transactionHash': HASH, 'status': 1, 'from': WALLET, 'to': target,
                        'blockNumber': 100, 'blockHash': BLOCK, 'gasUsed': 21000, 'effectiveGasPrice': 1000000000,
                        'logs': [{'address': PUSD, 'topics': [Web3.keccak(text='Transfer(address,address,uint256)'),
                           bytes.fromhex(target[2:]).rjust(32, b'\0'), bytes.fromhex(WALLET[2:]).rjust(32, b'\0')],
                           'data': (2500000).to_bytes(32, 'big'), 'logIndex': 0, 'transactionHash': HASH}]}
        self.block_number = 163
        self.chain_id = 137
        self.calls = []
        self.block_hashes = [BLOCK, BLOCK]
        self.failure = None

    def get_transaction(self, tx_hash):
        self.calls.append(('get_transaction', tx_hash))
        if self.failure == 'tx_timeout':
            raise TimeoutError('DO_NOT_LEAK_RPC_SECRET')
        if self.failure == 'tx_notfound':
            raise TransactionNotFound('DO_NOT_LEAK_RPC_SECRET')
        return self.tx

    def get_transaction_receipt(self, tx_hash):
        self.calls.append(('get_transaction_receipt', tx_hash))
        if self.failure == 'receipt_timeout':
            raise TimeoutError('DO_NOT_LEAK_RPC_SECRET')
        if self.failure == 'receipt_notfound':
            raise TransactionNotFound('DO_NOT_LEAK_RPC_SECRET')
        return self.receipt

    def get_block(self, number):
        self.calls.append(('get_block', number))
        if self.failure == 'block_timeout':
            raise TimeoutError('DO_NOT_LEAK_RPC_SECRET')
        return {'number': number, 'hash': self.block_hashes.pop(0)}


def save(path, data):
    path.write_text(json.dumps(data))


@pytest.fixture
def logs(tmp_path):
    directory = tmp_path / 'logs'
    directory.mkdir()
    save(directory / 'unreconciled.json', [{'kind': 'redemption_intent', 'condition_id': CID, 'market_id': 'market'}])
    save(directory / f'redemption-{CID}.json', {'condition_id': CID, 'wallet': WALLET, 'tx_hash': HASH,
                                              'status': 'confirmed', 'amount': 999999, 'private_key': 'DO_NOT_LEAK_KEY'})
    return directory


def run(logs, rpc=None, **kw):
    return recovery.audit(logs, rpc=rpc, wallet=WALLET, **kw)['records']


@pytest.mark.parametrize('neg', [False, True])
def test_verified_recomputed_and_readonly(logs, neg):
    before = {p: p.read_bytes() for p in logs.iterdir()}
    rpc = RPC(neg)
    result, = run(logs, rpc)
    assert result['status'] == 'verified_receipt'
    assert result['amount'] == 2.5  # ignore cached amount/status
    assert result['amounts_raw'] == {PUSD: 2500000}
    assert result['confirmations'] == 64
    assert result['gas_cost_wei'] == 21000000000000
    assert result['auto_resend_allowed'] is False
    assert rpc.calls == [('get_transaction', HASH), ('get_transaction_receipt', HASH), ('get_block', 100), ('get_block', 100)]
    assert {p: p.read_bytes() for p in logs.iterdir()} == before
    assert 'DO_NOT_LEAK' not in json.dumps(result)


@pytest.mark.parametrize('failure', ['tx_timeout', 'tx_notfound', 'receipt_timeout', 'receipt_notfound', 'block_timeout'])
def test_rpc_failures_manual_never_resend(logs, failure):
    rpc = RPC()
    rpc.failure = failure
    result, = run(logs, rpc)
    assert result['status'] == 'manual_review'
    assert not result['auto_resend_allowed']
    assert 'DO_NOT_LEAK' not in json.dumps(result)
    assert 'amount' not in result


@pytest.mark.parametrize('mutation,reason', [
    ('reorg', 'noncanonical_block'), ('reorg_during', 'canonical_block_changed'),
    ('young', 'insufficient_confirmations'), ('future', 'insufficient_confirmations'),
    ('revert', 'receipt_reverted'), ('no_logs', 'receipt_unattributed'),
    ('wrong_wallet', 'receipt_unattributed'), ('wrong_condition', 'receipt_unattributed'),
    ('wrong_chain', 'rpc_chain_mismatch'), ('wrong_hash', 'transaction_hash_mismatch'),
    ('different_block', 'transaction_receipt_block_mismatch'),
    ('missing_receipt', 'transaction_or_receipt_not_found'),
    ('pending', 'invalid_or_unavailable_evidence'),
])
def test_fail_closed(logs, mutation, reason):
    rpc = RPC()
    if mutation == 'reorg': rpc.block_hashes[0] = OTHER
    if mutation == 'reorg_during': rpc.block_hashes[1] = OTHER
    if mutation == 'young': rpc.block_number = 162
    if mutation == 'future': rpc.block_number = 99
    if mutation == 'revert': rpc.receipt['status'] = 0
    if mutation == 'no_logs': rpc.receipt['logs'] = []
    if mutation == 'wrong_wallet': rpc.tx['from'] = '0x' + 'aa' * 20
    if mutation == 'wrong_condition': rpc.tx['input'] = rpc.tx['input'].replace(CID[2:], OTHER[2:])
    if mutation == 'wrong_chain': rpc.chain_id = 1
    if mutation == 'wrong_hash': rpc.tx['hash'] = OTHER
    if mutation == 'different_block': rpc.tx['blockHash'] = OTHER
    if mutation == 'missing_receipt': rpc.receipt = None
    if mutation == 'pending': rpc.receipt['blockNumber'] = None
    result, = run(logs, rpc)
    assert result['status'] == 'manual_review'
    assert result['reason'] == reason
    assert not result['auto_resend_allowed']
    assert 'amounts_raw' not in result


def test_missing_hash_never_queries(logs):
    (logs / f'redemption-{CID}.json').unlink()
    rpc = RPC()
    result, = run(logs, rpc)
    assert result['reason'] == 'missing_transaction_hash'
    assert not rpc.calls


def test_inventory_without_rpc(logs):
    result, = run(logs)
    assert result['reason'] == 'rpc_not_configured'


def test_orphan_evidence(logs):
    save(logs / 'unreconciled.json', [{'kind': 'unrelated'}])
    result, = run(logs, RPC())
    assert result['status'] == 'verified_receipt'


def test_intent_hash_without_evidence(logs):
    (logs / f'redemption-{CID}.json').unlink()
    save(logs / 'unreconciled.json', [{'kind': 'redemption_intent', 'condition_id': CID, 'txhash': HASH}])
    assert run(logs, RPC())[0]['status'] == 'verified_receipt'


def test_conflicting_hashes(logs):
    save(logs / 'unreconciled.json', [{'kind': 'redemption_intent', 'condition_id': CID, 'tx_hash': OTHER}])
    rpc = RPC()
    assert run(logs, rpc)[0]['reason'] == 'conflicting_transaction_hashes'
    assert not rpc.calls


def test_duplicate_intents_fail_closed(logs):
    item = {'kind': 'redemption_intent', 'condition_id': CID}
    save(logs / 'unreconciled.json', [item, item])
    rpc = RPC()
    rpc.block_hashes *= 2
    results = run(logs, rpc)
    assert len(results) == 2
    assert all(r['status'] == 'manual_review' and 'amount' not in r for r in results)


@pytest.mark.parametrize('target', ['journal', 'evidence', 'mismatch', 'symlink', 'missing_journal'])
def test_bad_inputs_are_reported(logs, tmp_path, target):
    evidence = logs / f'redemption-{CID}.json'
    if target == 'journal': (logs / 'unreconciled.json').write_text('{bad secret')
    if target == 'evidence': evidence.write_text('{bad secret')
    if target == 'mismatch': save(evidence, {'condition_id': OTHER, 'tx_hash': HASH})
    if target == 'symlink':
        evidence.unlink()
        # Symlink target deliberately does not exist; it must never be followed.
        evidence.symlink_to(tmp_path / '.env')
    if target == 'missing_journal': (logs / 'unreconciled.json').unlink()
    results = run(logs)
    assert any(r['status'] == 'manual_review' for r in results)
    assert 'bad secret' not in json.dumps(results)


@pytest.mark.parametrize('value', [0, -1, True, 1.5])
def test_invalid_confirmations(logs, value):
    with pytest.raises(ValueError):
        run(logs, min_confirmations=value)


def test_cli_writes_separate_report_only(logs, tmp_path, capsys):
    output = tmp_path / 'audit'
    before = {p: p.read_bytes() for p in logs.iterdir()}
    args = ['--logs-dir', str(logs), '--output-dir', str(output), '--wallet', WALLET]
    assert recovery.main(args) == 2
    assert json.loads((output / 'report.json').read_text())['auto_resend_allowed'] is False
    assert {p: p.read_bytes() for p in logs.iterdir()} == before
    assert recovery.main(args) == 1  # no overwrite
    assert 'DO_NOT_LEAK' not in str(capsys.readouterr())


@pytest.mark.parametrize('where', ['logs', 'logs_child', 'repo', 'repo_child'])
def test_unsafe_output_rejected(logs, where):
    paths = {'logs': logs, 'logs_child': logs / 'new', 'repo': recovery.ROOT, 'repo_child': recovery.ROOT / 'new-audit'}
    with pytest.raises(ValueError):
        recovery.validate_output(paths[where], logs)


def test_output_symlink_resolved(logs, tmp_path):
    link = tmp_path / 'link'
    link.symlink_to(logs, target_is_directory=True)
    with pytest.raises(ValueError):
        recovery.validate_output(link / 'new', logs)


def test_untrusted_problem_text_not_copied(logs):
    save(logs / f'redemption-{CID}.json', {'condition_id': CID, 'tx_hash': HASH, '_problem': 'DO_NOT_LEAK_KEY'})
    save(logs / 'unreconciled.json', [{'kind': 'redemption_intent', 'condition_id': CID, '_problem': 'DO_NOT_LEAK_KEY'}])
    result, = run(logs, RPC())
    assert result['status'] == 'verified_receipt'
    assert 'DO_NOT_LEAK' not in json.dumps(result)


def test_fifo_rejected_without_blocking(logs):
    import os
    evidence = logs / f'redemption-{CID}.json'
    evidence.unlink()
    os.mkfifo(evidence)
    assert any(r['reason'] == 'unreadable_or_mismatched_evidence' for r in run(logs))


def test_cli_mock_rpc_success(logs, tmp_path, monkeypatch):
    import web3
    rpc = RPC()
    real_provider = web3.Web3.HTTPProvider
    def provider(url, **kwargs):
        assert url == 'https://offline.invalid'
        assert kwargs == {'request_kwargs': {'timeout': 3.0}, 'exception_retry_configuration': None}
        return real_provider(url, **kwargs)  # constructing a provider does not connect
    monkeypatch.setattr(web3.Web3, 'HTTPProvider', provider)
    from web3.eth import Eth
    monkeypatch.setattr(Eth, 'get_transaction', lambda self, h: rpc.get_transaction(h))
    monkeypatch.setattr(Eth, 'get_transaction_receipt', lambda self, h: rpc.get_transaction_receipt(h))
    monkeypatch.setattr(Eth, 'get_block', lambda self, n: rpc.get_block(n))
    monkeypatch.setattr(Eth, 'chain_id', property(lambda self: rpc.chain_id))
    monkeypatch.setattr(Eth, 'block_number', property(lambda self: rpc.block_number))
    output = tmp_path / 'mock-rpc-audit'
    assert recovery.main(['--logs-dir', str(logs), '--output-dir', str(output), '--wallet', WALLET,
                          '--rpc-url', 'https://offline.invalid', '--timeout', '3']) == 0
    assert json.loads((output / 'report.json').read_text())['records'][0]['amount'] == 2.5


def test_empty_inventory_cli_success(logs, tmp_path):
    save(logs / 'unreconciled.json', [])
    (logs / f'redemption-{CID}.json').unlink()
    assert recovery.main(['--logs-dir', str(logs), '--output-dir', str(tmp_path / 'empty-audit'), '--wallet', WALLET]) == 0
