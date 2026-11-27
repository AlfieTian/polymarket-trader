#!/usr/bin/env python3
"""Read-only redemption recovery audit; NEVER broadcasts or books proceeds.

CLI (run from repository root, no .env/config loading):
  uv run --no-env-file python -B scripts/audit_redemption_recovery.py \
    --logs-dir logs --output-dir /tmp/redemption-audit-UNIQUE \
    --wallet 0xYOUR_PUBLIC_WALLET --rpc-url https://polygon-rpc.com \
    --min-confirmations 64 --timeout 10

Omit --rpc-url for an offline inventory (hashed records require manual review).
--output-dir must NOT exist and must be outside the repository and logs tree.
Writes report.json only in that new directory. Exit 0: all records verified (or
empty inventory); 2: manual_review exists; 1: input/output/CLI failure. Nothing
is cleared from unreconciled.json; no perf/risk/position/ledger updates occur.
verified_receipt means canonical, sufficiently confirmed gross collateral
attribution at observation time, NOT net profit or authorization to retry/book.
Every result has auto_resend_allowed=false, including reverts and missing txs.
The RPC URL is never included in the report; use a public endpoint (CLI arguments
can be visible to other local users). No private key is needed or accepted.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import stat
from pathlib import Path
import sys

# Import only the pure parser, not run_trader/config or a Redeemer instance.
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.execution.redeemer import NEG_RISK_ADAPTER, parse_redemption_receipt


def hex_value(value, size):
    raw = bytes.fromhex(value.removeprefix('0x')) if isinstance(value, str) else bytes(value)
    if len(raw) != size:
        raise ValueError('invalid hex length')
    return '0x' + raw.hex()


def quantity(value):
    if isinstance(value, bool):
        raise ValueError('invalid quantity')
    result = int(value, 16) if isinstance(value, str) and value.startswith('0x') else int(value)
    if result < 0 or (not isinstance(value, (str, int))):
        raise ValueError('invalid quantity')
    return result


def read_json(path):
    # Refuse symlinks, including a log file redirected to .env. Never emit input
    # bodies or exception strings: they can contain secrets or RPC credentials.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError('input is not a regular file')
        data = stream.read()
        after = os.fstat(stream.fileno())
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('input changed')
    return json.loads(data)


def candidates(logs):
    """Join intents to evidence by condition; include orphan evidence as well."""
    records, evidence, problems = [], {}, []
    intent_path = logs / 'unreconciled.json'
    if intent_path.exists() or intent_path.is_symlink():
        try:
            intents = read_json(intent_path)
            if not isinstance(intents, list):
                raise ValueError('invalid journal')
            for item in intents:
                if not isinstance(item, dict):
                    problems.append('invalid_intent_record')
                elif item.get('kind') == 'redemption_intent':
                    records.append({k: v for k, v in item.items() if k != '_problem'})
        except Exception:
            problems.append('unreadable_intent_journal')
    else:
        problems.append('missing_intent_journal')
    for path in sorted(logs.glob('redemption-*.json')):
        try:
            cid = hex_value(path.name[len('redemption-'):-len('.json')], 32)
            item = read_json(path)
            if not isinstance(item, dict) or hex_value(item.get('condition_id'), 32) != cid:
                raise ValueError('condition mismatch')
            item.pop('_problem', None)
            evidence.setdefault(cid, []).append(item)
        except Exception:
            problems.append('unreadable_or_mismatched_evidence')
    used = set()
    for item in records:
        try:
            cid = hex_value(item.get('condition_id'), 32)
            matches = evidence.get(cid, [])
            used.add(cid)
            if len(matches) > 1:
                item['_problem'] = 'ambiguous_evidence'
            elif matches:
                journal_hashes = hash_candidates(item)
                saved_hashes = hash_candidates(matches[0])
                if journal_hashes and saved_hashes and journal_hashes != saved_hashes:
                    item['_problem'] = 'conflicting_transaction_hashes'
                else:
                    item = {**matches[0], **item}
                    # An intent normally predates the hash; null must not hide evidence.
                    if not journal_hashes and saved_hashes:
                        item['tx_hash'] = next(iter(saved_hashes))
        except Exception:
            item['_problem'] = 'invalid_intent'
        yield item
    for cid, items in evidence.items():
        if cid not in used:
            for item in items:
                yield {**item, **({'_problem': 'ambiguous_evidence'} if len(items) > 1 else {})}
    for problem in problems:
        yield {'_problem': problem}


def hash_candidates(item):
    return {hex_value(item[key], 32) for key in ('tx_hash', 'txhash', 'transactionHash') if item.get(key)}


def audit_record(item, rpc, wallet, min_confirmations):
    result = {'status': 'manual_review', 'reason': 'invalid_record',
              'auto_resend_allowed': False}
    try:
        cid = hex_value(item.get('condition_id'), 32)
        result['condition_id'] = cid
        hashes = hash_candidates(item)
        if len(hashes) > 1:
            result['reason'] = 'conflicting_transaction_hashes'
            return result
        tx_hash = next(iter(hashes), None)
        result['tx_hash'] = tx_hash
        if item.get('_problem'):
            result['reason'] = item['_problem']
            return result
        if not tx_hash:
            result['reason'] = 'missing_transaction_hash'
            return result
        if item.get('wallet') and hex_value(item['wallet'], 20) != wallet:
            result['reason'] = 'wallet_mismatch'
            return result
        if rpc is None:
            result['reason'] = 'rpc_not_configured'
            return result
        # No retry, nonce search, balance inference, signing, or sending APIs.
        tx = rpc.get_transaction(tx_hash)
        receipt = rpc.get_transaction_receipt(tx_hash)
        if tx is None or receipt is None:
            result['reason'] = 'transaction_or_receipt_not_found'
            return result
        if hex_value(tx['hash'], 32) != tx_hash or hex_value(receipt['transactionHash'], 32) != tx_hash:
            result['reason'] = 'transaction_hash_mismatch'
            return result
        number = quantity(receipt['blockNumber'])
        block_hash = hex_value(receipt['blockHash'], 32)
        if quantity(tx['blockNumber']) != number or hex_value(tx['blockHash'], 32) != block_hash:
            result['reason'] = 'transaction_receipt_block_mismatch'
            return result
        if quantity(rpc.chain_id) != 137:
            result['reason'] = 'rpc_chain_mismatch'
            return result
        block = rpc.get_block(number)
        head = quantity(rpc.block_number)
        if quantity(block['number']) != number or hex_value(block['hash'], 32) != block_hash:
            result['reason'] = 'noncanonical_block'
            return result
        confirmations = max(0, head - number + 1)
        result.update(block_number=number, block_hash=block_hash, confirmations=confirmations)
        # Determine path from the actual direct target, not missing journal metadata.
        neg = hex_value(tx['to'], 20) == NEG_RISK_ADAPTER.lower()
        parsed = parse_redemption_receipt(receipt, tx, wallet=wallet, condition_id=cid, neg_risk=neg)
        result['receipt_status'] = parsed['status']
        # Re-read canonical block after parsing to catch a reorg during observation.
        again = rpc.get_block(number)
        if quantity(again['number']) != number or hex_value(again['hash'], 32) != block_hash:
            result['reason'] = 'canonical_block_changed'
        elif confirmations < min_confirmations:
            result['reason'] = 'insufficient_confirmations'
        elif parsed['status'] != 'confirmed':
            result['reason'] = 'receipt_reverted' if parsed['status'] == 'reverted' else 'receipt_unattributed'
        else:
            result.update(status='verified_receipt', reason='canonical_confirmed_gross_only',
                          amounts_raw=parsed['amounts_raw'], amount=parsed['amount'],
                          gas_cost_wei=parsed['gas_cost_wei'])
    except Exception as exc:
        # Explicit static reasons; never serialize str(exc), RPC data or calldata.
        name = type(exc).__name__.lower()
        result['reason'] = ('rpc_timeout' if 'timeout' in name else
                            'transaction_or_receipt_not_found' if 'notfound' in name else
                            item.get('_problem', 'invalid_or_unavailable_evidence'))
    return result


def audit(logs, *, rpc=None, wallet, min_confirmations=64):
    logs = Path(logs).resolve()
    if not logs.is_dir():
        raise ValueError('logs directory missing')
    wallet = hex_value(wallet, 20)
    if isinstance(min_confirmations, bool) or not isinstance(min_confirmations, int) or min_confirmations < 1:
        raise ValueError('min confirmations must be positive')
    results = [audit_record(item, rpc, wallet, min_confirmations) for item in candidates(logs)]
    # No double-countable confirmed records, even when two intents share a tx/cid.
    for field in ('condition_id', 'tx_hash'):
        counts = {}
        for result in results:
            if result.get(field):
                counts[result[field]] = counts.get(result[field], 0) + 1
        for result in results:
            if counts.get(result.get(field), 0) > 1:
                result.update(status='manual_review', reason='duplicate_' + field)
                for key in ('amount', 'amounts_raw', 'gas_cost_wei'):
                    result.pop(key, None)
    return {'schema_version': 1, 'read_only': True, 'auto_resend_allowed': False,
            'min_confirmations': min_confirmations, 'records': results}


def validate_output(output, logs):
    output = Path(output).resolve()
    logs = Path(logs).resolve()
    if output.exists() or output == ROOT or ROOT in output.parents or output == logs or logs in output.parents or output in logs.parents:
        raise ValueError('output must be new and outside repository/logs')
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--logs-dir', type=Path, default=ROOT / 'logs')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--wallet', required=True, help='Public expected wallet; no keys or .env')
    parser.add_argument('--rpc-url', help='Optional read-only Polygon HTTP(S) endpoint')
    parser.add_argument('--min-confirmations', type=int, default=64)
    parser.add_argument('--timeout', type=float, default=10)
    args = parser.parse_args(argv)
    try:
        output = validate_output(args.output_dir, args.logs_dir)
        wallet = hex_value(args.wallet, 20)
        if args.min_confirmations < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError('invalid options')
        rpc = None
        if args.rpc_url:
            if not args.rpc_url.startswith(('https://', 'http://')):
                raise ValueError('invalid RPC scheme')
            from web3 import Web3
            from web3.middleware import ExtraDataToPOAMiddleware
            provider = Web3.HTTPProvider(args.rpc_url, request_kwargs={'timeout': args.timeout}, exception_retry_configuration=None)
            w3 = Web3(provider)
            w3.middleware_onion.inject(ExtraDataToPOAMiddleware, layer=0)
            rpc = w3.eth
        report = audit(args.logs_dir, rpc=rpc, wallet=wallet, min_confirmations=args.min_confirmations)
        output.mkdir(parents=True, exist_ok=False)
        with (output / 'report.json').open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')
        print('Read-only audit report written; no live state changed; automatic resend forbidden.')
        return 2 if any(row['status'] == 'manual_review' for row in report['records']) else 0
    except Exception:
        print('Audit failed: invalid/unavailable input, RPC configuration, or unsafe output path.', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
