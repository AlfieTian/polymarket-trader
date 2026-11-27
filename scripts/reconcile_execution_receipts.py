"""Independent read-only sell execution receipts; never imports trading/runtime modules.

Run offline tests first, then explicitly supply --env-file and a NEW --output-dir.
Only authenticated get_trades and read-only Polygon JSON RPC are used. Receipt
cashflow is transaction-scoped, NOT a reconciled PnL/fee/cost-basis calculation.
"""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import io
import json
import logging
from pathlib import Path
import re
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
PUSD = '0xc011a7e12a19f7b1f670d46f03b03f3342e82dfb'
USDC_E = '0x2791bca1f2de4661ed88a30c99a7a9449aa84174'
CTF = '0x4d97dcd97ec945f40cf65f87097ace5ea0476045'
TRANSFER = '0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef'
SINGLE = '0xc3d58168c5ae7397731d063d5bbf3d657854427343f4c083240f7aacaa2d0f62'
BATCH = '0x4a39dc06d4c0dbc64b70af90fd698a233a518aa5d07e595d983b8c0526c8f7fb'
RPCS = ('https://polygon-bor-rpc.publicnode.com', 'https://polygon-rpc.com')
WARNINGS = [
    'Receipt collateral net is wallet inflow minus outflow in the selected transactions only, not account PnL.',
    'gross_minus_net is a difference, NOT proven fees. Other transfers, routing, rebates or shared settlements may contribute.',
    'fee_rate / fee_rate_bps is a rate, NOT a fee amount; no actual fee amount is inferred.',
    'Entry cost remains unverified: archive entry_price is not evidence of acquisition cost; no realized profit is computed.',
    'Receipt event deltas are not historical balance snapshots. pUSD and USDC.e are kept separate; each uses 6 decimals.',
    'Native POL gas is excluded from collateral net and is not converted into collateral.',
    'API pagination and local archive are not an atomic snapshot; attribution covers only the latest archived sell.',
]


def number(value):
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError('Nonfinite number')
    return result


def fmt(value):
    return format(value, 'f').rstrip('0').rstrip('.') if '.' in format(value, 'f') else format(value, 'f')


def quantity(value):
    return int(value, 16) if isinstance(value, str) and value.startswith('0x') else int(value)


def hash32(value):
    if not isinstance(value, str) or not re.fullmatch(r'0x[0-9a-fA-F]{64}', value):
        raise ValueError('Invalid transaction/block hash')
    return value.lower()


def address(value):
    if not isinstance(value, str) or not re.fullmatch(r'0x[0-9a-fA-F]{40}', value):
        raise ValueError('Invalid wallet/contract address')
    return value.lower()


def topic_address(value):
    value = hash32(value)
    if value[2:26] != '0' * 24:
        raise ValueError('Invalid indexed address')
    return '0x' + value[-40:]


def latest_sell(archive):
    if not isinstance(archive, dict):
        raise ValueError('Invalid archive')
    sells = [(key, row) for key, row in archive.items() if row.get('order_side') == 'SELL']
    if not sells:
        raise ValueError('No archived sell')
    return max(sells, key=lambda item: number(item[1].get('created_at', 0)))


def execution_legs(trades, order_id, token_id):
    """Exact order-id matching; maker matched_amount/price never taker totals."""
    result, seen = [], {}
    for trade in trades:
        legs = []
        if trade.get('taker_order_id') == order_id:
            legs.append(('taker', trade, 'size'))
        for maker in trade.get('maker_orders') or []:
            if maker.get('order_id') == order_id:
                legs.append(('maker', maker, 'matched_amount'))
        for role, leg, size_key in legs:
            if leg.get('side') != 'SELL' or str(leg.get('asset_id')) != str(token_id):
                raise ValueError('Order side/token mismatch')
            if trade.get('status') != 'CONFIRMED' or not trade.get('id'):
                raise ValueError('Unconfirmed or unidentified execution')
            size, price = number(leg[size_key]), number(leg['price'])
            if size <= 0 or not 0 < price <= 1:
                raise ValueError('Invalid execution size/price')
            row = dict(trade_id=trade['id'], role=role, size=fmt(size), price=fmt(price),
                       gross=fmt(size * price), transaction_hash=hash32(trade.get('transaction_hash')))
            key = (trade['id'], role)
            if key in seen:
                if seen[key] != row:
                    raise ValueError('Conflicting duplicate trade')
                continue
            seen[key] = row
            result.append(row)
    return result


def parse_receipt(receipt, wallet, tx_hash):
    """Fail closed on unsuccessful/mismatched/malformed receipts; pure function."""
    wallet, tx_hash = address(wallet), hash32(tx_hash)
    if not isinstance(receipt, dict) or hash32(receipt.get('transactionHash')) != tx_hash:
        raise ValueError('Missing or mismatched receipt')
    if quantity(receipt.get('status', 0)) != 1 or receipt.get('blockNumber') is None:
        raise ValueError('Receipt not successfully mined')
    hash32(receipt.get('blockHash'))
    collateral = {key: {'in_raw': 0, 'out_raw': 0} for key in (PUSD, USDC_E)}
    inventory, events, seen = {}, [], set()
    logs = receipt.get('logs')
    if not isinstance(logs, list):
        raise ValueError('Missing receipt logs')
    for log in logs:
        if log.get('removed') or hash32(log.get('transactionHash', tx_hash)) != tx_hash:
            raise ValueError('Removed or mismatched log')
        index = quantity(log['logIndex'])
        if index in seen:
            raise ValueError('Duplicate receipt log')
        seen.add(index)
        contract = address(log['address'])
        topics = log.get('topics', [])
        if contract not in (PUSD, USDC_E, CTF) or not topics:
            continue
        topic = topics[0].lower()
        if not ((contract in collateral and topic == TRANSFER) or (contract == CTF and topic in (SINGLE, BATCH))):
            continue
        expected_topics = 3 if topic == TRANSFER else 4
        if len(topics) != expected_topics:
            raise ValueError('Invalid transfer topics')
        source, dest = map(topic_address, topics[-2:])
        data = log['data']
        if not isinstance(data, str) or not re.fullmatch(r'0x(?:[0-9a-fA-F]{64})*', data):
            raise ValueError('Invalid ABI data')
        words = [int(data[i:i+64], 16) for i in range(2, len(data), 64)]
        if topic == TRANSFER:
            if len(words) != 1:
                raise ValueError('Invalid ERC20 data')
            pairs = [(None, words[0])]
        elif topic == SINGLE:
            if len(words) != 2:
                raise ValueError('Invalid ERC1155 data')
            pairs = [(str(words[0]), words[1])]
        else:
            # Require canonical encoding (offsets, nonoverlap, equal lengths, no trailing data).
            if len(words) < 4 or words[0] != 64:
                raise ValueError('Invalid batch offsets')
            count = words[2]
            second = 3 + count
            if second >= len(words) or words[1] != second * 32 or words[second] != count or len(words) != 4 + count * 2:
                raise ValueError('Invalid batch arrays')
            pairs = [(str(words[3+i]), words[second+1+i]) for i in range(count)]
        if source != wallet and dest != wallet:
            continue
        for token, amount in pairs:
            target = collateral[contract] if token is None else inventory.setdefault(token, {'in_raw': 0, 'out_raw': 0})
            target['in_raw'] += amount if dest == wallet else 0
            target['out_raw'] += amount if source == wallet else 0
            events.append(dict(log_index=index, contract=contract, token_id=token,
                               source=source, destination=dest, amount_raw=str(amount)))
    for table in (collateral, inventory):
        for row in table.values():
            row['net_raw'] = row['in_raw'] - row['out_raw']
            for field in ('in', 'out', 'net'):
                row[field] = fmt(Decimal(row[field+'_raw']) / Decimal(1000000))
                row[field+'_raw'] = str(row[field+'_raw'])
    return dict(transaction_hash=tx_hash, block_hash=receipt['blockHash'],
                block_number=quantity(receipt['blockNumber']), collateral=collateral,
                inventory=inventory, wallet_transfer_events=events)


class ReadonlyRPC:
    ALLOWED = {'eth_chainId', 'eth_getTransactionReceipt', 'eth_getBlockByNumber', 'eth_blockNumber'}

    def __init__(self, url):
        self.url = url

    def call(self, method, params):
        if method not in self.ALLOWED:
            raise ValueError('Non-readonly RPC prohibited')
        payload = json.dumps(dict(jsonrpc='2.0', id=1, method=method, params=params)).encode()
        request = urllib.request.Request(self.url, data=payload, headers={'Content-Type':'application/json', 'User-Agent':'readonly-receipt-evidence/1'})
        with urllib.request.urlopen(request, timeout=35) as response:
            result = json.load(response)
        if result.get('error') or 'result' not in result:
            raise ValueError('RPC response unavailable')
        return result['result']


def fetch_receipt(tx_hash, urls):
    for url in urls:
        try:
            rpc = ReadonlyRPC(url)
            if quantity(rpc.call('eth_chainId', [])) != 137:
                continue
            receipt = rpc.call('eth_getTransactionReceipt', [tx_hash])
            if not receipt:
                continue
            block = rpc.call('eth_getBlockByNumber', [receipt['blockNumber'], False])
            if not block or hash32(block['hash']) != hash32(receipt['blockHash']):
                continue
            height = quantity(rpc.call('eth_blockNumber', []))
            confirmations = height - quantity(receipt['blockNumber']) + 1
            if confirmations < 1:
                continue
            return receipt, dict(chain_id=137, canonical_block_hash=block['hash'],
                                 observed_height=height, confirmations=confirmations, rpc_endpoint=url)
        except Exception:
            continue
    raise ValueError('All read-only Polygon RPC attempts failed')


def export(env_file, output_dir, archive_file, urls):
    # This sibling contains only evidence helpers; never instantiate CLOBExecutor.
    from export_account_evidence import build_client, validate_output
    output = validate_output(output_dir, Path(archive_file).parent)
    if not output.is_relative_to(ROOT / 'evidence'):
        raise ValueError('Output must be a NEW directory beneath repository evidence/')
    raw = Path(archive_file).read_bytes()
    archive = json.loads(raw)
    order_id, order = latest_sell(archive)
    if order.get('order_id', order_id) != order_id:
        raise ValueError('Archive order identifier mismatch')
    client, wallet, secrets = build_client(env_file)
    trades = client.get_trades()  # Existing ApiCreds only, default full pagination.
    if not isinstance(trades, list) or not all(isinstance(t, dict) for t in trades):
        raise ValueError('Unsupported trade response')
    legs = execution_legs(trades, order_id, order['token_id'])
    payloads = {'archive_snapshot.json': archive, 'trades_raw.json': trades}
    rows, errors = [], []
    for tx_hash in sorted({leg['transaction_hash'] for leg in legs}):
        try:
            receipt, verification = fetch_receipt(tx_hash, urls)
            payloads['receipt_'+tx_hash+'.json'] = receipt
            row = parse_receipt(receipt, wallet, tx_hash)
            row['verification'] = verification
            # A tx shared with another authenticated fill cannot be allocated solely to this sell.
            row['other_account_trade_ids'] = sorted({str(t.get('id')) for t in trades
                if str(t.get('transaction_hash', '')).lower() == tx_hash
                and t.get('id') not in {leg['trade_id'] for leg in legs}})
            rows.append(row)
        except Exception:
            errors.append({'transaction_hash':tx_hash, 'error':'receipt fetch or validation failed; no net asserted for this transaction'})
    gross = sum((number(leg['gross']) for leg in legs), Decimal(0))
    size = sum((number(leg['size']) for leg in legs), Decimal(0))
    complete = bool(legs) and not errors and len(rows) == len({leg['transaction_hash'] for leg in legs})
    totals = {}
    if complete:
        for contract in (PUSD, USDC_E):
            totals[contract] = {field: fmt(sum((number(row['collateral'][contract][field]) for row in rows), Decimal(0))) for field in ('in','out','net')}
    inventory_net = sum((number(row['inventory'].get(str(order['token_id']), {}).get('net', '0')) for row in rows), Decimal(0))
    inventory_match = complete and inventory_net == -size
    archive_match = bool(legs) and size == number(order.get('recorded_filled_size', 0))
    single_scope = complete and not any(row['other_account_trade_ids'] or set(row['inventory']) - {str(order['token_id'])} for row in rows)
    report = dict(schema_version=1, generated_at_utc=datetime.now(timezone.utc).isoformat(),
        wallet=wallet, order_id=order_id, token_id=order['token_id'],
        archive_sha256=hashlib.sha256(raw).hexdigest(), authenticated_trade_count=len(trades),
        execution_legs=legs, execution_size=fmt(size), api_execution_gross=fmt(gross) if legs else None,
        archive_filled_notional_unverified=order.get('recorded_filled_notional'),
        receipts_complete=complete, archive_filled_size_matches=archive_match,
        inventory_sell_delta_matches=inventory_match, selected_token_net=fmt(inventory_net) if complete else None,
        no_other_account_fills_or_tokens_observed=single_scope,
        collateral_totals=totals, transaction_scope_pusd_net=totals.get(PUSD, {}).get('net'),
        gross_minus_transaction_scope_pusd_net=fmt(gross-number(totals[PUSD]['net'])) if complete else None,
        attribution_status='receipt_cashflow_and_inventory_match_not_fee_or_pnl' if complete and inventory_match and archive_match and single_scope else 'incomplete_or_ambiguous_do_not_allocate_to_order',
        actual_fee=None, entry_cost=None, realized_pnl=None, warnings=WARNINGS,
        receipts=rows, errors=errors)
    payloads['report.json'] = report
    def clean(value):
        if isinstance(value, str):
            for secret in sorted(set(filter(None, secrets)), key=len, reverse=True):
                value = value.replace(secret, '[REDACTED_CREDENTIAL]')
            return value
        if isinstance(value, dict):
            return {clean(k):clean(v) for k,v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return value
    encoded = {name:(json.dumps(clean(value), indent=2, ensure_ascii=False, allow_nan=False)+'\n').encode() for name,value in payloads.items()}
    encoded['manifest.json'] = (json.dumps({name:dict(sha256=hashlib.sha256(data).hexdigest(),bytes=len(data)) for name,data in encoded.items()},indent=2)+'\n').encode()
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    for name, data in encoded.items():
        with (output/name).open('xb') as stream:
            stream.write(data)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-file', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--archive-file', default=str(ROOT/'logs/order_archive.json'))
    parser.add_argument('--rpc-url', action='append', help='Optional read-only Polygon endpoint(s)')
    args = parser.parse_args(argv)
    previous = logging.root.manager.disable
    try:
        logging.disable(logging.CRITICAL)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            report = export(args.env_file, args.output_dir, args.archive_file, args.rpc_url or RPCS)
    except Exception:
        print('Read-only export failed; diagnostic details suppressed to protect credentials. No trading actions performed.', file=sys.stderr)
        return 1
    finally:
        logging.disable(previous)
    print(json.dumps({'report_path':str(Path(args.output_dir).resolve()/'report.json'),
                      'receipts_complete':report['receipts_complete'],
                      'attribution_status':report['attribution_status']}))
    return 0 if report['receipts_complete'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
