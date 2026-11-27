"""Fail-closed single-lot pUSD reconciliation. No order submission methods.

Only a single fully filled taker BUY and SELL for the token in the complete
account trade inventory are supported. Partial fills, maker legs and multi-lots
remain quarantined. Verified means collateral cashflow, NOT fee classification
or all-in fiat PnL (native gas and off-chain costs are excluded).
"""
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import time
from decimal import Decimal

from scripts.reconcile_execution_receipts import (
    PUSD, USDC_E, TRANSFER, address, hash32, number, parse_receipt,
    quantity, topic_address, ReadonlyRPC, RPCS,
)

EXCHANGE = '0xe111180000d2663c0091e4f400237545b87b996b'
# Pinned v2 event layout: side, token, maker amount, taker amount, plus
# three opaque words. We deliberately do NOT name the latter as fees.
ORDER_EVENT = '0xd543adfd945773f1a62f74f0ee55a5e3b9b1a28262980ba90b1a89f2ea84d8ee'
FILES = ('trade_history.json', 'risk_state.json', 'unreconciled.json',
         'order_archive.json', 'pending_orders.json', 'positions_state.json')
JOURNAL = 'net_reconciliation_journal.json'
SCOPE = 'collateral_cashflow_excluding_native_gas_and_offchain_costs'


class StateDirectoryLock:
    """Lifetime single-writer lock. Never unlink the lock inode."""
    def __init__(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.stream = (directory / '.trader.lock').open('a')
        try:
            fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            self.stream.close()
            raise RuntimeError('state_directory_locked') from None

    def close(self):
        if not self.stream.closed:
            self.stream.close()


class UnsupportedEvidence(ValueError):
    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)



def read_state(directory):
    defaults = ({}, [])
    return {name: json.loads((Path(directory)/name).read_text())
            if (Path(directory)/name).exists() else copy.deepcopy(defaults[0 if name in
                ('risk_state.json', 'order_archive.json') else 1]) for name in FILES}


def durable_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.net-tmp')
    with tmp.open('w') as stream:
        json.dump(value, stream, allow_nan=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def recover(directory):
    """Roll forward before ANY state objects are loaded or writers run.

    Every file must still equal its preimage or postimage. Unknown concurrent
    edits abort startup, rather than overwriting unrelated accounting.
    """
    directory = Path(directory)
    path = directory/JOURNAL
    if not path.exists():
        return
    journal = json.loads(path.read_text())
    if journal.get('version') != 1 or set(journal['after']) != set(FILES):
        raise RuntimeError('Invalid reconciliation journal')
    current = read_state(directory)
    for name in FILES:
        if current[name] not in (journal['before'][name], journal['after'][name]):
            raise RuntimeError('Reconciliation journal conflicts with state')
    for name in FILES:
        if journal['after'][name] != journal['before'][name]:
            durable_write(directory/name, journal['after'][name])
    # Audit is also recoverable/idempotent; never append twice.
    durable_write(directory/('net-reconciliation-' + hash32(journal['evidence']['order_id']) + '.json'), journal['evidence'])
    path.unlink()
    fd = os.open(directory, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def commit(directory, before, after, evidence):
    if (Path(directory)/JOURNAL).exists():
        raise RuntimeError('Outstanding reconciliation journal')
    if read_state(directory) != before:
        return False  # background evidence became stale; retry, never merge blindly
    durable_write(Path(directory)/JOURNAL,
                  dict(version=1, before=before, after=after, evidence=evidence))
    recover(directory)
    return True


def checked_receipt(receipt, block, height, wallet, trade, order):
    tx = hash32(trade['transaction_hash'])
    parsed = parse_receipt(receipt, wallet, tx)
    if (hash32(block['hash']) != hash32(receipt['blockHash'])
            or quantity(block['number']) != parsed['block_number']
            or height - parsed['block_number'] + 1 < 64
            or tx not in [hash32(x) for x in block['transactions']]):
        raise ValueError('Noncanonical or insufficiently confirmed receipt')
    token, side = str(order['asset_id']), order['side']
    size = number(trade['size'])
    gross = size * number(trade['price']) * 1000000
    raw = size * 1000000
    if size <= 0 or raw != int(raw) or gross != int(gross):
        raise ValueError('Nonintegral execution units')
    if set(parsed['inventory']) != {token}:
        raise ValueError('Other inventory in settlement')
    inv = parsed['inventory'][token]
    incoming, outgoing = (int(raw), 0) if side == 'BUY' else (0, int(raw))
    if (int(inv['in_raw']), int(inv['out_raw'])) != (incoming, outgoing):
        raise ValueError('Inventory mismatch')
    # Exactly one collateral movement, against this exchange, and no unknown
    # ERC20 transfers touching wallet. No netting unrelated rebates/transfers.
    cash_events = []
    hits = []
    for log in receipt['logs']:
        if (log.get('blockHash', receipt['blockHash']).lower() != hash32(receipt['blockHash'])
                or quantity(log.get('blockNumber', receipt['blockNumber'])) != parsed['block_number']):
            raise ValueError('Log block mismatch')
        topics = [t.lower() for t in log['topics']]
        if topics and topics[0] == TRANSFER and len(topics) == 3:
            src, dst = map(topic_address, topics[1:])
            if wallet in (src, dst):
                if address(log['address']) != PUSD:
                    raise UnsupportedEvidence('unsupported_cross_currency' if address(log['address']) == USDC_E else 'unsupported_collateral')
                cash_events.append((src, dst, int(log['data'], 16)))
        if address(log['address']) == EXCHANGE and topics and topics[0] == ORDER_EVENT:
            if len(topics) != 4:
                raise ValueError('Unknown exchange layout')
            if topic_address(topics[2]) == wallet:
                if topics[1] != hash32(order['id']):
                    raise ValueError('Other wallet order in settlement')
                if not re.fullmatch(r'0x[0-9a-fA-F]{448}', log['data']):
                    raise ValueError('Unknown order layout')
                words = [int(log['data'][i:i+64], 16) for i in range(2, len(log['data']), 64)]
                expected = [0, int(token), int(gross), int(raw)] if side == 'BUY' else [1, int(token), int(raw), int(gross)]
                if words[:4] != expected or topic_address(topics[3]) != EXCHANGE:
                    raise ValueError('On-chain order mismatch')
                hits.append(quantity(log['logIndex']))
    if len(hits) != 1 or len(cash_events) != 1:
        raise ValueError('Ambiguous order cashflow')
    src, dst, cash = cash_events[0]
    if (src, dst) != ((wallet, EXCHANGE) if side == 'BUY' else (EXCHANGE, wallet)) or cash <= 0:
        raise ValueError('Wrong cashflow direction')
    return dict(cash=str(Decimal(cash)/1000000), block_time=quantity(block['timestamp']),
                block_number=parsed['block_number'], block_hash=hash32(block['hash']),
                transaction_hash=tx, order_id=order['id'], trade_id=trade['id'],
                order_log_index=hits[0], price=str(number(trade['price'])))


def prove(snapshot, order_id, trades, get_order, get_receipt, wallet):
    """Pure aside from injected read-only fetchers; returns proposal, not writes."""
    wallet = address(wallet)
    archive = snapshot['order_archive.json']
    sell = archive[order_id]
    token = str(sell['token_id'])
    history = snapshot['trade_history.json']
    rows = [r for r in history if r.get('order_id') == order_id]
    events = [e for e in snapshot['unreconciled.json'] if e.get('kind') == 'net_pnl_unverified' and e.get('order_id') == order_id]
    if (len(rows) != 1 or rows[0].get('verification') != 'gross_execution_only'
            or len(events) != 1 or sell.get('order_side') != 'SELL'
            or sell.get('terminal_status') != 'FILLED' or sell.get('applying')):
        raise ValueError('Unsupported accounting state')
    # Other local closes for this market make the entry-lot assignment ambiguous.
    if any(r is not rows[0] and r.get('market_id') == sell['market_id'] for r in history):
        raise UnsupportedEvidence('historical_lots')
    if any(str(p.get('token_id')) == token for name in ('pending_orders.json', 'positions_state.json') for p in snapshot[name]):
        raise ValueError('Lot still open or pending')
    # Complete account inventory, deduplicated with exact payload agreement.
    unique = {}
    for t in trades:
        if not t.get('id') or (t['id'] in unique and unique[t['id']] != t):
            raise ValueError('Conflicting trade inventory')
        unique[t['id']] = t
    related = [t for t in unique.values() if str(t.get('asset_id')) == token or
               any(str(m.get('asset_id')) == token and str(m.get('maker_address', '')).lower() == wallet for m in t.get('maker_orders', []))]
    if len(related) != 2:
        raise UnsupportedEvidence('historical_lots')
    by_side = {t['side']: t for t in related}
    if set(by_side) != {'BUY', 'SELL'}:
        raise ValueError('Not a roundtrip')
    evidence = {}
    for side in ('BUY', 'SELL'):
        t = by_side[side]
        oid = hash32(t['taker_order_id'])
        if (t.get('trader_side') != 'TAKER' or t.get('status') != 'CONFIRMED'
                or str(t.get('maker_address', '')).lower() != wallet
                or str(t.get('asset_id')) != token or t.get('market') != sell['condition_id']
                or number(t['size']) != number(sell['size'])
                or number(t['size']) != number(sell['recorded_filled_size'])
                or not 0 < number(t['price']) <= 1):
            raise ValueError('Unsupported or mismatched trade')
        if side == 'SELL' and (oid != order_id or set(rows[0].get('trade_ids') or []) != {t['id']}):
            raise ValueError('Exit provenance mismatch')
        if any(x['id'] != t['id'] and str(x.get('transaction_hash', '')).lower() == hash32(t['transaction_hash']) for x in unique.values()):
            raise ValueError('Shared account settlement')
        order = get_order(oid)
        if (order.get('id') != oid or order.get('side') != side or str(order.get('asset_id')) != token
                or order.get('market') != sell['condition_id']
                or order.get('status') not in ('MATCHED', 'FILLED')
                or number(order['original_size']) != number(t['size'])
                or number(order['size_matched']) != number(t['size'])
                or set(order.get('associate_trades') or []) != {t['id']}):
            raise ValueError('Remote order not completely matched')
        receipt, block, height = get_receipt(t['transaction_hash'])
        evidence[side] = checked_receipt(receipt, block, height, wallet, t, order)
        evidence[side]['receipt'] = receipt
        evidence[side]['canonical_block'] = block
        evidence[side]['observed_height'] = height
    buy, exit = evidence['BUY'], evidence['SELL']
    if buy['block_number'] >= exit['block_number']:
        raise ValueError('Invalid lot chronology')
    if rows[0]['market_id'] != sell['market_id'] or rows[0]['side'] != sell['side']:
        raise ValueError('History market mismatch')
    # Avoid assigning delayed accounting to a different day. Use the risk
    # manager's local calendar, and on-chain SELL time, never reconciliation time.
    close_day = time.strftime('%Y-%m-%d', time.localtime(exit['block_time']))
    if time.strftime('%Y-%m-%d', time.localtime(rows[0]['closed_at'])) != close_day:
        raise ValueError('Close date disagrees with settlement')
    after = copy.deepcopy(snapshot)
    row = next(r for r in after['trade_history.json'] if r.get('order_id') == order_id)
    cost, proceeds = number(buy['cash']), number(exit['cash'])
    pnl = proceeds - cost
    row.update(entry_price=float(buy['price']), exit_price=float(exit['price']),
               size_usdc=float(cost), realized_pnl=float(pnl), realized_pnl_pct=float(pnl/cost),
               verification='verified', fees_usdc=None, accounting_currency='pUSD',
               verification_scope=SCOPE, evidence_ref='net-reconciliation-' + hash32(order_id) + '.json',
               trade_ids=[buy['trade_id'], exit['trade_id']], transaction_hash=exit['transaction_hash'])
    risk = after['risk_state.json']
    if risk.get('daily_reset_date') == close_day:
        risk['daily_pnl'] = float(number(risk.get('daily_pnl', 0)) + pnl)
    after['unreconciled.json'].remove(events[0])
    evidence.update(order_id=order_id, wallet=wallet, close_day=close_day,
                    pnl_pusd=str(pnl), actual_fees=None, accounting_currency='pUSD', verification_scope=SCOPE,
                    scope='single complete lot collateral cashflow; no native gas/off-chain costs')
    return after, evidence


class ReadOnlySource:
    """Separate client: no executor init, balance sync, key derivation or posting."""
    def __init__(self, wallet, credentials):
        from py_clob_client_v2 import ClobClient, ApiCreds
        self.client = ClobClient('https://clob.polymarket.com', chain_id=137,
                                 key=credentials['private_key'], funder=wallet,
                                 creds=ApiCreds(api_key=credentials['api_key'], api_secret=credentials['api_secret'], api_passphrase=credentials['api_passphrase']))

    def get(self, path, params=None):
        import httpx
        headers = self.client._l2_headers('GET', path)
        with httpx.Client(timeout=15) as http:
            response = http.get(self.client.host + path, headers=headers, params=params)
            response.raise_for_status()
            return response.json()

    def trades(self):
        cursor, seen, rows = 'MA==', set(), []
        for _ in range(20):
            if cursor in seen:
                raise ValueError('Repeated trade cursor')
            seen.add(cursor)
            page = self.get('/data/trades', {'next_cursor': cursor})
            rows.extend(page['data'])
            cursor = page['next_cursor']
            if cursor == 'LTE=':
                return rows
        raise ValueError('Trade inventory exceeds bounded pagination')

    def order(self, oid):
        return self.get('/data/order/' + hash32(oid))

    def receipt(self, tx):
        for url in RPCS:
            try:
                rpc = ReadonlyRPC(url)
                if quantity(rpc.call('eth_chainId', [])) != 137:
                    continue
                receipt = rpc.call('eth_getTransactionReceipt', [hash32(tx)])
                block = rpc.call('eth_getBlockByNumber', [receipt['blockNumber'], False])
                return receipt, block, quantity(rpc.call('eth_blockNumber', []))
            except Exception:
                continue
        raise ValueError('Receipt unavailable')


def collect(snapshot, wallet, credentials, last_order_id=''):
    """Round-robin sorted IDs, one lot per call (bounded reads).

    Advance even on unsupported evidence/read errors. Only allowlisted machine
    reasons escape this worker, never exception strings or remote payloads.
    """
    candidates = sorted({e['order_id'] for e in snapshot['unreconciled.json']
                         if e.get('kind') == 'net_pnl_unverified'
                         and isinstance(e.get('order_id'), str)})
    if not candidates:
        return None
    oid = next((oid for oid in candidates if oid > last_order_id), candidates[0])
    report: dict = dict(order_id=oid, reason='read_failure', proposal=None)
    try:
        source = ReadOnlySource(wallet, credentials)
        trades = source.trades()
        after, evidence = prove(snapshot, oid, trades, source.order, source.receipt, wallet)
        report.update(reason='verified_collateral_cashflow', proposal=(snapshot, after, evidence))
    except UnsupportedEvidence as exc:
        report['reason'] = exc.reason if exc.reason in {
            'historical_lots', 'unsupported_cross_currency', 'unsupported_collateral'
        } else 'unsupported_evidence'
    except (ValueError, KeyError, TypeError):
        report['reason'] = 'incomplete_or_ambiguous_evidence'
    except Exception:
        pass
    return report
