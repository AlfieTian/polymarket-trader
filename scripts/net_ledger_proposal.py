"""Pure offline proposal for one proven roundtrip. Never edits live state.
Input receipts must be independently verified; this helper does not verify RPC data.
"""
from decimal import Decimal
import copy


def propose(history, risk, events, *, order_id, buy_cash, sell_cash, shares,
            fee_cash, entry_trade_id, exit_trade_id, entry_tx, exit_tx, close_date,
            entry_vwap, exit_vwap):
    def number(value):
        n = Decimal(str(value))
        if not n.is_finite():
            raise ValueError('nonfinite evidence')
        return n
    buy, sell, qty, fees = map(number, (buy_cash, sell_cash, shares, fee_cash))
    if buy <= 0 or sell < 0 or qty <= 0 or fees < 0:
        raise ValueError('invalid amounts')
    if not all((entry_trade_id, exit_trade_id, entry_tx, exit_tx, order_id)):
        raise ValueError('missing identifiers')
    rows = [i for i, t in enumerate(history) if t.get('order_id') == order_id]
    if len(rows) != 1:
        raise ValueError('ambiguous history')
    h, r, e = copy.deepcopy(history), copy.deepcopy(risk), copy.deepcopy(events)
    row = h[rows[0]]
    if row.get('verification') == 'verified':
        raise ValueError('already applied')
    if row.get('verification') != 'gross_execution_only':
        raise ValueError('unsupported prior accounting')
    if exit_trade_id not in (row.get('trade_ids') or []):
        raise ValueError('exit trade mismatch')
    if r.get('daily_reset_date') != close_date:
        raise ValueError('requires separate historical daily adjustment')
    matched = [x for x in e if x.get('kind') == 'net_pnl_unverified' and x.get('order_id') == order_id]
    if len(matched) != 1:
        raise ValueError('missing or duplicate quarantine')
    entry, exit = number(entry_vwap), number(exit_vwap)
    if not (0 < entry < 1 and 0 < exit < 1):
        raise ValueError('invalid execution prices')
    if abs((buy-entry*qty)+(exit*qty-sell)-fees) > Decimal('0.000001'):
        raise ValueError('cashflow fee reconciliation failed')
    pnl = sell - buy
    row.update(entry_price=float(entry), exit_price=float(exit),
               size_usdc=float(buy), realized_pnl=float(pnl), realized_pnl_pct=float(pnl/buy),
               verification='verified', fees_usdc=float(fees),
               trade_ids=[entry_trade_id, exit_trade_id], transaction_hash=exit_tx)
    # Fields remain compatible with ClosedTrade. Detailed provenance stays in external receipt bundle.
    r['daily_pnl'] = float(number(r.get('daily_pnl', 0)) + pnl)
    e = [x for x in e if x not in matched]
    return {'history': h, 'risk': r, 'events': e, 'entry_transaction_hash': entry_tx,
            'warning': 'Only independently attributed cashflows may be applied; legacy history is unchanged.'}
