#!/usr/bin/env python3
"""Offline replay of USER-SUPPLIED real exports; never generates historical data.

Usage: python scripts/replay_forecasts.py export.json --as-of 2026-09-01T00:00:00Z
       --initial-cash 1000
Only stdlib, local input and stdout; no network, keys, trading state or orders.

JSON object with three arrays (timestamps: timezone-aware ISO 8601):
forecasts: forecast_id, market_id, forecast_at, information_at, p_yes,
           market_p_yes, market_price_at.
  information_at is the latest availability time of ANY input to the forecast,
  not the date an article describes. market_p_yes is the contemporaneous YES
  market baseline, not a retrospectively selected price. Both must be available
  by forecast_at. One forecast per market/timestamp; IDs globally unique.
outcomes: market_id, resolved_at, yes (integer 0 or 1). Unresolved markets may
  be absent; no imputation. Only resolutions known by --as-of are scored.
executions: forecast_id, execution_at, status ('filled' or 'unfilled'),
            quote_at, quote_price, fee_usdc (actual total USDC fee, even zero).
  Quotes are for the purchased side, with quote_at <= execution_at. A quote is
  NOT evidence of a fill. Filled rows additionally require side ('YES'/'NO'),
  shares (>0), fill_price (actual price, not quote). Optional settled_at requires
  settlement_fee_usdc and an outcome resolved no later than settlement.
  settled_at means ACTUAL cash payout/closure, not merely resolution. Each
  winning share pays 1 USDC. Prices must be strictly between 0 and 1.

Exactly one terminal execution record per forecast is supported. 'unfilled'
means confirmed no fill/cancelled, not a pending order. Missing execution means
unknown, not assumed unfilled. Partial fills must be exported as a final
aggregate with actual filled shares/VWAP/total fee AFTER the remainder is
cancelled; aggregate timestamp is the last fill (interim exposure is then not
measured). Exits, live pending orders/reservations, transfers, rebates, shorts,
non-binary/void outcomes and multiple fills with distinct cash timelines are
not modeled: do not use such exports as though accounting were complete.

Validation rejects lookahead timestamps, duplicate IDs/market-time forecasts,
pre-forecast fills, post-resolution forecasts/fills and missing fees. Historical
rows after as-of are validated but excluded from that snapshot. This cannot
verify provenance or detect false timestamps; honest point-in-time exports and
out-of-sample selection are the user's responsibility. It is descriptive replay,
not proof of profitability or a strategy/counterfactual fill simulator.

Brier/logloss and market baseline use identical resolved forecast rows, equal
weight per forecast (repeated markets are correlated, not independent trials).
Logloss clips probabilities to [1e-15, 1-1e-15]. No confidence claims or Sharpe.
Cash accounting uses actual fills/fees and actual settlement times. Open costs
remain capital occupied; entry/unfilled fees are expensed immediately. Realized
net PnL includes those fees but not an assumed profit/loss on unsettled principal.
Drawdown is explicitly a conservative ZERO valuation of all open positions,
not mark-to-market drawdown; no missing quotes are invented. Report cash, open
cost and settled-only PnL separately. At equal timestamps debits precede payouts
(conservative funding test). Insufficient cash fails instead of inventing loans.
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path


def _time(value):
    if not isinstance(value, str):
        raise ValueError('timestamps must be timezone-aware ISO 8601 strings')
    try:
        t = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError as exc:
        raise ValueError(f'invalid timestamp: {value!r}') from exc
    if t.tzinfo is None or t.utcoffset() is None:
        raise ValueError('timestamps must include timezone')
    return t.astimezone(timezone.utc)


def _number(value, name, minimum=0, maximum=None, strict=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be numeric')
    if not math.isfinite(value) or value < minimum or (strict and value == minimum):
        raise ValueError(f'invalid {name}')
    if maximum is not None and (value > maximum or (strict and value == maximum)):
        raise ValueError(f'invalid {name}')
    return float(value)


def _id(row, key):
    value = row[key]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{key} must be a nonempty string')
    return value


def replay(data, *, as_of, initial_cash=1000):
    """Return a JSON-serializable report; invalid/incomplete schema raises ValueError."""
    try:
        return _replay(data, as_of, initial_cash)
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f'invalid export schema: {exc}') from exc


def _replay(data, as_of, initial_cash):
    cutoff = _time(as_of)
    initial_cash = _number(initial_cash, 'initial_cash', strict=True)
    for key in ('forecasts', 'outcomes', 'executions'):
        if not isinstance(data[key], list):
            raise ValueError(f'{key} must be an array')
    outcomes = {}
    for o in data['outcomes']:
        mid = _id(o, 'market_id')
        if mid in outcomes:
            raise ValueError('duplicate outcome')
        if type(o['yes']) is not int or o['yes'] not in (0, 1):
            raise ValueError('outcome yes must be integer 0 or 1')
        outcomes[mid] = (_time(o['resolved_at']), o['yes'])
    forecasts, seen = {}, set()
    for f in data['forecasts']:
        fid, mid = _id(f, 'forecast_id'), _id(f, 'market_id')
        t = _time(f['forecast_at'])
        if fid in forecasts or (mid, t) in seen:
            raise ValueError('duplicate forecast ID or market/timestamp')
        seen.add((mid, t))
        if _time(f['information_at']) > t or _time(f['market_price_at']) > t:
            raise ValueError('future information/market baseline leakage')
        if mid in outcomes and t >= outcomes[mid][0]:
            raise ValueError('forecast at/after resolution')
        forecasts[fid] = (mid, t, _number(f['p_yes'], 'p_yes', maximum=1),
                          _number(f['market_p_yes'], 'market_p_yes', maximum=1))
    counts = dict(forecasts=0, scored=0, unfilled=0, execution_unknown=0,
                  filled_unsettled=0, settled=0)
    executions, events = {}, []
    for e in data['executions']:
        fid = _id(e, 'forecast_id')
        if fid in executions or fid not in forecasts:
            raise ValueError('duplicate execution or unknown forecast')
        mid, ft, _, _ = forecasts[fid]
        t = _time(e['execution_at'])
        if t < ft or _time(e['quote_at']) > t:
            raise ValueError('execution/quote chronology invalid')
        _number(e['quote_price'], 'quote_price', maximum=1, strict=True)
        fee = _number(e['fee_usdc'], 'fee_usdc')
        status = e['status']
        if status not in ('filled', 'unfilled'):
            raise ValueError('only terminal filled/unfilled status supported')
        st = None
        if status == 'unfilled':
            if any(k in e for k in ('shares', 'fill_price', 'settled_at', 'settlement_fee_usdc')):
                raise ValueError('unfilled row cannot contain fill/settlement fields')
            events.append((t, 0, fid, -fee, 0., -fee))
        else:
            if mid in outcomes and t >= outcomes[mid][0]:
                raise ValueError('fill at/after resolution')
            shares = _number(e['shares'], 'shares', strict=True)
            price = _number(e['fill_price'], 'fill_price', maximum=1, strict=True)
            if e['side'] not in ('YES', 'NO'):
                raise ValueError('side must be YES or NO')
            cost = shares * price
            events.append((t, 0, fid, -cost-fee, cost, -fee))
            if e.get('settled_at') is not None:
                st = _time(e['settled_at'])
                if mid not in outcomes or st < outcomes[mid][0] or st < t:
                    raise ValueError('settlement requires prior fill and resolution')
                sf = _number(e['settlement_fee_usdc'], 'settlement_fee_usdc')
                won = outcomes[mid][1] == (1 if e['side'] == 'YES' else 0)
                payout = shares if won else 0.
                events.append((st, 1, fid, payout-sf, -cost, payout-cost-sf))
            elif 'settlement_fee_usdc' in e:
                raise ValueError('settlement fee without settlement timestamp')
        executions[fid] = (t, status, st)
    scored = []
    for fid, (mid, t, p, baseline) in forecasts.items():
        if t > cutoff:
            continue
        counts['forecasts'] += 1
        if mid in outcomes and outcomes[mid][0] <= cutoff:
            scored.append((p, baseline, outcomes[mid][1]))
        e = executions.get(fid)
        if e is None or e[0] > cutoff:
            counts['execution_unknown'] += 1
        elif e[1] == 'unfilled':
            counts['unfilled'] += 1
        elif e[2] is not None and e[2] <= cutoff:
            counts['settled'] += 1
        else:
            counts['filled_unsettled'] += 1
    counts['scored'] = len(scored)
    scores = {'n': len(scored), 'brier': None, 'logloss': None,
              'market_brier': None, 'market_logloss': None}
    def loss(p, y):
        p = min(1-1e-15, max(1e-15, p))
        return -math.log(p if y else 1-p)
    if scored:
        n = len(scored)
        scores.update(brier=sum((p-y)**2 for p, _, y in scored)/n,
                      market_brier=sum((b-y)**2 for _, b, y in scored)/n,
                      logloss=sum(loss(p, y) for p, _, y in scored)/n,
                      market_logloss=sum(loss(b, y) for _, b, y in scored)/n)
    cash, peak = initial_cash, initial_cash
    occupied = peak_occupied = pnl = dd = dd_pct = capital_seconds = 0.
    previous = None
    for t, _, _, cash_change, cost_change, realized in sorted(events):
        if t > cutoff:
            continue
        if previous is not None:
            capital_seconds += occupied * (t-previous).total_seconds()
        previous = t
        cash += cash_change
        occupied += cost_change
        pnl += realized
        if not all(math.isfinite(v) for v in (cash, occupied, pnl, capital_seconds)):
            raise ValueError('accounting numeric overflow')
        if cash < -1e-9:
            raise ValueError('insufficient cash for recorded executions/fees')
        peak_occupied = max(peak_occupied, occupied)
        peak = max(peak, cash)
        dd = max(dd, peak-cash)
        dd_pct = max(dd_pct, (peak-cash)/peak)
    if previous is not None:
        capital_seconds += occupied * (cutoff-previous).total_seconds()
    return {'as_of': cutoff.isoformat(), 'counts': counts, 'scores': scores,
            'accounting': {'initial_cash_usdc': initial_cash, 'cash_usdc': cash,
                'net_realized_pnl_usdc': pnl, 'capital_occupied_usdc': occupied,
                'peak_capital_occupied_usdc': peak_occupied,
                'capital_occupied_usdc_days': capital_seconds/86400,
                'max_drawdown_zero_open_value_usdc': dd,
                'max_drawdown_zero_open_value_fraction': dd_pct},
            'limitations': ['User-supplied provenance is not verified; not profitability proof.',
                'Unsettled positions valued at ZERO for drawdown, not market value.',
                'Unknown executions are excluded; missing data can bias all results.',
                'Forecast-weighted scores; repeated markets are not independent trials.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('export', type=Path)
    parser.add_argument('--as-of', required=True)
    parser.add_argument('--initial-cash', type=float, default=1000.)
    args = parser.parse_args()
    try:
        data = json.loads(args.export.read_text(encoding='utf-8'))
        report = replay(data, as_of=args.as_of, initial_cash=args.initial_cash)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.exit(2, f'Invalid export: {exc}\n')


if __name__ == '__main__':
    main()
