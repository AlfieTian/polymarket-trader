"""Read-only CLOB fill recovery; no credentials or client construction here.

``expected_size`` is the cumulative matched quantity to reconcile (normally
get_order's size_matched), NOT the original order size. None means evidence is
missing, contradictory, malformed, failed, or quantity does not reconcile.
MATCHED/MINED records are provisional, never confirmed settlement. Consumers
must check ``confirmed`` before booking settled inventory. Fees are unknown:
CLOB fee_rate_bps is not an actual fee amount and must not be treated as one.
"""
from decimal import Decimal, InvalidOperation
import math


def _number(value):
    if value is None or isinstance(value, bool):
        raise ValueError("missing number")
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("invalid number") from exc
    if not number.is_finite():
        raise ValueError("nonfinite number")
    return number


def _side(value):
    return str(getattr(value, "value", value)).upper()


def _leg(order_id, side, token_id, trade):
    makers = trade.get("maker_orders", [])
    if not isinstance(makers, list) or any(not isinstance(m, dict) for m in makers):
        raise ValueError("invalid maker list")
    matching = [m for m in makers if m.get("order_id") == order_id]
    taker = trade.get("taker_order_id") == order_id
    if not taker and not matching:
        return None
    if len(matching) > 1 or (taker and matching):
        raise ValueError("ambiguous role")
    leg = trade if taker else matching[0]
    role = "taker" if taker else "maker"
    if str(leg.get("asset_id", "")) != token_id:
        raise ValueError("wrong token")
    leg_side = _side(leg.get("side", ""))
    # Older maker payloads omit side. Opposite-side inference is safe only
    # for SAME-token trades, not complementary-token mint/merge matches.
    if not taker and not leg_side and str(trade.get("asset_id", "")) == token_id:
        leg_side = {"BUY": "SELL", "SELL": "BUY"}.get(_side(trade.get("side")), "")
    if leg_side != side:
        raise ValueError("wrong/unknown side")
    size = _number(leg.get("size" if taker else "matched_amount"))
    price = _number(leg.get("price"))
    if size <= 0 or not 0 < price <= 1:
        raise ValueError("invalid execution")
    return role, size, price


def aggregate_order_fills(order_id, side, token_id, expected_size, trades):
    """Return reconciled gross fills with provenance, or fail closed with None.

    Deduplicate by trade ID. Same-ID economic conflicts are rejected; status
    snapshots may advance MATCHED -> MINED -> CONFIRMED. FAILED, RETRYING and
    unknown statuses cannot contribute, even when another snapshot confirms.
    Unrelated orders are ignored; a matching order with wrong token is rejected.
    Returned fee/fee_usdc are deliberately None, including zero-rate records.
    """
    try:
        side, token_id = _side(side), str(token_id)
        expected = _number(expected_size)
        if not isinstance(order_id, str) or not order_id or side not in {"BUY", "SELL"}:
            return None
        if not token_id or expected <= 0 or not isinstance(trades, (list, tuple)):
            return None
        unique = {}
        rank = {"MATCHED": 0, "MINED": 1, "CONFIRMED": 2}
        for trade in trades:
            if not isinstance(trade, dict):
                return None
            leg = _leg(order_id, side, token_id, trade)
            if leg is None:
                continue
            trade_id = trade.get("id")
            status = str(trade.get("status", "")).upper()
            if not isinstance(trade_id, str) or not trade_id or status not in rank:
                return None
            if trade_id in unique:
                old_leg, old_status = unique[trade_id]
                if old_leg != leg:
                    return None
                status = max((old_status, status), key=rank.get)
            unique[trade_id] = (leg, status)
        total = sum((leg[1] for leg, _ in unique.values()), Decimal(0))
        # Decimal equality intentionally avoids forgiving missing micro-fills.
        if not unique or total != expected:
            return None
        notional = sum((leg[1] * leg[2] for leg, _ in unique.values()), Decimal(0))
        confirmed_size = sum((leg[1] for leg, status in unique.values()
                              if status == "CONFIRMED"), Decimal(0))
        confirmed = confirmed_size == total
        numbers = [float(total), float(notional), float(notional / total), float(confirmed_size)]
        if not all(math.isfinite(n) for n in numbers):
            return None
        return {
            "order_id": order_id, "side": side, "token_id": token_id,
            "filled_size": numbers[0], "filled_avg_price": numbers[2],
            "vwap": numbers[2], "notional": numbers[1],
            "confirmed": confirmed, "confirmed_size": numbers[3],
            "confirmation_status": "CONFIRMED" if confirmed else "UNCONFIRMED",
            "fee": None, "fee_usdc": None, "fee_known": False,
            "provenance": {
                "source": "clob.get_trades", "expected_size": str(expected),
                "quantity_reconciled": True, "price_basis": "order-specific execution legs",
                "fee_source": "unknown: fee_rate_bps is not a settled fee amount",
                "trades": [{"trade_id": tid, "role": leg[0], "size": str(leg[1]),
                            "price": str(leg[2]), "status": status}
                           for tid, (leg, status) in sorted(unique.items())],
            },
        }
    except (ValueError, TypeError, ArithmeticError, OverflowError):
        return None


def hydrate_order_fill(client, order_id, order_data, side, token_id, expected_size):
    """Query get_order associate_trades via installed v2 TradeParams(id=...).

    Caller supplies the authenticated client and get_order response; passing
    None for order_data performs get_order. Only read methods are used. v2
    get_trades returns a list and follows all pages by default. Do not filter by
    asset_id: complementary-token maker legs may differ from the taker asset.
    Query/network/schema failures return None, never synthesized fill prices.
    """
    try:
        from py_clob_client_v2.clob_types import TradeParams

        if order_data is None:
            order_data = client.get_order(order_id)
        if not isinstance(order_data, dict) or order_data.get("id") != order_id:
            return None
        if str(order_data.get("asset_id", "")) != str(token_id):
            return None
        if _side(order_data.get("side")) != _side(side):
            return None
        if _number(order_data.get("size_matched")) != _number(expected_size):
            return None
        ids = order_data.get("associate_trades")
        if not isinstance(ids, list) or not ids or any(not isinstance(t, str) or not t for t in ids):
            return None
        records = []
        for trade_id in dict.fromkeys(ids):
            result = client.get_trades(params=TradeParams(id=trade_id))
            if not isinstance(result, list):
                return None
            selected = [t for t in result if isinstance(t, dict) and t.get("id") == trade_id]
            if not selected or any(_leg(order_id, _side(side), str(token_id), t) is None
                                   for t in selected):
                return None
            records.extend(selected)
        fill = aggregate_order_fills(order_id, side, token_id, expected_size, records)
        if fill is not None:
            fill["provenance"].update({
                "source": "clob.get_order.associate_trades+clob.get_trades",
                "associate_trades": list(dict.fromkeys(ids)),
                "order_size_matched": str(order_data["size_matched"]),
            })
        return fill
    except Exception:
        # Recovery is best effort; an unavailable record must never become a
        # fabricated fill. No raw exception logging (SDK exceptions may leak auth).
        return None
