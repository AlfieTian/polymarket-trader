"""SYNTHETIC fixtures for accounting/validation unit tests, NOT historical evidence."""
import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.replay_forecasts import replay


def fixture():
    """Tiny explicitly synthetic export; no real market history implied."""
    return {
        "forecasts": [{"forecast_id": "f1", "market_id": "m1",
                       "forecast_at": "2026-01-01T00:00:00Z",
                       "information_at": "2025-12-31T23:59:00Z",
                       "market_price_at": "2026-01-01T00:00:00Z",
                       "p_yes": .8, "market_p_yes": .5}],
        "outcomes": [{"market_id": "m1", "resolved_at": "2026-01-02T00:00:00Z", "yes": 1}],
        "executions": [{"forecast_id": "f1", "status": "filled", "side": "YES",
                        "execution_at": "2026-01-01T00:01:00Z",
                        "quote_at": "2026-01-01T00:00:00Z", "quote_price": .5,
                        "shares": 10, "fill_price": .6, "fee_usdc": .1,
                        "settled_at": "2026-01-03T00:00:00Z", "settlement_fee_usdc": .2}]
    }


def run(data=None, as_of="2026-01-04T00:00:00Z", initial_cash=100):
    return replay(fixture() if data is None else data, as_of=as_of, initial_cash=initial_cash)


def test_scores_and_cash_use_actual_fill_not_quote():
    r = run()
    assert r["scores"]["brier"] == pytest.approx(.04)
    assert r["scores"]["market_brier"] == .25
    assert r["scores"]["logloss"] < r["scores"]["market_logloss"]
    assert r["accounting"]["net_realized_pnl_usdc"] == pytest.approx(3.7)
    assert r["accounting"]["cash_usdc"] == pytest.approx(103.7)
    assert r["accounting"]["peak_capital_occupied_usdc"] == 6
    assert r["accounting"]["max_drawdown_zero_open_value_usdc"] == pytest.approx(6.1)


def test_resolved_does_not_mean_paid_and_future_outcome_not_scored():
    r = run(as_of="2026-01-02T12:00:00Z")
    assert r["counts"]["filled_unsettled"] == 1
    assert r["accounting"]["cash_usdc"] == pytest.approx(93.9)
    assert r["accounting"]["capital_occupied_usdc"] == 6
    assert r["accounting"]["net_realized_pnl_usdc"] == pytest.approx(-.1)
    assert run(as_of="2026-01-01T12:00:00Z")["scores"]["n"] == 0


def test_missing_and_unfilled_not_assumed_trades():
    d = fixture()
    d["executions"] = []
    assert run(d)["counts"]["execution_unknown"] == 1
    d["executions"] = [{"forecast_id": "f1", "status": "unfilled",
                        "execution_at": "2026-01-01T00:01:00Z",
                        "quote_at": "2026-01-01T00:00:00Z", "quote_price": .5,
                        "fee_usdc": .05}]
    r = run(d)
    assert r["counts"]["unfilled"] == 1
    assert r["accounting"]["net_realized_pnl_usdc"] == -.05


@pytest.mark.parametrize("mutation", [
    lambda d: d["forecasts"].append(copy.deepcopy(d["forecasts"][0])),
    lambda d: d["forecasts"].append(dict(d["forecasts"][0], forecast_id="another")),
    lambda d: d["executions"].append(copy.deepcopy(d["executions"][0])),
    lambda d: d["outcomes"].append(copy.deepcopy(d["outcomes"][0])),
    lambda d: d["forecasts"][0].update(information_at="2026-01-01T00:00:01Z"),
    lambda d: d["forecasts"][0].update(market_price_at="2026-01-02T00:00:00Z"),
    lambda d: d["forecasts"][0].update(forecast_at="2026-01-02T00:00:00Z"),
    lambda d: d["forecasts"][0].update(p_yes=float("nan")),
    lambda d: d["forecasts"][0].update(forecast_at="2026-01-01"),
    lambda d: d["executions"][0].update(execution_at="2025-12-31T00:00:00Z"),
    lambda d: d["executions"][0].update(quote_at="2026-01-01T00:02:00Z"),
    lambda d: d["executions"][0].update(settled_at="2026-01-01T01:00:00Z"),
    lambda d: d["executions"][0].update(forecast_id="unknown"),
    lambda d: d["executions"][0].update(fee_usdc=-1),
    lambda d: d["executions"][0].pop("fee_usdc"),
    lambda d: d["executions"][0].update(shares=0),
    lambda d: d["outcomes"][0].update(yes=.5),
])
def test_reject_invalid_or_leaky_exports(mutation):
    d = fixture()
    mutation(d)
    with pytest.raises(ValueError):
        run(d)


def test_insufficient_cash_rejected_not_invented():
    with pytest.raises(ValueError, match="cash"):
        run(initial_cash=5)


def test_no_side_and_zero_probability_logloss():
    d = fixture()
    d["executions"][0]["side"] = "NO"
    d["forecasts"][0]["p_yes"] = 0
    r = run(d)
    assert r["accounting"]["net_realized_pnl_usdc"] == pytest.approx(-6.3)
    assert r["scores"]["logloss"] > 30


def test_capital_time_and_order_independence():
    d = fixture()
    f2 = dict(d['forecasts'][0], forecast_id='f2', market_id='m2')
    d['forecasts'].append(f2)
    d['outcomes'].append(dict(d['outcomes'][0], market_id='m2', yes=0))
    d['executions'].append(dict(d['executions'][0], forecast_id='f2'))
    r = run(d)
    assert r['accounting']['peak_capital_occupied_usdc'] == 12
    assert r['accounting']['capital_occupied_usdc_days'] == pytest.approx(12 * (2 - 1/1440))
    assert r['accounting']['net_realized_pnl_usdc'] == pytest.approx(-2.6)
    for rows in d.values():
        rows.reverse()
    assert run(d) == r
    with pytest.raises(ValueError, match='cash'):
        run(d, initial_cash=10)


def test_unresolved_fill_and_empty_scores():
    d = fixture()
    d['outcomes'] = []
    d['executions'][0].pop('settled_at')
    d['executions'][0].pop('settlement_fee_usdc')
    r = run(d)
    assert r['scores']['brier'] is None
    assert r['counts']['filled_unsettled'] == 1
    assert r['accounting']['capital_occupied_usdc'] == 6
    assert run({'forecasts': [], 'outcomes': [], 'executions': []})['scores']['n'] == 0


def test_cli_offline(tmp_path):
    path = tmp_path / "synthetic_unit_test_only.json"
    path.write_text(json.dumps(fixture()))
    script = Path(__file__).resolve().parents[1] / "scripts" / "replay_forecasts.py"
    p = subprocess.run([sys.executable, str(script), str(path), "--as-of",
                        "2026-01-04T00:00:00Z", "--initial-cash", "100"],
                       text=True, capture_output=True, check=True)
    assert json.loads(p.stdout)["counts"]["settled"] == 1
