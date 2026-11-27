"""Offline evidence tests: synthetic fixtures, no real .env or network access."""
import hashlib
import json
from unittest.mock import Mock, call

import pytest

from scripts import export_account_evidence as exporter


@pytest.fixture
def state(tmp_path):
    directory = tmp_path / "logs"
    directory.mkdir()
    (directory / "order_archive.json").write_text(json.dumps({
        "maker-1": {"order_id": "maker-1", "market_id": "market"},
        "missing": {"order_id": "missing", "market_id": "market"},
    }))
    (directory / "trade_history.json").write_text(json.dumps([
        {"order_id": "taker-1", "trade_ids": ["trade-1"], "transaction_hash": "0xabc",
         "realized_pnl": 123, "fees_usdc": None},
        {"market_id": "market", "realized_pnl": 456},
    ]))
    return directory


def test_export_raw_mapping_hashes_and_no_source_writes(state, tmp_path):
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in state.iterdir()}
    trades = [{"id": "trade-1", "taker_order_id": "taker-1", "transaction_hash": "0xabc",
               "maker_orders": [{"order_id": "maker-1", "fee_rate_bps": "200"}],
               "fee_rate_bps": "200", "match_time": "1700000000", "status": "CONFIRMED"}]
    client = Mock(spec=["get_trades"])
    client.get_trades.return_value = trades
    out = tmp_path / "evidence"
    metadata = exporter.export_evidence(client, "0xwallet", out, state)
    client.get_trades.assert_called_once_with()
    assert client.mock_calls == [call.get_trades()]
    assert json.loads((out / "trades_raw.json").read_text()) == trades
    assert json.loads((out / "local_trade_history.json").read_text())[0]["fees_usdc"] is None
    mapping = json.loads((out / "local_mapping.json").read_text())
    assert mapping[0]["matches"][0]["matched_identifiers"] == {"order_id": ["maker-1"]}
    assert mapping[1]["status"] == "unmatched"
    assert mapping[2]["matches"][0]["matched_identifiers"] == {
        "order_id": ["taker-1"], "trade_id": ["trade-1"], "transaction_hash": ["0xabc"]}
    assert mapping[3]["status"] == "unmatched"  # market_id alone is not execution proof
    assert metadata["wallet"] == "0xwallet"
    for field in ("started_at_utc", "fetched_at_utc", "completed_at_utc"):
        assert metadata[field].endswith("+00:00")
    for name, info in metadata["files"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == info["sha256"]
    for name, (raw, mtime) in before.items():
        assert (state / name).read_bytes() == raw
        assert (state / name).stat().st_mtime_ns == mtime
        assert metadata["local_sources"][name]["source_sha256"] == hashlib.sha256(raw).hexdigest()
    assert "NOT a fee amount" in " ".join(metadata["warnings"])
    assert "No net profit" in " ".join(metadata["warnings"])
    assert "net_pnl" not in metadata


def test_existing_credentials_only(monkeypatch):
    import py_clob_client_v2 as sdk
    values = {name: "synthetic-" + name for name in exporter.SECRET_NAMES}
    values["POLYMARKET_WALLET_ADDRESS"] = "0xsynthetic"
    loader = Mock(return_value=values)
    monkeypatch.setattr(exporter, "dotenv_values", loader)
    constructor = Mock()
    monkeypatch.setattr(sdk, "ClobClient", constructor)
    client, wallet, secrets = exporter.build_client("unused-test-env")
    loader.assert_called_once_with("unused-test-env", interpolate=False)
    kwargs = constructor.call_args.kwargs
    assert kwargs["creds"].api_key == values["POLYMARKET_API_KEY"]
    assert kwargs["creds"].api_secret == values["POLYMARKET_API_SECRET"]
    assert kwargs["creds"].api_passphrase == values["POLYMARKET_API_PASSPHRASE"]
    assert kwargs["key"] == values["POLYMARKET_PRIVATE_KEY"]
    assert kwargs["funder"] == wallet == "0xsynthetic"
    assert kwargs["chain_id"] == 137 and kwargs["signature_type"] == 0
    assert client.mock_calls == []  # no derive/create API, balance sync, or any remote call
    assert set(secrets) == {values[n] for n in exporter.SECRET_NAMES}


def test_sdk_default_pagination_is_not_truncated(monkeypatch, state, tmp_path):
    from py_clob_client_v2 import ClobClient
    from py_clob_client_v2.constants import END_CURSOR

    # Exercise installed SDK pagination with transport/auth mocked, never network.
    client = ClobClient(host=exporter.HOST, chain_id=137)
    monkeypatch.setattr(client, "_l2_headers", Mock(return_value={}))
    transport = Mock(side_effect=[
        {"data": [{"id": "page-one"}], "next_cursor": "second-page"},
        {"data": [{"id": "page-two"}], "next_cursor": END_CURSOR},
    ])
    monkeypatch.setattr(client, "_get", transport)
    result = exporter.export_evidence(client, "wallet", tmp_path / "evidence", state)
    assert result["trade_count"] == 2
    assert transport.call_count == 2
    assert transport.call_args_list[1].kwargs["params"]["next_cursor"] == "second-page"


def test_missing_credentials_fail_closed(monkeypatch):
    import py_clob_client_v2 as sdk
    monkeypatch.setattr(exporter, "dotenv_values", Mock(return_value={}))
    constructor = Mock()
    monkeypatch.setattr(sdk, "ClobClient", constructor)
    with pytest.raises(ValueError, match="credentials missing"):
        exporter.build_client("unused")
    constructor.assert_not_called()


def test_owner_credentials_redacted_without_mutating_response(state, tmp_path):
    secret = 'synthetic-secret-with-quote"\n'
    trades = [{"id": "trade", "owner": secret, "maker_orders": [{"owner": secret}]}]
    client = Mock(spec=["get_trades"])
    client.get_trades.return_value = trades
    metadata = exporter.export_evidence(client, "0xwallet", tmp_path / "evidence", state, (secret,))
    raw = json.loads((tmp_path / "evidence/trades_raw.json").read_text())
    assert raw[0]["owner"] == "[REDACTED_CREDENTIAL]"
    assert raw[0]["maker_orders"][0]["owner"] == "[REDACTED_CREDENTIAL]"
    assert metadata["credential_redactions"] == 2
    assert trades[0]["owner"] == secret


@pytest.mark.parametrize("destination", ["logs", "logs/evidence", "."])
def test_output_must_be_independent(state, tmp_path, destination):
    client = Mock(spec=["get_trades"])
    with pytest.raises(ValueError):
        exporter.export_evidence(client, "wallet", tmp_path / destination, state)
    client.get_trades.assert_not_called()


def test_symlink_into_state_rejected(state, tmp_path):
    (tmp_path / "alias").symlink_to(state, target_is_directory=True)
    with pytest.raises(ValueError):
        exporter.export_evidence(Mock(), "wallet", tmp_path / "alias/new", state)


def test_existing_output_not_overwritten(state, tmp_path):
    out = tmp_path / "evidence"
    out.mkdir()
    (out / "keep").write_text("sentinel")
    with pytest.raises(ValueError):
        exporter.export_evidence(Mock(), "wallet", out, state)
    assert (out / "keep").read_text() == "sentinel"


@pytest.mark.parametrize("response", [{"data": []}, None, [1]])
def test_unknown_remote_shape_does_not_write(state, tmp_path, response):
    client = Mock(spec=["get_trades"])
    client.get_trades.return_value = response
    with pytest.raises(ValueError):
        exporter.export_evidence(client, "wallet", tmp_path / "evidence", state)
    assert not (tmp_path / "evidence").exists()


def test_missing_sources_reported(tmp_path):
    client = Mock(spec=["get_trades"])
    client.get_trades.return_value = []
    meta = exporter.export_evidence(client, "wallet", tmp_path / "evidence", tmp_path / "missing")
    assert meta["trade_count"] == 0
    assert all(info["status"] == "missing" for info in meta["local_sources"].values())


@pytest.mark.parametrize("bad_data", ["broken", "[]", '{"id": null}'])
def test_invalid_local_source_fails_before_network(state, tmp_path, bad_data):
    (state / "order_archive.json").write_text(bad_data)
    client = Mock(spec=["get_trades"])
    with pytest.raises(ValueError):
        exporter.export_evidence(client, "wallet", tmp_path / "evidence", state)
    client.get_trades.assert_not_called()
    assert not (tmp_path / "evidence").exists()


def test_cli_suppresses_sensitive_sdk_errors(monkeypatch, state, tmp_path, capsys):
    secret = "test-secret-never-print"
    client = Mock(spec=["get_trades"])
    def failure():
        print(secret)
        raise RuntimeError(secret)
    client.get_trades.side_effect = failure
    monkeypatch.setattr(exporter, "build_client", Mock(return_value=(client, "wallet", (secret,))))
    code = exporter.main(["--env-file", "unused", "--output-dir", str(tmp_path / "evidence"),
                          "--state-dir", str(state)])
    captured = capsys.readouterr()
    assert code == 1
    assert secret not in captured.out + captured.err
    assert "failed" in captured.err
    assert not (tmp_path / "evidence").exists()


def test_cli_success_default_state(monkeypatch, state, tmp_path, capsys):
    client = Mock(spec=["get_trades"])
    client.get_trades.return_value = []
    monkeypatch.setattr(exporter, "ROOT", tmp_path)
    monkeypatch.setattr(exporter, "build_client", Mock(return_value=(client, "wallet", ())))
    code = exporter.main(["--env-file", "unused", "--output-dir", str(tmp_path / "evidence")])
    assert code == 0
    assert "not a net-return report" in capsys.readouterr().out
    assert (tmp_path / "evidence/local_order_archive.json").exists()
