"""Read-only authenticated trade evidence export (no ledger/PnL reconciliation).

Run explicitly: uv run python scripts/export_account_evidence.py --env-file PATH
--output-dir NEW_DIRECTORY [--state-dir PATH]. Importing this module does no I/O.
The default local state directory is the repository's logs directory.
"""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import io
import json
import logging
from pathlib import Path
import sys

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
HOST = "https://clob.polymarket.com"
SECRET_NAMES = ("POLYMARKET_PRIVATE_KEY", "POLYMARKET_API_KEY",
                "POLYMARKET_API_SECRET", "POLYMARKET_API_PASSPHRASE")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def build_client(env_file):
    """Use ONLY existing credentials; do not instantiate executor/trader objects."""
    from py_clob_client_v2 import ApiCreds, ClobClient

    # No os.environ mutation, implicit .env search, or interpolation of ambient secrets.
    values = dotenv_values(env_file, interpolate=False)
    names = (*SECRET_NAMES, "POLYMARKET_WALLET_ADDRESS")
    if any(not values.get(name) for name in names):
        raise ValueError("Required account credentials missing")
    creds = ApiCreds(api_key=values[SECRET_NAMES[1]],
                     api_secret=values[SECRET_NAMES[2]],
                     api_passphrase=values[SECRET_NAMES[3]])
    client = ClobClient(host=HOST, chain_id=137, key=values[SECRET_NAMES[0]],
                        creds=creds, signature_type=0,
                        funder=values["POLYMARKET_WALLET_ADDRESS"])
    return client, values["POLYMARKET_WALLET_ADDRESS"], tuple(values[n] for n in SECRET_NAMES)


def _identifiers(record, archive_key=None):
    """Only exact execution identifiers; never fuzzy market/price/time matches."""
    ids = {"order_id": set(), "trade_id": set(), "transaction_hash": set()}
    for key in (archive_key, record.get("order_id"), record.get("taker_order_id")):
        if isinstance(key, str) and key:
            ids["order_id"].add(key)
    for maker in record.get("maker_orders") or []:
        if isinstance(maker, dict) and maker.get("order_id"):
            ids["order_id"].add(maker["order_id"])
    for key in record.get("trade_ids") or []:
        if isinstance(key, str) and key:
            ids["trade_id"].add(key)
    if record.get("transaction_hash"):
        ids["transaction_hash"].add(record["transaction_hash"])
    return ids


def map_records(trades, archive, history):
    remote = []
    for trade in trades:
        ids = _identifiers(trade)
        if isinstance(trade.get("id"), str) and trade["id"]:
            ids["trade_id"].add(trade["id"])
        remote.append(ids)
    rows = []
    records = [("order_archive.json", key, rec) for key, rec in archive.items()]
    records += [("trade_history.json", index, rec) for index, rec in enumerate(history)]
    for source, key, rec in records:
        ids = _identifiers(rec, key if source == "order_archive.json" else None)
        matches = []
        for index, other in enumerate(remote):
            shared = {kind: sorted(values & other[kind]) for kind, values in ids.items()
                      if values & other[kind]}
            if shared:
                matches.append({"trade_index": index, "trade_id": trades[index].get("id"),
                                "matched_identifiers": shared})
        rows.append({"source": source, "record_key": key, "matches": matches,
                     "status": "identifier_match_only" if matches else "unmatched"})
    return rows


def validate_output(output_dir, state_dir):
    output = Path(output_dir).resolve()
    for protected in (Path(state_dir).resolve(), (ROOT / "logs").resolve()):
        if output == protected or output.is_relative_to(protected) or protected.is_relative_to(output):
            raise ValueError("Evidence directory must be independent of local state/logs")
    if output.exists():
        raise ValueError("Evidence directory must not already exist")
    return output


def export_evidence(client, wallet, output_dir, state_dir=None, secrets=()):
    """Only remote operation: get_trades() with SDK default full pagination.

    Raw records retain all fields except exact credential values, which may occur
    in the API's owner fields. No fees, balances, or net return are inferred.
    """
    state = Path(state_dir) if state_dir is not None else ROOT / "logs"
    output = validate_output(output_dir, state)
    started = utc_now()
    sources, parsed, payloads = {}, {}, {}
    for name, expected, empty in (("order_archive.json", dict, {}),
                                  ("trade_history.json", list, [])):
        path = state / name
        if not path.exists():
            sources[name] = {"status": "missing"}
            parsed[name] = empty
            continue
        raw = path.read_bytes()
        value = json.loads(raw)
        records = value.values() if isinstance(value, dict) else value
        if not isinstance(value, expected) or not all(isinstance(r, dict) for r in records):
            raise ValueError("Unsupported local evidence shape")
        parsed[name] = value
        payloads["local_" + name] = value
        sources[name] = {"status": "present", "source_sha256": hashlib.sha256(raw).hexdigest(),
                         "source_mtime_ns": path.stat().st_mtime_ns,
                         "snapshot_at_utc": utc_now(), "records": len(value)}
    trades = client.get_trades()  # Do not set only_first_page=True or filter to a market.
    if not isinstance(trades, list) or not all(isinstance(t, dict) for t in trades):
        raise ValueError("Unsupported authenticated trade response")
    fetched = utc_now()
    payloads["trades_raw.json"] = trades
    payloads["local_mapping.json"] = map_records(
        trades, parsed["order_archive.json"], parsed["trade_history.json"])
    redactions = 0

    def encode(value):
        nonlocal redactions
        # Replace within string values before JSON encoding (handles quotes/newlines).
        def clean(item):
            nonlocal redactions
            if isinstance(item, str):
                for secret in sorted(set(filter(None, secrets)), key=len, reverse=True):
                    redactions += item.count(secret)
                    item = item.replace(secret, "[REDACTED_CREDENTIAL]")
                return item
            if isinstance(item, list):
                return [clean(x) for x in item]
            if isinstance(item, dict):
                return {clean(k): clean(v) for k, v in item.items()}
            return item
        return (json.dumps(clean(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()

    encoded = {name: encode(value) for name, value in payloads.items()}
    metadata = {
        "schema_version": 1, "started_at_utc": started, "fetched_at_utc": fetched,
        "completed_at_utc": utc_now(), "wallet": wallet, "host": HOST, "chain_id": 137,
        "signature_type": 0, "trade_count": len(trades), "local_sources": sources,
        "retrieval": "authenticated ClobClient.get_trades() with SDK default pagination",
        "scope": "API-returned CLOB history only; not a complete on-chain account ledger",
        "credential_redactions": redactions,
        "warnings": [
            "fee_rate / fee_rate_bps is a rate, NOT a fee amount; actual fees remain unknown.",
            "No net profit, net return, or verified PnL is computed or asserted.",
            "Local PnL fields are unverified source claims, not account returns.",
            "Identifier matches are references only, not proof of settlement or ownership.",
            "Local files and remote pagination are not a single atomic account snapshot.",
            "Raw records preserve fields except credential values (including API owner keys).",
        ],
        "files": {name: {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
                  for name, data in encoded.items()},
    }
    encoded["metadata.json"] = encode(metadata)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    for name, data in encoded.items():
        with (output / name).open("xb") as stream:
            stream.write(data)
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--state-dir", default=str(ROOT / "logs"))
    args = parser.parse_args(argv)
    previous = logging.root.manager.disable
    try:
        # SDK/transport failures must never expose request headers or credentials.
        logging.disable(logging.CRITICAL)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            validate_output(args.output_dir, args.state_dir)
            client, wallet, secrets = build_client(args.env_file)
            export_evidence(client, wallet, args.output_dir, args.state_dir, secrets)
    except Exception:
        print("Evidence export failed; no trading actions performed. Details suppressed to protect credentials.",
              file=sys.stderr)
        return 1
    finally:
        logging.disable(previous)
    print("Read-only evidence export complete. This is not a net-return report.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
