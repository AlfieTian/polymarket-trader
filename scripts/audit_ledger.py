"""Read-only local ledger audit. Never reconciles or alters historical records.
Usage: python scripts/audit_ledger.py --state-dir logs
Output distinguishes legacy/inferred from execution-verified records.
"""
import argparse
import json
from pathlib import Path
from collections import Counter

def audit(directory):
    p = Path(directory)
    history = json.loads((p/'trade_history.json').read_text()) if (p/'trade_history.json').exists() else []
    verified = [r for r in history if r.get('verification') == 'verified' and (r.get('trade_ids') or r.get('transaction_hash')) and r.get('fees_usdc') is not None]
    unverified = [r for r in history if r not in verified]
    return {
        'records': len(history), 'execution_verified_records': len(verified),
        'legacy_or_unverified_records': len(unverified),
        'ledger_pnl_not_account_return': round(sum(float(r.get('realized_pnl',0)) for r in history), 6),
        'verified_pnl': round(sum(float(r.get('realized_pnl',0)) for r in verified), 6),
        'exit_reasons': dict(Counter(r.get('exit_reason','unknown') for r in history)),
        'warning': 'Legacy records are not retroactively verified. Reconstruct from exchange fills and chain receipts before calibration.'
    }

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state-dir',default='logs')
    args=parser.parse_args()
    print(json.dumps(audit(args.state_dir),ensure_ascii=False,indent=2))
