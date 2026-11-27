"""Read-only tuning readiness. Does not suggest or apply parameters."""
import argparse
import json
from pathlib import Path
import math


def audit(rows):
    verified=[]
    for r in rows:
        if (r.get('verification')=='verified' and (r.get('trade_ids') or r.get('transaction_hash'))
                and isinstance(r.get('fees_usdc'),(int,float)) and not isinstance(r.get('fees_usdc'),bool)
                and math.isfinite(r['fees_usdc']) and r['fees_usdc']>=0
                and isinstance(r.get('realized_pnl'),(int,float)) and math.isfinite(r['realized_pnl'])):
            verified.append(r)
    return {'total_records':len(rows),'verified_records':len(verified),
            'auto_tune_ready':False,
            'blockers':['No validated out-of-sample parameter-selection policy is implemented.',
                        'Verified PnL alone is not evidence that changing parameters improves returns.'],
            'parameters_modified':False}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--history',type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(audit(json.loads(a.history.read_text())),indent=2))
