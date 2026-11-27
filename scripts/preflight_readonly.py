"""Read-only live preflight: no trader construction, order submission or cancellation.
Usage: python scripts/preflight_readonly.py --env-file PATH --state-dir PATH
Only reads authenticated order inventory, collateral and token balances.
"""
import argparse
import json
import os
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dotenv import load_dotenv
from src.execution.clob_executor import CLOBExecutor

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--env-file', required=True)
    p.add_argument('--state-dir', required=True)
    a=p.parse_args(); load_dotenv(a.env_file, override=True)
    e=CLOBExecutor(private_key=os.getenv('POLYMARKET_PRIVATE_KEY',''),
        api_key=os.getenv('POLYMARKET_API_KEY',''),api_secret=os.getenv('POLYMARKET_API_SECRET',''),
        api_passphrase=os.getenv('POLYMARKET_API_PASSPHRASE',''),
        wallet_address=os.getenv('POLYMARKET_WALLET_ADDRESS',''),dry_run=False)
    from py_clob_client_v2 import ClobClient, ApiCreds
    creds=ApiCreds(api_key=e.api_key, api_secret=e.api_secret, api_passphrase=e.api_passphrase)
    e._clob_client=ClobClient(host=e.clob_url, chain_id=137, key=e.private_key,
        creds=creds, signature_type=0, funder=e.wallet_address)
    orders=e._clob_client.get_open_orders()
    if not isinstance(orders,list): raise RuntimeError('Unknown remote inventory shape')
    positions=json.loads((Path(a.state_dir)/'positions_state.json').read_text())
    if isinstance(positions,dict): positions=list(positions.values())
    output={'remote_open_orders':len(orders),'spendable_collateral':e._onchain_usdc_balance(fail_closed=False),'positions':[]}
    output['collateral_verified'] = output['spendable_collateral'] is not None
    for pos in positions:
        observed=e._onchain_token_balance(pos['token_id'])
        output['positions'].append({'market_id':pos['market_id'],'local_size':pos['size'],'chain_size':observed,
            'matched':observed is not None and abs(observed-pos['size'])<=.01})
    print(json.dumps(output,indent=2))

if __name__=='__main__': main()
