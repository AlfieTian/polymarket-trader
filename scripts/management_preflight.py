"""Read-only per-position market/exit readiness, without Trader construction.
No transaction client is constructed; public market/book calls only.
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.polymarket_client import PolymarketClient

async def inspect(state_dir):
    positions=json.loads((Path(state_dir)/'positions_state.json').read_text())
    client=PolymarketClient(dry_run=True)
    client.mock=False  # Public REST data needs no credentials; never synthesize fallback.
    results=[]
    try:
        for p in positions:
            row={'market_id':p['market_id'],'size':p['size']}
            try:
                market=await asyncio.wait_for(client.get_market(p['market_id']),15)
                if market is None:
                    market=await asyncio.wait_for(client.get_market_by_token(p['token_id']),15)
                book=await asyncio.wait_for(client.get_orderbook(p['token_id']),15)
                row.update(market_found=market is not None,
                           end_date=getattr(market,'end_date',None),
                           yes_price=getattr(market,'yes_price',None),
                           best_bid=max((float(b.price) for b in book.bids),default=None),
                           bid_levels=len(book.bids))
            except Exception as exc:
                row['error_type']=type(exc).__name__
            results.append(row)
    finally:
        await client.close()
    return results

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state-dir',default='logs')
    args=parser.parse_args()
    print(json.dumps(asyncio.run(inspect(args.state_dir)),indent=2))
