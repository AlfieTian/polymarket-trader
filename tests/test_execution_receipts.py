"""Pure offline receipt parsing; run with unittest to avoid runtime conftest imports."""
import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location('receipts', Path(__file__).resolve().parents[1] / 'scripts/reconcile_execution_receipts.py')
assert SPEC is not None and SPEC.loader is not None
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)
W = '0x' + '11' * 20
O = '0x' + '22' * 20
TX = '0x' + 'ab' * 32

def word(x):
    return f'{x:064x}'

def addr(x):
    return '0x' + x[2:].rjust(64, '0')

def transfer(source, dest, amount, contract=m.PUSD, index=0):
    return dict(address=contract, topics=[m.TRANSFER, addr(source), addr(dest)], data='0x'+word(amount), logIndex=hex(index), transactionHash=TX)

def single(source=W, dest=O, amount=5000000, token=123, index=1):
    return dict(address=m.CTF, topics=[m.SINGLE, addr(O), addr(source), addr(dest)], data='0x'+word(token)+word(amount), logIndex=hex(index), transactionHash=TX)

def receipt(logs, status='0x1'):
    return dict(status=status, transactionHash=TX, blockHash='0x'+'cd'*32, blockNumber='0x10', logs=logs)

class ReceiptTests(unittest.TestCase):
    def test_net_and_inventory(self):
        r=m.parse_receipt(receipt([transfer(O,W,4000000), transfer(W,O,12000,index=2),single()]),W,TX)
        self.assertEqual(r['collateral'][m.PUSD]['net'], '3.988')
        self.assertEqual(r['inventory']['123']['net'], '-5')
    def test_self_transfer_zero(self):
        r=m.parse_receipt(receipt([transfer(W,W,10)]),W,TX)
        self.assertEqual(r['collateral'][m.PUSD]['net'], '0')
    def test_wrong_contract_ignored(self):
        r=m.parse_receipt(receipt([transfer(O,W,4000000,contract=O)]),W,TX)
        self.assertEqual(r['collateral'][m.PUSD]['net'], '0')
    def test_legacy_separate(self):
        r=m.parse_receipt(receipt([transfer(O,W,4000000,contract=m.USDC_E)]),W,TX)
        self.assertEqual(r['collateral'][m.PUSD]['net'], '0')
        self.assertEqual(r['collateral'][m.USDC_E]['net'], '4')
    def test_failed_rejected(self):
        with self.assertRaises(ValueError): m.parse_receipt(receipt([], '0x0'),W,TX)
    def test_hash_mismatch(self):
        with self.assertRaises(ValueError): m.parse_receipt(receipt([]),W,'0x'+'ef'*32)
    def test_duplicate_log_rejected(self):
        with self.assertRaises(ValueError): m.parse_receipt(receipt([transfer(O,W,1),transfer(O,W,1)]),W,TX)
    def test_removed_rejected(self):
        log=transfer(O,W,1); log['removed']=True
        with self.assertRaises(ValueError): m.parse_receipt(receipt([log]),W,TX)
    def test_malformed_rejected(self):
        log=single(); log['data']='0x01'
        with self.assertRaises(ValueError): m.parse_receipt(receipt([log]),W,TX)
    def test_batch(self):
        log=single();log['topics'][0]=m.BATCH
        log['data']='0x'+''.join(word(n) for n in [64,160,2,123,456,2,5000000,2000000])
        r=m.parse_receipt(receipt([log]),W,TX)
        self.assertEqual(r['inventory']['456']['net'],'-2')
    def test_taker_gross(self):
        trade=dict(id='a', taker_order_id='order',side='SELL',asset_id='123',size='5',price='0.8',status='CONFIRMED',transaction_hash=TX)
        r=m.execution_legs([trade,trade], 'order','123')
        self.assertEqual(len(r),1); self.assertEqual(r[0]['gross'],'4')
    def test_maker_own_price_size(self):
        trade=dict(id='a',taker_order_id='other',side='BUY',asset_id='123',size='99',price='0.9',status='CONFIRMED',transaction_hash=TX,maker_orders=[dict(order_id='order',side='SELL',asset_id='123',matched_amount='5',price='0.8')])
        self.assertEqual(m.execution_legs([trade],'order','123')[0]['gross'],'4')
    def test_side_or_token_mismatch(self):
        trade=dict(id='a',taker_order_id='order',side='BUY',asset_id='123',size='5',price='0.8',status='CONFIRMED',transaction_hash=TX)
        with self.assertRaises(ValueError): m.execution_legs([trade],'order','123')
    def test_no_fuzzy_matches(self):
        self.assertEqual(m.execution_legs([dict(id='a',size='5',price='0.8')],'order','123'),[])
    def test_missing_tx_rejected(self):
        t=dict(id='a',taker_order_id='order',side='SELL',asset_id='123',size='5',price='0.8',status='CONFIRMED')
        with self.assertRaises(ValueError): m.execution_legs([t],'order','123')
    def test_batch_bad_offset(self):
        log=single(); log['topics'][0]=m.BATCH
        log['data']='0x'+''.join(word(n) for n in [64,96,1,123,1,5000000])
        with self.assertRaises(ValueError): m.parse_receipt(receipt([log]),W,TX)
    def test_unconfirmed_trade(self):
        t=dict(id='a',taker_order_id='order',side='SELL',asset_id='123',size='5',price='0.8',status='MATCHED',transaction_hash=TX)
        with self.assertRaises(ValueError): m.execution_legs([t],'order','123')
    def test_rpc_writes_prohibited_before_network(self):
        rpc=m.ReadonlyRPC('http://unused.invalid')
        for method in ('eth_sendRawTransaction','eth_sendTransaction','personal_unlockAccount'):
            with self.assertRaises(ValueError): rpc.call(method,[])
    def test_conflicting_duplicates_rejected(self):
        t=dict(id='a',taker_order_id='order',side='SELL',asset_id='123',size='5',price='0.8',status='CONFIRMED',transaction_hash=TX)
        with self.assertRaises(ValueError): m.execution_legs([t,dict(t,price='0.7')],'order','123')
    def test_latest_sell(self):
        a={'old':{'order_side':'SELL','created_at':1}, 'buy':{'order_side':'BUY','created_at':3}, 'new':{'order_side':'SELL','created_at':2}}
        self.assertEqual(m.latest_sell(a)[0],'new')

if __name__ == '__main__': unittest.main()
