from unittest.mock import Mock
from src.execution.clob_executor import CLOBExecutor
from src.data.news_feed import NewsFeed


def test_legacy_balance_warning_only_on_change(caplog):
    e=CLOBExecutor.__new__(CLOBExecutor)
    e.wallet_address='0x'+'11'*20
    e._rpc_read=lambda fn: 9000000
    e._usdc_e_contract=Mock()
    e._usdc_e_contract.functions.balanceOf.return_value.call.side_effect=[965700,965700,1000000]
    for _ in range(3):
        assert e._onchain_usdc_balance()==9
    assert sum('legacy USDC.e detected' in r.message for r in caplog.records)==2


def test_news_diagnostic_identifies_source_without_url(caplog):
    feed=NewsFeed()
    feed._request_diagnostic(feed.RSS_FEEDS[0],'transport_ConnectError')
    assert 'source=rss_0' in caplog.text
    assert 'https://' not in caplog.text
