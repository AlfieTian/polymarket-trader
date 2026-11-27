from src.strategy.performance_tracker import PerformanceTracker, ClosedTrade

def test_legacy_not_calibration_data():
    p=PerformanceTracker()
    p.record_close(ClosedTrade('m','YES',.4,.8,4,4,1,'legacy'))
    assert p.rolling_metrics()=={}
    assert p.suggest_adjustments({'kelly_fraction':.25,'min_edge':.05,'max_position_usdc':5}) is None

def test_verified_requires_fees_and_provenance():
    p=PerformanceTracker()
    t=ClosedTrade('m','YES',.4,.8,4,4,1,'sell',verification='verified',trade_ids=['t'],fees_usdc=0)
    p.record_close(t)
    assert p.rolling_metrics()['n_trades']==1
