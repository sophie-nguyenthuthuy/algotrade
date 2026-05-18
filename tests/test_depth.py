import pytest

from algotrade.data.streams import BinanceDepthStream, DepthSnapshot


def _snap(bids, asks):
    return DepthSnapshot(symbol="BTCUSDT", ts=None, bids=bids, asks=asks)


def test_mid_and_spread():
    s = _snap([(100.0, 1.0), (99.5, 2.0)], [(100.5, 1.0), (101.0, 2.0)])
    assert s.mid() == 100.25
    assert abs(s.spread_bps() - (0.5 / 100.25) * 1e4) < 1e-6


def test_imbalance_positive_bid_pressure():
    s = _snap([(100, 10), (99, 5)], [(101, 1), (102, 1)])
    ofi = s.imbalance(depth=2)
    assert ofi is not None
    assert ofi > 0


def test_imbalance_negative_ask_pressure():
    s = _snap([(100, 1), (99, 1)], [(101, 10), (102, 5)])
    ofi = s.imbalance(depth=2)
    assert ofi is not None
    assert ofi < 0


def test_imbalance_balanced_is_zero():
    s = _snap([(100, 5)], [(101, 5)])
    assert s.imbalance() == 0.0


def test_empty_book_returns_none():
    s = _snap([], [])
    assert s.mid() is None
    assert s.spread_bps() is None
    assert s.imbalance() is None


def test_invalid_levels():
    with pytest.raises(ValueError):
        BinanceDepthStream("BTCUSDT", levels=7)


def test_invalid_update_ms():
    with pytest.raises(ValueError):
        BinanceDepthStream("BTCUSDT", levels=5, update_ms=500)
