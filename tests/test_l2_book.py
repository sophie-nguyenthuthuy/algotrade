from algotrade.data.streams import L2Book


def _book():
    b = L2Book(symbol="BTCUSDT")
    b.apply_levels("bids", [(100.0, 5.0), (99.5, 3.0), (99.0, 10.0)])
    b.apply_levels("asks", [(101.0, 4.0), (101.5, 2.0), (102.0, 8.0)])
    return b


def test_top_and_ordering():
    b = _book()
    bids, asks = b.top(3)
    assert [p for p, _ in bids] == [100.0, 99.5, 99.0]
    assert [p for p, _ in asks] == [101.0, 101.5, 102.0]


def test_mid_and_spread():
    b = _book()
    assert b.mid() == 100.5
    assert abs(b.spread_bps() - (1.0 / 100.5) * 1e4) < 1e-9


def test_imbalance_directional():
    b = _book()
    ofi = b.imbalance(depth=3)
    # bids: 5+3+10=18, asks: 4+2+8=14  → OFI = +0.125
    assert ofi is not None
    assert abs(ofi - (18 - 14) / (18 + 14)) < 1e-9


def test_zero_qty_deletes_level():
    b = _book()
    b.apply_levels("bids", [(99.5, 0)])
    assert 99.5 not in b.bids


def test_market_impact_within_top_level():
    b = _book()
    # buying $200 only consumes 200/101 = 1.98 < 4 units at top ask → no slippage
    imp = b.market_impact("buy", 200)
    assert imp == 0.0


def test_market_impact_walks_book():
    b = _book()
    # buying $500: 4 units * 101 = 404 consumed, then 96/101.5 ≈ 0.945 at next
    imp = b.market_impact("buy", 500)
    assert imp > 0
    assert imp < 100  # within sanity range


def test_market_impact_insufficient_depth_returns_none():
    b = _book()
    assert b.market_impact("buy", 10_000_000) is None
