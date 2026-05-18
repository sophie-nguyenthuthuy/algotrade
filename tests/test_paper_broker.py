from algotrade.execution import Order, OrderSide, OrderType, PaperBroker


def test_paper_broker_buy_then_sell():
    b = PaperBroker(initial_cash=10_000, fee_bps=10)
    b.set_mark("BTCUSDT", 100.0)

    buy = b.submit(Order(symbol="BTCUSDT", side=OrderSide.BUY, qty=10, type=OrderType.MARKET))
    assert buy.status == "FILLED"
    assert b.positions() == {"BTCUSDT": 10.0}
    assert b.cash < 10_000

    b.set_mark("BTCUSDT", 110.0)
    sell = b.submit(Order(symbol="BTCUSDT", side=OrderSide.SELL, qty=10, type=OrderType.MARKET))
    assert sell.status == "FILLED"
    assert b.positions() == {}
    assert b.equity() > 10_000 * (1 - 0.002)
