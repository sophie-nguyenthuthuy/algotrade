import numpy as np
import pandas as pd

from algotrade.features import (
    ATR,
    EMA,
    RSI,
    SMA,
    BollingerBands,
    Feature,
    FeatureSet,
    LogReturn,
    RealizedVol,
    Return,
    ZScore,
    build,
)


def test_sma_matches_pandas(trending_bars):
    f = SMA(window=20)
    expected = trending_bars["close"].rolling(20).mean()
    pd.testing.assert_series_equal(f.compute(trending_bars), expected, check_names=False)


def test_rsi_within_bounds(trending_bars):
    rsi = RSI(window=14).compute(trending_bars).dropna()
    assert (rsi.between(0, 100)).all()


def test_atr_positive(trending_bars):
    atr = ATR().compute(trending_bars).dropna()
    assert (atr > 0).all()


def test_bollinger_returns_dataframe(trending_bars):
    bb = BollingerBands(window=20).compute(trending_bars)
    assert isinstance(bb, pd.DataFrame)
    assert {"upper", "lower", "mid", "width", "pct_b"} == set(bb.columns)


def test_feature_set_composes(trending_bars):
    fs = FeatureSet([SMA(10), EMA(20), RSI(14), Return(1)])
    df = fs.compute(trending_bars)
    assert isinstance(df, pd.DataFrame)
    assert {"sma_close_10", "ema_close_20", "rsi_14", "ret_close_1"} <= set(df.columns)


def test_feature_set_explodes_dataframe_features(trending_bars):
    fs = FeatureSet([BollingerBands(20)])
    df = fs.compute(trending_bars)
    assert any(c.startswith("bb_close_20_2.0.") for c in df.columns)


def test_log_return_matches_diff(trending_bars):
    expected = np.log(trending_bars["close"] / trending_bars["close"].shift(1))
    pd.testing.assert_series_equal(
        LogReturn().compute(trending_bars), expected, check_names=False
    )


def test_zscore_centered(trending_bars):
    z = ZScore(window=50).compute(trending_bars).dropna()
    assert abs(z.mean()) < 2.0
    assert 0.5 < z.std() < 3.0


def test_realized_vol_positive(trending_bars):
    rv = RealizedVol(30).compute(trending_bars).dropna()
    assert (rv > 0).all()


def test_registry_build_string():
    f = build("sma:window=50")
    assert isinstance(f, SMA)
    assert f.window == 50


def test_registry_build_dict():
    f = build({"name": "rsi", "window": 21})
    assert isinstance(f, RSI)
    assert f.window == 21


def test_feature_repr_uses_key():
    assert repr(SMA(10)) == "sma_close_10"
