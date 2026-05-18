import pandas as pd
import pytest

from algotrade.research import Regime, RegimeDetector


def test_regime_labels_are_valid(trending_bars):
    det = RegimeDetector(trend_window=50, vol_window=20)
    labels = det.label(trending_bars)
    valid = set(int(r) for r in Regime) | {float("nan")}
    assert all(pd.isna(v) or int(v) in {int(r) for r in Regime} for v in labels)


def test_trending_market_dominantly_bull(trending_bars):
    det = RegimeDetector(trend_window=50, vol_window=20)
    labels = det.label(trending_bars).dropna()
    bull = labels.isin([int(Regime.BULL_LOW_VOL), int(Regime.BULL_HIGH_VOL)]).mean()
    assert bull > 0.5


def test_report_summary_columns(trending_bars):
    det = RegimeDetector(trend_window=50, vol_window=20)
    rep = det.report(trending_bars)
    assert {"bars", "avg_ret", "vol", "sharpe", "share"}.issubset(rep.summary.columns)
    assert abs(rep.summary["share"].sum() - 1.0) < 1e-6


def test_invalid_quantile():
    with pytest.raises(ValueError):
        RegimeDetector(vol_quantile=1.5)
