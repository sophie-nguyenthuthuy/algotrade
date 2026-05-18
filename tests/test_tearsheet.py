import numpy as np
import pandas as pd

from algotrade.reporting import Tearsheet


def _equity_curve(n=300):
    idx = pd.date_range("2024-01-01", periods=n, freq="1D", tz="UTC")
    rets = np.random.RandomState(0).normal(0.0005, 0.01, n)
    return pd.Series(10_000 * np.cumprod(1 + rets), index=idx, name="equity")


def test_tearsheet_renders(tmp_path):
    equity = _equity_curve()
    ts = Tearsheet(
        title="unit test run",
        equity=equity,
        trades=pd.DataFrame({"pnl": [5, -3, 10, -2]}),
        metrics={"sharpe": 1.2, "total_return": 0.15, "max_drawdown": -0.08},
    )
    out = ts.render(tmp_path / "tearsheet.html")
    html = out.read_text()
    assert "<title>unit test run</title>" in html
    assert "Equity" in html
    assert "Drawdown" in html
    assert "1.2000" in html  # Sharpe is rendered
    assert "plotly" in html.lower()
    assert len(html) > 20_000  # chart data + layout embedded


def test_tearsheet_handles_empty_trades(tmp_path):
    equity = _equity_curve(100)
    out = Tearsheet(title="no trades", equity=equity).render(tmp_path / "t.html")
    assert out.exists()


def test_drawdown_max_matches_manual(tmp_path):
    idx = pd.date_range("2024-01-01", periods=4, freq="1D", tz="UTC")
    equity = pd.Series([100, 120, 90, 95], index=idx, dtype=float)
    ts = Tearsheet("dd check", equity=equity)
    dd = ts._drawdown()
    assert abs(dd.min() - (90 / 120 - 1)) < 1e-9
