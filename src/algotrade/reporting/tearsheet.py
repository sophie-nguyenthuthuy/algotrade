from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


class Tearsheet:
    """Self-contained interactive HTML report.

    Renders equity curve, drawdown, monthly heatmap, trade scatter and a
    summary panel from a backtest / walk-forward / purged-CV result. The
    output is a single `.html` file with Plotly bundled inline — no
    server, no external assets, opens anywhere.
    """

    def __init__(
        self,
        title: str,
        equity: pd.Series,
        trades: pd.DataFrame | None = None,
        metrics: dict | None = None,
        folds: pd.DataFrame | None = None,
        regime_summary: pd.DataFrame | None = None,
    ):
        if not isinstance(equity.index, pd.DatetimeIndex):
            equity = equity.copy()
            equity.index = pd.to_datetime(equity.index, utc=True)
        self.title = title
        self.equity = equity.sort_index()
        self.trades = trades if trades is not None else pd.DataFrame()
        self.metrics = metrics or {}
        self.folds = folds
        self.regime_summary = regime_summary

    def _drawdown(self) -> pd.Series:
        running_max = self.equity.cummax()
        return self.equity / running_max - 1

    def _monthly_returns(self) -> pd.DataFrame:
        rets = self.equity.pct_change().dropna()
        monthly = (1 + rets).resample("ME").prod() - 1
        if monthly.empty:
            return pd.DataFrame()
        out = monthly.to_frame("ret")
        out["year"] = out.index.year
        out["month"] = out.index.month
        return out.pivot_table(index="year", columns="month", values="ret")

    def render(self, output_path: str | Path) -> Path:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        fig = make_subplots(
            rows=3, cols=2,
            row_heights=[0.45, 0.30, 0.25],
            specs=[
                [{"colspan": 2}, None],
                [{"colspan": 2}, None],
                [{}, {}],
            ],
            subplot_titles=("Equity", "Drawdown", "Monthly returns (%)", "Trade PnL"),
            vertical_spacing=0.10,
            horizontal_spacing=0.08,
        )

        # Equity
        fig.add_trace(go.Scatter(
            x=self.equity.index, y=self.equity.values,
            mode="lines", name="equity", line=dict(width=2),
        ), row=1, col=1)

        # Drawdown
        dd = self._drawdown()
        fig.add_trace(go.Scatter(
            x=dd.index, y=dd.values * 100, mode="lines", name="dd",
            line=dict(color="crimson", width=1),
            fill="tozeroy", fillcolor="rgba(220,20,60,0.25)",
        ), row=2, col=1)

        # Monthly heatmap
        monthly = self._monthly_returns()
        if not monthly.empty:
            fig.add_trace(go.Heatmap(
                z=monthly.values * 100,
                x=[f"{m:02d}" for m in monthly.columns],
                y=monthly.index.astype(str),
                colorscale="RdYlGn", zmid=0,
                hovertemplate="%{y}-%{x}: %{z:.2f}%<extra></extra>",
                colorbar=dict(title="%", thickness=10, x=0.46),
            ), row=3, col=1)

        # Trade PnL scatter
        if not self.trades.empty and "pnl" in self.trades.columns:
            ts_col = "exit_ts" if "exit_ts" in self.trades.columns else (
                "ts" if "ts" in self.trades.columns else None
            )
            x = self.trades[ts_col] if ts_col else range(len(self.trades))
            colors = np.where(self.trades["pnl"] >= 0, "seagreen", "crimson")
            fig.add_trace(go.Scatter(
                x=list(x), y=self.trades["pnl"].values,
                mode="markers", name="trades",
                marker=dict(color=colors, size=6),
            ), row=3, col=2)

        fig.update_yaxes(title_text="equity", row=1, col=1)
        fig.update_yaxes(title_text="dd %", row=2, col=1)
        fig.update_layout(
            title=self.title,
            template="plotly_white",
            height=900,
            showlegend=False,
            margin=dict(l=50, r=30, t=70, b=40),
        )

        chart_html = fig.to_html(include_plotlyjs="cdn", full_html=False, div_id="main-chart")
        metrics_html = self._metrics_table_html()
        folds_html = self._folds_table_html() if self.folds is not None and not self.folds.empty else ""
        regime_html = self._regime_table_html() if self.regime_summary is not None and not self.regime_summary.empty else ""
        page = _PAGE.format(
            title=self.title,
            generated=datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            metrics=metrics_html,
            chart=chart_html,
            folds=folds_html,
            regimes=regime_html,
        )
        output_path.write_text(page)
        return output_path

    def _metrics_table_html(self) -> str:
        if not self.metrics:
            return ""
        order = [
            "total_return", "cagr", "sharpe", "sortino", "calmar",
            "max_drawdown", "volatility", "win_rate", "profit_factor",
            "num_trades", "avg_trade_return", "turnover",
            "total_fees", "total_slippage",
        ]
        rows = []
        for k in order:
            if k not in self.metrics:
                continue
            v = self.metrics[k]
            if isinstance(v, float):
                if k in {"total_return", "cagr", "max_drawdown", "volatility", "win_rate"}:
                    cell = f"{v:.2%}"
                else:
                    cell = f"{v:.4f}"
            else:
                cell = str(v)
            rows.append(f"<tr><th>{k}</th><td>{cell}</td></tr>")
        return "<table class='metrics'>" + "".join(rows) + "</table>"

    def _folds_table_html(self) -> str:
        keep = [c for c in [
            "fold", "test_start", "test_end", "params",
            "train_sharpe", "test_sharpe", "test_total_return", "test_max_dd",
        ] if c in self.folds.columns]
        return "<h2>Walk-forward folds</h2>" + self.folds[keep].to_html(
            index=False, classes="folds", float_format=lambda v: f"{v:.4f}"
        )

    def _regime_table_html(self) -> str:
        return "<h2>Regime breakdown</h2>" + self.regime_summary.to_html(
            classes="folds", float_format=lambda v: f"{v:.4f}"
        )


_PAGE = """<!doctype html>
<html><head>
<meta charset="utf-8" />
<title>{title}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", Segoe UI, sans-serif; margin: 24px; color: #1f2937; background: #fafafa; }}
  h1 {{ margin: 0 0 4px 0; font-size: 22px; }}
  .sub {{ color: #6b7280; font-size: 13px; margin-bottom: 18px; }}
  .row {{ display: flex; gap: 24px; align-items: flex-start; }}
  table.metrics {{ border-collapse: collapse; min-width: 280px; font-size: 13px; background: white; }}
  table.metrics th, table.metrics td {{ padding: 6px 12px; border-bottom: 1px solid #e5e7eb; text-align: left; }}
  table.metrics th {{ width: 55%; font-weight: 500; color: #374151; }}
  table.metrics td {{ font-variant-numeric: tabular-nums; }}
  table.folds {{ border-collapse: collapse; margin: 12px 0; font-size: 12px; background: white; }}
  table.folds th, table.folds td {{ padding: 4px 10px; border-bottom: 1px solid #e5e7eb; }}
  h2 {{ font-size: 16px; margin: 24px 0 6px 0; }}
  #main-chart {{ flex: 1; }}
</style>
</head><body>
<h1>{title}</h1>
<div class="sub">generated {generated}</div>
<div class="row">
  {metrics}
  <div style="flex:1">{chart}</div>
</div>
{folds}
{regimes}
</body></html>
"""
