from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from algotrade.backtest import (
    BacktestEngine,
    CostModel,
    Optimizer,
    PortfolioBacktestEngine,
    PurgedCVEngine,
    WalkForwardEngine,
)
from algotrade.config import settings
from algotrade.data import BarStore, get_source
from algotrade.portfolio import (
    DrawdownBreaker,
    EqualWeight,
    PortfolioStrategy,
    PositionCap,
    RiskStack,
    VolTarget,
)
from algotrade.reporting import Tearsheet
from algotrade.research import RegimeDetector
from algotrade.strategies import get_strategy, list_strategies

app = typer.Typer(help="algotrade — research → paper → live trading platform", no_args_is_help=True)
console = Console()


def _parse_date(s: str) -> datetime:
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


@app.command()
def fetch(
    source: str = typer.Option("yahoo", help="yahoo | binance"),
    symbol: str = typer.Option(..., help="e.g. BTC-USD (yahoo) or BTCUSDT (binance)"),
    start: str = typer.Option(..., help="ISO date, e.g. 2023-01-01"),
    end: str | None = typer.Option(None, help="ISO date, default today"),
    interval: str = typer.Option("1d", help="1m,5m,15m,1h,4h,1d,1wk"),
):
    """Download OHLCV bars and persist to DuckDB."""
    src = get_source(source)
    start_dt = _parse_date(start)
    end_dt = _parse_date(end) if end else None
    console.print(f"[cyan]fetching[/] {source}:{symbol} {interval} from {start_dt.date()}…")
    df = src.fetch(symbol=symbol, start=start_dt, end=end_dt, interval=interval)
    store = BarStore()
    n = store.upsert(source=source, symbol=symbol, interval=interval, df=df)
    console.print(f"[green]ok[/] inserted/updated {n} bars  range={df['ts'].min()} → {df['ts'].max()}")


@app.command(name="list-symbols")
def list_symbols():
    """List symbols available in the local store."""
    store = BarStore()
    df = store.symbols()
    if df.empty:
        console.print("[yellow]store is empty — run `algotrade fetch` first[/]")
        return
    table = Table(*df.columns)
    for _, row in df.iterrows():
        table.add_row(*[str(v) for v in row])
    console.print(table)


@app.command(name="list-strategies")
def list_strategies_cmd():
    """List available strategy names."""
    for s in list_strategies():
        console.print(f"  • {s}")


@app.command()
def backtest(
    symbol: str = typer.Option(..., help="symbol previously fetched"),
    strategy: str = typer.Option("momentum", help="strategy name"),
    source: str | None = typer.Option(None, help="filter by data source"),
    interval: str = typer.Option("1d"),
    start: str | None = typer.Option(None),
    end: str | None = typer.Option(None),
    capital: float = typer.Option(10_000.0),
    fee_bps: float = typer.Option(10.0),
    slippage_bps: float = typer.Option(5.0),
    params: str | None = typer.Option(None, help="json strategy kwargs, e.g. '{\"fast\":10,\"slow\":40}'"),
    save: bool = typer.Option(True, help="save run artifacts under runs/"),
):
    """Run a backtest against locally stored bars."""
    store = BarStore()
    start_dt = _parse_date(start) if start else None
    end_dt = _parse_date(end) if end else None
    bars = store.load(symbol=symbol, interval=interval, source=source, start=start_dt, end=end_dt)
    if bars.empty:
        console.print(f"[red]no bars for {symbol}[/] — run `algotrade fetch` first")
        raise typer.Exit(2)

    kwargs = json.loads(params) if params else {}
    strat = get_strategy(strategy, **kwargs)
    engine = BacktestEngine(
        cost_model=CostModel(fee_bps=fee_bps, slippage_bps=slippage_bps),
        initial_cash=capital,
    )
    result = engine.run(bars, strat)
    console.print(f"\n[bold cyan]{strat}[/] on {symbol} ({interval}) — {len(bars)} bars\n")
    console.print(result.summary())

    if save:
        run_id = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = settings.runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        result.equity.to_csv(run_dir / "equity.csv", header=True)
        result.trades.to_csv(run_dir / "trades.csv", index=False)
        with (run_dir / "summary.json").open("w") as f:
            json.dump(
                {
                    "symbol": symbol,
                    "strategy": strategy,
                    "params": kwargs,
                    "metrics": result.metrics.to_dict(),
                },
                f,
                indent=2,
                default=str,
            )
        latest = settings.runs_dir / "latest"
        if latest.is_symlink() or latest.exists():
            latest.unlink()
        latest.symlink_to(run_dir.name)
        console.print(f"[dim]saved → {run_dir}[/]")


@app.command()
def report(run: str = typer.Option("latest", help="run id or 'latest'")):
    """Show summary for a saved run."""
    run_dir = settings.runs_dir / run
    if not run_dir.exists():
        console.print(f"[red]no such run: {run}[/]")
        raise typer.Exit(2)
    with (run_dir / "summary.json").open() as f:
        data = json.load(f)
    console.print_json(data=data)


@app.command(name="paper-trade")
def paper_trade(
    symbol: str = typer.Option(..., help="binance symbol, e.g. BTCUSDT"),
    strategy: str = typer.Option("momentum"),
    interval: str = typer.Option("1m", help="1m,5m,15m,1h,4h,1d"),
    capital: float = typer.Option(10_000.0),
    warmup: int = typer.Option(200, help="closed bars to wait before trading"),
    fee_bps: float = typer.Option(10.0),
    seed_local: bool = typer.Option(True, help="seed warmup window from local store"),
    metrics: bool = typer.Option(False, help="enable Prometheus :9100"),
    telegram: bool = typer.Option(False, help="enable Telegram alerts"),
    params: str | None = typer.Option(None, help="json strategy kwargs"),
    persist: bool = typer.Option(True, help="persist state to runs/<run>/state.json"),
    resume: str | None = typer.Option(None, help="resume an existing run_id"),
    max_dd: float | None = typer.Option(None, help="drawdown breaker, e.g. 0.10 = flatten at -10%"),
    kill_file: str = typer.Option("./KILL", help="touch this file to trigger kill switch"),
):
    """Live paper trading via Binance WebSocket → PaperBroker.

    Runs until interrupted. Strategy is re-evaluated on every closed bar.
    State is persisted after each bar; restart with --resume <run_id> to
    pick up where you left off. `touch ./KILL` to flatten and halt remotely.
    """
    import asyncio

    from algotrade.execution import LivePaperTrader
    from algotrade.monitoring import MetricsServer, TelegramNotifier
    from algotrade.state import JSONStateStore, KillSwitch

    kwargs = json.loads(params) if params else {}
    strat = get_strategy(strategy, **kwargs)

    seed_df = None
    if seed_local:
        store = BarStore()
        seed_df = store.load(symbol=symbol, interval=interval).tail(warmup * 2)
        if seed_df.empty:
            seed_df = None
            console.print("[yellow]no local seed bars — warming up from live ticks only[/]")

    state_store = JSONStateStore(settings.runs_dir) if persist else None
    ks = KillSwitch(kill_file)
    if ks.engaged():
        console.print(f"[red]KILL file present at {kill_file} — remove it before starting[/]")
        raise typer.Exit(2)

    trader = LivePaperTrader(
        symbol=symbol,
        strategy=strat,
        interval=interval,
        capital=capital,
        warmup=warmup,
        fee_bps=fee_bps,
        notifier=TelegramNotifier() if telegram else None,
        metrics=MetricsServer() if metrics else None,
        seed_bars=seed_df,
        state_store=state_store,
        kill_switch=ks,
        run_id=resume,
        max_drawdown=max_dd,
    )
    console.print(
        f"[cyan]live paper[/] {strat} on {symbol} ({interval})  "
        f"run_id={trader.run_id}  capital={capital}"
    )
    if max_dd:
        console.print(f"[dim]DD breaker at -{max_dd:.0%}, kill file {kill_file}[/]")
    try:
        asyncio.run(trader.run())
    except KeyboardInterrupt:
        console.print(f"\n[dim]stopped. final equity={trader.broker.equity():.2f}[/]")


@app.command()
def walkforward(
    symbol: str = typer.Option(...),
    strategy: str = typer.Option("momentum"),
    interval: str = typer.Option("1d"),
    source: str | None = typer.Option(None),
    train: int = typer.Option(252, help="train window in bars"),
    test: int = typer.Option(63, help="test window in bars"),
    step: int | None = typer.Option(None, help="advance per fold (default: test)"),
    anchored: bool = typer.Option(False, help="anchored (expanding) train window"),
    grid: str | None = typer.Option(None, help="json param grid, e.g. '{\"fast\":[10,20],\"slow\":[50,100]}'"),
    capital: float = typer.Option(10_000.0),
    fee_bps: float = typer.Option(10.0),
    slippage_bps: float = typer.Option(5.0),
    save: bool = typer.Option(True),
    cache_features: str | None = typer.Option(
        None, help="comma-separated feature specs for caching, e.g. 'sma:window=20,sma:window=50,rsi:window=14'"
    ),
):
    """Walk-forward validation with optional in-sample param search."""
    import json as _json

    store = BarStore()
    bars = store.load(symbol=symbol, interval=interval, source=source)
    if bars.empty:
        console.print(f"[red]no bars for {symbol}[/] — run `algotrade fetch` first")
        raise typer.Exit(2)

    param_grid = _json.loads(grid) if grid else None
    strategy_cls = type(get_strategy(strategy))

    feat_cache = None
    if cache_features:
        from algotrade.features import CachedFeatureSet, build as build_feature
        feats = [build_feature(s.strip()) for s in cache_features.split(",") if s.strip()]
        feat_cache = CachedFeatureSet(features=feats)

    engine = WalkForwardEngine(
        train_bars=train, test_bars=test, step=step, anchored=anchored,
        strategy_cls=strategy_cls, param_grid=param_grid,
        cost_model=CostModel(fee_bps=fee_bps, slippage_bps=slippage_bps),
        initial_cash=capital, feature_cache=feat_cache,
    )
    result = engine.run(bars)
    console.print(f"\n[bold cyan]walkforward[/] {strategy} on {symbol} — {len(bars)} bars, {len(result.folds)} folds\n")
    console.print(result.summary())

    table = Table("fold", "test_start", "test_end", "params", "train_sharpe", "test_sharpe", "test_return")
    for _, row in result.folds_df.iterrows():
        table.add_row(
            str(row["fold"]),
            str(row["test_start"].date()),
            str(row["test_end"].date()),
            _json.dumps(row["params"]),
            f"{row['train_sharpe']:.2f}",
            f"{row['test_sharpe']:.2f}",
            f"{row['test_total_return']:.2%}",
        )
    console.print(table)

    if save:
        run_id = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ-wf")
        run_dir = settings.runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        result.equity.to_csv(run_dir / "oos_equity.csv", header=True)
        result.folds_df.to_csv(run_dir / "folds.csv", index=False)
        with (run_dir / "summary.json").open("w") as f:
            json.dump(
                {"symbol": symbol, "strategy": strategy,
                 "params_grid": param_grid, "metrics": result.metrics.to_dict()},
                f, indent=2, default=str,
            )
        console.print(f"[dim]saved → {run_dir}[/]")


@app.command()
def regimes(
    symbol: str = typer.Option(...),
    interval: str = typer.Option("1d"),
    source: str | None = typer.Option(None),
    trend_window: int = typer.Option(100),
    vol_window: int = typer.Option(30),
    vol_quantile: float = typer.Option(0.66),
):
    """Classify bars into 4 regimes (bull/bear × calm/storm) and print stats."""
    store = BarStore()
    bars = store.load(symbol=symbol, interval=interval, source=source)
    if bars.empty:
        console.print(f"[red]no bars for {symbol}[/]")
        raise typer.Exit(2)
    detector = RegimeDetector(
        trend_window=trend_window, vol_window=vol_window, vol_quantile=vol_quantile,
    )
    report = detector.report(bars)
    console.print(f"\n[bold cyan]regimes[/] {symbol} ({interval}) — {len(bars)} bars\n")
    console.print(report.describe())


@app.command()
def onchain(
    source: str = typer.Option("defillama", help="defillama | etherscan"),
    metric: str = typer.Option("chain_tvl", help="defillama: chain_tvl | protocol_tvl ; etherscan: gas | supply"),
    target: str = typer.Option("Ethereum", help="chain name or protocol slug or address"),
    limit: int = typer.Option(10, help="rows to show"),
):
    """Pull on-chain features from public APIs."""
    if source == "defillama":
        from algotrade.data.onchain import DefiLlama
        llama = DefiLlama()
        if metric == "chain_tvl":
            df = llama.chain_tvl(target).tail(limit)
        elif metric == "protocol_tvl":
            df = llama.protocol_tvl(target).tail(limit)
        else:
            raise typer.BadParameter(f"unknown defillama metric: {metric}")
    elif source == "etherscan":
        import os as _os
        from algotrade.data.onchain import Etherscan
        if not _os.environ.get("ETHERSCAN_API_KEY"):
            console.print(
                "[red]ETHERSCAN_API_KEY not set[/] — get a free key at "
                "https://etherscan.io/myapikey and add it to .env"
            )
            raise typer.Exit(2)
        es = Etherscan()
        if metric == "gas":
            console.print(es.gas_oracle())
            return
        if metric == "supply":
            console.print(f"ETH supply: {es.eth_supply():,.2f}")
            return
        if metric == "block":
            console.print(f"latest block: {es.block_no():,}")
            return
        raise typer.BadParameter(f"unknown etherscan metric: {metric}")
    else:
        raise typer.BadParameter(f"unknown on-chain source: {source}")

    table = Table(*df.columns)
    for _, row in df.iterrows():
        table.add_row(*[str(v) for v in row])
    console.print(table)


@app.command(name="portfolio-backtest")
def portfolio_backtest(
    symbols: str = typer.Option(..., help="comma-separated, e.g. BTC-USD,ETH-USD"),
    strategy: str = typer.Option("momentum"),
    interval: str = typer.Option("1d"),
    source: str | None = typer.Option(None),
    capital: float = typer.Option(10_000.0),
    allocator: str = typer.Option("equal", help="equal | voltarget"),
    vol_target: float = typer.Option(0.15, help="annualized vol target if --allocator voltarget"),
    max_leg: float = typer.Option(0.5, help="per-leg weight cap"),
    max_dd: float | None = typer.Option(None, help="trip DD breaker at this drawdown, e.g. 0.20"),
    fee_bps: float = typer.Option(10.0),
    slippage_bps: float = typer.Option(5.0),
    params: str | None = typer.Option(None, help="json strategy kwargs applied to every leg"),
):
    """Multi-symbol portfolio backtest with allocator + risk stack."""
    store = BarStore()
    syms = [s.strip() for s in symbols.split(",") if s.strip()]
    panel = {}
    for sym in syms:
        bars = store.load(symbol=sym, interval=interval, source=source)
        if bars.empty:
            console.print(f"[red]no bars for {sym}[/]")
            raise typer.Exit(2)
        panel[sym] = bars

    kwargs = json.loads(params) if params else {}
    legs = {sym: get_strategy(strategy, **kwargs) for sym in syms}
    pf_strat = PortfolioStrategy(legs=legs)

    if allocator == "voltarget":
        alloc = VolTarget(target_annual_vol=vol_target, max_leg_weight=max_leg)
    else:
        alloc = EqualWeight()

    guards: list = [PositionCap(max_leg)]
    if max_dd is not None:
        guards.append(DrawdownBreaker(max_dd))
    risk = RiskStack(guards=guards)

    engine = PortfolioBacktestEngine(
        cost_model=CostModel(fee_bps=fee_bps, slippage_bps=slippage_bps),
        initial_cash=capital, allocator=alloc, risk=risk,
    )
    result = engine.run(panel, pf_strat)
    console.print(f"\n[bold cyan]portfolio[/] {strategy}×{syms} ({interval})\n")
    console.print(result.summary())

    run_id = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ-pf")
    run_dir = settings.runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    result.equity.to_csv(run_dir / "equity.csv", header=True)
    result.weights.to_csv(run_dir / "weights.csv")
    result.trades.to_csv(run_dir / "trades.csv", index=False)
    with (run_dir / "summary.json").open("w") as f:
        json.dump(
            {"symbols": syms, "strategy": strategy, "allocator": allocator,
             "metrics": result.metrics.to_dict()}, f, indent=2, default=str,
        )
    console.print(f"[dim]saved → {run_dir}[/]")


@app.command(name="purged-cv")
def purged_cv(
    symbol: str = typer.Option(...),
    strategy: str = typer.Option("momentum"),
    interval: str = typer.Option("1d"),
    source: str | None = typer.Option(None),
    splits: int = typer.Option(5),
    purge: int = typer.Option(5),
    embargo: int = typer.Option(5),
    grid: str | None = typer.Option(None),
    capital: float = typer.Option(10_000.0),
    fee_bps: float = typer.Option(10.0),
    slippage_bps: float = typer.Option(5.0),
):
    """Purged k-fold cross-validation with embargo (López de Prado)."""
    store = BarStore()
    bars = store.load(symbol=symbol, interval=interval, source=source)
    if bars.empty:
        console.print(f"[red]no bars for {symbol}[/]")
        raise typer.Exit(2)

    param_grid = json.loads(grid) if grid else None
    engine = PurgedCVEngine(
        strategy_cls=type(get_strategy(strategy)),
        n_splits=splits, purge=purge, embargo=embargo,
        param_grid=param_grid,
        cost_model=CostModel(fee_bps=fee_bps, slippage_bps=slippage_bps),
        initial_cash=capital,
    )
    result = engine.run(bars)
    console.print(f"\n[bold cyan]purged-cv[/] {strategy} on {symbol} ({interval})\n")
    console.print(result.summary())

    table = Table("fold", "n_train", "n_test", "params", "train_sharpe", "test_sharpe", "test_return")
    for _, row in result.folds_df.iterrows():
        table.add_row(
            str(row["fold"]), str(row["n_train"]), str(row["n_test"]),
            json.dumps(row["params"]),
            f"{row['train_sharpe']:.2f}", f"{row['test_sharpe']:.2f}",
            f"{row['test_total_return']:.2%}",
        )
    console.print(table)


@app.command()
def optimize(
    symbol: str = typer.Option(...),
    strategy: str = typer.Option("momentum"),
    interval: str = typer.Option("1d"),
    source: str | None = typer.Option(None),
    space: str = typer.Option(..., help="json search space; see docs"),
    n_trials: int = typer.Option(50),
    capital: float = typer.Option(10_000.0),
    fee_bps: float = typer.Option(10.0),
    slippage_bps: float = typer.Option(5.0),
):
    """Optuna hyperparameter search.

    Example:
      algotrade optimize --symbol BTC-USD --strategy momentum \\
        --space '{"fast":{"type":"int","low":5,"high":40},"slow":{"type":"int","low":50,"high":200}}'
    """
    store = BarStore()
    bars = store.load(symbol=symbol, interval=interval, source=source)
    if bars.empty:
        console.print(f"[red]no bars for {symbol}[/]")
        raise typer.Exit(2)

    cls = type(get_strategy(strategy))
    constraint = None
    if strategy == "momentum":
        constraint = lambda p: p.get("fast", 0) < p.get("slow", 1)
    elif strategy == "breakout":
        constraint = lambda p: p.get("exit", 0) < p.get("entry", 1)

    opt = Optimizer(
        strategy_cls=cls, space=json.loads(space), n_trials=n_trials,
        cost_model=CostModel(fee_bps=fee_bps, slippage_bps=slippage_bps),
        initial_cash=capital, constraint=constraint,
    )
    result = opt.run(bars)
    console.print(f"\n[bold cyan]optimize[/] {strategy} on {symbol} — {n_trials} trials\n")
    console.print(f"best params : {result.best_params}")
    console.print(f"best score  : {result.best_score:.4f}")
    console.print(f"best Sharpe : {result.best_metrics.sharpe:.2f}")
    console.print(f"best return : {result.best_metrics.total_return:.2%}")
    console.print(f"best max DD : {result.best_metrics.max_drawdown:.2%}")


@app.command()
def tearsheet(
    run: str = typer.Option("latest", help="run id under runs/"),
    title: str | None = typer.Option(None),
):
    """Render an interactive HTML tearsheet for a saved run."""
    run_dir = settings.runs_dir / run
    if not run_dir.exists():
        console.print(f"[red]no such run: {run}[/]")
        raise typer.Exit(2)
    equity_csv = run_dir / "equity.csv"
    oos_csv = run_dir / "oos_equity.csv"
    src = equity_csv if equity_csv.exists() else oos_csv
    if not src.exists():
        console.print(f"[red]no equity csv in {run_dir}[/]")
        raise typer.Exit(2)
    equity = pd.read_csv(src, index_col=0).iloc[:, 0]
    equity.index = pd.to_datetime(equity.index, utc=True)

    trades = pd.DataFrame()
    if (run_dir / "trades.csv").exists():
        trades = pd.read_csv(run_dir / "trades.csv")
        for col in ("entry_ts", "exit_ts", "ts"):
            if col in trades.columns:
                trades[col] = pd.to_datetime(trades[col], utc=True)
        if "pnl" not in trades.columns and {"fill_price", "qty"}.issubset(trades.columns):
            trades["pnl"] = -trades["qty"] * trades["fill_price"] - trades.get("fee", 0)

    folds = None
    if (run_dir / "folds.csv").exists():
        folds = pd.read_csv(run_dir / "folds.csv")

    metrics = None
    if (run_dir / "summary.json").exists():
        with (run_dir / "summary.json").open() as f:
            metrics = json.load(f).get("metrics")

    out = run_dir / "tearsheet.html"
    Tearsheet(
        title=title or f"algotrade — {run}",
        equity=equity, trades=trades, metrics=metrics, folds=folds,
    ).render(out)
    console.print(f"[green]wrote[/] {out}")


@app.command()
def depth(
    symbol: str = typer.Option(..., help="binance symbol, e.g. BTCUSDT"),
    levels: int = typer.Option(5, help="5 | 10 | 20"),
    n: int = typer.Option(10, help="snapshots to print before exiting"),
):
    """Stream Binance order book snapshots; print OFI + spread."""
    import asyncio

    from algotrade.data.streams import BinanceDepthStream

    async def main():
        stream = BinanceDepthStream(symbol=symbol, levels=levels)
        i = 0
        async for snap in stream:
            i += 1
            mid = snap.mid()
            console.print(
                f"#{i:>3} mid={mid:.4f} spread={snap.spread_bps():.2f}bps "
                f"OFI={snap.imbalance():+.3f}"
            )
            if i >= n:
                return

    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass


@app.command(name="l2-book")
def l2_book(
    symbol: str = typer.Option(..., help="binance symbol, e.g. BTCUSDT"),
    n: int = typer.Option(10, help="number of reconciled snapshots to print"),
    depth: int = typer.Option(10, help="levels for OFI / impact calc"),
    impact_notional: float = typer.Option(50_000, help="estimate buy/sell impact for this USD size"),
):
    """Stream a fully-reconciled L2 order book; print mid/spread/OFI/impact."""
    import asyncio

    from algotrade.data.streams import L2OrderBookStream

    async def main():
        stream = L2OrderBookStream(symbol=symbol)
        i = 0
        async for book in stream:
            i += 1
            buy_imp = book.market_impact("buy", impact_notional)
            sell_imp = book.market_impact("sell", impact_notional)
            console.print(
                f"#{i:>3} u={book.last_update_id} mid={book.mid():.2f} "
                f"spread={book.spread_bps():.2f}bps OFI={book.imbalance(depth):+.3f} "
                f"buy_impact={buy_imp:.2f}bps sell_impact={sell_imp:.2f}bps"
            )
            if i >= n:
                return

    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass


@app.command()
def dune(
    query_id: int = typer.Option(..., help="Dune query id"),
    fresh: bool = typer.Option(False, help="execute fresh (costs credits) vs read cached"),
    params: str | None = typer.Option(None, help="json query parameters for fresh execution"),
    limit: int = typer.Option(10),
):
    """Pull rows from a Dune Analytics query."""
    import os as _os

    if not _os.environ.get("DUNE_API_KEY"):
        console.print(
            "[red]DUNE_API_KEY not set[/] — sign up at https://dune.com and add to .env"
        )
        raise typer.Exit(2)

    from algotrade.data.onchain import Dune
    client = Dune()
    if fresh:
        df = client.execute_and_wait(query_id, params=json.loads(params) if params else None)
    else:
        df = client.query_result(query_id)
    df = df.head(limit)
    if df.empty:
        console.print("[yellow]no rows[/]")
        return
    table = Table(*[str(c) for c in df.columns])
    for _, row in df.iterrows():
        table.add_row(*[str(v)[:60] for v in row])
    console.print(table)


@app.command(name="alpaca-account")
def alpaca_account(
    paper: bool = typer.Option(True, help="paper account (default) vs live"),
):
    """Show your Alpaca account state. Requires ALPACA_API_KEY/SECRET in env."""
    from algotrade.execution import get_alpaca

    try:
        broker = get_alpaca(paper=paper)
    except RuntimeError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(2)
    acct = broker.account()
    positions = broker.positions()
    console.print(f"[cyan]alpaca {'paper' if paper else 'LIVE'}[/]  status={acct['status']}")
    console.print(f"  equity        : ${acct['equity']:,.2f}")
    console.print(f"  cash          : ${acct['cash']:,.2f}")
    console.print(f"  buying_power  : ${acct['buying_power']:,.2f}")
    if positions:
        console.print(f"  positions     : {positions}")
    else:
        console.print("  positions     : (none)")


if __name__ == "__main__":
    app()
