from algotrade.state import JSONStateStore, KillSwitch, RunState


def test_save_and_load(tmp_path):
    store = JSONStateStore(tmp_path)
    state = RunState(
        run_id="r1", strategy="momentum", symbol="BTCUSDT",
        cash=9_950.0, positions={"BTCUSDT": 0.1}, high_water=10_500.0,
    )
    store.save(state)
    loaded = store.load("r1")
    assert loaded is not None
    assert loaded.cash == 9_950.0
    assert loaded.positions == {"BTCUSDT": 0.1}
    assert loaded.high_water == 10_500.0


def test_load_missing_returns_none(tmp_path):
    store = JSONStateStore(tmp_path)
    assert store.load("does-not-exist") is None


def test_record_fill_appends(tmp_path):
    store = JSONStateStore(tmp_path)
    store.record_fill("r1", {"side": "BUY", "qty": 0.1})
    store.record_fill("r1", {"side": "SELL", "qty": 0.1})
    fills_file = tmp_path / "r1" / "fills.jsonl"
    assert fills_file.exists()
    lines = fills_file.read_text().splitlines()
    assert len(lines) == 2


def test_idempotent_order_marking(tmp_path):
    store = JSONStateStore(tmp_path)
    assert not store.has_order("r1", "cid-1")
    store.add_order("r1", "cid-1")
    assert store.has_order("r1", "cid-1")
    # adding again is a no-op
    store.add_order("r1", "cid-1")
    state = store.load("r1")
    assert state.submitted_order_ids.count("cid-1") == 1


def test_kill_switch_file_based(tmp_path):
    path = tmp_path / "KILL"
    ks = KillSwitch(path)
    assert not ks.engaged()
    ks.engage()
    assert ks.engaged()
    ks.reset()
    assert not ks.engaged()
