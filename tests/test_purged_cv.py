import numpy as np
import pytest

from algotrade.backtest import CostModel, PurgedCVEngine, PurgedKFold
from algotrade.strategies import Momentum


def test_purged_kfold_basic_shape():
    kf = PurgedKFold(n_splits=5)
    splits = list(kf.split(100))
    assert len(splits) == 5
    for train, test in splits:
        assert len(np.intersect1d(train, test)) == 0


def test_embargo_removes_post_test_bars():
    kf = PurgedKFold(n_splits=4, embargo=3)
    splits = list(kf.split(100))
    for train, test in splits:
        if test.max() + 3 < 100:
            for i in range(test.max() + 1, test.max() + 4):
                assert i not in train


def test_purge_removes_pre_test_bars():
    kf = PurgedKFold(n_splits=4, purge=3)
    splits = list(kf.split(100))
    for train, test in splits:
        if test.min() >= 3:
            for i in range(test.min() - 3, test.min()):
                assert i not in train


def test_invalid_splits():
    with pytest.raises(ValueError):
        PurgedKFold(n_splits=1)
    with pytest.raises(ValueError):
        PurgedKFold(purge=-1)


def test_purged_cv_engine_runs(trending_bars):
    engine = PurgedCVEngine(
        strategy_cls=Momentum, n_splits=4, purge=5, embargo=5,
        param_grid={"fast": [5, 10], "slow": [30, 60]},
        cost_model=CostModel(0, 0),
    )
    result = engine.run(trending_bars)
    assert len(result.folds) >= 2
    assert "test_sharpe" in result.folds_df.columns
    for f in result.folds:
        assert f.params.get("fast", 0) < f.params.get("slow", 1)
