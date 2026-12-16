from pathlib import Path
import pandas as pd
import pytest
from quant_timing.cost_review import frozen_control, review


def test_frozen_weights_ignore_test_returns():
    history = pd.Series([0.2, 0.4, 0.6, 1.0, 1.0], name="equity")
    expected = frozen_control(history, 3)
    history.iloc[3:] = 0
    pd.testing.assert_frame_equal(expected, frozen_control(history, 3))
    assert expected.equity.tolist() == pytest.approx([0, 0, 0.4, 0.4, 0.4])


def test_review_paired_folds_and_no_publication(tmp_path):
    cfg = Path(__file__).resolve().parents[1] / "configs/market_comparison.yaml"
    out = tmp_path / "comparison"
    review(cfg, out)
    summary = pd.read_csv(out / "summary.csv")
    folds = pd.read_csv(out / "folds.csv")
    assert len(summary) == 8
    assert len(folds) == summary.folds.sum()
    assert (folds.train_end < folds.test_start).all()
    assert (folds.n_decisions == 120).all()
    assert not (out / "position_scale.json").exists()
    with pytest.raises(FileExistsError):
        review(cfg, out)
