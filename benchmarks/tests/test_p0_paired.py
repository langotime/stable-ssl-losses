"""Check pairing, query vs row weighting and recomputation of nonlinear scores."""

import numpy as np
import pytest

from benchmarks.timeseries.paired import bootstrap, contribution


def test_pairs_and_cluster_weighting():
    ids = np.array([1, 1, 1, 2, 3])
    x = np.array([1, 1, 1, 3, 2])
    data = dict(groups=ids, true=x * 0, pred=x)
    np.testing.assert_array_equal(contribution("boom", data, "pred"), [1, 3, 2])
    vals = bootstrap(np.stack([x, x + 1, x]), "cauker", ids, 500)
    np.testing.assert_allclose(vals[0], [1.6, 2.6, 1.6])
    np.testing.assert_allclose(vals[:, 1] - vals[:, 0], 1)
    np.testing.assert_array_equal(vals[:, 0], vals[:, 2])
    with pytest.raises(AssertionError):
        contribution("balanced", data, "pred")


def test_rare_recomputes_macro_f1():
    y = np.array([0] * 50 + [1] * 10)
    pred = np.array([0] * 40 + [1] * 20)
    data = dict(groups=np.arange(len(y)), true=y, pred=pred)
    x = np.stack([contribution("rare", data, k) for k in ("true", "pred")])
    t = bootstrap(x, "rare", data["groups"], 100)
    np.testing.assert_allclose(t[0], [100, 100 * (40 / 90 + 10 / 30)])
    assert np.ptp(t[1:, 1]) > 0


def test_recovery_and_right_censoring():
    from benchmarks.timeseries.trajectories import drawdown

    dev = [
        {"step": 100 * i, "backbone": {"dev_nn": v}}
        for i, v in enumerate([0.5, 0.75, 0.75, 0.5, 0.625, 0.875])
    ]
    assert drawdown(dev, "backbone") == dict(
        peak=200, trough=300, drop=25, recovery_step=500, steps_from_trough=200
    )
    assert drawdown(dev[:-1], "backbone")["recovery_step"] is None
