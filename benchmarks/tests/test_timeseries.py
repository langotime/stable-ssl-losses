"""Thin time-series launcher tests without optional model dependencies."""

import sys

import pytest

from benchmarks import timeseries


def test_pilot_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "lenepa_pilot.train_and_eval", None)
    with pytest.raises(ImportError, match="LeNEPA pilot"):
        timeseries.run_timeseries_benchmark()


def test_cli_resume_skips_missing_checkpoints(monkeypatch, tmp_path):
    from benchmarks import run

    args = ["timeseries", "--preset", "pilot", "--resume"]
    with pytest.raises(SystemExit):
        run.main(args)
    with pytest.raises(SystemExit):
        run.main([*args, "--save-checkpoint-dir", str(tmp_path)])
    checkpoint = tmp_path / "lejepa-sigreg" / "training.pt"
    checkpoint.parent.mkdir()
    checkpoint.touch()
    resumed = []
    cases = set()

    def fake_run(**kwargs):
        cases.add(
            (kwargs["recipe"], kwargs["loss_name"], kwargs.get("prediction", "mse"))
        )
        resumed.append(kwargs["resume"])
        return {}

    monkeypatch.setattr(timeseries, "run_timeseries_benchmark", fake_run)
    run.main(
        [
            "timeseries",
            "--preset",
            "pilot",
            "--save-checkpoint-dir",
            str(tmp_path),
            "--resume",
        ]
    )
    assert resumed == [True] + [False] * 9
    assert len(cases) == 10
    for name in ("spherical_log_sigreg", "spherical_log_swd"):
        for pred in ("mse", "spherical"):
            assert ("lenepa", name, pred) in cases
