"""Offline data checks and optional cross-repository CPU tests."""

from importlib.util import find_spec

import numpy as np
import pytest
import torch

from benchmarks.timeseries.data import TrainingWindows
from benchmarks.timeseries.train_and_eval import run_timeseries_benchmark


def test_mixed_training(tmp_path):
    path = tmp_path / "train.npy"
    np.save(path, np.full((8, 80), 77.0))
    data = TrainingWindows("mixed", path, 64, 8, 9)
    x = data.batch_at(3)
    assert x.shape == (8, 1, 64)
    assert (x == 77).all(-1).sum() == 4
    torch.testing.assert_close(x, data.batch_at(3))
    with pytest.raises(ValueError):
        TrainingWindows("synthetic", path, 64, 8, 9)
    np.save(tmp_path / "bad.npy", np.full((8, 64), np.nan))
    with pytest.raises(ValueError, match="finite"):
        TrainingWindows("local", tmp_path / "bad.npy", 64, 8, 9).batch_at(0)


@pytest.mark.parametrize(
    "recipe,name",
    [
        ("lenepa", "sigreg"),
        ("lenepa", "visreg"),
        ("lejepa", "sigreg"),
        ("lejepa", "visreg"),
        ("lejepa", "spherical_log_sigreg"),
        ("lejepa", "spherical_log_swd"),
    ],
)
def test_resume(recipe, name, tmp_path):
    if find_spec("models") is None:
        pytest.skip("Optional LeNEPA checkout unavailable")
    args = dict(recipe=recipe, loss_name=name, smoke=True)
    reference = run_timeseries_benchmark(**args)
    partial = run_timeseries_benchmark(
        **args, seconds=1e-10, save_checkpoint_dir=tmp_path
    )
    assert partial["completed_steps"] == 1
    resumed = run_timeseries_benchmark(
        **args, resume=True, save_checkpoint_dir=tmp_path
    )
    assert resumed["completed_steps"] == 2
    assert resumed["last_loss"] == pytest.approx(reference["last_loss"])
    assert resumed["synthetic_probe"] == reference["synthetic_probe"]
    with pytest.raises(ValueError, match="mismatch"):
        run_timeseries_benchmark(
            **args, resume=True, seed=22, save_checkpoint_dir=tmp_path
        )


def test_cli_resume_skips_missing_checkpoints(monkeypatch, tmp_path):
    from benchmarks import run
    from benchmarks.timeseries import train_and_eval

    args = ["timeseries", "--preset", "pilot", "--resume"]
    with pytest.raises(SystemExit):
        run.main(args)
    with pytest.raises(SystemExit):
        run.main([*args, "--save-checkpoint-dir", str(tmp_path)])
    checkpoint = tmp_path / "lejepa-sigreg" / "training.pt"
    checkpoint.parent.mkdir()
    checkpoint.touch()
    resumed = []

    def fake_run(**kwargs):
        resumed.append(kwargs["resume"])
        return {}

    monkeypatch.setattr(train_and_eval, "run_timeseries_benchmark", fake_run)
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
    assert resumed == [True, False, False, False, False, False]
