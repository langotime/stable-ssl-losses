"""Exercise the stand-alone CPU forecast script without importing benchmark dependencies."""

import importlib.util
import json
from pathlib import Path

import pytest

script = Path(__file__).resolve().parents[1] / "benchmarks/text/gradient_compare.py"
spec = importlib.util.spec_from_file_location("gradient_compare", script)
gc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gc)


def _fixtures(root: Path, cohort: str, steps: tuple) -> Path:
    for seed in gc.SEEDS:
        for j, arm in enumerate(gc.ARMS[cohort], start=1):
            for step in steps:
                path = root / f"{seed}-{arm}/{step}.json"
                path.parent.mkdir(exist_ok=True, parents=True)
                x = j / 16
                values = dict(mrr=1 - x / 2, r1=x / 2, margin=x, factors=[x] * 5)
                record = dict(
                    seed=seed,
                    arm=arm,
                    step=step,
                    gallery_hash="a" * 64,
                    sha256="b" * 64,
                    metrics=dict(values, near=-x, random=0, rank=42),
                )
                if step == 1000:
                    record["heldout"] = dict(values, mrr=x)
                    record["heldout_blocks"] = [
                        dict(record["heldout"], mrr=x + v)
                        for v in [-1 / 64, 1 / 64] * 4
                    ]
                path.write_text(json.dumps(record))
    return path


@pytest.mark.parametrize(
    "cohort,group,size", [("A", "projections", 6), ("B", "affine", 3)]
)
def test_two_phases(tmp_path: Path, cohort: str, group: str, size: int) -> None:
    out = tmp_path / "out"
    _fixtures(tmp_path, cohort, (8, 32))
    forecast = gc.run(tmp_path, out, cohort, "predict")
    assert (
        json.loads(forecast.read_text())["forecasts"]["74"]["margin_32"][
            gc.ARMS[cohort][-1]
        ]["rank"]
        == 1
    )
    _fixtures(tmp_path, cohort, (1000,))
    report = json.loads(gc.run(tmp_path, out, cohort, "evaluate").read_text())
    assert set(report["seeds"]) == {"74", "75", "76"}
    if cohort == "A":
        assert (
            report["random_within_rank"]["haar_rank_G"]["mrr"]["margin_32"][
                "outcome_ties"
            ]
            == 3
        )
    for data in report["seeds"].values():
        stats = data["agreement"][group]["mrr"]
        assert stats["margin_32"]["correct"] == size * (size - 1) // 2
        assert stats["near_8"]["spearman"] == -1
        assert stats["random_32"]["spearman"] is None
        assert stats["random_32"]["pair_accuracy"] == 0.5
        assert data["agreement"]["all"]["r1"]["mrr_32"]["reversed"] == 36
        if cohort == "B":
            effects = data["contrasts"][0]["effects"]
            assert effects["mrr"] == {"difference": 1 / 16, "ci95": [1 / 16] * 2}
            assert effects["factor_4"]["difference"] == 1 / 16
            assert effects["r1"]["difference"] == 1 / 32


def test_ties_and_bootstrap_weights() -> None:
    assert gc._midranks([2, 1, 2]) == [1.5, 3, 1.5]
    stats = gc._agreement([1, 2, 3], [1, 1, 1])
    assert stats["outcome_ties"] == 3 and stats["pair_accuracy"] is None
    assert sum(w for _, w in gc._resamples()) == 8**8
    # The number of draws of the single 1 follows Binomial(8, 1/8).
    assert gc._interval((0,) * 7 + (1,))["ci95"] == [0, 3 / 8]


def test_early_manifest_checked_before_final_read(tmp_path: Path) -> None:
    path = _fixtures(tmp_path, "A", (8, 32))
    forecast = gc.run(tmp_path, tmp_path, "A", "predict")
    saved = forecast.read_bytes()
    path.write_text(path.read_text().replace("b" * 64, "c" * 64))
    with pytest.raises(ValueError, match="saved predictions"):
        gc.run(tmp_path, tmp_path, "A", "evaluate")
    with pytest.raises(FileExistsError):
        gc.run(tmp_path, tmp_path, "A", "predict")
    assert forecast.read_bytes() == saved


@pytest.mark.parametrize(
    "change",
    [
        {"step": 8},
        {"gallery_hash": "f" * 64},
        {"heldout": {}},
        {"sha256": "oops"},
        {"metrics": {"mrr": float("nan"), "r1": 0, "factors": [0] * 5}},
    ],
)
def test_invalid_inputs(tmp_path: Path, change: dict) -> None:
    path = _fixtures(tmp_path, "B", (8, 32))
    path.write_text(json.dumps(json.loads(path.read_text()) | change))
    with pytest.raises(ValueError):
        gc.run(tmp_path, tmp_path, "B", "predict")
    assert not (tmp_path / "B-predictions.json").exists()


def test_inconsistent_blocks(tmp_path: Path) -> None:
    path = _fixtures(tmp_path, "A", (8, 32, 1000))
    gc.run(tmp_path, tmp_path, "A", "predict")
    data = json.loads(path.read_text())
    data["heldout_blocks"][0]["r1"] = 0
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="blocks"):
        gc.run(tmp_path, tmp_path, "A", "evaluate")
