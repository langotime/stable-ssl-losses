import numpy as np
import pytest

from benchmarks.text.replay import contrast, score


def test_matched():
    rows = [
        {"block": i // 4, "scope": "novel" if i % 2 else "familiar"} for i in range(16)
    ]
    wins = np.array([i % 2 for i in range(16)])
    diff = contrast(rows, wins, np.zeros_like(wins))
    assert diff["all"]["ci95"] == [50, 50]
    assert diff["familiar"]["pp"] == 0 and diff["novel"]["pp"] == 100
    with pytest.raises(ValueError):
        contrast(rows, wins, wins[:4])


def test_cpu_replay():
    rows = {}
    anchors = {}
    bank = {}
    random = np.random.default_rng(0)
    for split in ("fit", "val", "test"):
        rows[split] = [
            {
                "block": i // 4,
                "scope": "novel" if i % 2 else "familiar",
                "views": [f"{split} {i} {j}" for j in range(3)],
            }
            for i in range(48)
        ]
        x = random.normal(size=(48, 8)).astype("f4")
        for name in ["fft", "mantis"]:
            anchors[f"{split}_{name}"] = x
        for view in range(3):
            for field in ("layer4", "layer8", "layer12"):
                bank[f"{split}.{view}.{field}"] = x.copy()
    result = score(rows, anchors, bank, projector=None, width=8)
    assert result["technical_to_plain"]["r_at_1"] == 1
    assert result["plain_to_mantis"]["r_at_10"] == 1
    assert result["paired_rows"] == dict.fromkeys(("fit", "val", "test"), 48)
    bank["val.0.layer8"][0, 1] = np.nan
    with pytest.raises(ValueError):
        score(rows, anchors, bank, projector=None, width=8)


def test_replay_without_training_stack():
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import benchmarks.text.replay; assert 'torch' not in sys.modules",
        ],
        check=True,
    )
