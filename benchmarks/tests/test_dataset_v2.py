"""Fast, offline checks for the Dataset v2 boundary."""

from pathlib import Path

import pytest

from benchmarks.text.dataset_v2 import check_exposure, load_dataset


def fixture_rows() -> dict:
    rows = {"val": [], "test": [], "ssl": [], "fit": []}
    for split, event in (("val", "-"), ("test", "q2")):
        for i, (a, b) in enumerate(
            [("a", "sl"), ("g", "wm"), ("a", "wm"), ("g", "sl")]
        ):
            facts = f"{a} {b} {event} - -"
            rows[split].append(
                dict(facts=facts, block=0, scope="familiar" if i < 2 else "novel")
            )
            if i < 2:
                for key in ("ssl", "fit"):
                    rows[key].append(dict(facts=facts))
    return rows


def test_compositions() -> None:
    rows = fixture_rows()
    check_exposure(rows)
    rows["ssl"].append({"facts": "h sl - - -"})
    with pytest.raises(ValueError, match="exposure"):
        check_exposure(rows)
    rows = fixture_rows()
    rows["test"][2]["facts"] = "a wh q2 - -"
    with pytest.raises(ValueError, match="marginals"):
        check_exposure(rows)
    rows = fixture_rows()
    rows["fit"].pop()
    with pytest.raises(ValueError, match="exposure"):
        check_exposure(rows)


def test_pinned_manifest(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="manifest"):
        load_dataset(tmp_path)


def test_full_gallery_ties_and_no_test_selection() -> None:
    import numpy as np

    from benchmarks.text.paired_v2 import evaluate, recall

    a = np.ones((20, 2))
    scores = recall(a, a, ["familiar", "novel"] * 10)
    assert scores["familiar"]["r_at_10"] == scores["novel"]["r_at_10"] == 0.5
    assert scores["r_at_1"] == pytest.approx(0.05)
    rows = {
        k: [
            dict(scope=s, views=[str(i), str(i)])
            for i, s in enumerate(["familiar", "novel"] * 10)
        ]
        for k in ("fit", "val")
    }
    arrays = {k + "_" + a: np.eye(20) for k in rows for a in ("mantis", "fft")}

    def encode(texts: list[str]) -> np.ndarray:
        return np.eye(20)[list(map(int, texts))]

    result = evaluate(rows, arrays, encode)
    assert result["split"] == "val"
    assert result["technical_to_mantis"]["r_at_1"] == 1
    assert result["paired_rows"] == {"fit": 20, "val": 20}


def test_legacy_input_rejected() -> None:
    from benchmarks.text.train_and_eval import run_text_benchmark

    with pytest.raises(ValueError, match="isolated"):
        run_text_benchmark(dataset_v2=".", corpus_path="corpus")
    with pytest.raises(ValueError, match="requires"):
        run_text_benchmark(dataset_v2_test=True)


def test_training_receives_only_ssl(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np
    import torch
    import transformers

    from benchmarks.text import dataset_v2
    from benchmarks.text import train_and_eval as runner

    groups = {"ssl": [{"views": [f"train {i}"] * 6} for i in range(520)]}
    for split in ("fit", "val"):
        groups[split] = [
            {"scope": s, "views": [str(i)] * 3}
            for i, s in enumerate(["familiar", "novel"] * 10)
        ]
    arrays = {
        s + "_" + a: np.eye(20) for s in ("val", "fit") for a in ("fft", "mantis")
    }
    monkeypatch.setattr(dataset_v2, "load_dataset", lambda root: (groups, arrays))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    class Tokenizer:
        def __call__(self, texts, **kwargs):
            assert len(texts) == 520 * 6
            assert set(texts) == {f"train {i}" for i in range(520)}
            return {"input_ids": [[1]] * len(texts)}

    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: Tokenizer()
    )
    monkeypatch.setattr(runner, "build_text_encoder", lambda cfg: torch.nn.Identity())
    monkeypatch.setattr(
        runner,
        "_encode_texts",
        lambda model, texts, **kw: np.eye(20)[list(map(int, texts))],
    )
    result = runner.run_text_benchmark(loss_name="step0", dataset_v2=".", offline=True)
    assert result["dataset_v2"]["train_groups"] == 520
    assert result["evaluation_v2"]["split"] == "val"
