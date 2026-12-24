"""Fast, offline checks for the synthetic text benchmark boundary."""

from pathlib import Path

import pytest

from benchmarks.text.dataset import check_exposure, load_dataset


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

    from benchmarks.text.paired import evaluate, recall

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
        run_text_benchmark(text_dataset=".", corpus_path="corpus")
    with pytest.raises(ValueError, match="requires"):
        run_text_benchmark(text_dataset_test=True)


def test_training_receives_only_ssl(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np
    import torch
    import transformers

    from benchmarks.text import dataset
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
    monkeypatch.setattr(dataset, "load_dataset", lambda root: (groups, arrays))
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
    result = runner.run_text_benchmark(loss_name="step0", text_dataset=".", offline=True)
    assert result["text_dataset"]["train_groups"] == 520
    assert result["text_evaluation"]["split"] == "val"


def test_default_cli_selects_text_validation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from benchmarks import run
    from benchmarks.text import dataset, train_and_eval

    seen = []

    def stub(**kwargs):
        seen.append(kwargs)
        return {}

    monkeypatch.setattr(train_and_eval, "run_text_benchmark", stub)
    monkeypatch.setattr(
        dataset,
        "fetch_dataset",
        lambda *, cache_dir, offline: tmp_path if offline else None,
    )
    args = [
        "text",
        "--preset",
        "global-anchors",
        "--arm",
        "text-sigreg-g2-s42",
        "--offline",
    ]
    assert run.main(args) == 0
    assert seen[0]["text_dataset"] == tmp_path and not seen[0]["text_dataset_test"]
    assert run.main(args + ["--text-dataset-test"]) == 0
    assert seen[1]["text_dataset_test"]
    assert run.main(args + ["--corpus-path", str(tmp_path)]) == 0
    assert seen[2]["offline"] and "text_dataset" not in seen[2]
    with pytest.raises(ValueError):
        run.main(args + ["--text-dataset", str(tmp_path), "--corpus-path", str(tmp_path)])


def test_validation_tie_prefers_original_penalty() -> None:
    import numpy as np

    from benchmarks.text.paired import evaluate

    rows = {
        s: [
            {"views": [str(i), str(i)], "scope": "novel" if i % 2 else "familiar"}
            for i in range(24)
        ]
        for s in ("fit", "val")
    }
    x = np.eye(24)
    anchors = {s + "_" + k: x for s in rows for k in ("mantis", "fft")}
    result = evaluate(rows, anchors, lambda texts: x, sensitivity=True)
    assert result["split"] == "val"
    assert (
        result["technical_to_mantis_extended"]["alpha"]
        == result["technical_to_mantis"]["alpha"]
        == 0.1
    )
    assert not result["technical_to_mantis_extended"]["boundary"]


def test_extract_and_replay_text_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the text CLI, bank schema and both grids without network or CUDA."""
    import json

    import numpy as np
    import torch
    from safetensors.numpy import load_file

    transformers = pytest.importorskip("transformers")
    from benchmarks import extract
    from benchmarks.examples import cpu_analysis
    from benchmarks.text import dataset, model, refresh

    rows = {
        s: [
            dict(
                key=f"{s}-{i}",
                views=[f"{s}-{i}-{v}" for v in range(3)],
                scope="novel" if i % 2 else "familiar",
            )
            for i in range(16)
        ]
        for s in ("fit", "val", "test")
    }
    anchors = {
        f"{s}_{anchor}": np.eye(16) for s in rows for anchor in ("mantis", "fft")
    }

    class Encoder(torch.nn.Module):
        depth = 12
        projector = None

        def extract_layers(self, x, mask, layer_indices):
            assert layer_indices == (3, 7, 11)
            return [
                torch.nn.functional.one_hot(x[:, 1], 384).float() for _ in layer_indices
            ]

    def tokenizer(name, **kwargs):
        assert kwargs["local_files_only"] and kwargs["revision"] == refresh.BERT
        return lambda texts, **kw: {
            "input_ids": [[int(t.split("-")[1]) + 1] for t in texts]
        }

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", tokenizer)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(dataset, "load_dataset", lambda path: (rows, anchors))
    monkeypatch.setattr(
        model, "load_text_encoder_safetensors", lambda folder, device: Encoder()
    )

    out = tmp_path / "output"
    manifest = tmp_path / "items.json"
    args = [
        "text",
        "--offline",
        "--batch-manifest",
        str(manifest),
        "--text-dataset",
        str(tmp_path),
    ]
    weights = tmp_path / "model.safetensors"
    config = tmp_path / "config.json"
    weights.write_bytes(b"fixture")
    config.write_text("{}")
    item = dict(
        checkpoint_dir=str(tmp_path),
        output_dir=str(out),
        checkpoint_sha256=dataset.digest(weights),
        config_sha256="0" * 64,
    )
    manifest.write_text(json.dumps([item]))
    with pytest.raises(ValueError, match="Wrong encoder or config"):
        extract.main(args)
    assert not out.exists()
    item["config_sha256"] = dataset.digest(config)
    manifest.write_text(json.dumps([item]))
    assert extract.main(args) == 0

    class Handle(dict):
        split_name = "synthetic-text"
        run = {
            "resolved_config": {"model_mode": "scratch_small", "loss_name": "mlm_only"}
        }

        def ids(self, s):
            return [f"{s}-{i}" for i in range(16)]

    bank = Handle(load_file(out / "core.safetensors"))
    monkeypatch.setattr(cpu_analysis, "load", lambda ref, cache_dir: bank)
    result = cpu_analysis.analyze_text_run("fixture", rows=rows, anchors=anchors)
    assert result["technical_to_plain_r10"] == 1
    assert result["technical_to_mantis_r10"] == result["extended_r10"] == 1
    rows["test"].reverse()
    with pytest.raises(ValueError, match="Incorrect text evaluation rows"):
        cpu_analysis.analyze_text_run("fixture", rows=rows, anchors=anchors)
