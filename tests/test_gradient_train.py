"""CPU checks for staged text-head training. Requires the optional text group."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

for package in ("transformers", "sklearn", "safetensors", "yaml"):
    pytest.importorskip(package)

from safetensors.torch import load_file  # noqa: E402

from benchmarks.text import gradient_train as gt  # noqa: E402
from benchmarks.text import projectors  # noqa: E402


def test_matched_heads_and_independent_rng() -> None:
    state = torch.get_rng_state()
    assert len(gt.ARMS) == 9 and not set(gt.ARMS).intersection(projectors.ARMS)
    reference = gt.make_head("raw_affine2", 768, 74)
    for arm in gt.ARMS:
        head = gt.make_head(arm, 768, 74)
        linear = [layer for layer in head if isinstance(layer, nn.Linear)]
        assert len(linear) == {"raw_linear": 1, "raw_affine3": 3}.get(arm, 2)
        assert head[-1].out_features == 256 and head[-1].bias is not None
        assert all(layer.bias is None for layer in linear[:-1])
        assert any(isinstance(x, nn.BatchNorm1d) for x in head) == ("bn" in arm)
        assert any(isinstance(x, nn.LayerNorm) for x in head) == ("ln" in arm)
        assert any(isinstance(x, nn.GELU) for x in head) == ("gelu" in arm)
        if arm.endswith("512"):
            assert head[0].out_features == 512
        elif len(linear) == 2:
            for a, b in zip(linear, reference, strict=True):
                assert torch.equal(a.weight, b.weight)
    assert torch.equal(state, torch.get_rng_state())


def test_staged_training_matches_uninterrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokenizer = SimpleNamespace(
        cls_token_id=101, sep_token_id=102, mask_token_id=103, pad_token_id=0
    )
    monkeypatch.setattr(
        projectors.AutoTokenizer, "from_pretrained", lambda *a, **kw: tokenizer
    )
    arm, seed = "raw_bn_gelu", 75
    monkeypatch.setattr(gt, "ARMS", [arm])

    def data(study: gt.GradientStudy) -> None:
        study.tokens = {
            i: [[10 + j, 11, 12, 13 + int(i) % 4] for j in range(6)]
            for i in study.all_ids
        }

    monkeypatch.setattr(gt.GradientStudy, "training_data", data)
    direct = gt.GradientStudy(tmp_path, tmp_path / "direct", True, seed)
    direct.training_data()
    expected = direct.train(arm, seed)
    staged = gt.GradientStudy(tmp_path, tmp_path / "staged", True, seed)
    run = staged.out / "runs" / f"{seed}-{arm}"
    with pytest.raises(RuntimeError, match="Missing early"):
        staged.run_phase("full")
    staged.run_phase("early")
    partial = json.loads((run / "partial.json").read_text())
    assert partial["trace"] == expected["trace"][:1]
    assert partial["resolved_config"]["steps"] == 2
    assert (run / "resume.pt").is_file() and not (run / "run.json").exists()
    staged.run_phase("early")
    gt.GradientStudy(tmp_path, staged.out, True, seed).run_phase("full")
    result = json.loads((run / "run.json").read_text())
    assert result["trace"] == expected["trace"]
    assert not (run / "resume.pt").exists()
    assert [c["step"] for c in result["intermediate_checkpoints"]] == [0, 1, 2]
    for ck in result["intermediate_checkpoints"]:
        actual = load_file(run / ck["path"])
        reference = load_file(direct.out / "runs" / run.name / ck["path"])
        assert actual["1.1.num_batches_tracked"].item() == ck["step"]
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    monkeypatch.setattr(staged, "model", lambda: pytest.fail("retrained"))
    staged.run_phase("early")
    staged.run_phase("full")
