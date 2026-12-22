"""Small CPU checks for the shared-text archive path."""

import json

import numpy as np
import pytest
import torch

from benchmarks.examples.shared_archive import diagnostic, probe
from benchmarks.examples.shared_replay import replay
from benchmarks.text.model import TextModelConfig, build_text_encoder


def test_training_probe_preserves_batchnorm() -> None:
    model = build_text_encoder(
        TextModelConfig(mode="micro_smoke", proj_norm="batch", vocab_size=256)
    )
    before = {k: v.clone() for k, v in model.named_buffers()}
    ids = torch.randint(0, 256, (12, 10))
    stats = probe(model, dict(input_ids=ids, attention_mask=torch.ones_like(ids)), 100)
    assert model.training and stats["step"] == 100
    assert 1 <= stats["backbone"] <= 12
    assert 1 <= stats["projector"] <= 12
    assert all(torch.equal(v, before[k]) for k, v in model.named_buffers())


def test_partial_bundle_is_rejected(tmp_path) -> None:
    diagnostic(tmp_path, "pure_a", ["sample"], np.ones((1, 4), dtype=np.float32))
    (tmp_path / "draft_extraction.json").write_text(
        json.dumps(
            dict(
                split=dict(name="text-eval-v1"), precision="fp32_notf32", autocast=False
            )
        )
    )
    with pytest.raises(FileNotFoundError):
        replay(tmp_path)
