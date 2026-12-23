import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from benchmarks.text import refresh as r  # noqa: E402


def test_matrix():
    matrix = json.loads(r.MATRIX.read_text())
    assert len(matrix) == 175 and sum(c["steps"] for c in matrix.values()) == 886500
    for c in matrix.values():
        if c["loss_name"] != "mlm_only":
            r.objective(c)
        if r.pool(c) in ("twins", "seen"):
            a, b = [r.indices(c, i) for i in range(2)]
            assert np.all(a < 29600)
            if "samebatch" in c["corpus_family"]:
                x = dict(
                    c, corpus_family=c["corpus_family"].replace("samebatch", "adjacent")
                )
                v, w = [r.indices(x, i) for i in range(2)]
                assert sorted(np.r_[a, b]) == sorted(np.r_[v, w])
                assert set(v[v >= 20000] ^ 1) == set(w[w >= 20000])
                assert set(a[a >= 20000] ^ 1) == set(a[a >= 20000])


def test_resume_mid_pair(tmp_path):
    tok = SimpleNamespace(
        cls_token_id=101, sep_token_id=102, mask_token_id=103, pad_token_id=0
    )
    groups = [
        [[124, 130, 113, i % 100 + 110], [120, 140, 170, 114]] for i in range(29600)
    ]
    c = next(
        v
        for v in json.loads(r.MATRIX.read_text()).values()
        if "adjacent" in v.get("corpus_family", "")
    )
    c.update(steps=4, batch_size=8, loss_kwargs=dict(num_slices=16, n_global=2))

    def trial(directory, stop=None):
        r.seed_everything(46)
        m = r.build_text_encoder(
            r.TextModelConfig(mode="micro_smoke", proj_out_dim=12, vocab_size=256)
        )
        record = r.train(c, m, None, groups, tok, directory, "example", stop=stop)
        return m, record

    full, a = trial(tmp_path / "full")
    trial(tmp_path / "split", 1)
    resumed, b = trial(tmp_path / "split")
    assert a["loss"] == b["loss"] and a["step"] == b["step"] == 4
    for k, v in full.state_dict().items():
        assert torch.equal(v, resumed.state_dict()[k])


def test_window_views_and_anchors():
    tok = SimpleNamespace(
        cls_token_id=101, sep_token_id=102, mask_token_id=103, pad_token_id=0
    )
    groups = [
        [[124, 130, 113, i + 110], [120, 140, 170, i + 110]] for i in range(29600)
    ]
    matrix = json.loads(r.MATRIX.read_text())
    for c in matrix.values():
        if c["loss_name"] == "historical_sigreg_half_range":
            assert c["loss_kwargs"]["n_global"] == 2
    c = next(v for v in matrix.values() if "adjacent" in v.get("corpus_family", ""))

    def views(c):
        return sorted(
            tuple(row)
            for i in (0, 1)
            for row in r.batch(c, i, groups, tok, "cpu")[0].tolist()
        )

    assert views(c) == views(
        dict(c, corpus_family=c["corpus_family"].replace("adjacent", "samebatch"))
    )
