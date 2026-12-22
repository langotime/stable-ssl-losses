import csv
import json
import sys

import pytest

torch = pytest.importorskip("torch")
load_file = pytest.importorskip("safetensors.torch").load_file
pytest.importorskip("sklearn")

from benchmarks.examples.visreg_ablation import drawdown, main, split, terms  # noqa: E402
from benchmarks.examples.visreg_analysis import analyze  # noqa: E402
from losses import VISRegLoss  # noqa: E402


def test_four_crop_ablation_matches_public_loss():
    z = torch.randn(4, 16, 8, generator=torch.Generator().manual_seed(13), requires_grad=True)
    loss = VISRegLoss(n_global=4, num_slices=64, lamb=0.6, scale_weight=0.5, shape_weight=2, center_weight=0.5)
    public = loss(z, generator=torch.Generator().manual_seed(42))
    detached, parts, s = terms(z, loss, 42, False)
    live = terms(z, loss, 42, True)[0]
    torch.testing.assert_close(detached, public, rtol=0, atol=0)
    torch.testing.assert_close(live, public, rtol=0, atol=0)
    d = torch.autograd.grad(parts["shape"], z, retain_graph=True)[0]
    g, h, k = [torch.autograd.grad(t, z)[0] for t in (public, detached, live)]
    torch.testing.assert_close(g, h)
    x = z - z.mean(1, keepdim=True)
    assert s.min() > 1e-6
    col = x * ((d * x).sum(1, keepdim=True) / x.square().sum(1, keepdim=True))
    torch.testing.assert_close(h - k, loss.lamb * loss.shape_weight * col, atol=1e-7, rtol=1e-5)


def test_ablation_window_and_split():
    train, bank, dev = split([i % 10 for i in range(9469)], False)
    assert len(train) // 256 == 36 and len(dev) == 250 and len(bank) == 1000
    assert set(bank) <= set(train) and set(train).isdisjoint(dev)
    assert drawdown([3, 5, 5, 2, 3, 5, 4]) == (2, 4, 6)
    assert drawdown([3, 5, 5, 2, 3]) == (2, 4, None)


def test_ablation_fork_replays_original(tmp_path, monkeypatch):
    pytest.importorskip("timm")
    pytest.importorskip("torchvision")
    monkeypatch.setattr(sys, "argv", ["ablation", "--smoke", "--seed", "42", "--out", str(tmp_path)])
    main()

    def history(mode):
        with (tmp_path / mode / "steps.csv").open() as f:
            return list(csv.DictReader(f))

    base = history("detach")
    # Simulate interruption after the final resume checkpoint but before the completion marker.
    (tmp_path / "detach/done.json").unlink()
    main()
    assert history("detach") == base
    repeat = history("fork-detach")
    live = history("fork-live")
    assert live[0]["total"] == repeat[0]["total"]
    assert live[0]["grad_proj"] != repeat[0]["grad_proj"]
    for expected, actual in zip(base[-len(repeat) :], repeat, strict=True):
        assert expected.items() <= actual.items()
    ep = json.loads((tmp_path / "fork-detach/done.json").read_text())["last"]
    a, b = [load_file(tmp_path / mode / f"panel-{ep:03}.safetensors") for mode in ("detach", "fork-detach")]
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert analyze(tmp_path)["fork"]["max_replay_error_pp"] == 0
