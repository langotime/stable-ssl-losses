"""Private checkpoints, train-only rank probes and canonical extraction."""

import json
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file
from transformers import AutoTokenizer

from benchmarks.common.artifacts import sha256_file
from benchmarks.common.runtime import compute_rankme_and_pr
from benchmarks.examples.cpu_analysis import _load_frozen_anchors
from benchmarks.examples.shared_replay import replay
from benchmarks.extract import (
    SPLITS_ROOT,
    extract_text_embeddings,
    load_canonical_text_eval_splits,
)
from benchmarks.text.model import (
    load_text_encoder_safetensors,
    save_text_encoder_safetensors,
)


@torch.no_grad()
def probe(model, tokens: dict, step: int) -> dict:
    model.eval()
    try:
        h, z = model(**tokens)
        return dict(
            step=step,
            **{
                name: compute_rankme_and_pr(x.cpu().numpy())["rankme"]
                for name, x in (("backbone", h), ("projector", z))
            },
        )
    finally:
        model.train()


def checkpoint(root: Path, model, tokenizer, metadata: dict) -> None:
    root.mkdir(parents=True, exist_ok=False)
    save_text_encoder_safetensors(model, root, metadata=metadata)
    tokenizer.save_pretrained(root / "tokenizer")
    model.backbone.config.to_json_file(root / "backbone.json", use_diff=False)
    restored = load_text_encoder_safetensors(root)
    for k, v in model.state_dict().items():
        if not torch.equal(v.cpu(), restored.state_dict()[k]):
            raise ValueError(f"State mismatch at {k}")
    # Confirm that the saved tokenizer is usable without the source hub.
    test = ["An unseen signal over time."]
    local = AutoTokenizer.from_pretrained(root / "tokenizer", local_files_only=True)
    assert local(test)["input_ids"] == tokenizer(test)["input_ids"]
    (root / "checkpoint.sha256").write_text(
        sha256_file(root / "model.safetensors") + "\n"
    )


def export(root: Path, device: str, commit: str) -> None:
    model = load_text_encoder_safetensors(root)
    tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer", local_files_only=True)
    digest = sha256_file(root / "model.safetensors")
    assert digest == (root / "checkpoint.sha256").read_text().strip()
    order = SPLITS_ROOT / "text-eval-v1.jsonl.gz"
    shutil.copyfile(order, root / order.name)
    extract_text_embeddings(
        model,
        split_texts=load_canonical_text_eval_splits(),
        tokenizer=tokenizer,
        split_name="text-eval-v1",
        split_jsonl_gz=order,
        run_ref=root.name,
        extract_id="fp32-v1",
        checkpoint_sha256=digest,
        output_dir=root,
        device=torch.device(device),
        extract_commit_override=commit,
    )
    save_file(
        {
            f"{s}_{k}": v
            for s, group in zip(("a", "b"), _load_frozen_anchors(), strict=True)
            for k, v in group.items()
            if k in ("fit_anchors", "val_anchors", "test_anchors")
        },
        str(root / "anchors.safetensors"),
    )
    files = {
        str(p.relative_to(root)): sha256_file(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != "checksums.json"
    }
    (root / "checksums.json").write_text(json.dumps(files, indent=2) + "\n")
    result = replay(root)
    (root / "v1.json").write_text(json.dumps(result, allow_nan=False) + "\n")
    files["v1.json"] = sha256_file(root / "v1.json")
    (root / "checksums.json").write_text(json.dumps(files, indent=2) + "\n")


def diagnostic(root: Path, key: str, texts, embeddings: np.ndarray) -> None:
    import hashlib

    ids = [hashlib.sha256(t.encode()).hexdigest() for t in texts]
    save_file(
        {"cls_last": embeddings},
        str(root / f"{key}.safetensors"),
        metadata={"ordered_text_hashes": json.dumps(ids)},
    )
