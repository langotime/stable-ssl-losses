"""One-command publisher: uploads staged safetensors to HF Hub and writes immutable Git JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from benchmarks.bank import EXPERIMENTS_ROOT
from benchmarks.common.artifacts import is_full_commit_sha


def publish_extraction(
    stage_dir: Path,
    *,
    run_ref: str,
    extract_id: str,
    repo_id: str,
    experiments_root: Path = EXPERIMENTS_ROOT,
) -> Path:
    """Upload staged extraction safetensors to HF Hub and write pinned ``<extract_id>.json``."""
    from huggingface_hub import HfApi

    exp_id, run_id = run_ref.strip("/").split("/", 1)
    run_dir = experiments_root / exp_id / run_id
    run_json = run_dir / "run.json"
    if not run_json.is_file():
        raise FileNotFoundError(f"Parent run.json not found: {run_json}")
    dest_json = run_dir / f"{extract_id}.json"
    if dest_json.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing extraction manifest: {dest_json}. "
            "Pick a new extract_id to preserve append-only immutability."
        )

    draft_path = stage_dir / "draft_extraction.json"
    draft: dict[str, Any] = json.loads(draft_path.read_text())

    # Validate checkpoint binding against parent run.json before uploading
    run_rec = json.loads(run_json.read_text())
    if draft["checkpoint_sha256"] != run_rec["checkpoint"]["checkpoint_sha256"]:
        raise RuntimeError(
            "checkpoint_sha256 in draft_extraction.json does not match parent run.json!"
        )

    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True)
    path_in_repo = f"{exp_id}/{run_id}/{extract_id}"
    commit_info = api.upload_folder(
        folder_path=str(stage_dir),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type="dataset",
        ignore_patterns=["draft_extraction.json"],
        commit_message=f"Add extraction {path_in_repo}",
    )
    hf_rev = getattr(commit_info, "oid", None)
    if not is_full_commit_sha(hf_rev):
        hf_rev = api.repo_info(repo_id, repo_type="dataset").sha

    record = {
        **draft,
        "repo_id": repo_id,
        "hf_revision": hf_rev,
    }
    dest_json.write_text(json.dumps(record, indent=2) + "\n")
    return dest_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Publish staged embedding extraction to HF Hub.")
    parser.add_argument("stage_dir", type=Path, help="Local directory containing safetensors + draft_extraction.json")
    parser.add_argument("--run", required=True, help="Parent run reference '<exp_id>/<run_id>'")
    parser.add_argument("--extract-id", required=True, help="Unique extraction ID (e.g. 'fp32-v1')")
    parser.add_argument("--repo", default="langotime/stable-ssl-losses-embeddings", help="Target HF Dataset repo")
    args = parser.parse_args(argv)

    dest = publish_extraction(
        args.stage_dir,
        run_ref=args.run,
        extract_id=args.extract_id,
        repo_id=args.repo,
    )
    print(f"Published extraction manifest -> {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
