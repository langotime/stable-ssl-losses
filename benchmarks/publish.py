"""One-command publisher: uploads staged safetensors to HF Hub (single or atomic batch) and writes immutable Git JSON."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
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


def publish_extractions_batch(
    items: list[dict[str, Any]],
    *,
    repo_id: str,
    commit_message: str | None = None,
    experiments_root: Path = EXPERIMENTS_ROOT,
) -> list[Path]:
    """Validate and upload a batch of staged extractions in one atomic HF commit."""
    from huggingface_hub import HfApi

    if not items:
        return []

    validated: list[tuple[str, str, str, Path, dict[str, Any], Path]] = []
    for item in items:
        run_ref = str(item["run_ref"])
        extract_id = str(item["extract_id"])
        stage_dir = Path(item["stage_dir"])
        exp_id, run_id = run_ref.strip("/").split("/", 1)
        run_dir = experiments_root / exp_id / run_id
        run_json = run_dir / "run.json"
        if not run_json.is_file():
            raise FileNotFoundError(f"Parent run.json not found: {run_json}")
        dest_json = run_dir / f"{extract_id}.json"
        if dest_json.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing extraction manifest: {dest_json}."
            )
        draft = json.loads((stage_dir / "draft_extraction.json").read_text())
        run_rec = json.loads(run_json.read_text())
        if draft["checkpoint_sha256"] != run_rec["checkpoint"]["checkpoint_sha256"]:
            raise RuntimeError(
                f"checkpoint_sha256 mismatch for {run_ref}: "
                f"draft={draft['checkpoint_sha256']} vs run={run_rec['checkpoint']['checkpoint_sha256']}"
            )
        for fname in draft["files"]:
            if not (stage_dir / fname).is_file():
                raise FileNotFoundError(f"Missing staged tensor file {stage_dir / fname}")
        validated.append((exp_id, run_id, extract_id, stage_dir, draft, dest_json))

    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="ssl_pub_batch_") as tmp_str:
        tmp_root = Path(tmp_str)
        for exp_id, run_id, extract_id, stage_dir, draft, _ in validated:
            rel_dir = tmp_root / exp_id / run_id / extract_id
            rel_dir.mkdir(parents=True, exist_ok=True)
            for fname in draft["files"]:
                src = (stage_dir / fname).resolve()
                dst = rel_dir / fname
                try:
                    dst.symlink_to(src)
                except OSError:
                    shutil.copy2(src, dst)

        msg = commit_message or f"Add {len(validated)} extractions to embedding bank"
        commit_info = api.upload_folder(
            folder_path=str(tmp_root),
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=msg,
        )
        hf_rev = getattr(commit_info, "oid", None)
        if not is_full_commit_sha(hf_rev):
            hf_rev = api.repo_info(repo_id, repo_type="dataset").sha

    written: list[Path] = []
    for _, _, _, _, draft, dest_json in validated:
        record = {
            **draft,
            "repo_id": repo_id,
            "hf_revision": hf_rev,
        }
        dest_json.write_text(json.dumps(record, indent=2) + "\n")
        written.append(dest_json)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Publish staged embedding extraction(s) to HF Hub.")
    parser.add_argument("stage_dir", type=Path, nargs="?", default=None, help="Single staged directory")
    parser.add_argument("--run", default=None, help="Parent run reference '<exp_id>/<run_id>'")
    parser.add_argument("--extract-id", default=None, help="Unique extraction ID (e.g. 'fp32-v1')")
    parser.add_argument("--batch-manifest", type=Path, default=None, help="JSON list of {stage_dir, run_ref, extract_id}")
    parser.add_argument("--commit-message", default=None)
    parser.add_argument("--repo", default="langotime/stable-ssl-losses-embeddings", help="Target HF Dataset repo")
    args = parser.parse_args(argv)

    if args.batch_manifest is not None:
        items = json.loads(args.batch_manifest.read_text())
        written = publish_extractions_batch(
            items,
            repo_id=args.repo,
            commit_message=args.commit_message,
        )
        print(f"Published {len(written)} extraction manifests in one HF commit.")
        return 0

    if args.stage_dir is None or not args.run or not args.extract_id:
        raise SystemExit("Provide either --batch-manifest OR (stage_dir --run <exp/run> --extract-id <id>).")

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
