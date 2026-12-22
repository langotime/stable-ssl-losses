"""Shared runtime, artifact verification, and result comparison helpers (PyTorch-free import)."""

from .artifacts import (
    ArtifactSpec,
    compute_ordered_samples_sha256,
    ensure_hf_file,
    ensure_url_file,
    get_cache_dir,
    is_full_commit_sha,
    is_full_sha256,
    load_manifest,
    load_split_jsonl_gz,
    sha256_file,
)
from .results import compare_with_reference, load_reference_json, save_run_result
from .runtime import (
    assert_no_grad_accum_trap,
    collect_environment_metadata,
    compute_rankme_and_pr,
    paired_bootstrap_diff_ci,
    seed_everything,
)

__all__ = [
    "ArtifactSpec",
    "assert_no_grad_accum_trap",
    "collect_environment_metadata",
    "compare_with_reference",
    "compute_ordered_samples_sha256",
    "compute_rankme_and_pr",
    "ensure_hf_file",
    "ensure_url_file",
    "get_cache_dir",
    "is_full_commit_sha",
    "is_full_sha256",
    "load_manifest",
    "load_reference_json",
    "load_split_jsonl_gz",
    "paired_bootstrap_diff_ci",
    "save_run_result",
    "seed_everything",
    "sha256_file",
]
