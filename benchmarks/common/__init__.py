"""Shared runtime, artifact verification, and result comparison helpers."""

from .artifacts import (
    ArtifactSpec,
    ensure_hf_file,
    ensure_url_file,
    get_cache_dir,
    load_manifest,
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
    "compute_rankme_and_pr",
    "ensure_hf_file",
    "ensure_url_file",
    "get_cache_dir",
    "load_manifest",
    "load_reference_json",
    "paired_bootstrap_diff_ci",
    "save_run_result",
    "seed_everything",
    "sha256_file",
]
