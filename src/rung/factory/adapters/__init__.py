"""Language semantic adapter protocol and unavailability errors."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

from rung.factory.ir import CommitGraph


class AdapterUnavailable(RuntimeError):
    """Raised when a required language toolchain or runtime dependency is missing or unusable."""


@runtime_checkable
class SemanticAdapter(Protocol):
    """Protocol implemented by compiler-backed per-commit semantic IR extractors."""

    def env_hash(self, repo_root: Path, commit_sha: str) -> str: ...

    def extract(
        self,
        repo_root: Path,
        commit_sha: str,
        paths: Sequence[str] | None = None,
    ) -> CommitGraph: ...

    def close(self) -> None: ...


__all__ = ["AdapterUnavailable", "SemanticAdapter"]
