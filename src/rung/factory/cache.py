"""External content-addressed cache for per-commit dependency IR graphs."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

from rung.factory.canon import enc, sha
from rung.factory.ir import SCHEMA_VERSION, CommitGraph, commit_graph_from_dict, to_dict


def default_cache_dir() -> Path:
    """Return the external factory cache directory, never inside a target repository."""
    override = os.environ.get("RUNG_CACHE_DIR")
    if override:
        return Path(override) / "factory"
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA")
        base = Path(local_app_data) if local_app_data else Path.home() / "AppData" / "Local"
        return base / "rung" / "factory"
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg_cache) if xdg_cache else Path.home() / ".cache"
    return base / "rung" / "factory"


class GraphCache:
    """Content-addressed JSON cache keyed by `(SCHEMA_VERSION, commit_sha, env_hash)`."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = root if root is not None else default_cache_dir()

    def key(self, commit_sha: str, env_hash: str) -> str:
        """Compute the canonical hex cache key for `(commit_sha, env_hash)`."""
        return sha(enc("graphcache/1", str(SCHEMA_VERSION), commit_sha, env_hash)).split(":", 1)[1]

    def _entry_path(self, commit_sha: str, env_hash: str) -> Path:
        digest = self.key(commit_sha, env_hash)
        return self.root / f"{digest}.json"

    def get(self, commit_sha: str, env_hash: str) -> CommitGraph | None:
        """Load a cached `CommitGraph`, returning `None` on miss, corruption, or schema mismatch."""
        path = self._entry_path(commit_sha, env_hash)
        try:
            raw_text = path.read_text(encoding="utf-8")
            payload = json.loads(raw_text)
            if not isinstance(payload, dict):
                return None
            graph = commit_graph_from_dict(payload)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
            return None
        if graph.commit_sha != commit_sha or graph.env_hash != env_hash:
            return None
        return graph

    def put(self, graph: CommitGraph) -> Path:
        """Atomically persist `graph` into the external cache and return its path."""
        target = self._entry_path(graph.commit_sha, graph.env_hash)
        target.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(to_dict(graph), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=target.parent,
                prefix=f".{target.stem}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_path = handle.name
                handle.write(serialized)
            os.replace(tmp_path, target)
            tmp_path = None
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
        return target
