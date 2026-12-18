"""Canonical length-prefixed encoding, SHA-256 hashing, and bounded output truncation."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from pathlib import PurePosixPath

_TAG_RE = re.compile(r"\A[!-~]+\Z")


def normalize_posix_path(path: str) -> str:
    """Normalize a repository-relative path to POSIX forward slashes."""
    return PurePosixPath(path.replace("\\", "/")).as_posix()


def enc(tag: str, *fields: str) -> bytes:
    """Encode a tag and length-prefixed UTF-8 fields into canonical bytes."""
    if not isinstance(tag, str) or not _TAG_RE.match(tag):
        raise ValueError(f"invalid canon tag: {tag!r}")
    parts = [tag.encode("ascii")]
    for field in fields:
        raw = field.encode("utf-8")
        parts.append(f"{len(raw)}:".encode("ascii") + raw)
    return b" ".join(parts) + b"\n"


def sha(data: bytes) -> str:
    """Return a prefixed SHA-256 hex digest for canonical bytes."""
    return "sha256:" + hashlib.sha256(data).hexdigest()


def env_fingerprint(adapter: str, tool_version: str, config_blobs: Mapping[str, bytes]) -> str:
    """Compute a deterministic environment fingerprint across adapter, version, and config blobs."""
    chunks = [enc("env/1", adapter, tool_version)]
    normalized = [
        (normalize_posix_path(path), blob)
        for path, blob in config_blobs.items()
    ]
    normalized.sort(key=lambda item: (item[0].encode("utf-8"), sha(item[1]).encode("ascii")))
    for posix_path, blob in normalized:
        chunks.append(enc("cfg", posix_path, sha(blob)))
    return sha(b"".join(chunks))


def _utf8_head_end(raw: bytes, limit: int) -> int:
    i = min(max(limit, 0), len(raw))
    while 0 < i < len(raw) and (raw[i] & 0xC0) == 0x80:
        i -= 1
    return i


def _utf8_tail_start(raw: bytes, start: int) -> int:
    j = max(0, min(start, len(raw)))
    while j < len(raw) and (raw[j] & 0xC0) == 0x80:
        j += 1
    return j


def _elision_marker(elided_bytes: int) -> bytes:
    return f"\n…[rung: {elided_bytes} bytes elided]…\n".encode()


def truncate(text: str, cap: int = 8192) -> str:
    """Cap UTF-8 text to at most `cap` bytes, eliding the middle on valid UTF-8 boundaries."""
    if cap < 0:
        raise ValueError(f"cap must be non-negative, got {cap}")
    raw = text.encode("utf-8")
    if len(raw) <= cap:
        return text

    max_marker_len = len(_elision_marker(len(raw)))
    if cap < max_marker_len:
        return raw[: _utf8_head_end(raw, cap)].decode("utf-8")

    avail = cap - max_marker_len
    head_budget = avail // 2
    tail_budget = avail - head_budget
    head_end = _utf8_head_end(raw, head_budget)
    tail_start = _utf8_tail_start(raw, len(raw) - tail_budget)
    marker = _elision_marker(tail_start - head_end)

    refined_avail = cap - len(marker)
    if refined_avail > avail:
        hb2 = refined_avail // 2
        tb2 = refined_avail - hb2
        he2 = _utf8_head_end(raw, hb2)
        ts2 = _utf8_tail_start(raw, len(raw) - tb2)
        m2 = _elision_marker(ts2 - he2)
        if he2 + len(m2) + (len(raw) - ts2) <= cap:
            head_end, tail_start, marker = he2, ts2, m2

    return (raw[:head_end] + marker + raw[tail_start:]).decode("utf-8")
