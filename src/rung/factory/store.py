"""SQLite WAL factory state store for projects, cached IR, plans, leases, and single-use tickets."""

from __future__ import annotations

import json
import secrets
import sqlite3
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from rung.factory.ir import (
    SCHEMA_VERSION,
    CommitGraph,
    WavePlan,
    commit_graph_from_dict,
    to_dict,
)
from rung.factory.tickets import key_id

ALLOWED_JOB_STATES: frozenset[str] = frozenset(
    {
        "open",
        "leased",
        "landed",
        "failed",
        "bisected",
        "cas_conflict",
        "superseded",
    }
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS project (
    name TEXT PRIMARY KEY,
    repo_path TEXT NOT NULL,
    base_ref TEXT NOT NULL,
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS server_key (
    kid TEXT PRIMARY KEY,
    secret BLOB NOT NULL,
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS facts_cache (
    project TEXT NOT NULL REFERENCES project(name) ON DELETE CASCADE,
    commit_sha TEXT NOT NULL,
    env_hash TEXT NOT NULL,
    schema_version INTEGER NOT NULL,
    graph_json TEXT NOT NULL,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (project, commit_sha, env_hash, schema_version)
);

CREATE TABLE IF NOT EXISTS branch_submission (
    project TEXT NOT NULL REFERENCES project(name) ON DELETE CASCADE,
    ref TEXT NOT NULL,
    head_sha TEXT NOT NULL,
    env_hash TEXT NOT NULL,
    submitted_by TEXT NOT NULL,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (project, ref)
);

CREATE TABLE IF NOT EXISTS latest_plan (
    project TEXT PRIMARY KEY REFERENCES project(name) ON DELETE CASCADE,
    plan_hash TEXT NOT NULL,
    plan_json TEXT NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS wave_job (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project TEXT NOT NULL REFERENCES project(name) ON DELETE CASCADE,
    plan_hash TEXT NOT NULL,
    wave_index INTEGER NOT NULL,
    refs_json TEXT NOT NULL,
    mode TEXT NOT NULL,
    base_sha TEXT NOT NULL,
    candidate_sha TEXT,
    env_hash TEXT NOT NULL,
    state TEXT NOT NULL,
    worker_id TEXT,
    ticket_jti TEXT,
    leased_until INTEGER,
    verdict TEXT,
    diagnostics TEXT,
    repair_ticket_json TEXT,
    created_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_wave_job_claim
    ON wave_job (project, state, wave_index, id);

CREATE TABLE IF NOT EXISTS ticket_use (
    jti TEXT PRIMARY KEY,
    job_id INTEGER NOT NULL,
    used_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS landing_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project TEXT NOT NULL REFERENCES project(name) ON DELETE CASCADE,
    base_before TEXT NOT NULL,
    base_after TEXT NOT NULL,
    landed_refs_json TEXT NOT NULL,
    plan_hash TEXT NOT NULL,
    ticket_jti TEXT NOT NULL,
    landed_at INTEGER NOT NULL
);
"""


@dataclass(frozen=True)
class ProjectRow:
    """Registered repository project tracked by the factory store."""

    name: str
    repo_path: str
    base_ref: str
    created_at: int


@dataclass(frozen=True)
class SubmissionRow:
    """Latest branch head submission recorded for a project ref."""

    project: str
    ref: str
    head_sha: str
    env_hash: str
    submitted_by: str
    updated_at: int


@dataclass(frozen=True)
class WaveJobRow:
    """Persistent wave verification/landing job and lease record."""

    id: int
    project: str
    plan_hash: str
    wave_index: int
    refs: tuple[str, ...]
    mode: str
    base_sha: str
    candidate_sha: str | None
    env_hash: str
    state: str
    worker_id: str | None
    ticket_jti: str | None
    leased_until: int | None
    verdict: str | None
    diagnostics: str | None
    repair_ticket_json: str | None
    created_at: int


@dataclass(frozen=True)
class LandingRow:
    """Immutable audit record of an atomic base ref advancement."""

    id: int
    project: str
    base_before: str
    base_after: str
    landed_refs: tuple[str, ...]
    plan_hash: str
    ticket_jti: str
    landed_at: int


def _now(now: int | None) -> int:
    if now is None:
        return int(time.time())
    if isinstance(now, bool) or not isinstance(now, int):
        raise TypeError(f"now must be int | None, got {type(now).__name__}")
    return now


def _require_non_empty_str(val: str, name: str) -> str:
    if not isinstance(val, str) or not val:
        raise ValueError(f"{name} must be a non-empty str")
    return val


def _row_to_project(row: sqlite3.Row) -> ProjectRow:
    return ProjectRow(
        name=str(row["name"]),
        repo_path=str(row["repo_path"]),
        base_ref=str(row["base_ref"]),
        created_at=int(row["created_at"]),
    )


def _row_to_submission(row: sqlite3.Row) -> SubmissionRow:
    return SubmissionRow(
        project=str(row["project"]),
        ref=str(row["ref"]),
        head_sha=str(row["head_sha"]),
        env_hash=str(row["env_hash"]),
        submitted_by=str(row["submitted_by"]),
        updated_at=int(row["updated_at"]),
    )


def _row_to_wave_job(row: sqlite3.Row) -> WaveJobRow:
    refs_raw = json.loads(str(row["refs_json"]))
    if not isinstance(refs_raw, list) or not all(isinstance(r, str) for r in refs_raw):
        raise ValueError("corrupted refs_json in wave_job")
    return WaveJobRow(
        id=int(row["id"]),
        project=str(row["project"]),
        plan_hash=str(row["plan_hash"]),
        wave_index=int(row["wave_index"]),
        refs=tuple(refs_raw),
        mode=str(row["mode"]),
        base_sha=str(row["base_sha"]),
        candidate_sha=cast(str | None, row["candidate_sha"]),
        env_hash=str(row["env_hash"]),
        state=str(row["state"]),
        worker_id=cast(str | None, row["worker_id"]),
        ticket_jti=cast(str | None, row["ticket_jti"]),
        leased_until=int(row["leased_until"]) if row["leased_until"] is not None else None,
        verdict=cast(str | None, row["verdict"]),
        diagnostics=cast(str | None, row["diagnostics"]),
        repair_ticket_json=cast(str | None, row["repair_ticket_json"]),
        created_at=int(row["created_at"]),
    )


def _row_to_landing(row: sqlite3.Row) -> LandingRow:
    refs_raw = json.loads(str(row["landed_refs_json"]))
    if not isinstance(refs_raw, list) or not all(isinstance(r, str) for r in refs_raw):
        raise ValueError("corrupted landed_refs_json in landing_history")
    return LandingRow(
        id=int(row["id"]),
        project=str(row["project"]),
        base_before=str(row["base_before"]),
        base_after=str(row["base_after"]),
        landed_refs=tuple(refs_raw),
        plan_hash=str(row["plan_hash"]),
        ticket_jti=str(row["ticket_jti"]),
        landed_at=int(row["landed_at"]),
    )


_WAVE_JOB_COLS = (
    "id, project, plan_hash, wave_index, refs_json, mode, base_sha, candidate_sha, "
    "env_hash, state, worker_id, ticket_jti, leased_until, verdict, diagnostics, "
    "repair_ticket_json, created_at"
)


class SQLiteFactoryStore:
    """Thread-safe SQLite WAL store for factory coordination, IR cache, leases, and ticket replay."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = Path(db_path)
        if str(self._db_path) != ":memory:":
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._closed = False
        self._conn = sqlite3.connect(
            str(self._db_path),
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=5000")
        with self._tx(write=True) as conn:
            conn.executescript(_SCHEMA_SQL)

    def __enter__(self) -> SQLiteFactoryStore:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    @contextmanager
    def _tx(self, *, write: bool = True) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if self._closed:
                raise RuntimeError("SQLiteFactoryStore is closed")
            if write:
                self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                if write and self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise
            else:
                if write and self._conn.in_transaction:
                    self._conn.execute("COMMIT")

    def signing_key(self) -> tuple[str, bytes]:
        """Return the newest `(kid, secret)` or generate and persist a fresh 32-byte key."""
        with self._tx(write=True) as conn:
            row = conn.execute(
                "SELECT kid, secret FROM server_key ORDER BY created_at DESC, rowid DESC LIMIT 1"
            ).fetchone()
            if row is not None:
                return str(row["kid"]), bytes(row["secret"])

            secret = secrets.token_bytes(32)
            kid = key_id(secret)
            conn.execute(
                "INSERT INTO server_key (kid, secret, created_at) VALUES (?, ?, ?)",
                (kid, secret, int(time.time())),
            )
            return kid, secret

    def key_secret(self, kid: str) -> bytes | None:
        """Look up a signing secret by key identifier, returning `None` if unknown."""
        if not kid:
            return None
        with self._tx(write=False) as conn:
            row = conn.execute("SELECT secret FROM server_key WHERE kid = ?", (kid,)).fetchone()
            return bytes(row["secret"]) if row is not None else None

    def register_project(
        self,
        name: str,
        repo_path: str,
        base_ref: str = "main",
        now: int | None = None,
    ) -> ProjectRow:
        """Insert or update a project registration."""
        _require_non_empty_str(name, "name")
        _require_non_empty_str(repo_path, "repo_path")
        _require_non_empty_str(base_ref, "base_ref")
        ts = _now(now)
        with self._tx(write=True) as conn:
            conn.execute(
                """
                INSERT INTO project (name, repo_path, base_ref, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    repo_path = excluded.repo_path,
                    base_ref = excluded.base_ref
                """,
                (name, repo_path, base_ref, ts),
            )
            row = conn.execute(
                "SELECT name, repo_path, base_ref, created_at FROM project WHERE name = ?",
                (name,),
            ).fetchone()
            assert row is not None
            return _row_to_project(row)

    def get_project(self, name: str) -> ProjectRow | None:
        """Fetch a registered project by name, or `None` if missing."""
        with self._tx(write=False) as conn:
            row = conn.execute(
                "SELECT name, repo_path, base_ref, created_at FROM project WHERE name = ?",
                (name,),
            ).fetchone()
            return _row_to_project(row) if row is not None else None

    def put_facts(self, project: str, graph: CommitGraph, now: int | None = None) -> None:
        """Persist a serialized `CommitGraph` in `facts_cache`."""
        _require_non_empty_str(project, "project")
        ts = _now(now)
        payload = json.dumps(to_dict(graph), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        with self._tx(write=True) as conn:
            conn.execute(
                """
                INSERT INTO facts_cache (project, commit_sha, env_hash, schema_version, graph_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(project, commit_sha, env_hash, schema_version) DO UPDATE SET
                    graph_json = excluded.graph_json,
                    updated_at = excluded.updated_at
                """,
                (project, graph.commit_sha, graph.env_hash, graph.schema_version, payload, ts),
            )

    def get_facts(
        self,
        project: str,
        commit_sha: str,
        env_hash: str | None = None,
    ) -> CommitGraph | None:
        """Retrieve a cached `CommitGraph` for `(project, commit_sha)` and current `SCHEMA_VERSION`."""
        with self._tx(write=False) as conn:
            if env_hash is not None:
                row = conn.execute(
                    """
                    SELECT graph_json FROM facts_cache
                    WHERE project = ? AND commit_sha = ? AND env_hash = ? AND schema_version = ?
                    LIMIT 1
                    """,
                    (project, commit_sha, env_hash, SCHEMA_VERSION),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT graph_json FROM facts_cache
                    WHERE project = ? AND commit_sha = ? AND schema_version = ?
                    ORDER BY updated_at DESC, rowid DESC
                    LIMIT 1
                    """,
                    (project, commit_sha, SCHEMA_VERSION),
                ).fetchone()
            if row is None:
                return None
            parsed = json.loads(str(row["graph_json"]))
            if not isinstance(parsed, dict):
                raise ValueError("corrupted graph_json in facts_cache")
            return commit_graph_from_dict(parsed)

    def upsert_submission(
        self,
        project: str,
        ref: str,
        head_sha: str,
        env_hash: str,
        submitted_by: str,
        now: int | None = None,
    ) -> SubmissionRow:
        """Record or update a branch submission for a project ref."""
        _require_non_empty_str(project, "project")
        _require_non_empty_str(ref, "ref")
        _require_non_empty_str(head_sha, "head_sha")
        _require_non_empty_str(submitted_by, "submitted_by")
        ts = _now(now)
        with self._tx(write=True) as conn:
            conn.execute(
                """
                INSERT INTO branch_submission (project, ref, head_sha, env_hash, submitted_by, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(project, ref) DO UPDATE SET
                    head_sha = excluded.head_sha,
                    env_hash = excluded.env_hash,
                    submitted_by = excluded.submitted_by,
                    updated_at = excluded.updated_at
                """,
                (project, ref, head_sha, env_hash, submitted_by, ts),
            )
            row = conn.execute(
                """
                SELECT project, ref, head_sha, env_hash, submitted_by, updated_at
                FROM branch_submission
                WHERE project = ? AND ref = ?
                """,
                (project, ref),
            ).fetchone()
            assert row is not None
            return _row_to_submission(row)

    def list_submissions(self, project: str) -> list[SubmissionRow]:
        """List all branch submissions for `project` ordered by ref."""
        with self._tx(write=False) as conn:
            rows = conn.execute(
                """
                SELECT project, ref, head_sha, env_hash, submitted_by, updated_at
                FROM branch_submission
                WHERE project = ?
                ORDER BY ref ASC
                """,
                (project,),
            ).fetchall()
            return [_row_to_submission(r) for r in rows]

    def save_plan(self, project: str, plan: WavePlan, now: int | None = None) -> None:
        """Persist the latest serialized `WavePlan` for `project`."""
        _require_non_empty_str(project, "project")
        ts = _now(now)
        plan_json = json.dumps(to_dict(plan), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        with self._tx(write=True) as conn:
            conn.execute(
                """
                INSERT INTO latest_plan (project, plan_hash, plan_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(project) DO UPDATE SET
                    plan_hash = excluded.plan_hash,
                    plan_json = excluded.plan_json,
                    updated_at = excluded.updated_at
                """,
                (project, plan.plan_hash, plan_json, ts),
            )

    def latest_plan(self, project: str) -> dict[str, Any] | None:
        """Return the latest stored plan dictionary for `project`, or `None`."""
        with self._tx(write=False) as conn:
            row = conn.execute(
                "SELECT plan_json FROM latest_plan WHERE project = ?",
                (project,),
            ).fetchone()
            if row is None:
                return None
            loaded = json.loads(str(row["plan_json"]))
            if not isinstance(loaded, dict):
                raise ValueError("corrupted plan_json in latest_plan")
            return cast(dict[str, Any], loaded)

    def supersede_open_jobs(self, project: str) -> int:
        """Mark all `'open'` jobs for `project` as `'superseded'` and return affected count."""
        with self._tx(write=True) as conn:
            cur = conn.execute(
                "UPDATE wave_job SET state = 'superseded' WHERE project = ? AND state = 'open'",
                (project,),
            )
            return cur.rowcount

    def enqueue_job(
        self,
        *,
        project: str,
        plan_hash: str,
        wave_index: int,
        refs: Sequence[str],
        mode: str,
        base_sha: str,
        env_hash: str,
        candidate_sha: str | None = None,
        now: int | None = None,
    ) -> WaveJobRow:
        """Create a new `'open'` wave job and return its persisted row."""
        _require_non_empty_str(project, "project")
        _require_non_empty_str(plan_hash, "plan_hash")
        _require_non_empty_str(mode, "mode")
        _require_non_empty_str(base_sha, "base_sha")
        if isinstance(wave_index, bool) or not isinstance(wave_index, int):
            raise TypeError(f"wave_index must be int, got {type(wave_index).__name__}")
        ts = _now(now)
        refs_json = json.dumps(list(refs), ensure_ascii=False, separators=(",", ":"))
        with self._tx(write=True) as conn:
            cur = conn.execute(
                """
                INSERT INTO wave_job (
                    project, plan_hash, wave_index, refs_json, mode, base_sha,
                    candidate_sha, env_hash, state, worker_id, ticket_jti,
                    leased_until, verdict, diagnostics, repair_ticket_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'open', NULL, NULL, NULL, NULL, NULL, NULL, ?)
                """,
                (project, plan_hash, wave_index, refs_json, mode, base_sha, candidate_sha, env_hash, ts),
            )
            job_id = cur.lastrowid
            assert job_id is not None
            row = conn.execute(
                f"SELECT {_WAVE_JOB_COLS} FROM wave_job WHERE id = ?",
                (job_id,),
            ).fetchone()
            assert row is not None
            return _row_to_wave_job(row)

    def claim_next_job(
        self,
        project: str,
        worker_id: str,
        *,
        lease_s: int = 1800,
        now: int | None = None,
    ) -> WaveJobRow | None:
        """Atomically lease the earliest open or expired-lease job ordered by `(wave_index, id)`."""
        _require_non_empty_str(project, "project")
        _require_non_empty_str(worker_id, "worker_id")
        if isinstance(lease_s, bool) or not isinstance(lease_s, int) or lease_s <= 0:
            raise ValueError(f"lease_s must be a positive int, got {lease_s!r}")
        ts = _now(now)
        with self._tx(write=True) as conn:
            candidate = conn.execute(
                """
                SELECT id FROM wave_job
                WHERE project = ?
                  AND (state = 'open' OR (state = 'leased' AND leased_until <= ?))
                ORDER BY wave_index ASC, id ASC
                LIMIT 1
                """,
                (project, ts),
            ).fetchone()
            if candidate is None:
                return None
            job_id = int(candidate["id"])
            conn.execute(
                """
                UPDATE wave_job
                SET state = 'leased', worker_id = ?, leased_until = ?
                WHERE project = ? AND id = ?
                """,
                (worker_id, ts + lease_s, project, job_id),
            )
            row = conn.execute(
                f"SELECT {_WAVE_JOB_COLS} FROM wave_job WHERE project = ? AND id = ?",
                (project, job_id),
            ).fetchone()
            assert row is not None
            return _row_to_wave_job(row)

    def get_job(self, project: str, job_id: int) -> WaveJobRow | None:
        """Fetch a single wave job by `(project, job_id)`."""
        with self._tx(write=False) as conn:
            row = conn.execute(
                f"SELECT {_WAVE_JOB_COLS} FROM wave_job WHERE project = ? AND id = ?",
                (project, job_id),
            ).fetchone()
            return _row_to_wave_job(row) if row is not None else None

    def list_jobs(self, project: str) -> list[WaveJobRow]:
        """List all wave jobs for `project` ordered by `(wave_index, id)`."""
        with self._tx(write=False) as conn:
            rows = conn.execute(
                f"SELECT {_WAVE_JOB_COLS} FROM wave_job WHERE project = ? ORDER BY wave_index ASC, id ASC",
                (project,),
            ).fetchall()
            return [_row_to_wave_job(r) for r in rows]

    def update_job(
        self,
        project: str,
        job_id: int,
        *,
        state: str | None = None,
        base_sha: str | None = None,
        candidate_sha: str | None = None,
        ticket_jti: str | None = None,
        verdict: str | None = None,
        diagnostics: str | None = None,
        repair_ticket_json: str | None = None,
    ) -> WaveJobRow:
        """Update mutable fields of an existing wave job and return the updated row."""
        if state is not None and state not in ALLOWED_JOB_STATES:
            raise ValueError(f"invalid job state {state!r}; expected one of {sorted(ALLOWED_JOB_STATES)}")

        assignments: list[str] = []
        params: list[Any] = []
        field_updates: tuple[tuple[str, str | None], ...] = (
            ("state", state),
            ("base_sha", base_sha),
            ("candidate_sha", candidate_sha),
            ("ticket_jti", ticket_jti),
            ("verdict", verdict),
            ("diagnostics", diagnostics),
            ("repair_ticket_json", repair_ticket_json),
        )
        for col, val in field_updates:
            if val is not None:
                assignments.append(f"{col} = ?")
                params.append(val)

        with self._tx(write=True) as conn:
            existing = conn.execute(
                f"SELECT {_WAVE_JOB_COLS} FROM wave_job WHERE project = ? AND id = ?",
                (project, job_id),
            ).fetchone()
            if existing is None:
                raise KeyError(f"wave job {job_id} not found for project {project!r}")
            if assignments:
                params.extend([project, job_id])
                conn.execute(
                    f"UPDATE wave_job SET {', '.join(assignments)} WHERE project = ? AND id = ?",
                    params,
                )
                row = conn.execute(
                    f"SELECT {_WAVE_JOB_COLS} FROM wave_job WHERE project = ? AND id = ?",
                    (project, job_id),
                ).fetchone()
                assert row is not None
                return _row_to_wave_job(row)
            return _row_to_wave_job(existing)

    def consume_ticket(self, jti: str, job_id: int, now: int | None = None) -> bool:
        """Atomically record single-use ticket consumption; returns `False` on replay."""
        _require_non_empty_str(jti, "jti")
        if isinstance(job_id, bool) or not isinstance(job_id, int):
            raise TypeError(f"job_id must be int, got {type(job_id).__name__}")
        ts = _now(now)
        with self._tx(write=True) as conn:
            cur = conn.execute(
                "INSERT OR IGNORE INTO ticket_use (jti, job_id, used_at) VALUES (?, ?, ?)",
                (jti, job_id, ts),
            )
            return cur.rowcount == 1

    def record_landing(
        self,
        *,
        project: str,
        base_before: str,
        base_after: str,
        landed_refs: Sequence[str],
        plan_hash: str,
        ticket_jti: str,
        now: int | None = None,
    ) -> LandingRow:
        """Append an atomic landing audit entry and return the persisted `LandingRow`."""
        _require_non_empty_str(project, "project")
        _require_non_empty_str(base_before, "base_before")
        _require_non_empty_str(base_after, "base_after")
        _require_non_empty_str(plan_hash, "plan_hash")
        _require_non_empty_str(ticket_jti, "ticket_jti")
        ts = _now(now)
        refs_json = json.dumps(list(landed_refs), ensure_ascii=False, separators=(",", ":"))
        with self._tx(write=True) as conn:
            cur = conn.execute(
                """
                INSERT INTO landing_history (
                    project, base_before, base_after, landed_refs_json, plan_hash, ticket_jti, landed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (project, base_before, base_after, refs_json, plan_hash, ticket_jti, ts),
            )
            landing_id = cur.lastrowid
            assert landing_id is not None
            row = conn.execute(
                """
                SELECT id, project, base_before, base_after, landed_refs_json, plan_hash, ticket_jti, landed_at
                FROM landing_history
                WHERE id = ?
                """,
                (landing_id,),
            ).fetchone()
            assert row is not None
            return _row_to_landing(row)

    def list_landings(self, project: str) -> list[LandingRow]:
        """List all recorded landings for `project` in chronological insertion order."""
        with self._tx(write=False) as conn:
            rows = conn.execute(
                """
                SELECT id, project, base_before, base_after, landed_refs_json, plan_hash, ticket_jti, landed_at
                FROM landing_history
                WHERE project = ?
                ORDER BY id ASC
                """,
                (project,),
            ).fetchall()
            return [_row_to_landing(r) for r in rows]

    def close(self) -> None:
        """Close the underlying SQLite connection idempotently."""
        with self._lock:
            if not self._closed:
                self._closed = True
                self._conn.close()
