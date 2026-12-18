"""Lightweight, container-free, toolchain-free Ladder FastAPI coordination server."""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StrictInt
from starlette.middleware.trustedhost import TrustedHostMiddleware

from rung.factory import canon, tickets
from rung.factory.adapters import AdapterUnavailable
from rung.factory.git_ops import (
    GitOpError,
    cas_advance,
    discover_branches,
    merge_base,
    rev_parse,
    speculative_merge,
)
from rung.factory.ir import (
    CommitGraph,
    RepairTicket,
    commit_graph_from_dict,
    to_dict,
)
from rung.factory.planner import build_plan
from rung.factory.store import (
    LandingRow,
    ProjectRow,
    SQLiteFactoryStore,
    SubmissionRow,
    WaveJobRow,
)
from rung.factory.tickets import TicketError

DEFAULT_ALLOWED_HOSTS: tuple[str, ...] = ("127.0.0.1", "localhost", "testserver")


class MissingFactsError(AdapterUnavailable):
    """Raised when one or more commits lack cached semantic facts in the store."""

    def __init__(self, missing_shas: Sequence[str]) -> None:
        unique_sorted = tuple(sorted(set(missing_shas)))
        self.missing_shas: tuple[str, ...] = unique_sorted
        super().__init__(f"missing semantic facts for commits: {', '.join(unique_sorted)}")


class StoreBackedAdapter:
    """Toolchain-free `SemanticAdapter` backed exclusively by `SQLiteFactoryStore` facts."""

    def __init__(self, store: SQLiteFactoryStore, project: str) -> None:
        self._store = store
        self._project = project

    def env_hash(self, repo_root: Path, commit_sha: str) -> str:
        """Return the cached `env_hash` for `commit_sha`, raising `MissingFactsError` if absent."""
        graph = self._store.get_facts(self._project, commit_sha)
        if graph is None:
            raise MissingFactsError((commit_sha,))
        return graph.env_hash

    def extract(
        self,
        repo_root: Path,
        commit_sha: str,
        paths: Sequence[str] | None = None,
    ) -> CommitGraph:
        """Return the cached `CommitGraph` for `commit_sha`, raising `MissingFactsError` if absent."""
        graph = self._store.get_facts(self._project, commit_sha)
        if graph is None:
            raise MissingFactsError((commit_sha,))
        if paths is None:
            return graph
        wanted = {canon.normalize_posix_path(p) for p in paths}
        return CommitGraph(
            commit_sha=graph.commit_sha,
            env_hash=graph.env_hash,
            adapter=graph.adapter,
            schema_version=graph.schema_version,
            files={p: ff for p, ff in graph.files.items() if p in wanted},
        )

    def close(self) -> None:
        """Release adapter resources (no-op for SQLite-backed facts)."""
        return None


class _ProjectCreateIn(BaseModel):
    name: str = Field(min_length=1)
    repo_path: str = Field(min_length=1)
    base_ref: str = Field(default="main", min_length=1)


class _SubmissionIn(BaseModel):
    ref: str = Field(min_length=1)
    head_sha: str = Field(min_length=1)
    env_hash: str
    submitted_by: str = Field(default="cli", min_length=1)


class _FactsUploadIn(BaseModel):
    graphs: list[dict[str, Any]] = Field(default_factory=list)
    submissions: list[_SubmissionIn] = Field(default_factory=list)


class _PlanIn(BaseModel):
    pattern: str | None = None


class _ClaimIn(BaseModel):
    worker_id: str = Field(min_length=1)


class _VerdictIn(BaseModel):
    job_id: StrictInt
    ticket: str = Field(min_length=1)
    verdict: Literal["pass", "fail"]
    diagnostics: str = ""


def _json_compact(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _job_dict(job: WaveJobRow) -> dict[str, Any]:
    repair_ticket = json.loads(job.repair_ticket_json) if job.repair_ticket_json else None
    return {
        "id": job.id,
        "job_id": job.id,
        "project": job.project,
        "plan_hash": job.plan_hash,
        "wave_index": job.wave_index,
        "refs": list(job.refs),
        "mode": job.mode,
        "base_sha": job.base_sha,
        "candidate_sha": job.candidate_sha,
        "env_hash": job.env_hash,
        "state": job.state,
        "worker_id": job.worker_id,
        "ticket_jti": job.ticket_jti,
        "leased_until": job.leased_until,
        "verdict": job.verdict,
        "diagnostics": job.diagnostics,
        "repair_ticket": repair_ticket,
        "created_at": job.created_at,
    }


def _submission_dict(sub: SubmissionRow) -> dict[str, Any]:
    return {
        "project": sub.project,
        "ref": sub.ref,
        "head_sha": sub.head_sha,
        "env_hash": sub.env_hash,
        "submitted_by": sub.submitted_by,
        "updated_at": sub.updated_at,
    }


def _landing_dict(landing: LandingRow) -> dict[str, Any]:
    return {
        "id": landing.id,
        "project": landing.project,
        "base_before": landing.base_before,
        "base_after": landing.base_after,
        "landed_refs": list(landing.landed_refs),
        "plan_hash": landing.plan_hash,
        "ticket_jti": landing.ticket_jti,
        "landed_at": landing.landed_at,
    }


def _require_project(store: SQLiteFactoryStore, project: str) -> ProjectRow:
    proj = store.get_project(project)
    if proj is None:
        raise HTTPException(status_code=404, detail=f"unknown project {project!r}")
    return proj


def _plan_mr_map(latest_plan: dict[str, Any] | None, plan_hash: str) -> dict[str, str]:
    if latest_plan is None or latest_plan.get("plan_hash") != plan_hash:
        return {}
    raw_mrs = latest_plan.get("mrs")
    if not isinstance(raw_mrs, list):
        return {}
    out: dict[str, str] = {}
    for pair in raw_mrs:
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            out[str(pair[0])] = str(pair[1])
    return out


def _enqueue_bisection_children(
    store: SQLiteFactoryStore,
    job: WaveJobRow,
    live_base: str,
) -> tuple[WaveJobRow, WaveJobRow]:
    mid = len(job.refs) // 2
    left = job.refs[:mid]
    right = job.refs[mid:]
    children: list[WaveJobRow] = []
    for half in (left, right):
        children.append(
            store.enqueue_job(
                project=job.project,
                plan_hash=job.plan_hash,
                wave_index=job.wave_index,
                refs=half,
                mode="parallel_batch" if len(half) > 1 else "serialized_verify",
                base_sha=live_base,
                env_hash=job.env_hash,
                candidate_sha=None,
            )
        )
    return children[0], children[1]


def _missing_facts_response(missing_shas: Sequence[str]) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "detail": "missing semantic facts for one or more commits",
            "missing_shas": list(missing_shas),
        },
    )


def create_factory_app(
    store: SQLiteFactoryStore,
    *,
    allowed_hosts: Sequence[str] | None = None,
    lease_s: int = 1800,
) -> FastAPI:
    """Create the container-free FastAPI Ladder server app backed by `store`."""
    if isinstance(lease_s, bool) or not isinstance(lease_s, int) or lease_s <= 0:
        raise ValueError(f"lease_s must be a positive int, got {lease_s!r}")

    app = FastAPI(title="Rung Factory Ladder", version="2.0.0")
    hosts = list(DEFAULT_ALLOWED_HOSTS) if allowed_hosts is None else list(allowed_hosts)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)

    locks_guard = threading.Lock()
    project_locks: dict[str, threading.RLock] = {}

    def _project_lock(project: str) -> threading.RLock:
        with locks_guard:
            lock = project_locks.get(project)
            if lock is None:
                lock = threading.RLock()
                project_locks[project] = lock
            return lock

    @app.post("/api/v2/projects")
    def register_project(payload: _ProjectCreateIn) -> dict[str, Any]:
        repo = Path(payload.repo_path)
        if not repo.exists() or not repo.is_dir():
            raise HTTPException(status_code=400, detail=f"repo_path does not exist: {payload.repo_path}")
        try:
            base_sha = rev_parse(repo, payload.base_ref)
        except GitOpError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        repo_str = str(repo) if repo.is_absolute() else str(repo.resolve())
        with _project_lock(payload.name):
            proj = store.register_project(payload.name, repo_str, base_ref=payload.base_ref)
        return {
            "name": proj.name,
            "repo_path": proj.repo_path,
            "base_ref": proj.base_ref,
            "base_sha": base_sha,
            "created_at": proj.created_at,
        }

    @app.post("/api/v2/projects/{project}/facts")
    def upload_facts(project: str, payload: _FactsUploadIn) -> dict[str, int]:
        parsed_graphs: list[CommitGraph] = []
        for idx, raw_graph in enumerate(payload.graphs):
            try:
                parsed_graphs.append(commit_graph_from_dict(raw_graph))
            except (TypeError, ValueError) as exc:
                raise HTTPException(
                    status_code=422,
                    detail=f"invalid CommitGraph at index {idx}: {exc}",
                ) from exc

        with _project_lock(project):
            proj = _require_project(store, project)
            for cg in parsed_graphs:
                store.put_facts(proj.name, cg)
            for sub in payload.submissions:
                store.upsert_submission(
                    proj.name,
                    sub.ref,
                    sub.head_sha,
                    sub.env_hash,
                    sub.submitted_by,
                )
        return {
            "stored_graphs": len(parsed_graphs),
            "stored_submissions": len(payload.submissions),
        }

    @app.post("/api/v2/projects/{project}/plan", response_model=None)
    def plan_waves(
        project: str,
        payload: Annotated[_PlanIn | None, Body()] = None,
    ) -> dict[str, Any] | JSONResponse:
        pattern = payload.pattern if payload is not None else None
        with _project_lock(project):
            proj = _require_project(store, project)
            repo = Path(proj.repo_path)

            try:
                base_sha, branches = discover_branches(repo, base=proj.base_ref, pattern=pattern)
                required_shas: set[str] = {base_sha}
                for branch in branches:
                    required_shas.add(branch.sha)
                    required_shas.add(merge_base(repo, base_sha, branch.sha))
            except GitOpError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            missing_shas = sorted(
                sha_val for sha_val in required_shas if store.get_facts(project, sha_val) is None
            )
            if missing_shas:
                return _missing_facts_response(missing_shas)

            adapter = StoreBackedAdapter(store, project)
            try:
                plan = build_plan(repo, base=proj.base_ref, pattern=pattern, adapter=adapter)
            except MissingFactsError as exc:
                return _missing_facts_response(exc.missing_shas)
            except GitOpError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            finally:
                adapter.close()

            store.save_plan(project, plan)
            store.supersede_open_jobs(project)
            created_jobs: list[WaveJobRow] = []
            for wave in plan.waves:
                created_jobs.append(
                    store.enqueue_job(
                        project=project,
                        plan_hash=plan.plan_hash,
                        wave_index=wave.index,
                        refs=wave.refs,
                        mode=wave.mode,
                        base_sha=plan.base_sha,
                        env_hash=plan.env_hash,
                        candidate_sha=None,
                    )
                )
            return {
                "plan": to_dict(plan),
                "jobs": [_job_dict(j) for j in created_jobs],
            }

    @app.post("/api/v2/projects/{project}/jobs/claim")
    def claim_job(project: str, payload: _ClaimIn) -> dict[str, Any]:
        with _project_lock(project):
            proj = _require_project(store, project)
            repo = Path(proj.repo_path)
            latest = store.latest_plan(project)

            while True:
                job = store.claim_next_job(project, payload.worker_id, lease_s=lease_s)
                if job is None:
                    return {"job": None}

                try:
                    live_base = rev_parse(repo, proj.base_ref)
                    plan_mrs = _plan_mr_map(latest, job.plan_hash)
                    ref_shas = [
                        plan_mrs[ref] if ref in plan_mrs else rev_parse(repo, ref)
                        for ref in job.refs
                    ]
                    cand, conflict = speculative_merge(repo, live_base, ref_shas)
                except GitOpError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc

                if cand is None:
                    conflict_diag = canon.truncate(conflict) if conflict else "merge conflict"
                    if len(job.refs) > 1:
                        store.update_job(
                            project,
                            job.id,
                            state="bisected",
                            base_sha=live_base,
                            diagnostics=conflict_diag,
                        )
                        _enqueue_bisection_children(store, job, live_base)
                        continue

                    ticket_obj = RepairTicket(
                        ref=job.refs[0] if job.refs else "",
                        base_sha=live_base,
                        blocked_by=(),
                        reason_kind="merge_conflict",
                        interactions=(),
                        diagnostics=conflict_diag,
                    )
                    store.update_job(
                        project,
                        job.id,
                        state="failed",
                        base_sha=live_base,
                        diagnostics=conflict_diag,
                        repair_ticket_json=_json_compact(to_dict(ticket_obj)),
                    )
                    continue

                kid, secret = store.signing_key()
                token, claims = tickets.issue_ticket(
                    kid=kid,
                    secret=secret,
                    sub=payload.worker_id,
                    project=project,
                    job_id=job.id,
                    plan_hash=job.plan_hash,
                    candidate_sha=cand,
                    env_hash=job.env_hash,
                    ttl_s=lease_s,
                )
                updated = store.update_job(
                    project,
                    job.id,
                    base_sha=live_base,
                    candidate_sha=cand,
                    ticket_jti=claims.jti,
                )
                return {
                    "job": {
                        **_job_dict(updated),
                        "repo_path": proj.repo_path,
                        "ticket": token,
                    }
                }

    @app.post("/api/v2/projects/{project}/verdicts")
    def submit_verdict(project: str, payload: _VerdictIn) -> dict[str, Any]:
        try:
            claims = tickets.decode_and_verify(payload.ticket, store.key_secret)
        except TicketError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

        if claims.project != project or claims.job_id != payload.job_id:
            raise HTTPException(status_code=403, detail="ticket claims do not match target project or job")

        with _project_lock(project):
            proj = _require_project(store, project)
            repo = Path(proj.repo_path)
            job = store.get_job(project, payload.job_id)
            if job is None:
                raise HTTPException(status_code=404, detail=f"job {payload.job_id} not found")

            if (
                job.state != "leased"
                or job.ticket_jti != claims.jti
                or job.candidate_sha != claims.candidate_sha
                or job.plan_hash != claims.plan_hash
                or job.env_hash != claims.env_hash
                or job.worker_id != claims.sub
            ):
                raise HTTPException(
                    status_code=409,
                    detail="ticket claims do not match active leased job state",
                )

            if not store.consume_ticket(claims.jti, payload.job_id):
                raise HTTPException(status_code=409, detail="ticket already used")

            diagnostics = canon.truncate(payload.diagnostics) if payload.diagnostics else ""

            if payload.verdict == "pass":
                try:
                    advanced = cas_advance(repo, proj.base_ref, claims.candidate_sha, job.base_sha)
                    live_base = "" if advanced else rev_parse(repo, proj.base_ref)
                except GitOpError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc

                if not advanced:
                    rt = RepairTicket(
                        ref=job.refs[0] if len(job.refs) == 1 else "+".join(job.refs),
                        base_sha=live_base,
                        blocked_by=(),
                        reason_kind="cas_conflict",
                        interactions=(),
                        diagnostics="base ref moved before landing completed",
                    )
                    rt_dict = to_dict(rt)
                    updated = store.update_job(
                        project,
                        job.id,
                        state="cas_conflict",
                        verdict="pass",
                        diagnostics=diagnostics,
                        repair_ticket_json=_json_compact(rt_dict),
                    )
                    return {
                        "status": "cas_conflict",
                        "job": _job_dict(updated),
                        "repair_ticket": rt_dict,
                    }

                store.record_landing(
                    project=project,
                    base_before=job.base_sha,
                    base_after=claims.candidate_sha,
                    landed_refs=job.refs,
                    plan_hash=job.plan_hash,
                    ticket_jti=claims.jti,
                )
                updated = store.update_job(
                    project,
                    job.id,
                    state="landed",
                    verdict="pass",
                    diagnostics=diagnostics,
                )
                return {
                    "status": "landed",
                    "base_sha": claims.candidate_sha,
                    "landed": list(job.refs),
                    "job": _job_dict(updated),
                }

            if len(job.refs) > 1:
                try:
                    live_base = rev_parse(repo, proj.base_ref)
                except GitOpError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc

                updated = store.update_job(
                    project,
                    job.id,
                    state="bisected",
                    verdict="fail",
                    diagnostics=diagnostics,
                )
                c1, c2 = _enqueue_bisection_children(store, job, live_base)
                return {
                    "status": "bisected",
                    "children": [_job_dict(c1), _job_dict(c2)],
                    "job": _job_dict(updated),
                }

            rt = RepairTicket(
                ref=job.refs[0] if job.refs else "",
                base_sha=job.base_sha,
                blocked_by=(),
                reason_kind="verify_failed",
                interactions=(),
                diagnostics=diagnostics or "verification failed",
            )
            rt_dict = to_dict(rt)
            updated = store.update_job(
                project,
                job.id,
                state="failed",
                verdict="fail",
                diagnostics=diagnostics,
                repair_ticket_json=_json_compact(rt_dict),
            )
            return {
                "status": "failed",
                "repair_ticket": rt_dict,
                "job": _job_dict(updated),
            }

    @app.get("/api/v2/projects/{project}/state")
    def project_state(project: str) -> dict[str, Any]:
        with _project_lock(project):
            proj = _require_project(store, project)
            try:
                base_sha = rev_parse(Path(proj.repo_path), proj.base_ref)
            except GitOpError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            submissions = [_submission_dict(s) for s in store.list_submissions(project)]
            latest_plan = store.latest_plan(project)
            jobs = store.list_jobs(project)
            landings = [_landing_dict(item) for item in store.list_landings(project)]

            repair_tickets: list[dict[str, Any]] = []
            if latest_plan is not None:
                raw_plan_tickets = latest_plan.get("repair_tickets")
                if isinstance(raw_plan_tickets, list):
                    for rt in raw_plan_tickets:
                        if isinstance(rt, dict):
                            repair_tickets.append(rt)
            for job in jobs:
                if job.state in ("failed", "cas_conflict") and job.repair_ticket_json:
                    parsed_rt = json.loads(job.repair_ticket_json)
                    if isinstance(parsed_rt, dict):
                        repair_tickets.append(parsed_rt)

            return {
                "project": proj.name,
                "base_ref": proj.base_ref,
                "base_sha": base_sha,
                "submissions": submissions,
                "latest_plan": latest_plan,
                "jobs": [_job_dict(j) for j in jobs],
                "repair_tickets": repair_tickets,
                "landings": landings,
            }

    return app
