"""HTTP client and local branch-submission / worker-loop helpers for the Ladder server."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Coroutine, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import quote

import httpx

from rung.factory.adapters import SemanticAdapter
from rung.factory.cache import GraphCache
from rung.factory.git_ops import discover_branches, merge_base
from rung.factory.ir import CommitGraph, to_dict
from rung.factory.runner import verify_candidate


def _validate_positive_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _run_coro_sync[T](coro: Coroutine[Any, Any, T]) -> T:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class _AsyncTransportAdapter(httpx.BaseTransport):
    """Bridge an `httpx.AsyncBaseTransport` (such as `ASGITransport`) onto sync `httpx.Client`."""

    def __init__(self, async_transport: httpx.AsyncBaseTransport) -> None:
        self._async_transport = async_transport

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        body = request.read()
        async_request = httpx.Request(
            method=request.method,
            url=request.url,
            headers=request.headers,
            content=body,
            extensions=request.extensions,
        )

        async def _send() -> httpx.Response:
            async_resp = await self._async_transport.handle_async_request(async_request)
            try:
                content = await async_resp.aread()
            finally:
                await async_resp.aclose()
            return httpx.Response(
                status_code=async_resp.status_code,
                headers=async_resp.headers,
                content=content,
                extensions=async_resp.extensions,
            )

        return _run_coro_sync(_send())

    def close(self) -> None:
        _run_coro_sync(self._async_transport.aclose())


class FactoryClientError(RuntimeError):
    """Raised when a Ladder HTTP request fails or returns a non-2xx status."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status: int | None = status
        self.payload: dict[str, Any] | None = payload


class FactoryClient:
    """Synchronous HTTP client for the lightweight `rung factory serve` API."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_s: float = 30.0,
        transport: httpx.BaseTransport | httpx.AsyncBaseTransport | None = None,
    ) -> None:
        cleaned_url = base_url.strip().rstrip("/")
        if not cleaned_url:
            raise ValueError("base_url must be non-empty")
        timeout = _validate_positive_finite(timeout_s, "timeout_s")
        sync_transport: httpx.BaseTransport | None
        if isinstance(transport, httpx.AsyncBaseTransport) and not isinstance(transport, httpx.BaseTransport):
            sync_transport = _AsyncTransportAdapter(transport)
        else:
            sync_transport = transport
        self._client = httpx.Client(
            base_url=cleaned_url,
            timeout=timeout,
            transport=sync_transport,
        )

    def __enter__(self) -> FactoryClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying `httpx.Client` connection pool."""
        self._client.close()

    @staticmethod
    def _project_path(project: str, suffix: str = "") -> str:
        if not project or not project.strip():
            raise ValueError("project name must be non-empty")
        return f"/api/v2/projects/{quote(project, safe='')}{suffix}"

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            resp = self._client.request(method, path, json=json_body)
        except httpx.HTTPError as exc:
            raise FactoryClientError(f"{method} {path} failed: {exc}") from exc

        if not (200 <= resp.status_code < 300):
            payload: dict[str, Any] | None = None
            try:
                parsed = resp.json()
                if isinstance(parsed, dict):
                    payload = cast(dict[str, Any], parsed)
            except ValueError:
                payload = None

            detail = _format_error_detail(resp, payload)
            raise FactoryClientError(
                f"{method} {path} returned HTTP {resp.status_code}: {detail}",
                status=resp.status_code,
                payload=payload,
            )

        try:
            data = resp.json()
        except ValueError as exc:
            raise FactoryClientError(
                f"{method} {path} returned invalid JSON (HTTP {resp.status_code}): {exc}",
                status=resp.status_code,
            ) from exc

        if not isinstance(data, dict):
            raise FactoryClientError(
                f"{method} {path} returned unexpected JSON type {type(data).__name__}",
                status=resp.status_code,
            )
        return cast(dict[str, Any], data)

    def register_project(
        self,
        name: str,
        repo_path: str | Path,
        *,
        base_ref: str = "main",
    ) -> dict[str, Any]:
        """Register or update a project on Ladder (`POST /api/v2/projects`)."""
        return self._request(
            "POST",
            "/api/v2/projects",
            json_body={
                "name": name,
                "repo_path": str(repo_path),
                "base_ref": base_ref,
            },
        )

    def upload_facts(
        self,
        project: str,
        graphs: Sequence[CommitGraph],
        submissions: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Upload per-commit `CommitGraph` facts and branch submissions (`POST /api/v2/projects/{project}/facts`)."""
        return self._request(
            "POST",
            self._project_path(project, "/facts"),
            json_body={
                "graphs": [to_dict(graph) for graph in graphs],
                "submissions": [dict(sub) for sub in submissions],
            },
        )

    def plan(self, project: str, *, pattern: str | None = None) -> dict[str, Any]:
        """Trigger server-side KxK wave planning (`POST /api/v2/projects/{project}/plan`)."""
        return self._request(
            "POST",
            self._project_path(project, "/plan"),
            json_body={"pattern": pattern},
        )

    def claim_job(self, project: str, worker_id: str) -> dict[str, Any] | None:
        """Claim the next open wave job (`POST /api/v2/projects/{project}/jobs/claim`)."""
        resp = self._request(
            "POST",
            self._project_path(project, "/jobs/claim"),
            json_body={"worker_id": worker_id},
        )
        job = resp["job"]
        if job is None:
            return None
        if not isinstance(job, dict):
            raise FactoryClientError(
                f"POST {self._project_path(project, '/jobs/claim')} returned unexpected job type {type(job).__name__}"
            )
        return cast(dict[str, Any], job)

    def submit_verdict(
        self,
        project: str,
        *,
        job_id: int,
        ticket: str,
        verdict: Literal["pass", "fail"],
        diagnostics: str = "",
    ) -> dict[str, Any]:
        """Submit a signed worker verdict (`POST /api/v2/projects/{project}/verdicts`)."""
        return self._request(
            "POST",
            self._project_path(project, "/verdicts"),
            json_body={
                "job_id": job_id,
                "ticket": ticket,
                "verdict": verdict,
                "diagnostics": diagnostics,
            },
        )

    def state(self, project: str) -> dict[str, Any]:
        """Fetch current project state (`GET /api/v2/projects/{project}/state`)."""
        return self._request("GET", self._project_path(project, "/state"))


def _format_error_detail(resp: httpx.Response, payload: dict[str, Any] | None) -> str:
    detail: str | None = None
    if payload is not None:
        raw_detail = payload.get("detail")
        if isinstance(raw_detail, str) and raw_detail.strip():
            detail = raw_detail.strip()
        elif raw_detail is not None:
            detail = str(raw_detail)
        missing = payload.get("missing_shas")
        if isinstance(missing, list) and missing:
            missing_list = ", ".join(str(sha_val) for sha_val in missing)
            detail = f"{detail or 'missing semantic facts'}: {missing_list}"
    if detail:
        return detail
    text = resp.text.strip()
    return text or resp.reason_phrase or "request failed"


def submit_branches(
    client: FactoryClient,
    root: Path,
    project: str,
    *,
    base: str = "main",
    pattern: str | None = None,
    adapter: SemanticAdapter,
    cache: GraphCache | None = None,
    submitted_by: str = "cli",
    auto_register: bool = True,
) -> dict[str, Any]:
    """Extract local semantic IR graphs for open branches and upload them to Ladder."""
    resolved_root = root.resolve()
    if auto_register:
        client.register_project(project, resolved_root, base_ref=base)

    base_sha, branches = discover_branches(resolved_root, base=base, pattern=pattern)

    unique_shas: list[str] = [base_sha]
    seen_shas: set[str] = {base_sha}
    for branch in branches:
        fork_sha = merge_base(resolved_root, base_sha, branch.sha)
        for sha_val in (fork_sha, branch.sha):
            if sha_val not in seen_shas:
                seen_shas.add(sha_val)
                unique_shas.append(sha_val)

    graphs_by_sha: dict[str, CommitGraph] = {}
    for commit_sha in unique_shas:
        graph: CommitGraph | None = None
        if cache is not None:
            env_hash = adapter.env_hash(resolved_root, commit_sha)
            graph = cache.get(commit_sha, env_hash)
        if graph is None:
            graph = adapter.extract(resolved_root, commit_sha)
            if cache is not None:
                cache.put(graph)
        graphs_by_sha[commit_sha] = graph

    submissions: list[dict[str, str]] = [
        {
            "ref": branch.name,
            "head_sha": branch.sha,
            "env_hash": graphs_by_sha[branch.sha].env_hash,
            "submitted_by": submitted_by,
        }
        for branch in branches
    ]
    unique_graphs = [graphs_by_sha[sha_val] for sha_val in unique_shas]
    resp = client.upload_facts(project, unique_graphs, submissions)
    return {
        "project": project,
        "base_sha": base_sha,
        "uploaded_graphs": len(unique_graphs),
        "submissions": submissions,
        "server": resp,
    }


def run_worker_once(
    client: FactoryClient,
    project: str,
    *,
    worker_id: str,
    verify_cmd: str | None = None,
    timeout_s: float = 300.0,
) -> dict[str, Any] | None:
    """Claim one job from Ladder, verify its candidate locally, and post the signed verdict."""
    timeout = _validate_positive_finite(timeout_s, "timeout_s")
    job = client.claim_job(project, worker_id)
    if job is None:
        return None

    ok, diagnostics = verify_candidate(
        Path(str(job["repo_path"])),
        str(job["candidate_sha"]),
        verify_cmd,
        timeout,
    )
    verdict: Literal["pass", "fail"] = "pass" if ok else "fail"
    verdict_resp = client.submit_verdict(
        project,
        job_id=int(job["id"]),
        ticket=str(job["ticket"]),
        verdict=verdict,
        diagnostics=diagnostics,
    )
    return {
        "job": job,
        "verdict": verdict,
        "diagnostics": diagnostics,
        "result": verdict_resp,
    }


__all__ = [
    "FactoryClient",
    "FactoryClientError",
    "run_worker_once",
    "submit_branches",
]
