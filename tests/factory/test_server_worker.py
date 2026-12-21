"""Tests for the lightweight container-free Ladder FastAPI server (`server.py`)."""

from __future__ import annotations

import base64
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from rung.factory.adapters import SemanticAdapter
from rung.factory.ir import (
    SCHEMA_VERSION,
    CommitGraph,
    FileFacts,
    Reference,
    Span,
    Symbol,
    to_dict,
)
from rung.factory.server import MissingFactsError, StoreBackedAdapter, create_factory_app
from rung.factory.store import SQLiteFactoryStore
from rung.factory.tickets import issue_ticket


def _git(root: Path, *args: str, env: dict[str, str] | None = None) -> str:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    merged_env.setdefault("GIT_AUTHOR_NAME", "Test Author")
    merged_env.setdefault("GIT_AUTHOR_EMAIL", "test@example.com")
    merged_env.setdefault("GIT_COMMITTER_NAME", "Test Committer")
    merged_env.setdefault("GIT_COMMITTER_EMAIL", "test@example.com")
    proc = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=merged_env,
        check=True,
    )
    return proc.stdout.strip()


def _init_repo(tmp_path: Path, name: str = "repo") -> Path:
    root = tmp_path / name
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main", str(root)], check=True, capture_output=True)
    return root


def _commit_files(
    root: Path,
    files: dict[str, str | None],
    message: str,
    timestamp: int,
) -> str:
    for rel_path, content in files.items():
        target = root / rel_path
        if content is None:
            if target.exists():
                target.unlink()
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
    _git(root, "add", "-A")
    env = {
        "GIT_AUTHOR_DATE": f"@{1_700_000_000 + timestamp}",
        "GIT_COMMITTER_DATE": f"@{1_700_000_000 + timestamp}",
    }
    _git(
        root,
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-m",
        message,
        env=env,
    )
    return _git(root, "rev-parse", "HEAD")


def _tree_files(root: Path, rev: str) -> set[str]:
    out = _git(root, "ls-tree", "-r", "--name-only", rev)
    return {line for line in out.splitlines() if line}


def _span(file: str, line: int = 1) -> Span:
    return Span(file=file, line=line, col=1, end_line=line, end_col=12)


def _graph(commit_sha: str, files: dict[str, FileFacts], env_hash: str = "sha256:test-env") -> CommitGraph:
    return CommitGraph(
        commit_sha=commit_sha,
        env_hash=env_hash,
        adapter="python",
        schema_version=SCHEMA_VERSION,
        files=files,
    )


def _empty_file_facts(path: str, blob_sha: str = "blob0") -> FileFacts:
    return FileFacts(
        path=path,
        blob_sha=blob_sha,
        symbols=(),
        references=(),
        contracts=(),
        uncertainties=(),
    )


def test_store_backed_adapter_reads_cached_facts_and_fails_closed(tmp_path: Path) -> None:
    sha_a = "a" * 40
    sha_missing = "b" * 40
    graph = _graph(
        sha_a,
        {
            "pkg/one.py": _empty_file_facts("pkg/one.py", "blob1"),
            "pkg/two.py": _empty_file_facts("pkg/two.py", "blob2"),
        },
        env_hash="sha256:py-env",
    )

    with SQLiteFactoryStore(tmp_path / "factory.db") as store:
        store.register_project("proj", str(tmp_path), base_ref="main")
        store.put_facts("proj", graph)

        adapter = StoreBackedAdapter(store, "proj")
        assert isinstance(adapter, SemanticAdapter)
        assert adapter.env_hash(tmp_path, sha_a) == "sha256:py-env"
        assert adapter.extract(tmp_path, sha_a) == graph

        filtered = adapter.extract(tmp_path, sha_a, paths=["pkg\\one.py"])
        assert list(filtered.files.keys()) == ["pkg/one.py"]

        with pytest.raises(MissingFactsError) as exc_env:
            adapter.env_hash(tmp_path, sha_missing)
        assert exc_env.value.missing_shas == (sha_missing,)

        with pytest.raises(MissingFactsError) as exc_ext:
            adapter.extract(tmp_path, sha_missing)
        assert exc_ext.value.missing_shas == (sha_missing,)

        adapter.close()


def test_server_plan_fails_closed_422_when_facts_missing(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    fork_sha = _commit_files(repo, {"app.py": "print('fork')\n"}, "fork", 100)
    base_sha = _commit_files(repo, {"app.py": "print('base')\n"}, "main advance", 150)

    _git(repo, "checkout", "-b", "feat/one", fork_sha)
    head_one = _commit_files(repo, {"one.py": "print(1)\n"}, "feat one", 200)

    _git(repo, "checkout", "-b", "feat/two", base_sha)
    head_two = _commit_files(repo, {"two.py": "print(2)\n"}, "feat two", 300)
    _git(repo, "checkout", "main")

    with SQLiteFactoryStore(tmp_path / "factory.db") as store:
        app = create_factory_app(store)
        client = TestClient(app)

        reg = client.post(
            "/api/v2/projects",
            json={"name": "demo", "repo_path": str(repo), "base_ref": "main"},
        )
        assert reg.status_code == 200
        assert reg.json()["base_sha"] == base_sha

        # No facts uploaded yet -> 422 listing base, stale fork, and both branch heads
        plan_missing_all = client.post("/api/v2/projects/demo/plan")
        assert plan_missing_all.status_code == 422
        body_all = plan_missing_all.json()
        assert body_all["detail"] == "missing semantic facts for one or more commits"
        assert set(body_all["missing_shas"]) == {base_sha, fork_sha, head_one, head_two}

        # Upload base + feat/one head -> 422 still fails closed for stale fork_sha + head_two
        up = client.post(
            "/api/v2/projects/demo/facts",
            json={
                "graphs": [
                    to_dict(_graph(base_sha, {"app.py": _empty_file_facts("app.py")})),
                    to_dict(_graph(head_one, {"one.py": _empty_file_facts("one.py")})),
                ],
                "submissions": [],
            },
        )
        assert up.status_code == 200
        assert up.json() == {"stored_graphs": 2, "stored_submissions": 0}

        plan_missing_partial = client.post("/api/v2/projects/demo/plan", json={})
        assert plan_missing_partial.status_code == 422
        body_partial = plan_missing_partial.json()
        assert body_partial["missing_shas"] == sorted([fork_sha, head_two])


def test_server_facts_plan_claim_verify_and_cas_land_plus_replay_409(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    hook_file = "src/hook.py"
    dialog_file = "src/dialog.py"
    util_file = "src/util.py"
    sym_id = f"py:{hook_file}#use_disclosure"

    base_sha = _commit_files(
        repo,
        {
            hook_file: "def use_disclosure(initial: bool = False) -> bool:\n    return initial\n",
            dialog_file: "from .hook import use_disclosure\n",
            util_file: "def noop() -> None:\n    pass\n",
        },
        "base",
        100,
    )

    def _hook_sym(default_val: str, signature: str = "def use_disclosure(initial: bool) -> bool") -> Symbol:
        return Symbol(
            id=sym_id,
            kind="fn",
            name="use_disclosure",
            span=_span(hook_file, 1),
            signature=signature,
            defaults=(("initial", default_val),),
            body_hash="sha256:hook-body",
            exports=("use_disclosure",),
        )

    base_graph = _graph(
        base_sha,
        {
            hook_file: FileFacts(
                path=hook_file,
                blob_sha="b0",
                symbols=(_hook_sym("False"),),
                references=(),
                contracts=(),
                uncertainties=(),
            ),
            dialog_file: _empty_file_facts(dialog_file, "b1"),
            util_file: _empty_file_facts(util_file, "b2"),
        },
    )

    # Branch 1: changes default False -> True
    _git(repo, "checkout", "-b", "mr/default-change", base_sha)
    mr1_sha = _commit_files(
        repo,
        {hook_file: "def use_disclosure(initial: bool = True) -> bool:\n    return initial\n"},
        "change use_disclosure's signature",
        200,
    )
    mr1_graph = _graph(
        mr1_sha,
        {
            hook_file: FileFacts(
                path=hook_file,
                blob_sha="b0-mr1",
                # mr1 changes use_disclosure's signature (an `interface` meeting with mr3's call; until 2026-12-19
                # this fixture changed the default, which is now serialized, never held).
                symbols=(_hook_sym("False", "def use_disclosure(initial: bool, mode: str) -> bool"),),
                references=(),
                contracts=(),
                uncertainties=(),
            )
        },
    )

    # Branch 2: disjoint helper in util.py
    _git(repo, "checkout", "-b", "mr/disjoint-util", base_sha)
    mr2_sha = _commit_files(
        repo,
        {util_file: "def helper() -> int:\n    return 7\n"},
        "add helper",
        300,
    )
    mr2_graph = _graph(
        mr2_sha,
        {
            util_file: FileFacts(
                path=util_file,
                blob_sha="b2-mr2",
                symbols=(
                    Symbol(
                        id=f"py:{util_file}#helper",
                        kind="fn",
                        name="helper",
                        span=_span(util_file, 1),
                        signature="def helper() -> int",
                        defaults=(),
                        body_hash="sha256:helper",
                        exports=("helper",),
                    ),
                ),
                references=(),
                contracts=(),
                uncertainties=(),
            )
        },
    )

    # Branch 3: calls use_disclosure() relying on default `initial` -> collides with mr1
    _git(repo, "checkout", "-b", "mr/colliding-dialog", base_sha)
    mr3_sha = _commit_files(
        repo,
        {dialog_file: "from .hook import use_disclosure\n\ndef open_dialog() -> bool:\n    return use_disclosure()\n"},
        "call use_disclosure with default",
        400,
    )
    mr3_graph = _graph(
        mr3_sha,
        {
            dialog_file: FileFacts(
                path=dialog_file,
                blob_sha="b1-mr3",
                symbols=(),
                references=(
                    Reference(
                        source_id=f"py:{dialog_file}#open_dialog",
                        target_id=sym_id,
                        kind="call",
                        span=_span(dialog_file, 4),
                        explicit_args=(),
                        defaulted_args=("initial",),
                        confidence="exact",
                        scope=dialog_file,
                        detail="use_disclosure()",
                    ),
                ),
                contracts=(),
                uncertainties=(),
            )
        },
    )
    _git(repo, "checkout", "main")

    with SQLiteFactoryStore(tmp_path / "factory.db") as store:
        app = create_factory_app(store)
        client = TestClient(app)

        assert (
            client.post(
                "/api/v2/projects",
                json={"name": "app", "repo_path": str(repo), "base_ref": "main"},
            ).status_code
            == 200
        )

        facts_resp = client.post(
            "/api/v2/projects/app/facts",
            json={
                "graphs": [to_dict(base_graph), to_dict(mr1_graph), to_dict(mr2_graph), to_dict(mr3_graph)],
                "submissions": [
                    {"ref": "mr/default-change", "head_sha": mr1_sha, "env_hash": base_graph.env_hash},
                    {"ref": "mr/disjoint-util", "head_sha": mr2_sha, "env_hash": base_graph.env_hash},
                    {"ref": "mr/colliding-dialog", "head_sha": mr3_sha, "env_hash": base_graph.env_hash},
                ],
            },
        )
        assert facts_resp.status_code == 200
        assert facts_resp.json() == {"stored_graphs": 4, "stored_submissions": 3}

        plan_resp = client.post("/api/v2/projects/app/plan", json={})
        assert plan_resp.status_code == 200
        plan_body = plan_resp.json()
        assert plan_body["plan"]["held"] == ["mr/colliding-dialog"]
        assert len(plan_body["plan"]["waves"]) == 1
        assert plan_body["plan"]["waves"][0]["refs"] == ["mr/default-change", "mr/disjoint-util"]
        assert len(plan_body["jobs"]) == 1

        claim_resp = client.post("/api/v2/projects/app/jobs/claim", json={"worker_id": "worker-1"})
        assert claim_resp.status_code == 200
        job = claim_resp.json()["job"]
        assert job is not None
        assert job["refs"] == ["mr/default-change", "mr/disjoint-util"]
        assert job["repo_path"] == str(repo)
        candidate_sha = job["candidate_sha"]
        assert candidate_sha is not None
        ticket = job["ticket"]

        # Tampered ticket signature -> 403
        hdr, payload_b64, sig_b64 = ticket.split(".")
        sig_bytes = bytearray(base64.urlsafe_b64decode(sig_b64 + "=" * (-len(sig_b64) % 4)))
        sig_bytes[0] ^= 0xFF
        bad_sig_b64 = base64.urlsafe_b64encode(bytes(sig_bytes)).decode("ascii").rstrip("=")
        tampered_ticket = f"{hdr}.{payload_b64}.{bad_sig_b64}"
        tampered_resp = client.post(
            "/api/v2/projects/app/verdicts",
            json={"job_id": job["id"], "ticket": tampered_ticket, "verdict": "pass"},
        )
        assert tampered_resp.status_code == 403

        # Wrong job_id with valid ticket -> 403
        wrong_job_resp = client.post(
            "/api/v2/projects/app/verdicts",
            json={"job_id": job["id"] + 999, "ticket": ticket, "verdict": "pass"},
        )
        assert wrong_job_resp.status_code == 403

        # Expired ticket -> 403
        kid, secret = store.signing_key()
        expired_token, _ = issue_ticket(
            kid=kid,
            secret=secret,
            sub="worker-1",
            project="app",
            job_id=job["id"],
            plan_hash=job["plan_hash"],
            candidate_sha=candidate_sha,
            env_hash=job["env_hash"],
            ttl_s=10,
            now=1,
        )
        expired_resp = client.post(
            "/api/v2/projects/app/verdicts",
            json={"job_id": job["id"], "ticket": expired_token, "verdict": "pass"},
        )
        assert expired_resp.status_code == 403

        # Mismatched worker / candidate_sha / plan_hash / env_hash -> 409 (and must NOT consume active ticket)
        spoofed_worker_token, _ = issue_ticket(
            kid=kid,
            secret=secret,
            sub="worker-spoof",
            project="app",
            job_id=job["id"],
            plan_hash=job["plan_hash"],
            candidate_sha=candidate_sha,
            env_hash=job["env_hash"],
        )
        assert (
            client.post(
                "/api/v2/projects/app/verdicts",
                json={"job_id": job["id"], "ticket": spoofed_worker_token, "verdict": "pass"},
            ).status_code
            == 409
        )

        # Legitimate pass verdict lands via CAS
        verdict_resp = client.post(
            "/api/v2/projects/app/verdicts",
            json={"job_id": job["id"], "ticket": ticket, "verdict": "pass", "diagnostics": "green"},
        )
        assert verdict_resp.status_code == 200
        vbody = verdict_resp.json()
        assert vbody["status"] == "landed"
        assert vbody["base_sha"] == candidate_sha
        assert vbody["landed"] == ["mr/default-change", "mr/disjoint-util"]
        assert vbody["job"]["state"] == "landed"

        # Main moved atomically to candidate_sha and carries both merged changes
        assert _git(repo, "rev-parse", "main") == candidate_sha
        assert "initial: bool = True" in _git(repo, "show", f"main:{hook_file}")
        assert "def helper()" in _git(repo, "show", f"main:{util_file}")

        # Replaying the exact same ticket must fail with 409
        replay_resp = client.post(
            "/api/v2/projects/app/verdicts",
            json={"job_id": job["id"], "ticket": ticket, "verdict": "pass"},
        )
        assert replay_resp.status_code == 409

        # State shows landing + held repair ticket
        state_resp = client.get("/api/v2/projects/app/state")
        assert state_resp.status_code == 200
        state = state_resp.json()
        assert state["project"] == "app"
        assert state["base_ref"] == "main"
        assert state["base_sha"] == candidate_sha
        assert len(state["submissions"]) == 3
        assert len(state["landings"]) == 1
        assert state["landings"][0]["landed_refs"] == ["mr/default-change", "mr/disjoint-util"]
        assert len(state["repair_tickets"]) == 1
        assert state["repair_tickets"][0]["ref"] == "mr/colliding-dialog"
        assert state["repair_tickets"][0]["reason_kind"] == "interface"
        assert state["repair_tickets"][0]["blocked_by"] == ["mr/default-change"]


def test_server_bisects_failing_batch_and_lands_healthy_subset_against_updated_base(
    tmp_path: Path,
) -> None:
    repo = _init_repo(tmp_path)
    base_sha = _commit_files(repo, {"README.md": "hello\n"}, "init", 100)

    _git(repo, "checkout", "-b", "good1", base_sha)
    good1_sha = _commit_files(repo, {"good1.txt": "ok 1\n"}, "good 1", 200)

    _git(repo, "checkout", "-b", "bad", base_sha)
    bad_sha = _commit_files(repo, {"bad.txt": "boom\n"}, "bad", 300)

    _git(repo, "checkout", "-b", "good2", base_sha)
    good2_sha = _commit_files(repo, {"good2.txt": "ok 2\n"}, "good 2", 400)
    _git(repo, "checkout", "main")

    with SQLiteFactoryStore(tmp_path / "factory.db") as store:
        app = create_factory_app(store)
        client = TestClient(app)

        assert (
            client.post(
                "/api/v2/projects",
                json={"name": "bisect", "repo_path": str(repo), "base_ref": "main"},
            ).status_code
            == 200
        )

        assert (
            client.post(
                "/api/v2/projects/bisect/facts",
                json={
                    "graphs": [
                        to_dict(_graph(base_sha, {"README.md": _empty_file_facts("README.md")})),
                        to_dict(_graph(good1_sha, {"good1.txt": _empty_file_facts("good1.txt")})),
                        to_dict(_graph(bad_sha, {"bad.txt": _empty_file_facts("bad.txt")})),
                        to_dict(_graph(good2_sha, {"good2.txt": _empty_file_facts("good2.txt")})),
                    ],
                    "submissions": [],
                },
            ).status_code
            == 200
        )

        plan_resp = client.post("/api/v2/projects/bisect/plan")
        assert plan_resp.status_code == 200
        waves = plan_resp.json()["plan"]["waves"]
        assert len(waves) == 1
        assert waves[0]["refs"] == ["good1", "bad", "good2"]

        def _claim_and_verify(worker_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
            c_resp = client.post("/api/v2/projects/bisect/jobs/claim", json={"worker_id": worker_id})
            assert c_resp.status_code == 200
            job = c_resp.json()["job"]
            assert job is not None
            files = _tree_files(repo, str(job["candidate_sha"]))
            verdict = "fail" if "bad.txt" in files else "pass"
            diag = "bad.txt found in candidate" if verdict == "fail" else "clean"
            v_resp = client.post(
                "/api/v2/projects/bisect/verdicts",
                json={
                    "job_id": job["id"],
                    "ticket": job["ticket"],
                    "verdict": verdict,
                    "diagnostics": diag,
                },
            )
            assert v_resp.status_code == 200
            return job, v_resp.json()

        # 1. Batch [good1, bad, good2] fails -> bisects into [good1] and [bad, good2]
        job1, v1 = _claim_and_verify("w1")
        assert job1["refs"] == ["good1", "bad", "good2"]
        assert job1["base_sha"] == base_sha
        assert v1["status"] == "bisected"
        assert [c["refs"] for c in v1["children"]] == [["good1"], ["bad", "good2"]]

        # 2. [good1] passes -> lands and advances main
        job2, v2 = _claim_and_verify("w1")
        assert job2["refs"] == ["good1"]
        assert v2["status"] == "landed"
        main_after_good1 = str(v2["base_sha"])
        assert _git(repo, "rev-parse", "main") == main_after_good1

        # 3. [bad, good2] claims against updated main_after_good1, fails, bisects to [bad] + [good2]
        job3, v3 = _claim_and_verify("w2")
        assert job3["refs"] == ["bad", "good2"]
        assert job3["base_sha"] == main_after_good1
        assert v3["status"] == "bisected"
        assert [c["refs"] for c in v3["children"]] == [["bad"], ["good2"]]

        # 4. [bad] fails -> RepairTicket stored
        job4, v4 = _claim_and_verify("w2")
        assert job4["refs"] == ["bad"]
        assert job4["base_sha"] == main_after_good1
        assert v4["status"] == "failed"
        assert v4["repair_ticket"]["ref"] == "bad"
        assert v4["repair_ticket"]["reason_kind"] == "verify_failed"

        # 5. [good2] claims against main_after_good1, passes, lands cleanly without CAS conflict
        job5, v5 = _claim_and_verify("w3")
        assert job5["refs"] == ["good2"]
        assert job5["base_sha"] == main_after_good1
        assert v5["status"] == "landed"
        main_after_good2 = str(v5["base_sha"])
        assert _git(repo, "rev-parse", "main") == main_after_good2

        # 6. Queue exhausted
        empty_claim = client.post("/api/v2/projects/bisect/jobs/claim", json={"worker_id": "w3"})
        assert empty_claim.status_code == 200
        assert empty_claim.json() == {"job": None}

        final_files = _tree_files(repo, "main")
        assert final_files == {"README.md", "good1.txt", "good2.txt"}

        state = client.get("/api/v2/projects/bisect/state").json()
        assert len(state["landings"]) == 2
        assert state["repair_tickets"][0]["ref"] == "bad"
        assert state["repair_tickets"][0]["reason_kind"] == "verify_failed"


def test_server_allowed_hosts_enforced(tmp_path: Path) -> None:
    with SQLiteFactoryStore(tmp_path / "factory.db") as store:
        app = create_factory_app(store, allowed_hosts=["ladder.internal"])
        client = TestClient(app)

        evil_resp = client.get("/api/v2/projects/missing/state", headers={"Host": "evil.example"})
        assert evil_resp.status_code == 400

        allowed_resp = client.get("/api/v2/projects/missing/state", headers={"Host": "ladder.internal"})
        assert allowed_resp.status_code == 404


def test_server_cas_conflict_and_claim_time_merge_conflict_bisection(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    base_sha = _commit_files(repo, {"shared.txt": "line1\n"}, "init", 100)

    _git(repo, "checkout", "-b", "feat/conflict", base_sha)
    conflict_sha = _commit_files(repo, {"shared.txt": "branch change\n"}, "conflict branch", 200)

    _git(repo, "checkout", "-b", "feat/clean", base_sha)
    clean_sha = _commit_files(repo, {"clean.txt": "clean\n"}, "clean branch", 300)
    _git(repo, "checkout", "main")

    with SQLiteFactoryStore(tmp_path / "factory.db") as store:
        app = create_factory_app(store)
        client = TestClient(app)

        # Invalid repo_path / base_ref -> 400
        assert (
            client.post(
                "/api/v2/projects",
                json={"name": "bad", "repo_path": str(tmp_path / "missing"), "base_ref": "main"},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/v2/projects",
                json={"name": "badref", "repo_path": str(repo), "base_ref": "nonexistent"},
            ).status_code
            == 400
        )

        assert (
            client.post(
                "/api/v2/projects",
                json={"name": "proj", "repo_path": str(repo), "base_ref": "main"},
            ).status_code
            == 200
        )

        # Invalid graph schema -> 422
        bad_graph_resp = client.post(
            "/api/v2/projects/proj/facts",
            json={"graphs": [{"commit_sha": base_sha, "schema_version": 999}], "submissions": []},
        )
        assert bad_graph_resp.status_code == 422

        assert (
            client.post(
                "/api/v2/projects/proj/facts",
                json={
                    "graphs": [
                        to_dict(_graph(base_sha, {"shared.txt": _empty_file_facts("shared.txt")})),
                        to_dict(_graph(conflict_sha, {"shared.txt": _empty_file_facts("shared.txt")})),
                        to_dict(_graph(clean_sha, {"clean.txt": _empty_file_facts("clean.txt")})),
                    ],
                    "submissions": [],
                },
            ).status_code
            == 200
        )
        plan_resp = client.post("/api/v2/projects/proj/plan")
        assert plan_resp.status_code == 200
        assert plan_resp.json()["plan"]["waves"][0]["refs"] == ["feat/conflict", "feat/clean"]

        # Simulate concurrent external move on shared.txt AFTER planning but BEFORE claim:
        # Claiming [feat/conflict, feat/clean] hits merge conflict on live base -> auto-bisects,
        # marks [feat/conflict] failed with merge_conflict RepairTicket, and immediately returns [feat/clean]!
        new_main = _commit_files(repo, {"shared.txt": "external main change\n"}, "concurrent push", 400)

        claimed = client.post("/api/v2/projects/proj/jobs/claim", json={"worker_id": "w1"}).json()["job"]
        assert claimed is not None
        assert claimed["refs"] == ["feat/clean"]
        assert claimed["base_sha"] == new_main

        # Now simulate a second concurrent push while w1 verifies [feat/clean] -> CAS conflict on verdict
        moved_main = _commit_files(repo, {"other.txt": "moved again\n"}, "second concurrent push", 500)
        cas_resp = client.post(
            "/api/v2/projects/proj/verdicts",
            json={"job_id": claimed["id"], "ticket": claimed["ticket"], "verdict": "pass"},
        )
        assert cas_resp.status_code == 200
        cas_body = cas_resp.json()
        assert cas_body["status"] == "cas_conflict"
        assert cas_body["job"]["state"] == "cas_conflict"
        assert cas_body["repair_ticket"]["reason_kind"] == "cas_conflict"
        assert cas_body["repair_ticket"]["base_sha"] == moved_main
        assert _git(repo, "rev-parse", "main") == moved_main

        state = client.get("/api/v2/projects/proj/state").json()
        reasons = {rt["ref"]: rt["reason_kind"] for rt in state["repair_tickets"]}
        assert reasons == {"feat/conflict": "merge_conflict", "feat/clean": "cas_conflict"}


def test_submit_and_worker_once_end_to_end_in_agent_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    from rung.factory.cache import GraphCache
    from rung.factory.client import FactoryClient, run_worker_once, submit_branches

    monkeypatch.setenv("RUNG_AGENT", "alice")
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("AI_AGENT", "1")
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))

    repo = _init_repo(tmp_path, name="e2e-repo")
    base_sha = _commit_files(repo, {"README.md": "base\n"}, "init", 100)

    _git(repo, "checkout", "-b", "good1", base_sha)
    good1_sha = _commit_files(repo, {"good1.txt": "ok 1\n"}, "good1", 200)

    _git(repo, "checkout", "-b", "bad", base_sha)
    bad_sha = _commit_files(repo, {"bad.txt": "boom\n"}, "bad", 300)

    _git(repo, "checkout", "-b", "good2", base_sha)
    good2_sha = _commit_files(repo, {"good2.txt": "ok 2\n"}, "good2", 400)
    _git(repo, "checkout", "--detach", base_sha)

    graphs_by_sha = {
        base_sha: _graph(base_sha, {"README.md": _empty_file_facts("README.md", "b0")}),
        good1_sha: _graph(good1_sha, {"good1.txt": _empty_file_facts("good1.txt", "b1")}),
        bad_sha: _graph(bad_sha, {"bad.txt": _empty_file_facts("bad.txt", "b2")}),
        good2_sha: _graph(good2_sha, {"good2.txt": _empty_file_facts("good2.txt", "b3")}),
    }

    class _FakeAdapter:
        def env_hash(self, repo_root: Path, commit_sha: str) -> str:
            return "sha256:test-env"

        def extract(
            self,
            repo_root: Path,
            commit_sha: str,
            paths: Any = None,
        ) -> CommitGraph:
            return graphs_by_sha[commit_sha]

        def close(self) -> None:
            return None

    import sys

    verify_cmd = (
        f'"{sys.executable}" -c "import pathlib, sys; '
        "sys.stderr.write('found bad.txt\\n') if pathlib.Path('bad.txt').exists() else None; "
        "sys.exit(1 if pathlib.Path('bad.txt').exists() else 0)"
        '"'
    )

    with SQLiteFactoryStore(tmp_path / "factory.db") as store:
        app = create_factory_app(store)
        transport = httpx.ASGITransport(app=app)
        with FactoryClient("http://testserver", transport=transport) as client:
            submit_resp = submit_branches(
                client,
                repo,
                "e2e",
                base="main",
                adapter=_FakeAdapter(),
                cache=GraphCache(tmp_path / "cache" / "factory"),
                submitted_by="alice",
            )
            assert submit_resp["project"] == "e2e"
            assert submit_resp["base_sha"] == base_sha
            assert submit_resp["uploaded_graphs"] == 4
            assert {s["ref"] for s in submit_resp["submissions"]} == {"good1", "bad", "good2"}

            plan_resp = client.plan("e2e")
            assert plan_resp["plan"]["waves"][0]["refs"] == ["good1", "bad", "good2"]

            outcomes: list[dict[str, Any]] = []
            for idx in range(10):
                outcome = run_worker_once(
                    client,
                    "e2e",
                    worker_id=f"worker-{idx}",
                    verify_cmd=verify_cmd,
                    timeout_s=30.0,
                )
                if outcome is None:
                    break
                outcomes.append(outcome)

            assert len(outcomes) == 5
            assert run_worker_once(client, "e2e", worker_id="worker-end", verify_cmd=verify_cmd) is None

            state = client.state("e2e")
            assert len(state["landings"]) == 2
            landed_refs = [ref for landing in state["landings"] for ref in landing["landed_refs"]]
            assert landed_refs == ["good1", "good2"]
            assert len(state["repair_tickets"]) == 1
            assert state["repair_tickets"][0]["ref"] == "bad"
            assert state["repair_tickets"][0]["reason_kind"] == "verify_failed"
            assert "bad.txt" in state["repair_tickets"][0]["diagnostics"]

            assert _tree_files(repo, "main") == {"README.md", "good1.txt", "good2.txt"}
            assert _git(repo, "status", "--porcelain") == ""
            worktree_list = _git(repo, "worktree", "list", "--porcelain")
            assert worktree_list.count("worktree ") == 1


def test_cli_serve_submit_worker_help_and_worker_error_exit_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import json

    from rung import cli as root_cli
    from rung.factory import cli as factory_cli
    from rung.factory.client import FactoryClientError

    for sub in ("serve", "submit", "worker"):
        rc = factory_cli.main([sub, "--help"])
        assert rc == 0
        out, err = capsys.readouterr()
        assert err == ""
        assert f"rung factory {sub}" in out
        assert "Traceback" not in out

        monkeypatch.setattr("sys.argv", ["rung", "factory", sub, "--help"])
        with pytest.raises(SystemExit) as exc:
            root_cli.main()
        assert exc.value.code == 0
        r_out, r_err = capsys.readouterr()
        assert r_err == ""
        assert f"rung factory {sub}" in r_out
        assert "Traceback" not in r_out

    class _FailingClient:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def __enter__(self) -> _FailingClient:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def claim_job(self, project: str, worker_id: str) -> dict[str, Any] | None:
            raise FactoryClientError("ladder unreachable", status=503, payload={"detail": "unavailable"})

    monkeypatch.setattr("rung.factory.client.FactoryClient", _FailingClient)  # cli imports it when worker runs

    rc_text = factory_cli.main(
        ["worker", "--ladder", "http://127.0.0.1:8765", "--project", "demo", "--once"]
    )
    assert rc_text == 2
    t_out, t_err = capsys.readouterr()
    assert t_out == ""
    assert t_err.startswith("rung factory worker: ")
    assert "ladder unreachable" in t_err
    assert "Traceback" not in t_err

    rc_json = factory_cli.main(
        ["worker", "--ladder", "http://127.0.0.1:8765", "--project", "demo", "--once", "--json"]
    )
    assert rc_json == 2
    j_out, j_err = capsys.readouterr()
    assert j_err == ""
    parsed = json.loads(j_out)
    assert parsed["exit"] == 2
    assert "ladder unreachable" in parsed["error"]

    # Also verify serve wires allowed_hosts and auto-registers ROOT without starting a real socket
    repo = _init_repo(tmp_path, name="serve-repo")
    base_sha = _commit_files(repo, {"README.md": "hi\n"}, "init", 100)
    db_path = tmp_path / "serve.sqlite"
    captured: dict[str, Any] = {}

    def _fake_uvicorn_run(app: Any, *, host: str, port: int) -> None:
        captured["app"] = app
        captured["host"] = host
        captured["port"] = port
        tc = TestClient(app)
        assert tc.get("/api/v2/projects/serve-repo/state", headers={"Host": "evil.example"}).status_code == 400
        ok_resp = tc.get("/api/v2/projects/serve-repo/state", headers={"Host": "ladder.internal"})
        assert ok_resp.status_code == 200
        assert ok_resp.json()["base_sha"] == base_sha

    import uvicorn

    monkeypatch.setattr(uvicorn, "run", _fake_uvicorn_run)
    rc_serve = factory_cli.main(
        [
            "serve",
            str(repo),
            "--db",
            str(db_path),
            "--host",
            "0.0.0.0",
            "--port",
            "9999",
            "--allowed-host",
            "ladder.internal",
        ]
    )
    assert rc_serve == 0
    assert captured["host"] == "0.0.0.0"
    assert captured["port"] == 9999
    capsys.readouterr()


def test_client_error_verify_candidate_and_submit_worker_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import json

    import httpx

    from rung.factory import cli as factory_cli
    from rung.factory.adapters import AdapterUnavailable
    from rung.factory.client import FactoryClient, FactoryClientError
    from rung.factory.runner import verify_candidate

    repo = _init_repo(tmp_path, name="cli-repo")
    base_sha = _commit_files(repo, {"README.md": "hello\n"}, "init", 100)
    _git(repo, "checkout", "-b", "feat/ok", base_sha)
    feat_sha = _commit_files(repo, {"feat.txt": "feature\n"}, "feat", 200)
    _git(repo, "checkout", "--detach", base_sha)

    # verify_candidate validation and no-cmd pass
    assert verify_candidate(repo, feat_sha, None) == (True, "")
    with pytest.raises(ValueError, match="positive finite"):
        verify_candidate(repo, feat_sha, None, timeout_s=0)
    with pytest.raises(ValueError, match="positive finite"):
        verify_candidate(repo, feat_sha, None, timeout_s=float("nan"))

    graphs_by_sha = {
        base_sha: _graph(base_sha, {"README.md": _empty_file_facts("README.md", "b0")}),
        feat_sha: _graph(feat_sha, {"feat.txt": _empty_file_facts("feat.txt", "b1")}),
    }

    class _FakeTSAdapter:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def __enter__(self) -> _FakeTSAdapter:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def env_hash(self, repo_root: Path, commit_sha: str) -> str:
            return "sha256:test-env"

        def extract(self, repo_root: Path, commit_sha: str, paths: Any = None) -> CommitGraph:
            return graphs_by_sha[commit_sha]

        def close(self) -> None:
            return None

    with SQLiteFactoryStore(tmp_path / "factory.db") as store:
        app = create_factory_app(store)
        transport = httpx.ASGITransport(app=app)

        # Unknown project -> FactoryClientError with status=404 and parsed payload
        with FactoryClient("http://testserver", transport=transport) as raw_client:
            with pytest.raises(FactoryClientError) as exc_info:
                raw_client.state("missing-proj")
            assert exc_info.value.status == 404
            assert isinstance(exc_info.value.payload, dict)

        monkeypatch.setattr(factory_cli, "CompositeAdapter", _FakeTSAdapter)
        monkeypatch.setattr(  # cli imports the client when submit/worker run
            "rung.factory.client.FactoryClient",
            lambda base_url, **_kw: FactoryClient(base_url, transport=transport),
        )

        # submit --plan --json
        rc_submit = factory_cli.main(
            [
                "submit",
                str(repo),
                "--ladder",
                "http://testserver",
                "--project",
                "cli-proj",
                "--no-cache",
                "--plan",
                "--json",
            ]
        )
        assert rc_submit == 0
        sub_out, sub_err = capsys.readouterr()
        assert sub_err == ""
        sub_data = json.loads(sub_out)
        assert sub_data["uploaded_graphs"] == 2
        assert sub_data["plan"]["waves"][0]["refs"] == ["feat/ok"]

        # worker --once runs the queued job -> exits 0
        rc_worker = factory_cli.main(
            [
                "worker",
                "--ladder",
                "http://testserver",
                "--project",
                "cli-proj",
                "--once",
                "--worker-id",
                "w-cli",
                "--json",
            ]
        )
        assert rc_worker == 0
        w_out, w_err = capsys.readouterr()
        assert w_err == ""
        w_data = json.loads(w_out)
        assert w_data["worker_id"] == "w-cli"
        assert w_data["outcome"]["verdict"] == "pass"
        assert w_data["outcome"]["result"]["status"] == "landed"

        # worker --once on empty queue -> still exits 0
        rc_empty = factory_cli.main(
            ["worker", "--ladder", "http://testserver", "--project", "cli-proj", "--once"]
        )
        assert rc_empty == 0
        empty_out, empty_err = capsys.readouterr()
        assert empty_err == ""
        assert "no open jobs" in empty_out

    # submit exits 2 cleanly when adapter is unavailable
    class _BrokenAdapter(_FakeTSAdapter):
        def __enter__(self) -> _BrokenAdapter:
            raise AdapterUnavailable("missing toolchain")

    monkeypatch.setattr(factory_cli, "CompositeAdapter", _BrokenAdapter)
    rc_broken = factory_cli.main(
        ["submit", str(repo), "--ladder", "http://testserver", "--project", "cli-proj", "--json"]
    )
    assert rc_broken == 2
    b_out, b_err = capsys.readouterr()
    assert b_err == ""
    assert json.loads(b_out)["exit"] == 2


