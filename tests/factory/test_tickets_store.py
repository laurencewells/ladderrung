"""Tests for signed single-use tickets and SQLite WAL factory store."""

from __future__ import annotations

import base64
import json
import sqlite3
from pathlib import Path

import pytest

from rung.factory.ir import (
    SCHEMA_VERSION,
    CommitGraph,
    FileFacts,
    Span,
    Symbol,
    Wave,
    WavePlan,
)
from rung.factory.store import SQLiteFactoryStore
from rung.factory.tickets import (
    DEFAULT_TTL_S,
    ISSUER,
    TicketClaims,
    TicketError,
    decode_and_verify,
    issue_ticket,
    key_id,
)


def _b64u_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64u_decode(part: str) -> bytes:
    pad = "=" * (-len(part) % 4)
    return base64.urlsafe_b64decode(part + pad)


def _sample_graph(commit_sha: str, env_hash: str, symbol_name: str = "fn_a") -> CommitGraph:
    span = Span(file="src/app.py", line=1, col=0, end_line=3, end_col=10)
    sym = Symbol(
        id=f"py:src/app.py:{symbol_name}",
        kind="fn",
        name=symbol_name,
        span=span,
        signature=f"def {symbol_name}(x: int) -> int",
        defaults=(),
        body_hash="sha256:body",
        exports=(symbol_name,),
    )
    return CommitGraph(
        commit_sha=commit_sha,
        env_hash=env_hash,
        adapter="python",
        schema_version=SCHEMA_VERSION,
        files={
            "src/app.py": FileFacts(
                path="src/app.py",
                blob_sha="blob123",
                symbols=(sym,),
                references=(),
                contracts=(),
                uncertainties=(),
            )
        },
    )


def test_ticket_issue_verify_tamper_and_expiry() -> None:
    secret = b"super-secret-factory-signing-key-32b"
    kid = key_id(secret)
    assert kid.startswith("hs256:")
    assert len(kid) == len("hs256:") + 16

    def lookup(requested_kid: str) -> bytes | None:
        return secret if requested_kid == kid else None

    token, issued = issue_ticket(
        kid=kid,
        secret=secret,
        sub="worker-01",
        project="demo",
        job_id=42,
        plan_hash="sha256:plan",
        candidate_sha="a" * 40,
        env_hash="sha256:env",
        ttl_s=DEFAULT_TTL_S,
        now=1_000_000,
    )
    assert isinstance(issued, TicketClaims)
    assert issued.iss == ISSUER
    assert issued.iat == 1_000_000
    assert issued.exp == 1_000_000 + DEFAULT_TTL_S
    assert len(issued.jti) == 32

    verified = decode_and_verify(token, lookup, now=1_000_000 + DEFAULT_TTL_S - 1)
    assert verified == issued

    # Invalid issuance inputs
    with pytest.raises(ValueError):
        issue_ticket(
            kid=kid,
            secret=secret,
            sub="worker-01",
            project="demo",
            job_id=1,
            plan_hash="p",
            candidate_sha="c",
            env_hash="e",
            ttl_s=0,
        )
    with pytest.raises(ValueError):
        issue_ticket(
            kid=kid,
            secret=b"",
            sub="worker-01",
            project="demo",
            job_id=1,
            plan_hash="p",
            candidate_sha="c",
            env_hash="e",
        )
    with pytest.raises(ValueError):
        issue_ticket(
            kid=kid,
            secret=secret,
            sub="",
            project="demo",
            job_id=1,
            plan_hash="p",
            candidate_sha="c",
            env_hash="e",
        )
    with pytest.raises(ValueError):
        issue_ticket(
            kid=kid,
            secret=secret,
            sub="worker-01",
            project="",
            job_id=1,
            plan_hash="p",
            candidate_sha="c",
            env_hash="e",
        )

    header_b64, payload_b64, sig_b64 = token.split(".")

    # Altered payload
    payload = json.loads(_b64u_decode(payload_b64).decode("utf-8"))
    altered_payload = dict(payload, job_id=99)
    altered_payload_b64 = _b64u_encode(json.dumps(altered_payload, separators=(",", ":")).encode("utf-8"))
    with pytest.raises(TicketError):
        decode_and_verify(f"{header_b64}.{altered_payload_b64}.{sig_b64}", lookup, now=1_000_001)

    # Altered signature
    sig_raw = bytearray(_b64u_decode(sig_b64))
    sig_raw[0] ^= 0xFF
    altered_sig_b64 = _b64u_encode(bytes(sig_raw))
    with pytest.raises(TicketError):
        decode_and_verify(f"{header_b64}.{payload_b64}.{altered_sig_b64}", lookup, now=1_000_001)

    # Wrong kid (unknown key)
    with pytest.raises(TicketError):
        decode_and_verify(token, lambda _kid: None, now=1_000_001)

    # Expired token (exp == current_time is expired because current_time < claims.exp required)
    with pytest.raises(TicketError):
        decode_and_verify(token, lookup, now=1_000_000 + DEFAULT_TTL_S)
    with pytest.raises(TicketError):
        decode_and_verify(token, lookup, now=1_000_000 + DEFAULT_TTL_S + 60)

    # Malformed token parts
    with pytest.raises(TicketError):
        decode_and_verify("not-a-jwt", lookup, now=1_000_001)

    # Wrong issuer (re-signed with valid secret)
    def _resign(hdr: dict[str, object], body: dict[str, object]) -> str:
        import hashlib
        import hmac

        h_part = _b64u_encode(json.dumps(hdr, separators=(",", ":")).encode("utf-8"))
        p_part = _b64u_encode(json.dumps(body, separators=(",", ":")).encode("utf-8"))
        signing_input = f"{h_part}.{p_part}".encode("ascii")
        sig = hmac.new(secret, signing_input, hashlib.sha256).digest()
        return f"{h_part}.{p_part}.{_b64u_encode(sig)}"

    valid_header: dict[str, object] = {"alg": "HS256", "kid": kid, "typ": "JWT"}
    wrong_iss_tok = _resign(valid_header, dict(payload, iss="evil-issuer"))
    with pytest.raises(TicketError):
        decode_and_verify(wrong_iss_tok, lookup, now=1_000_001)

    # Wrong alg
    wrong_alg_tok = _resign({"alg": "none", "kid": kid, "typ": "JWT"}, payload)
    with pytest.raises(TicketError):
        decode_and_verify(wrong_alg_tok, lookup, now=1_000_001)

    # Non-int job_id and bool rejection for int fields
    str_job_tok = _resign(valid_header, dict(payload, job_id="42"))
    with pytest.raises(TicketError):
        decode_and_verify(str_job_tok, lookup, now=1_000_001)

    bool_job_tok = _resign(valid_header, dict(payload, job_id=True))
    with pytest.raises(TicketError):
        decode_and_verify(bool_job_tok, lookup, now=1_000_001)

    bool_exp_tok = _resign(valid_header, dict(payload, exp=True))
    with pytest.raises(TicketError):
        decode_and_verify(bool_exp_tok, lookup, now=1_000_001)


def test_sqlite_store_projects_facts_submissions_and_ticket_replay(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "factory.db"
    with SQLiteFactoryStore(db_path) as store:
        # Check WAL mode and foreign_keys
        conn = sqlite3.connect(db_path)
        try:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            assert str(mode).lower() == "wal"
        finally:
            conn.close()

        kid, secret = store.signing_key()
        assert kid == key_id(secret)
        assert store.signing_key() == (kid, secret)
        assert store.key_secret(kid) == secret
        assert store.key_secret("hs256:missing") is None

        proj = store.register_project("demo", "/tmp/demo-repo", base_ref="main", now=100)
        assert proj.name == "demo"
        assert proj.repo_path == "/tmp/demo-repo"
        assert proj.base_ref == "main"
        assert proj.created_at == 100

        proj_updated = store.register_project("demo", "/tmp/demo-repo-v2", base_ref="master", now=200)
        assert proj_updated.repo_path == "/tmp/demo-repo-v2"
        assert proj_updated.base_ref == "master"
        assert store.get_project("demo") == proj_updated
        assert store.get_project("unknown") is None

        # Facts cache round-trip by exact env_hash and latest env_hash=None
        g1 = _sample_graph("c" * 40, "sha256:env1", symbol_name="fn_old")
        g2 = _sample_graph("c" * 40, "sha256:env2", symbol_name="fn_new")
        store.put_facts("demo", g1, now=100)
        store.put_facts("demo", g2, now=200)

        assert store.get_facts("demo", "c" * 40, env_hash="sha256:env1") == g1
        assert store.get_facts("demo", "c" * 40, env_hash="sha256:env2") == g2
        assert store.get_facts("demo", "c" * 40, env_hash="sha256:missing") is None
        assert store.get_facts("demo", "c" * 40, env_hash=None) == g2

        # Submissions upsert & list
        s1 = store.upsert_submission("demo", "feat/a", "1" * 40, "sha256:env1", "agent-1", now=110)
        s2 = store.upsert_submission("demo", "feat/b", "2" * 40, "sha256:env1", "agent-2", now=120)
        s1_upd = store.upsert_submission("demo", "feat/a", "3" * 40, "sha256:env2", "agent-1", now=130)
        assert s1_upd.head_sha == "3" * 40
        assert s1.ref == "feat/a"
        subs = store.list_submissions("demo")
        assert subs == [s1_upd, s2]

        # Plan save & load
        plan = WavePlan(
            base_ref="main",
            base_sha="0" * 40,
            env_hash="sha256:env2",
            plan_hash="sha256:plan1",
            mrs=(("feat/a", "3" * 40),),
            interactions=(),
            waves=(Wave(index=0, refs=("feat/a",), mode="parallel_batch"),),
            held=(),
            repair_tickets=(),
        )
        store.save_plan("demo", plan, now=140)
        loaded_plan = store.latest_plan("demo")
        assert loaded_plan is not None
        assert loaded_plan["plan_hash"] == "sha256:plan1"
        assert store.latest_plan("unknown") is None

        # Ticket replay protection: True once, then False
        assert store.consume_ticket("jti-abc-123", job_id=1, now=150) is True
        assert store.consume_ticket("jti-abc-123", job_id=1, now=151) is False
        assert store.consume_ticket("jti-abc-123", job_id=2, now=152) is False


def test_sqlite_store_job_lease_reclaim_update_and_landings(tmp_path: Path) -> None:
    db_path = tmp_path / "factory.db"
    with SQLiteFactoryStore(db_path) as store:
        store.register_project("proj", "/tmp/proj", base_ref="main", now=10)

        job1 = store.enqueue_job(
            project="proj",
            plan_hash="sha256:plan1",
            wave_index=0,
            refs=("feat/a", "feat/b"),
            mode="parallel_batch",
            base_sha="0" * 40,
            env_hash="sha256:env1",
            now=100,
        )
        job2 = store.enqueue_job(
            project="proj",
            plan_hash="sha256:plan1",
            wave_index=1,
            refs=("feat/c",),
            mode="serialized_verify",
            base_sha="0" * 40,
            env_hash="sha256:env1",
            now=100,
        )
        assert job1.state == "open"
        assert job1.refs == ("feat/a", "feat/b")

        # Claim job1
        claimed = store.claim_next_job("proj", "worker-a", lease_s=60, now=100)
        assert claimed is not None
        assert claimed.id == job1.id
        assert claimed.state == "leased"
        assert claimed.worker_id == "worker-a"
        assert claimed.leased_until == 160

        # Claim next open job gets job2
        claimed2 = store.claim_next_job("proj", "worker-b", lease_s=60, now=110)
        assert claimed2 is not None
        assert claimed2.id == job2.id

        # While both leased and not expired, next claim returns None
        assert store.claim_next_job("proj", "worker-c", lease_s=60, now=159) is None

        # At now + lease_s + 1, job1 lease is expired and reclaimed by worker-c
        reclaimed = store.claim_next_job("proj", "worker-c", lease_s=60, now=161)
        assert reclaimed is not None
        assert reclaimed.id == job1.id
        assert reclaimed.worker_id == "worker-c"
        assert reclaimed.leased_until == 221

        # Update job1 -> landed
        updated = store.update_job(
            "proj",
            job1.id,
            state="landed",
            candidate_sha="9" * 40,
            ticket_jti="jti-1",
            verdict="passed",
            diagnostics="all tests green",
        )
        assert updated.state == "landed"
        assert updated.candidate_sha == "9" * 40
        assert updated.ticket_jti == "jti-1"
        assert updated.verdict == "passed"
        assert updated.diagnostics == "all tests green"
        assert store.get_job("proj", job1.id) == updated

        # Record and list landings
        landing = store.record_landing(
            project="proj",
            base_before="0" * 40,
            base_after="9" * 40,
            landed_refs=("feat/a", "feat/b"),
            plan_hash="sha256:plan1",
            ticket_jti="jti-1",
            now=200,
        )
        assert landing.landed_refs == ("feat/a", "feat/b")
        assert store.list_landings("proj") == [landing]

        # Enqueue an open job and test supersede_open_jobs
        job3 = store.enqueue_job(
            project="proj",
            plan_hash="sha256:plan1",
            wave_index=2,
            refs=("feat/d",),
            mode="parallel_batch",
            base_sha="9" * 40,
            env_hash="sha256:env1",
            now=210,
        )
        superseded_count = store.supersede_open_jobs("proj")
        assert superseded_count == 1
        job3_after = store.get_job("proj", job3.id)
        assert job3_after is not None
        assert job3_after.state == "superseded"
        # Leased job2 was not open, so it remains leased
        job2_after = store.get_job("proj", job2.id)
        assert job2_after is not None
        assert job2_after.state == "leased"
        assert len(store.list_jobs("proj")) == 3
