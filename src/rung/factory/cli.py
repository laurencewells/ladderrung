"""Headless CLI subcommands (`rung factory plan`, `land`, `serve`, `submit`, and `worker`)."""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rung.factory.adapters import AdapterUnavailable
from rung.factory.adapters.registry import CompositeAdapter
from rung.factory.cache import GraphCache, default_cache_dir
from rung.factory.git_ops import GitOpError, rev_parse
from rung.factory.ir import Question, WavePlan, to_dict
from rung.factory.planner import build_plan
from rung.factory.runner import LandResult, execute_plan
from rung.factory.store import SQLiteFactoryStore


def _add_common_plan_args(subparser: argparse.ArgumentParser, *, base_help: str) -> None:
    subparser.add_argument(
        "root",
        nargs="?",
        default=".",
        help="Path to the target git repository root (default: current directory).",
    )
    subparser.add_argument(
        "--base",
        default="main",
        help=base_help,
    )
    subparser.add_argument(
        "--refs",
        default=None,
        metavar="PATTERN",
        help="Optional git ref glob pattern for candidate branches.",
    )
    subparser.add_argument(
        "--ts-lib",
        default=None,
        metavar="PATH",
        help="Path to the TypeScript compiler package or typescript.js.",
    )
    subparser.add_argument(
        "--pyright-bin",
        default=None,
        metavar="PATH",
        help="Path to pyright-langserver (needed only for commits with Python files).",
    )
    subparser.add_argument(
        "--go-bin",
        default=None,
        metavar="PATH",
        help="Path to the go toolchain (needed only for commits with Go files; default $RUNG_GO or PATH).",
    )
    subparser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable the external per-commit IR cache.",
    )
    subparser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rung factory",
        description="Plan and land parallel speculative waves on a local git repository.",
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    plan_parser = subparsers.add_parser(
        "plan",
        help="Build a deterministic KxK semantic wave plan for open branches.",
    )
    _add_common_plan_args(plan_parser, base_help="Base ref to plan against (default: main).")

    gate_parser = subparsers.add_parser(
        "gate",
        help="Decide one pre-merge attempt with Ladder's queue order (allow, block, defer or ask, and the PR number).",
    )
    gate_parser.add_argument("root", nargs="?", default=".", help="Path to the target git repository.")
    gate_parser.add_argument("--request", default="-", metavar="FILE",
                             help="The request JSON (main_ref, candidate, peers, accepted); '-' reads stdin (default).")
    gate_parser.add_argument("--state-dir", default=None, metavar="DIR",
                             help="Where the queue order is kept (default: under Rung's cache, outside the repo).")
    gate_parser.add_argument("--ts-lib", default=None, metavar="PATH")
    gate_parser.add_argument("--pyright-bin", default=None, metavar="PATH")
    gate_parser.add_argument("--go-bin", default=None, metavar="PATH")
    gate_parser.add_argument("--defer-s", type=int, default=30)
    gate_parser.add_argument("--pending-cap-s", type=int, default=1200)
    gate_parser.add_argument("--pair-holds", choices=("block", "wait"), default="block",
                             help="A hold against earlier in-flight tasks only: block (default) or wait for them. "
                                  "In either mode, a hold whose only proof is git text conflicts with earlier "
                                  "in-flight tasks waits.")
    gate_parser.add_argument("--value-changes", choices=("note", "ask", "strict"), default="note",
                             help="A value the branch relies on that main changed, or the reverse: allow with a note "
                                  "that says how it changed (default), ask the branch's agent, or hold it when both "
                                  "values are known (strict).")
    gate_parser.add_argument("--json", action="store_true", help="Emit the answer as JSON (always on).")

    land_parser = subparsers.add_parser(
        "land",
        help="Plan, verify, and atomically land waves onto the base ref.",
    )
    _add_common_plan_args(land_parser, base_help="Base ref to land onto (default: main).")
    land_parser.add_argument(
        "--verify",
        default=None,
        metavar="CMD",
        help="Verification shell command executed inside each isolated candidate worktree.",
    )
    land_parser.add_argument("--value-changes", choices=("note", "ask", "strict"), default="note",
                             help="A value a branch relies on that the base changed, or the reverse: land it and print "
                                  "how it changed (default), leave the branch out and print the question (ask), or "
                                  "hold it when both values are known (strict).")
    land_parser.add_argument("--accept", action="append", default=[], metavar="ID",
                             help="The id of a question whose change is fine for its branch (repeatable).")
    land_parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        metavar="SECONDS",
        help="Per-candidate verification timeout in seconds (default: 300).",
    )
    land_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run speculative merges and verification without advancing the base ref.",
    )

    serve_parser = subparsers.add_parser(
        "serve",
        help="Run the lightweight, container-free Ladder coordination server.",
    )
    serve_parser.add_argument(
        "root",
        nargs="?",
        default=None,
        help="Optional path to a git repository to auto-register on startup.",
    )
    serve_parser.add_argument(
        "--project",
        default=None,
        metavar="NAME",
        help="Project name when auto-registering ROOT (default: ROOT directory name).",
    )
    serve_parser.add_argument(
        "--base",
        default="main",
        metavar="REF",
        help="Base ref when auto-registering ROOT (default: main).",
    )
    serve_parser.add_argument(
        "--db",
        default=None,
        metavar="PATH",
        help="Path to the SQLite state database (default: external cache ladder.sqlite).",
    )
    serve_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host address (default: 127.0.0.1).",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Bind TCP port (default: 8765).",
    )
    serve_parser.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        metavar="HOST",
        help="Additional Host header value allowed by TrustedHostMiddleware (repeatable).",
    )

    submit_parser = subparsers.add_parser(
        "submit",
        help="Extract semantic IR locally and upload branch facts to Ladder.",
    )
    submit_parser.add_argument(
        "root",
        nargs="?",
        default=".",
        help="Path to the target git repository root (default: current directory).",
    )
    submit_parser.add_argument(
        "--ladder",
        required=True,
        metavar="URL",
        help="Ladder server base URL.",
    )
    submit_parser.add_argument(
        "--project",
        required=True,
        metavar="NAME",
        help="Target project name on Ladder.",
    )
    submit_parser.add_argument(
        "--base",
        default="main",
        metavar="REF",
        help="Base ref to compare against (default: main).",
    )
    submit_parser.add_argument(
        "--refs",
        default=None,
        metavar="PATTERN",
        help="Optional git ref glob pattern for candidate branches.",
    )
    submit_parser.add_argument(
        "--ts-lib",
        default=None,
        metavar="PATH",
        help="Path to the TypeScript compiler package or typescript.js.",
    )
    submit_parser.add_argument(
        "--pyright-bin",
        default=None,
        metavar="PATH",
        help="Path to pyright-langserver (needed only for commits with Python files).",
    )
    submit_parser.add_argument(
        "--go-bin",
        default=None,
        metavar="PATH",
        help="Path to the go toolchain (needed only for commits with Go files; default $RUNG_GO or PATH).",
    )
    submit_parser.add_argument(
        "--submitted-by",
        default="cli",
        metavar="NAME",
        help="Submitter identity recorded with each branch submission (default: cli).",
    )
    submit_parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable the external per-commit IR cache.",
    )
    submit_parser.add_argument(
        "--plan",
        action="store_true",
        help="Trigger server-side wave planning immediately after uploading facts.",
    )
    submit_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )

    worker_parser = subparsers.add_parser(
        "worker",
        help="Claim speculative merge jobs from Ladder and post signed verification verdicts.",
    )
    worker_parser.add_argument(
        "--ladder",
        required=True,
        metavar="URL",
        help="Ladder server base URL.",
    )
    worker_parser.add_argument(
        "--project",
        required=True,
        metavar="NAME",
        help="Target project name on Ladder.",
    )
    worker_parser.add_argument(
        "--verify",
        default=None,
        metavar="CMD",
        help="Verification shell command executed inside each isolated candidate worktree.",
    )
    worker_parser.add_argument(
        "--once",
        action="store_true",
        help="Claim and verify at most one job, then exit.",
    )
    worker_parser.add_argument(
        "--poll",
        type=float,
        default=2.0,
        metavar="SECONDS",
        help="Polling interval in seconds when the queue is empty (default: 2.0).",
    )
    worker_parser.add_argument(
        "--worker-id",
        default=None,
        metavar="ID",
        help="Worker identity used on job leases and signed tickets.",
    )
    worker_parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        metavar="SECONDS",
        help="Per-candidate verification timeout in seconds (default: 300).",
    )
    worker_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )

    return parser


def _missing_ladder_dependency(subcmd: str, exc: ModuleNotFoundError, *, as_json: bool) -> int:
    """serve, submit and worker talk to Ladder over HTTP; plan, gate and land need only `.[graph]`."""
    return _emit_error(
        subcmd,
        f"needs the Ladder's dependencies, and {exc.name or 'one'} is not installed: install rung with the ladder"
        " extra and httpx (uv tool install --editable '.[graph,ladder]' --with httpx)",
        as_json=as_json,
    )


def _emit_error(subcmd: str, message: str, *, as_json: bool) -> int:
    if as_json:
        print(json.dumps({"error": message.strip(), "exit": 2}))
    else:
        one_line = " ".join(message.split())
        print(f"rung factory {subcmd}: {one_line}", file=sys.stderr)
    return 2


def _format_plan_lines(plan: WavePlan) -> list[str]:
    lines = [
        f"base: {plan.base_ref} ({plan.base_sha[:12]})  plan: {plan.plan_hash[:12]}  mrs: {len(plan.mrs)}"
    ]
    if not plan.mrs:
        lines.append(f"no open branches ahead of {plan.base_ref}")
        return lines
    for wave in plan.waves:
        refs_text = ", ".join(wave.refs)
        lines.append(f"Wave {wave.index} [{wave.mode}]: {refs_text}")
    if plan.held:
        tickets_by_ref = {t.ref: t for t in plan.repair_tickets}
        lines.append("held:")
        for ref in plan.held:
            ticket = tickets_by_ref.get(ref)
            if ticket is None:
                lines.append(f"  {ref}: held")
            else:
                blockers = ", ".join(ticket.blocked_by) if ticket.blocked_by else "none"
                detail = f" ({ticket.interactions[0].target})" if ticket.interactions else ""
                lines.append(f"  {ref}: {ticket.reason_kind} blocked by {blockers}{detail}")
    if plan.value_notes:
        lines += ["changed values (nothing is held for these):", *(f"  {q.ref}: {q.text}" for q in plan.value_notes)]
    return [*lines, *_format_questions(plan.questions)]


def _format_questions(questions: Sequence[Question]) -> list[str]:
    lines = ["asked (left out until answered):"] if questions else []
    for q in questions:
        lines += [f"  {q.ref}: {q.text}", f"    if that's fine: rung factory land --accept {q.id}"]
    return lines


def _format_land_lines(plan: WavePlan, result: LandResult, *, dry_run: bool) -> list[str]:
    lines = _format_plan_lines(plan)
    lines += _format_questions(result.questions[len(plan.questions):])  # those a landing in this run gave rise to
    landed_text = ", ".join(result.landed) if result.landed else "none"
    failed_text = ", ".join(result.failed) if result.failed else "none"
    held_text = ", ".join(result.held) if result.held else "none"
    lines.append(f"landed ({len(result.landed)}): {landed_text}")
    lines.append(f"failed ({len(result.failed)}): {failed_text}")
    lines.append(f"held ({len(result.held)}): {held_text}")
    if dry_run:
        lines.append(f"dry-run: {result.base_ref} unchanged at {result.end_sha[:12]}")
    else:
        lines.append(f"updated {result.base_ref}: {result.start_sha[:12]} -> {result.end_sha[:12]}")
    for outcome in result.outcomes:
        for ticket in outcome.repair_tickets:
            diag = f" - {ticket.diagnostics.splitlines()[0]}" if ticket.diagnostics else ""
            lines.append(f"  repair {ticket.ref}: {ticket.reason_kind} at {ticket.base_sha[:12]}{diag}")
    return lines


def _compute_plan(root: Path, ns: argparse.Namespace, only: tuple[str, str] | None = None) -> WavePlan:
    """The plan the arguments ask for, or with `only` that of one commit against another (base, head)."""
    if not root.is_dir():
        raise GitOpError(f"repository path is not a directory: {root}")
    cache = None if ns.no_cache else GraphCache()
    ts_lib_path = Path(ns.ts_lib) if ns.ts_lib else None
    with CompositeAdapter(root, ts_lib=ts_lib_path, pyright_bin=ns.pyright_bin, go_bin=ns.go_bin) as adapter:
        plan = build_plan(
            root,
            base=only[0] if only else ns.base,
            pattern=None if only else ns.refs,
            refs=only[1:] if only else None,
            adapter=adapter,
            cache=cache,
            value_changes=getattr(ns, "value_changes", "note"),
            accepted=frozenset(getattr(ns, "accept", ())),
        )
        _emit_warnings(ns.subcommand, tuple(getattr(adapter, "warnings", ())))
        return plan


def _emit_warnings(subcmd: str, warnings: Sequence[str]) -> None:
    """Adapter warnings (e.g. Rust files skipped) go to stderr, in text and JSON mode alike (stdout stays data)."""
    for warning in warnings:
        print(f"rung factory {subcmd}: warning: {warning}", file=sys.stderr)


def _run_plan(ns: argparse.Namespace) -> int:
    root = Path(ns.root).resolve()
    try:
        plan = _compute_plan(root, ns)
    except (AdapterUnavailable, GitOpError) as exc:
        return _emit_error("plan", str(exc), as_json=ns.json)

    if ns.json:
        print(json.dumps(to_dict(plan), indent=2))
    else:
        print("\n".join(_format_plan_lines(plan)))
    return 0


def _run_gate(ns: argparse.Namespace) -> int:
    """One pre-merge decision as JSON on stdout. A plumbing failure answers `block` (fail closed) and exits 2."""
    from rung.factory.gate import REBUILD, GateRequestError, answer_to_json, request_from_json, run_gate

    try:
        raw = sys.stdin.buffer.read().decode("utf-8") if ns.request == "-" else Path(ns.request).read_text(
            encoding="utf-8")
        answer = run_gate(
            Path(ns.root),
            request_from_json(json.loads(raw)),
            state_dir=Path(ns.state_dir) if ns.state_dir else None,
            ts_lib=Path(ns.ts_lib) if ns.ts_lib else None,
            pyright_bin=ns.pyright_bin,
            go_bin=ns.go_bin,
            defer_s=ns.defer_s,
            pending_cap_s=ns.pending_cap_s,
            pair_holds=ns.pair_holds,
            value_changes=ns.value_changes,
        )
    except GateRequestError as exc:  # the factory's call is wrong: say so, an agent's rebuild can't fix it
        print(json.dumps({"decision": "block", "status": "incomplete", "pr": None, "error": str(exc)[:2000],
                          "reason": f"The factory's gate request is invalid ({exc}); held (fail closed) until the "
                                    "request is fixed. This is not a problem with the change itself."}))
        return 2
    except Exception as exc:  # noqa: BLE001 - any failure must fail closed
        print(json.dumps({"decision": "block", "status": "incomplete", "pr": None,
                          "error": f"{type(exc).__name__}: {exc}"[:2000],
                          "reason": f"The semantic merge check failed before deciding; held (fail closed). {REBUILD}"}))
        return 2
    print(json.dumps(answer_to_json(answer)))
    return 0


def _run_land(ns: argparse.Namespace) -> int:
    if not math.isfinite(ns.timeout) or ns.timeout <= 0:
        return _emit_error(
            "land",
            f"--timeout must be a positive finite number, got {ns.timeout}",
            as_json=ns.json,
        )

    root = Path(ns.root).resolve()
    try:
        plan = _compute_plan(root, ns)
        result = execute_plan(
            root,
            plan,
            verify_cmd=ns.verify,
            dry_run=ns.dry_run,
            timeout_s=ns.timeout,
            replan=None if ns.value_changes == "note" else lambda base, head: _compute_plan(root, ns, (base, head)),
        )
    except (AdapterUnavailable, GitOpError) as exc:
        return _emit_error("land", str(exc), as_json=ns.json)

    if ns.json:
        print(json.dumps({"plan": to_dict(plan), "result": to_dict(result)}, indent=2))
    else:
        print("\n".join(_format_land_lines(plan, result, dry_run=ns.dry_run)))

    if not plan.mrs:
        return 0
    return 0 if result.landed else 1


def _run_serve(ns: argparse.Namespace) -> int:
    if ns.port <= 0 or ns.port > 65535:
        return _emit_error("serve", f"--port must be between 1 and 65535, got {ns.port}", as_json=False)

    try:
        import uvicorn

        from rung.factory.server import create_factory_app
    except ModuleNotFoundError as exc:
        return _missing_ladder_dependency("serve", exc, as_json=False)

    db_path = Path(ns.db).expanduser().resolve() if ns.db else default_cache_dir() / "ladder.sqlite"
    allowed_hosts = list(dict.fromkeys(["127.0.0.1", "localhost", ns.host, *ns.allowed_host]))

    try:
        with SQLiteFactoryStore(db_path) as store:
            if ns.root is not None:
                root = Path(ns.root).resolve()
                if not root.is_dir():
                    return _emit_error("serve", f"repository path is not a directory: {root}", as_json=False)
                rev_parse(root, ns.base)
                project_name = ns.project or root.name
                store.register_project(project_name, str(root), base_ref=ns.base)

            app = create_factory_app(store, allowed_hosts=allowed_hosts)
            uvicorn.run(app, host=ns.host, port=ns.port)
    except (GitOpError, OSError, ValueError) as exc:
        return _emit_error("serve", str(exc), as_json=False)
    return 0


def _run_submit(ns: argparse.Namespace) -> int:
    try:
        from rung.factory.client import FactoryClient, FactoryClientError, submit_branches
    except ModuleNotFoundError as exc:
        return _missing_ladder_dependency("submit", exc, as_json=ns.json)

    root = Path(ns.root).resolve()
    if not root.is_dir():
        return _emit_error("submit", f"repository path is not a directory: {root}", as_json=ns.json)

    cache = None if ns.no_cache else GraphCache()
    ts_lib_path = Path(ns.ts_lib) if ns.ts_lib else None

    try:
        with (
            CompositeAdapter(root, ts_lib=ts_lib_path, pyright_bin=ns.pyright_bin, go_bin=ns.go_bin) as adapter,
            FactoryClient(ns.ladder) as client,
        ):
            payload = submit_branches(
                client,
                root,
                ns.project,
                base=ns.base,
                pattern=ns.refs,
                adapter=adapter,
                cache=cache,
                submitted_by=ns.submitted_by,
            )
            _emit_warnings("submit", tuple(getattr(adapter, "warnings", ())))
            if ns.plan:
                plan_resp = client.plan(ns.project, pattern=ns.refs)
                payload["plan"] = plan_resp["plan"]
                payload["jobs"] = plan_resp["jobs"]
    except (AdapterUnavailable, FactoryClientError, GitOpError, ValueError) as exc:
        return _emit_error("submit", str(exc), as_json=ns.json)

    if ns.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"submitted {len(payload['submissions'])} branch(es) for {ns.project} "
            f"({payload['uploaded_graphs']} graph(s), base {payload['base_sha'][:12]})"
        )
        if ns.plan:
            plan_obj = payload["plan"]
            print(
                f"planned {len(plan_obj['waves'])} wave(s), {len(plan_obj['held'])} held "
                f"(plan {plan_obj['plan_hash'][:12]})"
            )
    return 0


def _default_worker_id() -> str:
    host = socket.gethostname() or "worker"
    return f"{host}-{os.getpid()}"


def _format_worker_outcome(worker_id: str, project: str, outcome: dict[str, Any] | None) -> str:
    if outcome is None:
        return f"worker {worker_id}: no open jobs for {project}"
    job = outcome["job"]
    refs = ", ".join(str(ref) for ref in job.get("refs", ()))
    verdict = outcome["verdict"]
    status = outcome["result"].get("status", verdict)
    return f"worker {worker_id}: job {job['id']} [{refs}] verdict={verdict} status={status}"


def _run_worker(ns: argparse.Namespace) -> int:
    try:
        from rung.factory.client import FactoryClient, FactoryClientError, run_worker_once
    except ModuleNotFoundError as exc:
        return _missing_ladder_dependency("worker", exc, as_json=ns.json)

    if not math.isfinite(ns.timeout) or ns.timeout <= 0:
        return _emit_error(
            "worker",
            f"--timeout must be a positive finite number, got {ns.timeout}",
            as_json=ns.json,
        )
    if not math.isfinite(ns.poll) or ns.poll <= 0:
        return _emit_error(
            "worker",
            f"--poll must be a positive finite number, got {ns.poll}",
            as_json=ns.json,
        )

    worker_id = (
        ns.worker_id.strip()
        if isinstance(ns.worker_id, str) and ns.worker_id.strip()
        else _default_worker_id()
    )

    try:
        with FactoryClient(ns.ladder) as client:
            if ns.once:
                outcome = run_worker_once(
                    client,
                    ns.project,
                    worker_id=worker_id,
                    verify_cmd=ns.verify,
                    timeout_s=ns.timeout,
                )
                if ns.json:
                    print(
                        json.dumps(
                            {
                                "project": ns.project,
                                "worker_id": worker_id,
                                "outcome": outcome,
                            },
                            indent=2,
                        )
                    )
                else:
                    print(_format_worker_outcome(worker_id, ns.project, outcome))
                return 0

            while True:
                outcome = run_worker_once(
                    client,
                    ns.project,
                    worker_id=worker_id,
                    verify_cmd=ns.verify,
                    timeout_s=ns.timeout,
                )
                if outcome is not None:
                    if ns.json:
                        print(
                            json.dumps(
                                {
                                    "project": ns.project,
                                    "worker_id": worker_id,
                                    "outcome": outcome,
                                }
                            ),
                            flush=True,
                        )
                    else:
                        print(_format_worker_outcome(worker_id, ns.project, outcome), flush=True)
                else:
                    time.sleep(ns.poll)
    except KeyboardInterrupt:
        return 0
    except (FactoryClientError, GitOpError, ValueError) as exc:
        return _emit_error("worker", str(exc), as_json=ns.json)


def main(args: Sequence[str] | None = None) -> int:
    """Entry point for `rung factory` subcommands."""
    parser = _build_parser()
    try:
        ns = parser.parse_args(list(args) if args is not None else sys.argv[1:])
    except SystemExit as exc:
        if isinstance(exc.code, int):
            return exc.code
        return 0 if exc.code is None else 2

    if ns.subcommand == "plan":
        return _run_plan(ns)
    if ns.subcommand == "land":
        return _run_land(ns)
    if ns.subcommand == "gate":
        return _run_gate(ns)
    if ns.subcommand == "serve":
        return _run_serve(ns)
    if ns.subcommand == "submit":
        return _run_submit(ns)
    if ns.subcommand == "worker":
        return _run_worker(ns)
    return 2


__all__ = ["main"]
