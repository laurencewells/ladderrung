"""The `rung` command: `rung factory <subcommand>` (plan, gate, land, serve, submit, worker)."""

from __future__ import annotations

import sys

USAGE = """usage: rung factory <subcommand> [options]

rung factory plan [ROOT] [--base REF] [--refs PATTERN] [--json]     plan landing waves for open branches
rung factory gate [ROOT] [--request FILE]                           decide one merge attempt (allow, block, defer, ask)
rung factory land [ROOT] [--base REF] [--refs PATTERN] [--verify CMD] [--dry-run]
                                                                    verify and land the planned waves onto base
rung factory serve [ROOT] [--project NAME] [--port PORT]            start the lightweight Ladder coordination server
rung factory submit [ROOT] --ladder URL --project NAME              extract facts locally and submit branches to Ladder
rung factory worker --ladder URL --project NAME [--verify CMD]      claim and verify speculative jobs from Ladder

Run `rung factory <subcommand> --help` for every option."""


def main() -> None:
    args = sys.argv[1:]
    if hasattr(sys.stdout, "reconfigure"):  # a Windows console's code page can't print every mark
        sys.stdout.reconfigure(encoding="utf-8")
    if not args or args[0] in ("-h", "--help"):
        print(USAGE)
        raise SystemExit(0)
    if args[0] != "factory":
        print(f"rung: unknown command {args[0]!r}\n\n{USAGE}", file=sys.stderr)
        raise SystemExit(2)
    from rung.factory.cli import main as factory_main

    raise SystemExit(factory_main(args[1:]))
