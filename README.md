# Rung + Ladder

**A pre-merge gate and merge queue for parallel AI coding agents.**

When several agents work on one codebase at once, two changes can each pass CI on their own and still break the app
together. Git merges them cleanly, and `main` is broken.

<p align="center"><img src="assets/collision.svg" alt="Two agent branches leave main. Alice changes the default of price; Bob adds total, which calls price, in another file. Git merges them cleanly; Rung's gate blocks the second merge." width="100%"></p>

- **Rung** reads each change with the language's own tooling (the TypeScript compiler, Pyright, Go's type checker,
  rust-analyzer), builds a typed dependency picture of what it defines and uses, and compares it with what `main` gained since the
  branch forked. A proven clash holds the merge, with a ticket in plain words for the agent's retry.
- **Ladder** orders the merge queue: each task keeps its place across retries, and branches that meet land one after
  the other with verification in between, while unrelated branches land together.

It works on any local `git init` repository with no config file, no database and no containers, and it never writes
into the repository it checks (its cache lives outside it).

Status: experimental. Early trials with six AI agents merging in parallel into a TypeScript app showed about 40%
fewer cross-change breaks reaching `main`, at the same cost.

## How a merge is decided

```mermaid
flowchart LR
    C["Candidate branch"] --> A["Language adapters<br/>TypeScript · Python · Go · Rust"]
    M["main, and the other<br/>tasks in flight"] --> A
    A --> D["Typed dependency facts<br/>what each side defines and uses"]
    D --> P{"Do they meet?"}
    P -- "proven clash" --> B["block<br/>with a repair ticket"]
    P -- "uncertain, or a<br/>behaviour change" --> S["allow, verified on its own<br/>(land: one at a time with --verify)"]
    P -- "an earlier task<br/>should land first" --> F["defer"]
    P -- "no meeting" --> L["allow"]
```

## Where two changes can meet

| Rung holds the merge when one side... | ...and the other side |
|---|---|
| changes an **interface**: a signature, a type, a field | newly uses it |
| changes a **default** value | relies on the old one |
| removes or renames a **contract**: a route, a JSON wire field, a query key, an env var, a database column | newly reads or writes it |
| has a **text conflict** with it | |

When Rung can't be sure, it doesn't guess and it doesn't block unrelated work. Dynamic code it can't resolve, a changed
function body that the other side newly calls, and a behaviour change several calls away in the dependency graph, send
just that pair to one-at-a-time verification. Uncertainty that was already on `main` before the branch doesn't count against it.

## How it fits a factory

<p align="center"><img src="assets/ladder.svg" alt="Three rungs. 1: a step in your merge loop, rung factory gate, no server. 2: land in waves, rung factory land. 3: Ladder across machines, rung factory serve, submit and worker." width="100%"></p>

## Install

```
uv tool install --python 3.12 --editable ".[graph]"
```

Language tooling, used where your project already has it:
- **TypeScript:** Node.js and the project's `typescript` package (or pass `--ts-lib PATH`).
- **Python:** Pyright (`--pyright-bin PATH`).
- **Go:** the Go toolchain (`--go-bin PATH`).
- **Rust:** cargo and rust-analyzer (`$RUNG_RUST_ANALYZER`, else `PATH`, else `~/.cargo/bin`); without it, Rust files
  beside other languages are skipped with a warning.

## Use

```
cd your-app
rung factory plan --base main --refs 'work/*'     # which open branches clash, and the landing waves
rung factory land --base main --refs 'work/*' --verify 'make test'   # verify and land those waves onto main
```

In a factory's merge loop, call the gate before each merge:

```
rung factory gate --request req.json   # {"main_ref": ..., "candidate": ..., "peers": [...]} -> allow, block or defer
```

`main_ref` and each `ref` are commit SHAs. A peer with a `ref` needs a `status`: `submitted` or `verifying` for a task
waiting to land (the gate checks the candidate against it), or `done`, `integrated`, `merged`, `running`, `failed` or
`blocked` for one that is not. Not waiting means that ref won't be merged without calling the gate again. Any other
status, or a malformed request, is refused: held, with a reason that says the request is at fault.

For several machines, `rung factory serve` starts a small Ladder coordination server, `rung factory submit` sends a
machine's branches to it, and `rung factory worker` claims and verifies jobs. Every subcommand takes `--help`.

## Develop

```
uv sync --frozen --extra graph
uv run --frozen pytest tests -n auto
uv run --frozen ruff check src tests
uv run --frozen mypy --strict src
```

Tests that need a toolchain skip without it. TypeScript tests look for the compiler in `$RUNG_TS_LIB` (a
`node_modules/typescript` folder, TypeScript 5.x). The grounding scorecard
([tests/fixtures/grounding](tests/fixtures/grounding/README.md)) runs planted collisions and precision controls on five
small real apps: `uv run --frozen python -m tests.factory.grounding.runner --check`. The replay fixtures are described in
[tests/fixtures/replays](tests/fixtures/replays/README.md).
