# Grounding Fixtures

Deterministic, witness-verified semantic-collision grounding suite across five real MIT applications:

| Stack | Upstream MIT App | Base SHA |
|---|---|---|
| `ts-react` | `alan2207/bulletproof-react` (`apps/react-vite`) | `4eeac273cc1fcdc1706b4986df8231e212555351` |
| `ts-express` | `edwinhern/express-typescript` | `2621eac051313d21141b8ea75024b7a1e5c89aca` |
| `go-gin` | `gothinkster/golang-gin-realworld-example-app` | `2a0a1f23cdabb98ee0afbe9c2019aeb9b404acfe` |
| `py-fastapi` | `fastapi/full-stack-fastapi-template` (`backend`) | `f530110bebe9ca825e40a3911cefbf1b532425d2` |
| `rust-axum` | `ndelvalle/rustapi` (Axum 0.8) | `474231cb606bf5d6d88cb87cab092c66d90804d1` |

Each stack directory contains:

- `provenance.json` — upstream repository URL, commit/tag, license, and tool versions.
- `make_branches.py` — deterministic branch generator on top of `base_sha`.
- `application.bundle` — frozen Git bundle containing `main` (`base_sha`) and all `work/*` branches.
- `oracle.json` (`grounding-oracle/1`) — immutable ground truth for pair cases, multi-branch queue scenarios, and `run_gate` scenarios.
- `known_gaps.json` (`grounding-gaps/1`) — tracked baseline Rung gaps that still need stabilization fixes.
- `witnesses/summary.json` (`grounding-witness/1`) — recorded test-execution proof + SHA-256 digests of `oracle.json` and `application.bundle`.

---

## 1. Running the Rapid Scorecard

The rapid runner (`tests.factory.grounding.runner`) creates a fresh per-invocation `GraphCache` in a temporary directory, warms `CompositeAdapter` once per unique commit in the bundle, evaluates every case, queue scenario, and gate scenario, and verifies that the extracted repo under Rung's external cache stays completely clean.

Prerequisite for `rust-axum` (scorecard and witnesses alike): `rustup` with the `rust-analyzer` component (`rustup component add rust-analyzer`). Without it the Rust adapter fails loud on a pure Rust repo such as this one, as the Go adapter does without `go` (a mixed repo skips its Rust files with a warning). Fetch the crates once with `cargo fetch --locked` from a base checkout (as `scripts/check.sh` does): with them rust-analyzer loads the crate through Cargo, as the recorded scorecard did; without them the adapter falls back to a `rust-project.json` without external crates, a different `env_hash` and possibly different facts. Witness runs need more; see the `rust-axum` prerequisites in section 2.

Run all five stacks:

```powershell
uv run --frozen python -m tests.factory.grounding.runner
```

### Reading it

The scorecard counts what Rung really did, whether or not a miss is a known gap:

- **Merges that break** pass every test alone and fail once merged. Rung can stop one for certain (`held`), ask the
  branch's agent (`asked`), or send it to verification on its own (`verify`). `MISSED` means it said nothing.
- **Merges that are safe** should be `let through`. `verify` costs time. `HELD` or `ASKED` is a false alarm.
- In the grid, `*` marks a known gap, `!` a surprise that fails `--check`, and `-` a case not planted on that app.

Every surprise and every known gap is then listed with its reason.

Run a single stack:

```powershell
uv run --frozen python -m tests.factory.grounding.runner --stack py-fastapi
```

Write JSON scorecard output and diff against a recorded baseline (`+FIXED` / `-REGRESSED`):

```powershell
uv run --frozen python -m tests.factory.grounding.runner `
  --json out/scorecard.json `
  --compare docs/evidence/2026-12-14-grounding-baseline/scorecard.json
```

Run the unified pytest regression gate:

```powershell
uv run --frozen pytest tests/factory/test_grounding.py -v
```

---

## 2. Running the Witness Verifier

Witness verification proves ground truth directly with each stack's real test runner (`vitest`, `go test`, `cargo test`, or `pytest` + `TestClient` with an in-memory SQLite override). It is only needed when adding or modifying planted branches, `application.bundle`, or `oracle.json`.

Witness dependencies live outside the repository in `<rung-cache>/grounding-deps/<stack>/` (default
`~/.cache/rung/factory/grounding-deps/`). Install them once from a base checkout of each bundle
(`git clone -q --branch main <stack>/application.bundle <tmp>/<stack>`):

- `py-fastapi`: in the checkout, `UV_PROJECT_ENVIRONMENT=<deps>/py-fastapi/.venv uv sync --frozen --all-packages`.
- `ts-react`: in the checkout, `yarn install --frozen-lockfile --ignore-engines`, then move `node_modules` to
  `<deps>/ts-react/node_modules`.
- `ts-express` (no lockfile): in the checkout, `npm install --no-package-lock`, then move `node_modules` to
  `<deps>/ts-express/node_modules`.
- `go-gin`: the Go module cache and a C compiler, because its SQLite driver uses cgo. Without one on Windows, set
  `CGO_ENABLED=1` and `CC="<path to zig.exe> cc"` (the `ziglang` Python package has it). `rust-axum`: below.

`ts-react`'s witnesses need Node 24 or older: on Node 25+ the test DOM sees Node's own `localStorage` global and fails
with "Cannot read properties of undefined (reading 'getItem')". Put an older `node` first on `PATH` for that run.

`rust-axum` witness prerequisites:

- `rustup` with `cargo`, `rustc` and the `rust-analyzer` component (see section 1).
- Before witness runs, fetch the crates once with `cargo fetch --locked` from a base checkout into the default `CARGO_HOME` (see `rust-axum/provenance.json`). Witness builds go to `CARGO_TARGET_DIR=<rung-cache>/grounding-deps/rust-axum/target`, outside the repo.
- The witnesses need no Postgres, Docker or network: they serve `create_app` on `127.0.0.1:0` with a lazy `PgPool` on a closed port, and `witness.py` exempts loopback through `NO_PROXY`.

For each case, `tests.factory.grounding.witness`:

1. Extracts `application.bundle` into external scratch worktrees (`<rung-cache>/grounding-witness-worktrees/<stack>/`) and links external pre-installed dependencies (`<rung-cache>/grounding-deps/<stack>/`) so the repository stays untouched.
2. Runs `left_witness_test` (when set) on `left` alone and `witness_test` on `right` alone, asserting both pass.
3. Runs `git merge --no-edit` of `left` + `right` and fails immediately if a textual conflict occurs.
4. Runs `witness_test` on the merged tree and asserts failure for `breaks_merged` or pass for `safe_merged`.
5. Writes `witnesses/summary.json` with the current SHA-256 digests of `oracle.json` and `application.bundle`.

Verify one stack or all stacks:

```powershell
uv run --frozen python -m tests.factory.grounding.witness --stack py-fastapi
uv run --frozen python -m tests.factory.grounding.witness --all
```

One test run may take 120 seconds. Add `--timeout 900` for a first Rust or Go build, or on a busy machine. On Windows, set
`PYTHONUTF8=1` for `py-fastapi`: the app reads its email templates in the system's own encoding.

If you regenerate a bundle with `make_branches.py`, remember to re-run `witness.py` afterwards so `witnesses/summary.json` matches the new `application.bundle` and `oracle.json` digests.

---

### Learned cases

A case with `learned_from` repeats a clash, a miss or a false alarm recorded in a factory run, and names that run. The
change on each side is one an agent could reasonably make: a page size, an error message, a moved module, a shared
setting. Two rules apply when you add one:

- Decide its expected outcome from the policy in section 3 before looking at Rung's answer. A case Rung gets wrong goes
  into `known_gaps.json` with its reason, not into the oracle with a softer outcome.
- Add its branches after all the others in `make_branches.py`. Commit times follow that order, so older branches keep
  their SHAs.

---

## 3. `oracle.json` vs `known_gaps.json`

- **`oracle.json` is immutable ground truth.** Never weaken an expected outcome in `oracle.json` to hide a Rung miss or false hold. Any edit to `oracle.json` or `application.bundle` invalidates the SHA-256 digests recorded in `witnesses/summary.json`, causing `test_witness_summary_matches_oracle_and_bundle` to fail until witnesses are re-verified.
- **An expected outcome changes only by a recorded policy decision of the project owner, never to hide a miss**, and the witnesses are then re-run. The ground truth (`ground_truth`, the witness tests) never changes. So far: policy (b), 2026-12-17: `behaviour_direct` (a function's body changed, met by a new direct call) expects `serialize`, not `hold`, because in replays of 104 real factory attempts that rule held 2 real clashes and 2 harmless merges, and a hold must be certain. Zero false holds, 2026-12-19 (a hold must be certain; uncertain is fine): `default` meetings are serialized, never held, so every stack's `default_collision` case expects `serialize` and its `mixed_collision_queue` lists `work/default-use` under `expected_serialized_refs`; the witnesses were re-run. Value questions, 2026-12-21 (ask by default, strict as a setting): Rung asks the branch's agent about a changed value it relies on, so on `ts-react` and `ts-express`, the two stacks whose adapter reads values, `default_collision`, `behaviour_direct` and `behaviour_indirect` expect `ask`. Such a case is planned with `left` as the base and `value_changes="ask"`, and needs exactly one question, on the expected target, with `expected_old` and `expected_new` where both values are known. Every `clear` case is planned that way as well and must get no question. The other stacks keep `serialize` until their adapters record values.
- **`known_gaps.json` tracks current Rung stabilization items.** Items listed by `item_id` (`case:<id>`, `queue:<id>`, or `gate:<id>`) are marked `pytest.xfail(strict=True, reason=..., raises=AssertionError)` in `tests/factory/test_grounding.py` and tagged `[known_gap]` in the runner output.
- **Cheap gap promotion:** Editing `known_gaps.json` does **not** invalidate `witnesses/summary.json`. When a fix in `src/rung/factory/` resolves a tracked gap, `pytest tests/factory/test_grounding.py` immediately reports an `XPASS(strict)` failure—delete that entry from `known_gaps.json` to promote the case to a permanent hard regression gate.
