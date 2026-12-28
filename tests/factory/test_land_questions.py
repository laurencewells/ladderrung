"""`rung factory land` leaves out a branch with an open question about a changed value, and lands the rest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from rung.factory import cli
from rung.factory.adapters import AdapterUnavailable
from rung.factory.cli import main
from rung.factory.ir import WavePlan
from tests.factory.test_gate import _branch, _git, _ts_lib, repo  # noqa: F401

SIZE = "export const size = (): number => %d;\n"
USE = {"src/use.ts": "import { size } from './size';\n\nexport const pages = (n: number) => n / size();\n"}
OTHER = {"src/other.ts": "export const other = 1;\n"}


@pytest.fixture()
def sized(repo: tuple[Path, str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:  # noqa: F811
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    root, base = repo
    _git(root, "merge", "-q", "--ff-only", _branch(root, "sized", base, {"src/size.ts": SIZE % 10}))
    _git(root, "branch", "-qD", "sized")
    return root


def _moved(root: Path) -> str:
    """Branches `work/use` and `work/other`, then main changes the value `work/use` relies on."""
    base = _git(root, "rev-parse", "main")
    _branch(root, "work/use", base, USE)
    _branch(root, "work/other", base, OTHER, ts=1_700_000_200)
    _git(root, "merge", "-q", "--ff-only", _branch(root, "landed", base, {"src/size.ts": SIZE % 25}))
    _git(root, "branch", "-qD", "landed")
    return _git(root, "rev-parse", "main")


def _files(root: Path) -> set[str]:
    return set(_git(root, "ls-tree", "-r", "--name-only", "main").splitlines())


def _land(capsys: pytest.CaptureFixture[str], root: Path, *flags: str) -> tuple[int, dict[str, object]]:
    """`land` in `ask` mode, unless the flags name another."""
    mode = () if "--value-changes" in flags else ("--value-changes", "ask")
    code = main(["land", str(root), "--refs", "work/*", "--json", *mode, *flags])
    out = json.loads(capsys.readouterr().out)
    return code, out["result"]


def test_asked_branch_is_left_out_and_the_rest_land(sized: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _moved(sized)
    assert main(["land", str(sized), "--refs", "work/*", "--value-changes", "ask"]) == 0
    out = capsys.readouterr().out
    assert "pages uses size at src/use.ts:3. Main changed it from 10 to 25." in out and "--accept v1:" in out
    assert "landed (1): work/other" in out and "failed (0): none" in out
    assert "src/other.ts" in _files(sized) and "src/use.ts" not in _files(sized)
    code, result = _land(capsys, sized)  # only the asked branch is left: nothing lands
    assert (code, result["landed"], result["failed"], len(result["questions"])) == (1, [], [], 1)  # type: ignore[arg-type]


def test_accept_lands_it(sized: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _moved(sized)
    qid = _land(capsys, sized, "--dry-run")[1]["questions"][0]["id"]  # type: ignore[index]
    code, result = _land(capsys, sized, "--accept", "v1:unknown", "--accept", qid)
    assert (code, result["questions"]) == (0, []) and set(result["landed"]) == {"work/use", "work/other"}  # type: ignore[call-overload]
    assert "src/use.ts" in _files(sized)


def _pair(root: Path) -> None:
    base = _git(root, "rev-parse", "main")
    _branch(root, "work/size", base, {"src/size.ts": SIZE % 25})
    _branch(root, "work/use", base, USE, ts=1_700_000_200)


@pytest.mark.parametrize("dry", [(), ("--dry-run",)])
def test_pair_in_one_run_is_asked_after_the_first_lands(sized: Path, capsys: pytest.CaptureFixture[str],
                                                        dry: tuple[str, ...]) -> None:
    _pair(sized)
    code, result = _land(capsys, sized, *dry)
    assert (code, result["landed"], result["failed"], result["held"]) == (0, ["work/size"], [], [])
    (q,) = result["questions"]  # type: ignore[misc]
    assert q["ref"] == "work/use" and q["change"]["changed_by"] == "main"
    assert q["text"] == "pages uses size at src/use.ts:3. Main changed it from 10 to 25."
    if not dry:
        assert _land(capsys, sized, "--accept", q["id"])[1]["landed"] == ["work/use"]


def test_strict_holds_the_second_of_a_pair(sized: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _pair(sized)
    code, result = _land(capsys, sized, "--value-changes", "strict")
    assert (code, result["landed"], result["held"], result["questions"]) == (0, ["work/size"], ["work/use"], [])
    (ticket,) = result["repair_tickets"]  # type: ignore[misc]
    assert (ticket["ref"], ticket["blocked_by"]) == ("work/use", ["main"])
    assert ticket["interactions"][0]["value"]["new"] == "25"


def test_by_default_it_lands_with_a_note(sized: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _moved(sized)
    assert main(["land", str(sized), "--refs", "work/*"]) == 0
    out = capsys.readouterr().out
    assert "work/use: pages uses size at src/use.ts:3. Main changed it from 10 to 25." in out
    assert "--accept" not in out and "left out" not in out
    assert "[serialized_verify]: work/use" in out
    assert {"src/use.ts", "src/other.ts"} <= _files(sized)


def test_note_lands_both(sized: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _pair(sized)
    code, result = _land(capsys, sized, "--value-changes", "note")
    assert (code, result["landed"], result["questions"]) == (0, ["work/size", "work/use"], [])


def test_dry_run_moves_nothing_and_shows_the_question(sized: Path, capsys: pytest.CaptureFixture[str]) -> None:
    before = _moved(sized)
    code, result = _land(capsys, sized, "--dry-run")
    assert code == 0 and len(result["questions"]) == 1  # type: ignore[arg-type]
    assert _git(sized, "rev-parse", "main") == before


def test_plan_shows_the_note(sized: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _moved(sized)
    assert main(["plan", str(sized), "--refs", "work/*"]) == 0
    out = capsys.readouterr().out
    assert "work/use: pages uses size at src/use.ts:3. Main changed it from 10 to 25." in out
    assert "[serialized_verify]: work/use" in out and "--accept" not in out


@pytest.mark.parametrize("error", [AdapterUnavailable("no worker"), ValueError("bad facts")])
def test_a_failed_second_plan_still_reports_what_landed(sized: Path, capsys: pytest.CaptureFixture[str],
                                                        monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    _pair(sized)
    real = cli._compute_plan

    def plan(root: Path, ns: argparse.Namespace, only: tuple[str, str] | None = None) -> WavePlan:
        if only is not None:
            raise error
        return real(root, ns, only)

    monkeypatch.setattr(cli, "_compute_plan", plan)
    code, result = _land(capsys, sized)
    assert (code, result["landed"], result["held"]) == (0, ["work/size"], ["work/use"])
    assert result["end_sha"] == _git(sized, "rev-parse", "main") and "src/use.ts" not in _files(sized)
    (ticket,) = result["repair_tickets"]  # type: ignore[misc]
    assert (ticket["ref"], ticket["reason_kind"]) == ("work/use", "replan_failed")
    assert str(error) in ticket["diagnostics"]
