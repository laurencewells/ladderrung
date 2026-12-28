"""The gate asks the branch's agent about a changed value it relies on (`--value-changes ask|strict|note`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rung.factory.gate import GateAnswer, GatePeer, GateRequest, answer_to_json, run_gate
from rung.factory.planner import ValueMode
from tests.factory.test_gate import _branch, _git, _ts_lib, repo  # noqa: F401

LIB = "src/lib.ts"
SIZE = "export const size = (): number => %d;\n"
USE = {"src/use.ts": "import { size } from './size';\n\nexport const pages = (n: number) => n / size();\n"}
NAME = {"src/name.ts": "export const name = (s: string): string => s;\n"}
LOWER = {"src/name.ts": "export const name = (s: string): string => s.toLowerCase();\n"}
USE_NAME = {"src/greet.ts": "import { name } from './name';\n\nexport const greet = (s: string) => name(s);\n"}
BREAK = {"src/size.ts": "export const size = (n: string): string => n;\n"}


@pytest.fixture()
def sized(repo: tuple[Path, str]) -> tuple[Path, str]:  # noqa: F811
    root, base = repo
    return root, _branch(root, "sized", base, {"src/size.ts": SIZE % 10, **NAME})


def _gate(root: Path, tmp: Path, main: str, cid: str, ref: str, *, accepted: tuple[str, ...] = (), attempt: int = 1,
          peers: tuple[GatePeer, ...] = (), mode: ValueMode = "ask") -> GateAnswer:
    request = GateRequest(main_ref=main, candidate_id=cid, candidate_ref=ref, attempt=attempt, peers=peers,
                          accepted=accepted)
    return run_gate(root, request, state_dir=tmp / "gate-state", value_changes=mode)


def _sides(root: Path, base: str) -> tuple[str, str]:
    return _branch(root, "landed", base, {"src/size.ts": SIZE % 25}), _branch(root, "b", base, USE)


def test_ask_names_both_values(sized: tuple[Path, str], tmp_path: Path) -> None:
    root, base = sized
    main, b = _sides(root, base)
    ans = _gate(root, tmp_path, main, "b", b)
    assert (ans.decision, ans.status) == ("ask", "value_changed")
    (q,) = ans.questions
    assert (q.change.old, q.change.new, q.change.known) == ("10", "25", True)
    assert q.text == "pages uses size at src/use.ts:3. Main changed it from 10 to 25."
    out = answer_to_json(ans)
    assert out["questions"] == [{"id": q.id, "text": q.text, "old": "10", "new": "25", "changed_by": "main",
                                 "changed_at": "src/size.ts:1", "used_at": "src/use.ts:3", "path": ["pages", "size"]}]
    assert q.id.startswith("v1:") and "sha256" not in q.id and "wait_for" not in out


def test_the_branch_that_made_the_change_is_asked_too(sized: tuple[Path, str], tmp_path: Path) -> None:
    root, base = sized
    changed, user = _sides(root, base)
    ans = _gate(root, tmp_path, user, "b", changed)
    assert ans.decision == "ask"
    assert ans.questions[0].text == "pages uses size at src/use.ts:3. Your branch changed it from 10 to 25."
    assert answer_to_json(ans)["questions"][0]["changed_by"] == "your branch"


def test_accepting_allows(sized: tuple[Path, str], tmp_path: Path) -> None:
    root, base = sized
    main, b = _sides(root, base)
    qid = _gate(root, tmp_path, main, "b", b).questions[0].id
    assert _gate(root, tmp_path, main, "b", b).decision == "ask"  # unanswered: asked again, never allowed
    ok = _gate(root, tmp_path, main, "b", b, accepted=(qid, "v1:unknown"))
    assert (ok.decision, ok.questions) == ("allow", ())
    moved = _branch(root, "b2", b, {"src/use.ts": "\n\n// moved\n" + USE["src/use.ts"]})
    assert _gate(root, tmp_path, main, "b", moved).decision == "allow"  # remembered for the task
    assert _gate(root, tmp_path / "2", main, "other", moved).decision == "ask"  # but not for another one


def test_a_new_value_asks_again(sized: tuple[Path, str], tmp_path: Path) -> None:
    root, base = sized
    main, b = _sides(root, base)
    qid = _gate(root, tmp_path, main, "b", b).questions[0].id
    later = _branch(root, "later", main, {"src/size.ts": SIZE % 50})
    ans = _gate(root, tmp_path, later, "b", b, accepted=(qid,))
    assert ans.decision == "ask" and ans.questions[0].id != qid and ans.questions[0].change.new == "50"


def test_strict_holds_known_values(sized: tuple[Path, str], tmp_path: Path) -> None:
    root, base = sized
    main, b = _sides(root, base)
    qid = _gate(root, tmp_path, main, "b", b).questions[0].id
    ans = _gate(root, tmp_path, main, "b", b, mode="strict", accepted=(qid,))  # only a rebuilt branch lifts it
    assert (ans.decision, ans.status, ans.held_by) == ("block", "collision", ("main",))
    assert ans.reason is not None and "from 10 to 25" in ans.reason
    assert "src/size.ts:1" in ans.reason and "src/use.ts:3" in ans.reason and f"Rebase target: {main}" in ans.reason
    assert ans.questions == ()


def test_strict_asks_when_not_known(sized: tuple[Path, str], tmp_path: Path) -> None:
    root, base = sized
    main = _branch(root, "landed", base, LOWER)
    b = _branch(root, "b", base, USE_NAME)
    ans = _gate(root, tmp_path, main, "b", b, mode="strict")
    assert ans.decision == "ask"
    (q,) = ans.questions
    assert not q.change.known and ".toLowerCase()" in q.change.new
    assert "Main changed how it is worked out: from " in q.text


OLD_USE = "import { size } from './size';\n\nexport const pages = (n: number) => [\n  n / size(),\n  '%s',\n];\n"


def test_strict_only_asks_about_a_use_the_branch_did_not_add(sized: tuple[Path, str], tmp_path: Path) -> None:
    root, base = sized
    base = _branch(root, "used", base, {"src/use.ts": OLD_USE % "a"})
    main = _branch(root, "landed", base, {"src/size.ts": SIZE % 25})
    b = _branch(root, "b", base, {"src/use.ts": OLD_USE % "b"})
    ans = _gate(root, tmp_path, main, "b", b, mode="strict")
    assert ans.decision == "ask"
    assert [q.text for q in ans.questions] == ["pages uses size at src/use.ts:4. Main changed it from 10 to 25."]
    new = USE["src/use.ts"].replace("pages", "z")
    both = _branch(root, "both", base, {"src/use.ts": OLD_USE % "b", "src/z.ts": new})
    ans = _gate(root, tmp_path, main, "both", both, mode="strict")
    assert ans.decision == "block" and ans.reason is not None and "src/z.ts:3" in ans.reason


def test_a_note_with_both_values_is_the_default(sized: tuple[Path, str], tmp_path: Path) -> None:
    """Policy, 2026-12-23: a changed value never stops a merge by default. The note says what a question would."""
    root, base = sized
    changed, user = _sides(root, base)
    for main, b, who in ((changed, user, "Main"), (user, changed, "Your branch")):
        ans = run_gate(root, GateRequest(main_ref=main, candidate_id="b", candidate_ref=b), state_dir=tmp_path / who)
        assert (ans.decision, ans.status, ans.questions) == ("allow", "incomplete", ())
        assert ans.note is not None
        assert f"pages uses size at src/use.ts:3. {who} changed it from 10 to 25." in ans.note
        assert "questions" not in answer_to_json(ans)


def test_a_note_says_how_an_unknown_value_changed(sized: tuple[Path, str], tmp_path: Path) -> None:
    root, base = sized
    main, b = _branch(root, "landed", base, LOWER), _branch(root, "b", base, USE_NAME)
    ans = _gate(root, tmp_path, main, "b", b, mode="note")
    assert ans.decision == "allow" and ans.note is not None
    assert "Main changed how it is worked out: from " in ans.note and ".toLowerCase()" in ans.note


def test_the_same_value_is_clear_in_note_mode(sized: tuple[Path, str], tmp_path: Path) -> None:
    root, base = sized
    main = _branch(root, "landed", base, {"src/size.ts": "export const size = (): number => 5 + 5;\n"})
    b = _branch(root, "b", base, USE)
    ans = _gate(root, tmp_path, main, "b", b, mode="note")
    assert (ans.decision, ans.status, ans.note) == ("allow", "clear", None)


def test_off_does_not_look_at_values(sized: tuple[Path, str], tmp_path: Path) -> None:
    root, base = sized
    main, b = _sides(root, base)
    ans = _gate(root, tmp_path, main, "b", b, mode="off")
    assert (ans.decision, ans.status, ans.questions) == ("allow", "incomplete", ())
    assert ans.note is not None and "size" in ans.note and "from 10 to 25" not in ans.note


def test_earlier_task_in_flight_is_a_note_then_a_question(sized: tuple[Path, str], tmp_path: Path) -> None:
    root, base = sized
    a, b = _sides(root, base)
    assert _gate(root, tmp_path, base, "a", a).decision == "allow"
    ans = _gate(root, tmp_path, base, "b", b, peers=(GatePeer("a", a, "submitted"),))
    assert (ans.decision, ans.status, ans.questions) == ("allow", "incomplete", ())
    assert _gate(root, tmp_path, a, "b", b, peers=(GatePeer("a", a, "done"),)).decision == "ask"


@pytest.mark.parametrize("mode", ["ask", "strict"])
def test_an_earlier_tasks_own_question_is_not_the_candidates(sized: tuple[Path, str], tmp_path: Path,
                                                             mode: ValueMode) -> None:
    """The earlier task has the question with main; the candidate still meets that task as it does today."""
    root, base = sized
    main, a = _sides(root, base)
    main = _branch(root, "landed2", main, NAME | {"src/x.ts": "export const x = (n: number): number => n;\n"})
    a = _branch(root, "a", main, {"src/x.ts": "export const x = (n: string): string => n;\n", **USE})
    user = _branch(root, "user", main, {"src/y.ts": "import { x } from './x';\n\nexport const y = x(1);\n"},
                   ts=1_700_000_200)
    old_a = _branch(root, "a-old", base, USE)
    assert _gate(root, tmp_path, main, "old", old_a, mode=mode).decision == ("ask" if mode == "ask" else "block")
    _gate(root, tmp_path, main, "a", a, mode=mode)
    ans = _gate(root, tmp_path, main, "user", user, mode=mode,
                peers=(GatePeer("old", old_a, "submitted"), GatePeer("a", a, "submitted")))
    assert (ans.decision, ans.held_by, ans.questions) == ("block", ("PR 2",), ())


def test_a_hold_or_a_wait_comes_before_a_question(sized: tuple[Path, str], tmp_path: Path) -> None:
    """What the candidate meets in earlier work is decided as in `note` mode, and only then is it asked."""
    root, base = sized
    number, string = "export const x = (n: number): number => n;\n", "export const x = (n: string): string => n;\n"
    base = _branch(root, "consts", base, {"src/k.ts": "export const K = 10;\n", "src/x.ts": number})
    main = _branch(root, "landed", base, {"src/k.ts": "export const K = 25;\n"})
    uses = "import { K } from './k';\nimport { x } from './x';\n\nexport const y = x(1);\nexport const k = () => K;\n"
    b = _branch(root, "b", base, {"src/y.ts": uses}, ts=1_700_000_150)
    for peer, ts, expected in (("older", 1_700_000_120, "block"), ("newer", 1_700_000_190, "defer")):
        a = _branch(root, peer, main, {"src/x.ts": string}, ts=ts)
        for mode in ("note", "ask"):
            state = tmp_path / f"{peer}-{mode}"
            assert _gate(root, state, main, "a", a).pr == 1
            ans = _gate(root, state, main, "b", b, peers=(GatePeer("a", a, "submitted"),), mode=mode)
            assert (ans.decision, ans.questions) == (expected, ()), (peer, mode)
    assert _gate(root, tmp_path / "alone", main, "b", b).decision == "ask"


def test_asked_task_keeps_its_place(sized: tuple[Path, str], tmp_path: Path) -> None:
    root, base = sized
    main, b = _sides(root, base)
    assert _gate(root, tmp_path, main, "b", b, attempt=2).decision == "ask"
    later = _branch(root, "later", base, {"src/w2.ts": "export const k = 1;\n"})
    assert _gate(root, tmp_path, main, "later", later).earlier == (1,)


def test_malformed_accepted_is_refused(sized: tuple[Path, str], tmp_path: Path,
                                       capsys: pytest.CaptureFixture[str]) -> None:
    from rung.factory.cli import main as cli

    root, base = sized
    main, b = _sides(root, base)
    req = tmp_path / "req.json"

    def call(accepted: object, *flags: str) -> tuple[int, dict[str, object]]:
        req.write_text(json.dumps({"main_ref": main, "candidate": {"id": "b", "ref": b}, "accepted": accepted}))
        code = cli(["gate", str(root), "--request", str(req), "--state-dir", str(tmp_path / "st"), *flags])
        return code, json.loads(capsys.readouterr().out)

    for bad in ("v1:abc", [1], {"id": "v1:abc"}):
        code, out = call(bad)
        assert (code, out["decision"]) == (2, "block") and "accepted" in str(out["error"])
    code, out = call([])
    assert (code, out["decision"], out["status"]) == (0, "allow", "incomplete") and "from 10 to 25" in str(out["note"])
    code, out = call([], "--value-changes", "ask")
    assert (code, out["decision"], out["status"]) == (0, "ask", "value_changed")
    assert call([], "--value-changes", "strict")[1]["decision"] == "block"
    assert call([], "--value-changes", "note")[1]["decision"] == "allow"


def test_repository_is_left_untouched_when_asking(sized: tuple[Path, str], tmp_path: Path) -> None:
    root, base = sized
    main, b = _sides(root, base)
    refs = _git(root, "for-each-ref")
    assert _gate(root, tmp_path, main, "b", b).decision == "ask"
    assert _git(root, "status", "--porcelain", "--ignored") == "" and _git(root, "for-each-ref") == refs
