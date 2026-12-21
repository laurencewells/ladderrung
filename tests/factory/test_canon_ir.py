from __future__ import annotations

import json
from dataclasses import FrozenInstanceError

import pytest

from rung.factory import SCHEMA_VERSION
from rung.factory.canon import enc, env_fingerprint, sha, truncate
from rung.factory.ir import (
    CommitGraph,
    Contract,
    Delta,
    FileFacts,
    Interaction,
    Reference,
    RepairTicket,
    Span,
    Symbol,
    Uncertainty,
    Wave,
    WavePlan,
    commit_graph_from_dict,
    to_dict,
)


def test_enc_length_prefixed_and_deterministic() -> None:
    assert enc("tag/1", "a b", "c\nd") == b"tag/1 3:a b 3:c\nd\n"
    assert enc("u", "£") == b"u 2:\xc2\xa3\n"
    assert enc("empty") == b"empty\n"
    assert enc("empty-field", "") == b"empty-field 0:\n"

    digest = sha(enc("x", "1"))
    assert digest.startswith("sha256:")
    assert len(digest) == 7 + 64
    assert digest == sha(enc("x", "1"))

    for bad_tag in ("", "a b", "bad\ntag", "bad\ttag", "bad\x00tag", "£"):
        with pytest.raises(ValueError):
            enc(bad_tag, "x")


def test_env_fingerprint_changes_on_config_or_version() -> None:
    h1 = env_fingerprint("ts", "5.7.2", {"tsconfig.json": b"{}", "yarn.lock": b"a"})
    h2 = env_fingerprint("ts", "5.7.2", {"yarn.lock": b"a", "tsconfig.json": b"{}"})
    h3 = env_fingerprint("ts", "5.8.0", {"tsconfig.json": b"{}", "yarn.lock": b"a"})
    h4 = env_fingerprint("py", "5.7.2", {"tsconfig.json": b"{}", "yarn.lock": b"a"})
    h5 = env_fingerprint("ts", "5.7.2", {"tsconfig.json": b'{"strict":true}', "yarn.lock": b"a"})
    assert h1 == h2
    assert len({h1, h3, h4, h5}) == 4

    win_path = env_fingerprint("ts", "5.7.2", {"packages\\web\\tsconfig.json": b"{}"})
    dot_path = env_fingerprint("ts", "5.7.2", {"./packages/web/tsconfig.json": b"{}"})
    posix_path = env_fingerprint("ts", "5.7.2", {"packages/web/tsconfig.json": b"{}"})
    assert win_path == dot_path == posix_path


def test_truncate_elides_middle_on_utf8_boundaries() -> None:
    short = "hello £ world"
    assert truncate(short, cap=len(short.encode("utf-8"))) == short

    text = "a" * 5000 + "£" * 3000 + "z" * 5000
    out = truncate(text, cap=200)
    assert "[rung:" in out
    assert "bytes elided]" in out
    assert out.startswith("a" * 50)
    assert out.endswith("z" * 50)
    assert len(out.encode("utf-8")) <= 200

    emoji_text = "🚀" * 100
    for cap in (50, 51, 52, 53, 80, 10):
        elided = truncate(emoji_text, cap=cap)
        raw_out = elided.encode("utf-8")
        assert len(raw_out) <= cap
        assert raw_out.decode("utf-8") == elided
        if cap >= 50:
            assert "\n…[rung:" in elided


def test_commit_graph_json_round_trip() -> None:
    sp = Span("src/a.ts", 1, 1, 3, 2)
    sym = Symbol("ts:src/a.ts#f", "fn", "f", sp, "(x: number) => number", (("x", "1"),), "sha256:abc", ("f",))
    ref = Reference("ts:src/b.ts#g", "ts:src/a.ts#f", "call", sp, (), ("x",), "exact", "src/a.ts", "")
    ctr = Contract("c1", "query_key", "ts:src/q.ts#qc", ("discussions",), "define", sp, False)
    unc = Uncertainty("u1", "src/a.ts", "ts:src/a.ts#*", "computed_access", "disclosure[name]", sp)
    cg = CommitGraph(
        "deadbeef",
        "sha256:env",
        "ts",
        SCHEMA_VERSION,
        {"src/a.ts": FileFacts("src/a.ts", "blob1", (sym,), (ref,), (ctr,), (unc,))},
    )

    payload = json.loads(json.dumps(to_dict(cg)))
    rebuilt = commit_graph_from_dict(payload)
    assert rebuilt == cg
    ff = rebuilt.files["src/a.ts"]
    assert isinstance(ff, FileFacts)
    assert isinstance(ff.symbols, tuple) and isinstance(ff.symbols[0], Symbol)
    assert isinstance(ff.symbols[0].defaults, tuple)
    assert isinstance(ff.symbols[0].defaults[0], tuple)
    assert isinstance(ff.references, tuple) and isinstance(ff.references[0], Reference)
    assert isinstance(ff.contracts, tuple) and isinstance(ff.contracts[0], Contract)
    assert isinstance(ff.uncertainties, tuple) and isinstance(ff.uncertainties[0], Uncertainty)

    # Verify remaining IR dataclasses serialize cleanly and are frozen
    delta = Delta(
        ref="mr-1",
        fork_sha="aaa",
        head_sha="bbb",
        changed_files=("src/a.ts",),
        symbols_added=(),
        symbols_removed=(),
        interface_changed=(),
        defaults_changed=((sym, sym, ("x",)),),
        body_changed=(),
        refs_added=(ref,),
        refs_touched=(),
        contracts_added=(),
        contracts_removed=(),
        new_uncertainties=(unc,),
    )
    inter = Interaction("mr-1", "mr-2", "default", sym.id, "default changed", (sp,), (sp,))
    ticket = RepairTicket("mr-2", "aaa", ("mr-1",), "default", (inter,), diagnostics="err")
    wave = Wave(1, ("mr-1",), "parallel_batch")
    plan = WavePlan(
        "main",
        "aaa",
        "sha256:env",
        "sha256:plan",
        (("mr-1", "bbb"),),
        (inter,),
        (wave,),
        ("mr-2",),
        (ticket,),
    )
    plan_dict = to_dict(plan)
    assert plan_dict["waves"][0]["refs"] == ["mr-1"]
    assert to_dict(delta)["defaults_changed"][0][2] == ["x"]

    with pytest.raises(FrozenInstanceError):
        sp.line = 99  # type: ignore[misc]

    # Invalid schema validation checks
    bad_version = json.loads(json.dumps(payload))
    bad_version["schema_version"] = 99
    with pytest.raises(ValueError):
        commit_graph_from_dict(bad_version)

    bool_version = json.loads(json.dumps(payload))
    bool_version["schema_version"] = True
    with pytest.raises((ValueError, TypeError)):
        commit_graph_from_dict(bool_version)

    missing_field = json.loads(json.dumps(payload))
    del missing_field["commit_sha"]
    with pytest.raises(ValueError):
        commit_graph_from_dict(missing_field)

    bad_kind = json.loads(json.dumps(payload))
    bad_kind["files"]["src/a.ts"]["symbols"][0]["kind"] = "bogus"
    with pytest.raises(ValueError):
        commit_graph_from_dict(bad_kind)

    bad_span_type = json.loads(json.dumps(payload))
    bad_span_type["files"]["src/a.ts"]["symbols"][0]["span"]["line"] = "1"
    with pytest.raises(TypeError):
        commit_graph_from_dict(bad_span_type)

    bad_defaults = json.loads(json.dumps(payload))
    bad_defaults["files"]["src/a.ts"]["symbols"][0]["defaults"] = [["only_one"]]
    with pytest.raises((ValueError, TypeError)):
        commit_graph_from_dict(bad_defaults)
