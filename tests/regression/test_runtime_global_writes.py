"""Own global assignments in a fresh guest without any dependency emulation."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from check_runtime import evaluate, main, read_vectors
from runtime_compare import Invocation, compare, outcome, packet, prepare, recompile
from runtime_coverage import line_report
from runtime_vm import run_guest
from targets import ARTIFACTS
from validate import execute

from luavibes import load


def test_writes_are_explicit_on_the_wire():
    rows = read_vectors(
        b'[{"args":[],"allow_global_writes":true},{"args":[],"allow_global_writes":false},[]]'
    )
    assert rows[0]["allow_global_writes"] is True
    assert rows[1]["allow_global_writes"] is False
    assert "allow_global_writes" not in rows[2]
    assert packet("T", b"x", [], allow_global_writes=True).endswith(b"O 0 1 0 0\nG\n")
    assert packet("T", b"x", [], allow_global_writes=False) == packet("T", b"x", [])
    assert packet(
        "T",
        b"x",
        [],
        allow_global_writes=True,
        libraries=True,
        random_seed=42,
        invoke=(Invocation((), 2, event=1),),
    ).endswith(b"J42\nG\nV1\nE 1 2 0 0\n")
    with pytest.raises(ValueError, match="execution"):
        packet("C", b"return 2", [], allow_global_writes=True)


@pytest.mark.parametrize("bad", [b"null", b"0", b"1", b"[]", b"{}", b'"true"'])
def test_invalid_write_switch(bad):
    with pytest.raises(ValueError, match="Boolean"):
        read_vectors(b'[{"args":[],"allow_global_writes":' + bad + b"}]")


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    @pytest.mark.parametrize("profile", ["lua51", "lua54", "lnum32", "luajit-v2.0", "luajit-fr1"])
    def test_mutation_after_a_global_or_nested_binding_is_cleared(profile):
        cases = [
            b"local t={n=0}; published=t; published=nil; t.n=%d",
            b"local t={n=0}; published={child=t}; published.child=nil; t.n=%d",
            b"local t={n=0}; t.self=t; published={a=t,b=t}; t.n=%d; published=false",
            b"local t={n=0}; published=t; t.n=%d; published=nil; error('done')",
        ]
        replies = run_guest(
            profile,
            [
                packet(
                    "T",
                    template % n,
                    [],
                    allow_global_writes=not assisted,
                    libraries=True,
                    substitutes="missing" if assisted else None,
                )
                for assisted in (False, True)
                for template in cases
                for n in (1, 2)
            ],
        )
        for i, (left, right) in enumerate(zip(replies[::2], replies[1::2], strict=True)):
            assert outcome(left) == outcome(right) == ("error" if i % len(cases) == 3 else "ok")
            assert compare(left, right) == "behavior-mismatch"

    def test_event_framing_keeps_the_original_scalar_bound():
        results = run_guest(
            "lua54",
            [
                packet(
                    "T",
                    b"published=string.rep('x'," + str(n).encode() + b")",
                    [],
                    libraries=True,
                    allow_global_writes=True,
                )
                for n in (4080, 4096, 8192, 8193)
            ],
        )
        assert list(map(outcome, results)) == ["ok", "ok", "ok", "unsupported"]
        assert compare(results[0], results[1]) == "behavior-mismatch"

    @pytest.mark.parametrize("profile", ["lua51", "lua54", "lnum32", "luajit-v2.0", "luajit-fr1"])
    def test_dense_binary_publications_fit_the_original_instruction_limit(profile):
        body = b"local msg=...; for i=1,32 do published=msg end; return msg"
        data = bytes(range(256))
        replies = run_guest(
            profile,
            [
                packet("T", body, [value], allow_global_writes=True)
                for value in (data, data, data[::-1])
            ],
        )
        assert [outcome(reply) for reply in replies] == ["ok"] * 3
        encoded = data.hex().encode("ascii")
        assert replies[0].output.startswith(b"ok|1:s" + encoded + b"|")
        assert replies[0].output.count(encoded.hex().encode("ascii")) == 32
        assert compare(replies[0], replies[1]) == "behavior-match"
        assert compare(replies[0], replies[2]) == "behavior-mismatch"

    @pytest.mark.parametrize(
        "profile",
        [
            "lua51",
            "lua52",
            "lua53",
            "lua54",
            "lua55",
            "lnum32",
            "lnum32-float",
            "luajit-v2.0",
            "luajit-fr1",
        ],
    )
    def test_writes_observed_with_no_unresolved_globals(profile):
        def make(src, *, on=True, invoke=()):
            return packet("T", src, [], libraries=True, allow_global_writes=on, invoke=invoke)

        define = b"function double(x) return x*2 end"
        follow = (Invocation((6,), 2, event=1),)
        rows = run_guest(
            profile,
            [
                make(b"count=7;return count", on=False),
                make(b"count=7;return count"),
                make(b"return count"),
                make(b"count=nil;assert(count==nil);count=false;return count"),
                make(b"data={};data.n=1;return 2"),
                make(b"data={};data.n=2;return 2"),
                make(b"v=1;v=2;return v"),
                make(b"v=0;v=2;return v"),
                make(b"v=1;return unbound"),
                make(b"count=7;return os"),
                make(b"io={}"),
                make(b"return require('nothing')"),
                make(define),
                make(define, invoke=follow),
                make(define.replace(b"x*2", b"x*3"), invoke=follow),
            ],
        )
        assert list(map(outcome, rows)) == [
            "blocked",
            "ok",
            "blocked",
            "ok",
            "ok",
            "ok",
            "ok",
            "ok",
            "blocked",
            "blocked",
            "blocked",
            "blocked",
            "opaque",
            "ok",
            "ok",
        ]
        for first in (4, 6, 13):
            assert compare(rows[first], rows[first + 1]) == "behavior-mismatch"
        assert compare(rows[12], rows[12]) != "behavior-match"

    @pytest.mark.parametrize("profile", ["lua52", "lua53", "lua54", "lua55"])
    def test_named_environment_iteration_and_raw_reads(profile):
        def make(src):
            return packet("T", src, [], libraries=True, allow_global_writes=True)

        result = run_guest(
            profile,
            [
                make(b"""
x=4
y=false
x=nil
assert(rawget(_ENV,"x")==nil and rawget(_ENV,"y")==false)
local iter,state=pairs(_ENV)
assert(state==_ENV)
local key,val=next(_ENV)
assert(key=="y" and val==false)
local total=0
for k,v in pairs(_ENV) do assert(k=="y" and v==false);total=total+1 end
assert(total==1)
return y
"""),
                make(b"_ENV[1]=3"),
                make(b"local _,state=pairs(_ENV);rawset(state,'x',4)"),
                make(
                    b"assert(next(_ENV)==nil);local t={a=1};assert(next(t)=='a' and rawget(t,'a')==1)"
                ),
            ],
        )
        assert list(map(outcome, result)) == ["ok", "blocked", "blocked", "ok"]

    def test_write_mode_in_replay_and_selected_position_coverage():
        program = b"function bump(x) local y=x+1;answer=y;return answer end"
        raw, _ = execute(
            [str(ARTIFACTS / "x86_64" / "5.4" / "luac"), "-s", "-o", "-", "-"], program
        )
        pair = prepare(raw, "main", module=True)
        plan = read_vectors(
            b'[{"args":[],"allow_global_writes":true,"invoke":[{"event":1,"argument":2,"args":[7]}]}]'
        )
        for run in (pair, recompile(pair)):
            result = evaluate(run, plan, samples=3)
            assert result["grade"] == "behavior-match" and result["substitutes"] is None
            assert result["vectors"][0]["allow_global_writes"] is True
            # The line map belongs to the source reconstruction, even if
            # this result came from the additional dumped form.
            trace = line_report(load(raw), "main", pair, plan, result)
            assert trace["trials"][0]["accepted"] and trace["trials"][0]["pcs"]

    def test_write_mode_command_line(tmp_path: Path, monkeypatch, capsys):
        path = tmp_path / "demo.luac"
        plan = tmp_path / "plan.json"
        execute(
            [str(ARTIFACTS / "x86_64" / "5.4" / "luac"), "-s", "-o", str(path), "-"],
            b"local x=...;example=x;return example",
        )
        plan.write_text("[[55]]")
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "check_runtime.py",
                "run",
                str(path),
                "--inputs",
                str(plan),
                "--module",
                "--allow-global-writes",
                "--line-events",
                "--dump-replay",
            ],
        )
        assert main() == 0
        out, err = capsys.readouterr()
        report = json.loads(out)
        assert not err
        assert report["grade"] == report["dump_replay"]["grade"] == "behavior-match"
        assert report["vectors"][0]["allow_global_writes"] is True
        assert report["line_events"]["trials"][0]["accepted"] is True
        assert report["dump_replay"]["vectors"][0]["allow_global_writes"] is True
