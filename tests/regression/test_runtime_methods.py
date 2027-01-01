"""A method invocation receives the actual table that owns the final path key."""

from __future__ import annotations

import json
import os

import pytest
from check_runtime import assessment, evaluate, read_vectors
from runtime_compare import Input, Invocation, TableRef, compare, outcome, packet, prepare
from runtime_vm import run_guest


@pytest.mark.parametrize(
    "source,prefix",
    [
        ({"result": 2}, b"M 2 "),
        ({"from_call": 1, "result": 1}, b"M R 1 1 "),
        ({"event": 2, "argument": 3}, b"M E 2 3 "),
        ({"input_table": 1}, b"M T 1 1 "),
    ],
)
def test_method_selections_are_explicit_and_keep_existing_wire_ids(source, prefix):
    call = dict(args=[{"$ref": 1}, None], path=["child", 2], method=True, **source)
    data = [dict(args=[{}], invoke=[{"args": []}, call])]
    (row,) = read_vectors(json.dumps(data).encode())
    action = row["invoke"][-1]
    assert action.method and action.args == (TableRef(1), None)
    original = packet("T", b"return 1", row["args"], invoke=row["invoke"])
    assert original.endswith(prefix + b"2 2\ns6368696c64\nd2\nr1\nn\n")
    call.pop("method")
    (ordinary,) = read_vectors(json.dumps(data).encode())
    assert packet("T", b"return 1", [{}], invoke=ordinary["invoke"]) == original.replace(
        b"\nM ", b"\n"
    )


@pytest.mark.parametrize("method", [None, 0, 1, "true", [], {}])
def test_reject_non_boolean_method_flag(method):
    payload = [dict(args=[], invoke=[dict(method=method, path=["f"], args=[])])]
    with pytest.raises(ValueError, match="method"):
        read_vectors(json.dumps(payload).encode())


def test_receiver_fits_within_existing_argument_limit():
    with pytest.raises(ValueError, match="nonempty"):
        Invocation((), method=True)
    with pytest.raises(ValueError, match="63"):
        Invocation((1,) * 64, method=True, path=("run",))
    assert Invocation((None,) * 63, path=(2,), method=True).method


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    @pytest.mark.parametrize(
        "profile", ["lua51", "lnum32", "lua54", "lua55", "luajit-v2.0", "luajit-fr1", "luajit-v2.1"]
    )
    def test_real_owner_nested_path_and_argument_count(profile):
        body = b"""
local obj={n=2}
function obj:step(delta,...)
  assert(self==obj and select('#',...)==2 and select(1,...)==false and select(2,...)==nil)
  self.n=self.n+delta
  return self.n,self,nil
end
return 0,{child=obj}
"""
        action = Invocation((7, False, None), 2, ("child", "step"), method=True)
        repeat = Invocation((3, False, None), 2, ("step",), from_call=1, method=True)

        def build(src, actions):
            return packet("T", src, [], invoke=actions, libraries=True)

        plans = (action, repeat)
        base, same, changed, wrong, missing = run_guest(
            profile,
            [
                build(body, plans),
                build(body, plans),
                build(body.replace(b"+delta", b"+delta+1"), plans),
                build(body, (Invocation(action.args, 2, action.path),)),
                build(body, (Invocation((), 2, ("x", "missing"), method=True),)),
            ],
        )
        assert list(map(outcome, (base, same, changed, wrong, missing))) == [
            "ok",
            "ok",
            "ok",
            "error",
            "unavailable",
        ]
        assert (
            compare(base, same) == "behavior-match"
            and compare(base, changed) == "behavior-mismatch"
        )
        assert assessment([(base, same)])["original"][0]["return_counts"] == [2, 3, 3]

    @pytest.mark.parametrize("profile", ["lua51", "lua54", "luajit-fr1"])
    def test_event_method_preserves_the_detached_parent(profile):
        src = b"""
local save=...
local obj={n=1}
function obj:step() assert(self==obj); self.n=self.n+2 end
local v={nested=obj}
save(v)
v.nested={}
obj.step=nil
"""
        action = Invocation((), path=("nested", "step"), event=1, method=True)

        def run(body):
            return packet("T", body, [Input.RETURN_NIL], libraries=True, invoke=(action,))

        a, b, c = run_guest(profile, [run(src), run(src), run(src.replace(b"+2", b"+4"))])
        assert compare(a, b) == "behavior-match"
        assert compare(a, c) == "behavior-mismatch"

    def test_owner_is_passed_without_creating_a_new_input_table():
        src = b"""local t=...; function t:count(...)return self==t,select('#',...) end"""
        call = Invocation((None,) * 63, input_table=1, path=("count",), method=True)
        empty = Invocation((), input_table=1, path=("count",), method=True)

        def request(action):
            return packet("T", src, [{}], libraries=True, invoke=(action,))

        a, b = run_guest("lua54", [request(call), request(empty)])
        assert outcome(a) == outcome(b) == "ok"
        assert b";2:t,i63|" in a.output and b";2:t,i0|" in b.output

    def test_compiled_method_and_reconstructed_caller_keep_receiver():
        from pattern_compilers import Compiler

        data = Compiler("puc", "5.4.8", "strip").dump(
            "return function(n) local t={n=n};function t:bump(x) self.n=self.n+x; return self.n end;return t end"
        )
        plan = read_vectors(b'[{"args":[1],"invoke":[{"path":["bump"],"args":[2],"method":true}]}]')
        report = evaluate(prepare(data, "main.0"), plan, samples=2)
        assert report["grade"] == "behavior-match"
        assert report["vectors"][0]["method_invocations"] == [1]
