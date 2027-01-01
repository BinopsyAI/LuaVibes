"""LuaJIT can save repeated values for fields of distinct stable receivers."""

from __future__ import annotations

import pytest
from build_dialects import HISTORICAL, NATIVE_JIT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import listing, reconstruct


@pytest.fixture(params=[*NATIVE_JIT, *HISTORICAL])
def writer(request: pytest.FixtureRequest) -> Compiler:
    compiler = Compiler("luajit", request.param, "strip")
    try:
        compiler.provenance()
    except OSError:
        pytest.skip("optional LuaJIT compiler")
    return compiler


def test_closure_copies_after_explicit_field_stores(writer: Compiler) -> None:
    original = """
local record = {}
local read = factory("source").read
local labels = {"one", "two"}
record.get = function(p) return record, p end
record.lookup = function(_, i) return labels[i] end
record.read = function(_, _, ...) return read(...) end
local function empty() end
record.first, record.second, record.third = empty, empty, empty
return record
"""
    chunk = writer.compile(original)
    recovered = reconstruct(chunk, strict=True).source
    assert "r0.first, r0.second, r0.third = r3, r3, r3" in recovered
    assert writer.dump(recovered) == writer.dump(original)
    ops = listing(chunk)["functions"][0]["instructions"][-8:]
    assert [(op["name"], op["operands"]) for op in ops[:6]] == [
        ("FNEW", "3 9"),
        ("MOV", "4 3"),
        ("MOV", "5 3"),
        ("TSETS", "3 0 12"),
        ("TSETS", "5 0 11"),
        ("TSETS", "4 0 10"),
    ]
    assert [(op["name"], op["a"]) for op in ops[6:]] == [("UCLO", 0), ("RET1", 0)]


def test_repeated_closure_copies_across_stable_alias(writer: Compiler) -> None:
    original = """
local record = {}
local function ready() end
local alias = record
record.first, alias.second, record.third = ready, ready, ready
return record
"""
    chunk = writer.compile(original)
    recovered = reconstruct(chunk, strict=True).source
    assert "r0.first, r2.second, r0.third = r1, r1, r1" in recovered
    assert writer.dump(recovered) == writer.dump(original)
    ops = listing(chunk)["functions"][0]["instructions"][-7:-2]
    assert [(op["name"], op["operands"]) for op in ops] == [
        ("MOV", "3 1"),
        ("MOV", "4 1"),
        ("TSETS", "1 0 3"),
        ("TSETS", "4 2 2"),
        ("TSETS", "3 0 1"),
    ]


@pytest.mark.parametrize(
    "body",
    [
        "local x,y=f,f; t.third=f; u.second=y; t.first=x; return t",
        "observe(t.first,u.second,t.third); t.first,u.second,t.third=f,f,f; return t",
        "local x,y=f,f; t.third=f; u.second=y; t.first=x; return t,x",
    ],
    ids=["separate-stores", "reused-keys", "live-local"],
)
def test_mixed_receivers_require_private_values_and_new_keys(writer: Compiler, body: str) -> None:
    original = f"return function(t,u,f) {body} end"
    recovered = reconstruct(writer.compile(original), strict=True).source
    assert "arg1.first, arg2.second, arg1.third =" not in recovered
    assert writer.dump(recovered) == writer.dump(original)


@pytest.mark.parametrize("captured_receiver", [False, True])
def test_setters_can_rebind_captured_local(writer: Compiler, captured_receiver: bool) -> None:
    assignment = "u=v" if captured_receiver else "f=v; return u"
    original = f"""
return function(t, u, f, remember)
    remember(function(v) {assignment} end)
    t.first, u.second, u.third, t.fourth = f, f, f, f
    return t, u
end
"""
    recovered = reconstruct(writer.compile(original), strict=True).source
    expected = "arg1.first, arg2.second, arg2.third, arg1.fourth ="
    if captured_receiver:
        assert expected not in recovered
    else:
        assert expected in recovered
        assert writer.dump(recovered) == writer.dump(original)
    expected_events = (
        "t:fourth,new:third,new:second,t:first"
        if captured_receiver
        else ("t:fourth,u:third,u:second,t:first")
    )
    change = "replacement" if captured_receiver else "function() end"
    harness = f"""
local original = (function() {original} end)()
local recovered = (function() {recovered} end)()
local function trial(fn)
    local events, rebind, replacement = {{}}, nil, nil
    local function value() end
    local function target(name)
        return setmetatable({{}}, {{__newindex=function(_, key, rhs)
            events[#events + 1] = name .. ":" .. key
            assert(rhs == value)
            if key == "fourth" then rebind({change}) end
        end}})
    end
    replacement = target("new")
    fn(target("t"), target("u"), value, function(move) rebind = move end)
    assert(table.concat(events, ",") == "{expected_events}")
end
trial(original)
trial(recovered)
"""
    assert execute(runtime(writer), harness.encode()) == (b"", b"")
