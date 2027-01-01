"""Preserve Lua 5.4's late upvalue read in computed indexed assignments."""

import pytest
from pattern_compilers import Compiler
from targets import ARTIFACTS, RELEASES
from validate import execute

from luavibes import compare_chunks, decompile


@pytest.fixture(params=("debug", "strip"))
def compiler(request: pytest.FixtureRequest) -> Compiler:
    compiler = Compiler("target", RELEASES["5.4"][0], request.param)
    try:
        compiler.provenance()
    except OSError:
        pytest.skip("optional Lua 5.4 compiler unavailable")
    return compiler


def recover(compiler: Compiler, source: str, *, exact: bool = True) -> str:
    original = compiler.compile(source)
    recovered = decompile(original)
    if exact:
        assert compare_chunks(original, compiler.compile(recovered)).status == "exact"
        unguided = decompile(original, use_patterns=False)
        assert compare_chunks(original, compiler.compile(unguided)).status == "exact"
    return recovered


def run_lua(source: str, check: str) -> None:
    vm = ARTIFACTS / "x86_64" / "5.4" / "lua"
    if not vm.is_file():
        pytest.skip("optional Lua 5.4 interpreter unavailable")
    program = ("local factory = (function(...)\n" + source + "\nend)\n" + check).encode()
    assert execute([str(vm), "-"], program) == (b"", b"")


def test_record_append_reads_receiver_after_both_metamethods(compiler: Compiler) -> None:
    source = """
local rows, latest = ...
return function(item, extra)
    local rec = {key = extra}
    rows[#rows + 1] = rec
    if item.active then latest.value = rec.key end
end, function(other) rows = other end
"""
    recovered = recover(compiler, source)
    check = """
local events = {}
local function note(event) events[#events + 1] = event end
local rebind
local latest, middle = {}, {}
local final = setmetatable({}, {__newindex = function(t, key, rec)
    note("store")
    assert(key == 7 and rec.key == "record")
    rec.key = "updated"
    rawset(t, key, rec)
end})
local length = setmetatable({}, {__add = function(value, increment)
    note("add")
    assert(increment == 1)
    rebind(final)
    return 7
end})
local old = setmetatable({}, {__len = function(t)
    note("len")
    rebind(middle)
    return length
end})
local run
run, rebind = factory(old, latest)
local item = setmetatable({}, {__index = function(_, key)
    assert(key == "active" and final[7].key == "updated")
    note("guard")
    return true
end})
run(item, "record")
assert(table.concat(events, ",") == "len,add,store,guard")
assert(next(old) == nil and next(middle) == nil and latest.value == "updated")
"""
    for text in (source, recovered):
        run_lua(text, check)


@pytest.mark.parametrize("saved_receiver", [False, True])
def test_append_preserves_recipient_and_lower_rhs_read(
    compiler: Compiler, saved_receiver: bool
) -> None:
    store = "rows[#rows + 1] = value"
    if saved_receiver:
        store = "local target = rows; target[#rows + 1] = value"
    source = f"""
local rows = ...
return function(value, bind)
    bind(function(new) value = new end)
    {store}
end, function(other) rows = other end
"""
    recovered = recover(compiler, source)
    target = "old" if saved_receiver else "final"
    check = f"""
local change, rebind
local final = {{}}
local old = setmetatable({{}}, {{__len = function()
    change("new value")
    rebind(final)
    return 2
end}})
local run
run, rebind = factory(old)
run("old value", function(set) change = set end)
assert({target}[3] == "new value")
assert(({target} == old and final or old)[3] == nil)
"""
    for text in (source, recovered):
        run_lua(text, check)


@pytest.mark.parametrize(
    "body",
    (
        "rows[1 + #other] = value",
        "rows[#rows * 2] = value",
        "rows[#rows + extra] = value",
        "rows[#rows] = value",
        "rows[#rows + 1] = true",
        "local key = #rows + 1; rows[key] = value",
        "rows[value.index] = extra",
    ),
)
def test_late_receiver_register_windows(compiler: Compiler, body: str) -> None:
    recover(compiler, f"local rows, other = ...; return function(value, extra) {body} end")


def test_effectful_rhs_runs_after_saving_receiver(compiler: Compiler) -> None:
    source = """
local rows = ...
return function(make_value)
    rows[#rows + 1] = make_value()
end, function(other) rows = other end
"""
    recovered = recover(compiler, source, exact=False)
    check = """
local rebind
local after_key, after_rhs = {}, {}
local old = setmetatable({}, {__len = function()
    rebind(after_key)
    return 4
end})
local run
run, rebind = factory(old)
run(function()
    rebind(after_rhs)
    return "result"
end)
assert(after_key[5] == "result" and next(old) == nil and next(after_rhs) == nil)
"""
    for text in (source, recovered):
        run_lua(text, check)
