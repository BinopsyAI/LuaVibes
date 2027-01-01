"""LuaJIT assignments with two private operands and reverse upvalue stores."""

import re

import build_dialects
import pytest
from pattern_compilers import Compiler
from validate import execute

import luavibes

JIT20 = Compiler("luajit", "luajit-v2.0", "strip")
ASSIGNMENT = re.compile(r"^\s*([a-zA-Z0-9_]+), ([a-zA-Z0-9_]+) = ", re.M)


def recover(source, compiler=JIT20, *, exact=True):
    original = compiler.compile(source)
    recovered = luavibes.decompile(original, use_patterns=False)
    if exact:
        verification = luavibes.compare_chunks(original, compiler.compile(recovered))
        assert verification.status == "exact", (verification, recovered)
    return recovered


def run_lua(source, check):
    driver = 'local make = assert(loadstring(io.read("*a"), "=synthetic"));\n' + check
    executable = build_dialects.OUT / JIT20.release / "luajit"
    return execute([str(executable), "-joff", "-e", driver], source.encode())[0]


@pytest.mark.parametrize("release", ["luajit-v2.0", "luajit-v2.1"])
@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_private_table_pair_before_calls(release, mode):
    compiler = Compiler("luajit", release, mode)
    source = """
local a, b = ...
return function()
    a, b = {}, {}
    lib.first.check(a, b)
    lib.second.check(a, b)
    lib.third.check(a, b)
end
"""
    out = recover(source, compiler)
    assert len(ASSIGNMENT.findall(out)) == 1
    if mode == "strip":
        assert compiler.dump(source) == compiler.dump(out)
    check = """
local initial = {}
local run = make(initial, initial)
local first, second
local function observe(a, b)
    assert(type(a) == "table" and type(b) == "table" and a ~= b)
    assert(a ~= initial and b ~= initial)
    if first then
        assert(a == first and b == second)
    else
        first, second = a, b
    end
end
lib = {first = {check = observe}, second = {check = observe}, third = {check = observe}}
run()
assert(first and second)
"""
    run_lua(out, check)


def test_repeated_pairs_use_independent_tables():
    source = """
local a, b = ...
return function()
    a, b = {}, {}
    a, b = {tag = 1}, {tag = 2}
    inspect(a, b)
    a, b = {tag = 3}, {tag = 4}
    return a, b
end
"""
    out = recover(source)
    assert len(ASSIGNMENT.findall(out)) == 3
    run_lua(
        out,
        """
local first, second
inspect = function(a, b)
    assert(a ~= b and a.tag == 1 and b.tag == 2)
    first, second = a, b
end
local a, b = make(nil, nil)()
assert(a ~= b and a.tag == 3 and b.tag == 4)
assert(a ~= first and b ~= second and first.tag == 1 and second.tag == 2)
""",
    )


def test_evaluate_calls_once_in_order_before_stores():
    source = """
local a, b = ...
return function()
    a, b = make_value("left", a, b), make_value("right", a, b)
    return a, b
end, function()
    return a, b
end
"""
    out = recover(source)
    assert len(ASSIGNMENT.findall(out)) == 1
    run_lua(
        out,
        """
local old_a, old_b = {}, {}
local run, observe = make(old_a, old_b)
local seen = {}
make_value = function(name, a, b)
    assert(a == old_a and b == old_b)
    local current_a, current_b = observe()
    assert(current_a == old_a and current_b == old_b)
    seen[#seen+1] = name
    return name, "extra", "extra"
end
local a, b = run()
assert(a == "left" and b == "right")
assert(seen[1] == "left" and seen[2] == "right" and seen[3] == nil)
local now_a, now_b = observe()
assert(now_a == a and now_b == b)
""",
    )


def test_pair_does_not_require_already_numbered_destinations_to_be_ascending():
    out = recover("""
local a, b = ...
return function()
    visit(b, a)
    a, b = b, a
    return a, b
end
""")
    assert len(ASSIGNMENT.findall(out)) == 1
    run_lua(
        out,
        """
local a, b = {}, {}
visit = function(x, y) assert(x == b and y == a) end
local swapped_a, swapped_b = make(a, b)()
assert(swapped_a == b and swapped_b == a)
""",
    )


@pytest.mark.parametrize(
    "body",
    [
        """
local x, y = {tag = "left"}, {tag = "right"}
b = y
a = x
return a, b, x, y
""",
        """
local x, y = {tag = "old"}, {tag = "old"}
note(x, y)
x, y = {tag = "left"}, {tag = "right"}
b = y
a = x
return a, b, x, y
""",
    ],
)
def test_preserves_live_local_aliases(body):
    out = recover("local a, b = ...; return function() " + body + " end")
    upvalues = re.search(r"^local (\w+), (\w+) = \.\.\.", out).groups()
    assert upvalues not in ASSIGNMENT.findall(out)
    run_lua(
        out,
        """
note = function(x, y) assert(x ~= y and x.tag == "old" and y.tag == "old") end
local a, b, x, y = make(nil, nil)()
assert(a == x and b == y and a ~= b)
assert(a.tag == "left" and b.tag == "right")
""",
    )


def test_preserves_captured_locals():
    source = """
local a, b = ...
return function()
    local x, y = {tag = "left"}, {tag = "right"}
    b = y
    a = x
    return a, b, function() return x, y end
end
"""
    out = recover(source)
    assert not ASSIGNMENT.search(out)
    run_lua(
        out,
        """
local a, b, peek = make(nil, nil)()
local x, y = peek()
assert(a == x and b == y and a ~= b)
assert(a.tag == "left" and b.tag == "right")
""",
    )


def test_does_not_reorder_first_mentions_across_sequential_stores():
    source = """
local a, b = ...
return function()
    do
        local x, y = {tag = "left"}, {tag = "right"}
        b = y
        a = x
    end
    return a, b
end
"""
    out = recover(source, exact=False)
    assert not ASSIGNMENT.search(out)
    run_lua(
        out,
        """
local a, b = make(nil, nil)()
assert(a.tag == "left" and b.tag == "right")
""",
    )


def test_duplicate_destination_keeps_both_rhs_and_store_order():
    source = """
local a = ...
return function()
    a, a = produce("left"), produce("right")
    return a
end
"""
    out = recover(source, exact=False)
    assert not ASSIGNMENT.search(out)
    run_lua(
        out,
        """
local seen = {}
produce = function(tag) seen[#seen+1] = tag return tag end
assert(make(nil)() == "left")
assert(seen[1] == "left" and seen[2] == "right" and seen[3] == nil)
""",
    )


def test_empty_return_does_not_prove_branch_slots_are_private():
    source = """
local a, b = ...
return function(enter)
    local x, y = {tag = "old-left"}, {tag = "old-right"}
    note(x, y)
    note(a, b)
    if enter then
        x = {tag = "new-left"}
        y = {tag = "new-right"}
        b = y
        a = x
        return
    end
    note(x, y)
end, function() return a, b end
"""
    out = recover(source)
    assert not ASSIGNMENT.search(out)
    run_lua(
        out,
        """
local seen = 0
local a, b = {}, {}
local run, peek = make(a, b)
note = function(x, y)
    seen = seen + 1
    if seen == 1 then
        assert(x.tag == "old-left" and y.tag == "old-right")
    else
        assert(x == a and y == b)
    end
end
run(true)
assert(seen == 2)
local new_a, new_b = peek()
assert(new_a.tag == "new-left" and new_b.tag == "new-right")
""",
    )
