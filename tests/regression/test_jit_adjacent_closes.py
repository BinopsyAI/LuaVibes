"""Check scope reconstruction using synthetic Lua compiled by the pinned JITs."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, listing, reconstruct


@pytest.fixture(params=("luajit-v2.0", "luajit-v2.1", "luajit-fr1"))
def release(request):
    return request.param


@pytest.fixture(params=("strip", "debug"))
def jit(release, request):
    return Compiler("luajit", release, request.param)


def verify(jit, source, check, *, exact=True):
    original = jit.compile(source)
    recovered = reconstruct(original, strict=True)
    assert recovered.generated_functions == 0
    if exact:
        assert compare_chunks(original, jit.compile(recovered.source)).status == "exact"
    for text in source, recovered.source:
        program = f"local t = (function()\n{text}\nend)()\n{check}"
        assert execute(runtime(jit), program.encode()) == (b"", b"")
    return original, recovered


def assert_close_lines(original, recovered, levels):
    native = listing(original)["functions"][0]["instructions"]
    rows = [
        row
        for row in recovered.source_map["lines"]
        if row["function"] == "main" and row["kind"] == "end"
    ]
    assert [native[row["pc"] - 1]["a"] for row in rows] == levels
    for row in rows:
        assert row["start_pc"] == row["pc"] == row["end_pc"]
        op = native[row["pc"] - 1]
        assert op["name"] == "UCLO"
        assert op["target"] == row["pc"] + 1
        assert row["offset"] == op["offset"]
        assert row["source_line"] == op["line"]


def test_minimal(jit):
    source = (
        "local t={}; do local a=1; t.a=function() return a end;"
        "do local b=2; t.b=function()return b end end end;return t"
    )
    original, recovered = verify(jit, source, "assert(t.a() == 1 and t.b() == 2)")
    assert_close_lines(original, recovered, [2, 1])


def mutable_tower(depth, prefix="", suffix=""):
    opens = []
    for i in range(1, depth + 1):
        opens.append(
            f"do local x{i}={i * 10}\nt.f{i}=function(delta) x{i}=x{i}+delta; return x{i} end\n"
        )
    return "local t={}\n" + prefix + "".join(opens) + "end\n" * depth + suffix + "return t"


def check_tower(depth):
    return f"""
for i = 1, {depth} do
    assert(t["f" .. i](i) == i * 11)
end
for i = {depth}, 1, -1 do
    assert(t["f" .. i](-i) == i * 10)
end
"""


@pytest.mark.parametrize("depth", (3, 6, 20, 60))
def test_adjacent_mutating_captures(jit, depth):
    original, recovered = verify(jit, mutable_tower(depth), check_tower(depth))
    assert_close_lines(original, recovered, list(range(depth, 0, -1)))


def test_earlier_escaped_slot_remains_independent(jit):
    earlier = """
do
    local old = 100
    t.old = function(delta) old = old + delta; return old end
end
"""
    source = mutable_tower(3, prefix=earlier)
    check = "assert(t.old(7) == 107)\n" + check_tower(3) + "\nassert(t.old(-3) == 104)"
    original, recovered = verify(jit, source, check)
    assert_close_lines(original, recovered, [1, 3, 2, 1])


def test_escaped_binding_survives_following_close(jit):
    earlier = """
local old = 100
t.old = function(delta) old = old + delta; return old end
"""
    source = mutable_tower(3, prefix=earlier, suffix="old = old + 1\n")
    check = "assert(t.old(7) == 108)\n" + check_tower(3) + "\nassert(t.old(-3) == 105)"
    original, recovered = verify(jit, source, check)
    assert_close_lines(original, recovered, [4, 3, 2])


def test_branch_can_bypass_inner_closes(jit):
    source = """
local t = {}
do
    local a = 10
    t.a = function(delta) a = a + delta; return a end
    if flag then
        local b = 20
        t.b = function(delta) b = b + delta; return b end
        do
            local c = 30
            t.c = function(delta) c = c + delta; return c end
        end
    end
end
return t
"""
    early = "assert(t.a(2) == 12 and t.b == nil and t.c == nil and t.a(1) == 13)"
    _, recovered = verify(jit, source, early, exact=False)
    assert sum(row["kind"] == "do" for row in recovered.source_map["lines"]) == 1
    for text in source, recovered.source:
        late = f"""
flag = true
local t = (function()\n{text}\nend)()
assert(t.b(1) == 21 and t.c(2) == 32 and t.a(3) == 13 and t.b(-1) == 20)
"""
        assert execute(runtime(jit), late.encode()) == (b"", b"")


def test_prior_scope_inside_recovered_scope(jit):
    source = """
local t = {}
do local a = 10; t.a = function() return a end
   do local b = 20; t.b = function() return b end
      do local q = 100; t.q = function(d) q = q + d; return q end end
      do local c = 30; t.c = function(d) c = c + d; return c end end
   end
end
return t
"""
    check = """
assert(t.a() == 10 and t.b() == 20)
assert(t.q(1) == 101 and t.c(-1) == 29 and t.q(2) == 103 and t.c(2) == 31)
"""
    original, recovered = verify(jit, source, check)
    assert_close_lines(original, recovered, [3, 3, 2, 1])


def test_close_level_can_precede_two_captured_locals(jit):
    source = """
local t = {}
do local a = 10; t.a = function() return a end
   do local b = 20; t.b = function() return b end
      do
          local x, y, z = 1, 2, 3
          t.c = function(d) y = y + d; z = z + 1; return y, z end
      end
   end
end
return t
"""
    check = """
assert(t.a() == 10 and t.b() == 20)
local y, z = t.c(2)
assert(y == 4 and z == 4)
y, z = t.c(-1)
assert(y == 3 and z == 5)
"""
    original, recovered = verify(jit, source, check)
    assert_close_lines(original, recovered, [3, 2, 1])


def test_recursive_capture_at_the_innermost_close(jit):
    source = """
local t = {}
do local a = 10; t.a = function() return a end
   do local b = 20; t.b = function() return b end
      do
         local function f(n)
             if n == 0 then return 0 end
             return f(n - 1) + 1
         end
         t.f = f
         t.get = function() return f end
      end
   end
end
return t
"""
    check = "assert(t.a() == 10 and t.b() == 20 and t.f == t.get() and t.f(4) == 4)"
    original, recovered = verify(jit, source, check)
    assert_close_lines(original, recovered, [3, 2, 1])
