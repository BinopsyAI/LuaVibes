"""Executable scope boundaries at the latch of a Lua 5.1 for loop."""

import pytest
from pattern_compilers import Compiler
from targets import ARTIFACTS
from validate import execute

from luavibes import compare_chunks, reconstruct

GENERIC = "for i, val in ipairs(feed) do {} end"
OUTER = "local outer = val.n; "
INNER = "local inner = val.m; "
READ = "add(function() return inner, outer end)"
READ_INDEX = "add(function() return inner, outer, i end)"
READ_EXTRA = "add(function() return inner, outer, extra end)"
UPDATE = (
    "add(function(delta) inner = inner + delta; outer = outer + delta; return inner, outer end)"
)
BREAK = "if val.stop then break end"


def nested(body: str) -> str:
    return GENERIC.format(OUTER + "do " + INNER + body + " end")


BASIC = nested(READ)
TWO_LOCALS = nested("local extra = val.p; " + READ_EXTRA)
NESTED_TWICE = GENERIC.format(
    OUTER + "do local extra = val.p; do " + INNER + READ_EXTRA + " end end"
)
INDEX = nested(READ_INDEX)
BREAK_AFTER = nested(READ + "; " + BREAK)
BREAK_BEFORE = nested(BREAK + "; " + READ)
MUTABLE = nested(UPDATE)
GUARD = GENERIC.format("if val.ok then " + OUTER + "do " + INNER + READ + " end end")
NUMERIC = "for i = 1, 3 do local outer = i + 1; do local inner = i + 2; " + READ + " end end"

NO_BLOCK = GENERIC.format(OUTER + INNER + READ)
INDEX_ONLY = GENERIC.format(INNER + "add(function() return inner, i end)")
NO_CLOSE = GENERIC.format("do local value = val.m; add(value) end")


@pytest.fixture
def compiler():
    def verified(mode: str) -> Compiler:
        c = Compiler("target", "5.1.5", mode)
        try:
            c.provenance()
        except OSError:
            pytest.skip("optional Lua 5.1 reference compiler unavailable")
        return c

    return verified


@pytest.mark.parametrize(
    ("mode", "source", "blocks"),
    [
        ("strip", BASIC, 1),
        ("debug", BASIC, 1),
        ("strip", TWO_LOCALS, 1),
        ("debug", TWO_LOCALS, 1),
        ("debug", NESTED_TWICE, 2),
        ("debug", INDEX, 1),
        ("debug", BREAK_AFTER, 1),
        ("debug", BREAK_BEFORE, 1),
        ("strip", MUTABLE, 1),
        ("debug", MUTABLE, 1),
        ("strip", GUARD, 1),
        ("debug", NUMERIC, 1),
        ("strip", NO_BLOCK, 0),
        ("debug", NO_BLOCK, 0),
        ("strip", INDEX_ONLY, 0),
        ("debug", INDEX_ONLY, 0),
        ("strip", NO_CLOSE, 0),
        ("debug", NO_CLOSE, 0),
    ],
)
def test_terminal_loop_closes(compiler, mode: str, source: str, blocks: int) -> None:
    c = compiler(mode)
    original = c.compile(source)
    recovered = reconstruct(original, strict=True)
    assert recovered.generated_functions == 0
    assert sum(line.strip() == "do" for line in recovered.source.splitlines()) == blocks
    assert compare_chunks(original, c.compile(recovered.source)).status == "exact"


HARNESS = """
local callbacks, seen = {}, {}
feed = {}
for i = 1, 3 do
  local fields = {n = 10 * i, m = 100 * i, p = 1000 * i, stop = i == 2, ok = i ~= 2}
  feed[i] = setmetatable({}, {
    __index = function(_, key)
      seen[#seen + 1] = key
      return fields[key]
    end,
  })
end
function add(fn) callbacks[#callbacks + 1] = fn end
"""


@pytest.mark.parametrize(
    ("mode", "source", "order", "indices", "third", "mutable"),
    [
        ("strip", BASIC, "n,m,n,m,n,m", (1, 2, 3), "nil", False),
        ("debug", TWO_LOCALS, "n,m,p,n,m,p,n,m,p", (1, 2, 3), "1000 * i", False),
        ("debug", NESTED_TWICE, "n,p,m,n,p,m,n,p,m", (1, 2, 3), "1000 * i", False),
        ("debug", INDEX, "n,m,n,m,n,m", (1, 2, 3), "i", False),
        ("strip", INDEX, "n,m,n,m,n,m", (1, 2, 3), "i", False),
        ("debug", BREAK_AFTER, "n,m,stop,n,m,stop", (1, 2), "nil", False),
        ("strip", BREAK_AFTER, "n,m,stop,n,m,stop", (1, 2), "nil", False),
        ("debug", BREAK_BEFORE, "n,m,stop,n,m,stop", (1,), "nil", False),
        ("strip", BREAK_BEFORE, "n,m,stop,n,m,stop", (1,), "nil", False),
        ("strip", GUARD, "ok,n,m,ok,ok,n,m", (1, 3), "nil", False),
        ("strip", MUTABLE, "n,m,n,m,n,m", (1, 2, 3), "nil", True),
    ],
)
def test_callbacks_keep_their_own_iteration(
    compiler,
    mode: str,
    source: str,
    order: str,
    indices: tuple[int, ...],
    third: str,
    mutable: bool,
) -> None:
    lua = ARTIFACTS / "x86_64" / "5.1" / "lua"
    if not lua.is_file():
        pytest.skip("optional Lua 5.1 reference interpreter unavailable")
    recovered = reconstruct(compiler(mode).compile(source), strict=True)
    for text in (source, recovered.source):
        program = (
            HARNESS
            + "\n"
            + text
            + f"""
assert(table.concat(seen, ",") == "{order}")
assert(#callbacks == {len(indices)})
local indices = {{{", ".join(map(str, indices))}}}
for pass = 1, 2 do
  for slot, i in ipairs(indices) do
    local a, b, c = callbacks[slot](i)
    local delta = {("pass * i" if mutable else "0")}
    assert(a == 100 * i + delta and b == 10 * i + delta and c == {third})
  end
end
"""
        )
        assert execute([str(lua), "-"], program.encode()) == (b"", b"")
