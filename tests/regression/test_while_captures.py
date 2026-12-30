"""Keep mutable captures private to each trip through a Lua 5.1 while loop."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct


@pytest.fixture(params=["5.1.5", "lnum32", "lnum64"])
def compiler(request: pytest.FixtureRequest) -> Compiler:
    version = request.param
    compiler = Compiler("lnum" if version.startswith("lnum") else "target", version, "strip")
    try:
        compiler.provenance()
    except OSError:
        pytest.skip("optional compiler unavailable")
    return compiler


@pytest.mark.parametrize("condition", ("true", "x", "n < x"))
def test_delayed_callback_cannot_update_the_next_iteration(
    compiler: Compiler, condition: str
) -> None:
    source = f"""return function(send, x)
  local n = 0
  while {condition} do
    local stop = false
    n = n + 1
    send(function() stop = true; return n, x end)
    if not stop then return n end
  end
end"""
    original = compiler.compile(source)
    result = reconstruct(original, strict=True)
    assert compare_chunks(original, compiler.compile(result.source)).status == "exact"
    assert "_cell" not in result.source
    program = """
local callbacks = {}
local function send(callback)
  callbacks[#callbacks + 1] = callback
  assert(#callbacks <= 2)
  print(callbacks[1]())
end
print(run(send, 3))
print(callbacks[2]())
"""
    lua = runtime(compiler)
    expected = b"1\t3\n2\t3\n2\n2\t3\n"
    for text in source, result.source:
        data = ("local run = (function()\n" + text + "\nend)()\n" + program).encode()
        assert execute(lua, data) == (expected, b"")


@pytest.mark.parametrize(
    ("loop", "exact"),
    (
        ("while n < x do BODY end", True),
        ("while n < x do BODY; if n == 2 then break end end", False),
        ("while n < x do if n >= 0 then BODY end end", False),
        ("repeat BODY until n == x", False),
    ),
)
def test_callbacks_retain_their_own_mutable_state_after_the_loop(
    compiler: Compiler, loop: str, exact: bool
) -> None:
    body = """local snapshot = n
    send(function() snapshot = snapshot + 1; return snapshot end)
    n = n + 1"""
    source = f"return function(send, x) local n = 0; {loop.replace('BODY', body)} end"
    original = compiler.compile(source)
    result = reconstruct(original, strict=True)
    if exact:
        assert compare_chunks(original, compiler.compile(result.source)).status == "exact"
    program = """
local callbacks = {}
run(function(callback) callbacks[#callbacks + 1] = callback end, 2)
print(callbacks[1](), callbacks[1](), callbacks[2](), callbacks[2]())
"""
    lua = runtime(compiler)
    for text in source, result.source:
        data = ("local run = (function()\n" + text + "\nend)()\n" + program).encode()
        assert execute(lua, data) == (b"1\t2\t2\t3\n", b"")
