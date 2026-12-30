"""Separate closed captures from a final binding that closes at return."""

import pytest
from pattern_compilers import Compiler
from targets import ARTIFACTS
from validate import execute

from luavibes import compare_chunks, reconstruct

CAPTURE = "local t = {}; send(function(x) t[x] = x end); use(t)"
PAIRED = CAPTURE.replace("end);", "end, function(x) return t[x] end);")
FINAL = CAPTURE + "; return t"
SHAPES = (
    f"do {CAPTURE} end; do {CAPTURE} end; {FINAL}",
    f"do {PAIRED} end; do {PAIRED} end; {PAIRED}; return t",
    f"if tag then {CAPTURE} else {CAPTURE} end; {FINAL}",
    f"do {CAPTURE} end; do {CAPTURE} end; if tag then {FINAL} else {FINAL} end",
    f"do {CAPTURE} end; {CAPTURE}; for i=1,2 do assert(t) end; return t",
    f"for i=1,2 do assert(i) end; do {CAPTURE} end; do {CAPTURE} end; {FINAL}",
)


@pytest.mark.parametrize(
    ("family", "version"),
    [
        ("target", "5.1.5"),
        ("lnum", "lnum32"),
        ("lnum", "lnum64"),
        ("lnum", "lnum32-float"),
    ],
)
@pytest.mark.parametrize("body", SHAPES)
def test_capture_reuse_before_return_stays_lexical(family: str, version: str, body: str) -> None:
    compiler = Compiler(family, version, "strip")
    try:
        compiler.provenance()
    except OSError:
        pytest.skip("optional compiler unavailable")
    original = compiler.compile(f"return function(send, tag) {body} end")
    result = reconstruct(original, strict=True)
    assert result.generated_functions == 0
    assert compare_chunks(original, compiler.compile(result.source)).status == "exact"


@pytest.mark.parametrize("body", SHAPES)
def test_delayed_callbacks_mutate_only_their_own_table(body: str) -> None:
    lua = ARTIFACTS / "x86_64" / "5.1" / "lua"
    if not lua.is_file():
        pytest.skip("optional interpreter unavailable")
    source = f"return function(send, tag) {body} end"
    result = reconstruct(Compiler("target", "5.1.5", "strip").compile(source), strict=True)
    program = """
for _, tag in ipairs({true, false}) do
  local callbacks, readers, tables = {}, {}, {}
  local function send(callback, read)
    callbacks[#callbacks + 1] = callback
    readers[#callbacks] = read
  end
  function use(t) tables[#tables + 1] = t end
  local final = run(send, tag)
  assert(final == tables[#tables])
  for i, callback in ipairs(callbacks) do callback(i) end
  for i, t in ipairs(tables) do
    for j = 1, #callbacks do
      local expected = i == j and j or nil
      assert(t[j] == expected)
      if readers[i] then assert(readers[i](j) == expected) end
    end
  end
end
"""
    for text in source, result.source:
        data = ("local run = (function()\n" + text + "\nend)()\n" + program).encode()
        assert execute([str(lua), "-"], data) == (b"", b"")


def test_loop_can_still_write_the_last_binding() -> None:
    compiler = Compiler("target", "5.1.5", "strip")
    try:
        compiler.provenance()
    except OSError:
        pytest.skip("optional 5.1 compiler unavailable")
    source = f"""return function(send)
      do {CAPTURE} end
      do {CAPTURE} end
      {CAPTURE}
      for i=1,2 do t={{}} end
      return t
    end"""
    result = reconstruct(compiler.compile(source), strict=True)
    for text in (source, result.source):
        harness = f"""
        local saved = {{}}
        function use() end
        local run=(function() {text} end)()
        local final=run(function(f) saved[#saved+1]=f end)
        for i,f in ipairs(saved) do f(i) end
        assert(final[1]==nil and final[2]==nil and final[3]==3)
        """
        lua = ARTIFACTS / "x86_64" / "5.1" / "lua"
        assert execute([str(lua), "-"], harness.encode()) == (b"", b"")
