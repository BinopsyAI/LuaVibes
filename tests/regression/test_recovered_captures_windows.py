"""Recover a closed recursive local shared with sibling closures."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

import luavibes.decompiler as decompiler
from luavibes import compare_chunks, reconstruct

PROGRAM = """
return function(keep, scratch)
  do
    local function f(n)
      if n == 0 then return 0 end
      return f(n - 1) + 1
    end
    keep(f, function()
      return function() return f end
    end)
    UPDATE
  end
  FINISH
end
"""

HARNESS = """
local run = (function()
SOURCE
end)()
local closures = {}
local function keep(f, make_reader)
  closures[#closures + 1] = {f, make_reader}
end
local function scratch()
  return function() return 20 end
end
local first = run(keep, scratch)
local second = run(keep, scratch)
assert(first() == 20 and second() == 20)
for _, pair in ipairs(closures) do
  local f, make_reader = pair[1], pair[2]
  local reader = make_reader()
  CHECK
end
assert(closures[1][1] ~= closures[2][1])
assert(closures[1][2]()() ~= closures[2][2]()())
"""


@pytest.fixture(
    params=[
        ("puc", "5.1.5"),
        ("lnum", "lnum32"),
        ("luajit", "luajit-fr1"),
        ("luajit", "luajit-v2.0"),
        ("luajit", "luajit-v2.1"),
    ]
)
def compiler(request: pytest.FixtureRequest) -> Compiler:
    family, version = request.param
    result = Compiler(family, version, "strip")
    try:
        result.provenance()
    except OSError:
        pytest.skip("optional compiler unavailable")
    return result


@pytest.mark.parametrize(
    "finish",
    (
        "return scratch()",
        "local function f() return 20 end; return f",
    ),
)
def test_recursive_local_and_nested_reader(compiler: Compiler, finish: str) -> None:
    source = PROGRAM.replace("UPDATE", "").replace("FINISH", finish)
    original = compiler.compile(source)
    recovered = reconstruct(original, strict=True)
    assert recovered.generated_functions == 0
    assert compare_chunks(original, compiler.compile(recovered.source)).status == "exact"
    for text in source, recovered.source:
        harness = HARNESS.replace("SOURCE", text).replace(
            "CHECK", "assert(reader() == f and reader()(4) == 4)"
        )
        assert execute(runtime(compiler), harness.encode()) == (b"", b"")


def test_open_parent_write_keeps_capture_cell(compiler: Compiler) -> None:
    source = PROGRAM.replace("UPDATE", "f = function() return 31 end").replace(
        "FINISH", "return scratch()"
    )
    recovered = reconstruct(compiler.compile(source), strict=True)
    assert recovered.generated_functions == 2
    for text in source, recovered.source:
        harness = HARNESS.replace("SOURCE", text).replace(
            "CHECK", "assert(reader() ~= f and reader()() == 31 and f(4) == 32)"
        )
        assert execute(runtime(compiler), harness.encode()) == (b"", b"")


def test_unplaced_recursive_declaration_falls_back(
    compiler: Compiler, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = PROGRAM.replace("UPDATE", "").replace("FINISH", "return scratch()")
    observed = []
    restore = decompiler.restore_scopes

    def refuse_scope(items, lift):
        if lift.names.recursive_siblings:
            observed.append(tuple(lift.names.recursive_siblings))
        else:
            restore(items, lift)

    monkeypatch.setattr(decompiler, "restore_scopes", refuse_scope)
    recovered = reconstruct(compiler.compile(source), strict=True)
    assert len(observed) == 1
    assert recovered.generated_functions == 2
    harness = HARNESS.replace("SOURCE", recovered.source).replace(
        "CHECK", "assert(reader() == f and reader()(4) == 4)"
    )
    assert execute(runtime(compiler), harness.encode()) == (b"", b"")
