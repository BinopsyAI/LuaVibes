"""Preserve Lua 5.4's lexical order and late lookup for upvalue fields."""

import pytest
from pattern_compilers import Compiler
from targets import ARTIFACTS, RELEASES
from validate import execute

from luavibes import compare_chunks, reconstruct


@pytest.fixture(params=("debug", "strip"))
def compiler(request: pytest.FixtureRequest) -> Compiler:
    compiler = Compiler("target", RELEASES["5.4"][0], request.param)
    try:
        compiler.provenance()
    except OSError:
        pytest.skip("optional compiler unavailable")
    return compiler


@pytest.mark.parametrize(
    "body",
    (
        "holder.field = lib.build(function(v) return x(v) end); holder.field:go(5)",
        "holder.field = lib.build(holder)",
        "holder.field = lib.build(other()); return holder.field",
        "holder.field = lib.build() or fallback()",
        "holder.field = lib.build() + other()",
        "local value = lib.build(holder); holder.field = value; use(value)",
        "local snapshot = holder; snapshot.field = lib.build(holder)",
    ),
)
def test_upvalue_field_first_use_round_trips(compiler: Compiler, body: str) -> None:
    original = compiler.compile(f"local holder, lib, x = ...; return function() {body} end")
    result = reconstruct(original, strict=True)
    assert compare_chunks(original, compiler.compile(result.source)).status == "exact"


@pytest.mark.parametrize(
    ("body", "written_to"),
    (
        ("holder.field = lib.build(holder)", "new"),
        ("local value = lib.build(holder); holder.field = value", "new"),
        ("local snapshot = holder; snapshot.field = lib.build(holder)", "old"),
    ),
)
def test_upvalue_field_keeps_late_read_and_setter(
    compiler: Compiler, body: str, written_to: str
) -> None:
    vm = ARTIFACTS / "x86_64" / "5.4" / "lua"
    if not vm.is_file():
        pytest.skip("optional interpreter unavailable")
    source = f"""local holder, lib = ...
return function() {body} end, function(replacement) holder = replacement end"""
    original = compiler.compile(source)
    result = reconstruct(original, strict=True)
    assert compare_chunks(original, compiler.compile(result.source)).status == "exact"
    harness = """
local function target(label)
  return setmetatable({}, {
    __newindex = function(t, key, value)
      print("write", label, key, value)
      rawset(t, key, value)
    end
  })
end
local old, new = target("old"), target("new")
local change
local lib = setmetatable({}, {
  __index = function(_, key)
    print("lookup", key)
    change(new)
    return function(receiver)
      print("call", receiver == new)
      return 17, nil, 33
    end
  end
})
local run
run, change = factory(old, lib)
run()
"""
    expected = f"lookup\tbuild\ncall\ttrue\nwrite\t{written_to}\tfield\t17\n".encode()
    for text in source, result.source:
        data = ("local factory = (function(...)\n" + text + "\nend)\n" + harness).encode()
        assert execute([str(vm), "-"], data) == (expected, b"")
