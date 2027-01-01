"""Retain the native scratch slots of a lazy update in Lua 5.4."""

from __future__ import annotations

import pytest
from pattern_compilers import Compiler
from runtime_engines import engine_path
from validate import execute

from luavibes import compare_chunks, listing, load, reconstruct

PREFIX = """return function(input)
  local item = input.row
  if not item then return nil end
"""
CHOICE = "item.flag and 'yes' or 'no'"
GUARDED = f"""local result = item.kind
  if not result then result = {CHOICE} end
  return result"""
SELF_OR = f"""local result = item.kind
  result = result or ({CHOICE})
  return result"""
INITIALIZER = f"""local result = item.kind or ({CHOICE})
  return result"""
DIRECT_RETURN = f"return item.kind or ({CHOICE})"


@pytest.fixture(params=("debug", "strip"))
def compiler(request: pytest.FixtureRequest) -> Compiler:
    writer = Compiler("target", "5.4.9", request.param)
    try:
        writer.provenance()
    except FileNotFoundError:
        pytest.skip("optional Lua 5.4 compiler unavailable")
    return writer


@pytest.mark.parametrize("body", (GUARDED, SELF_OR, INITIALIZER, DIRECT_RETURN))
def test_lazy_update_preserves_native_slots(compiler: Compiler, body: str) -> None:
    original = compiler.compile(f"{PREFIX}  {body}\nend")
    recovered = reconstruct(original, strict=True)
    copies = [
        op for op in listing(original)["functions"][1]["instructions"] if op["name"] == "TESTSET"
    ]
    if body in (GUARDED, SELF_OR):
        assert [(op["a"], op["b"], op["k"]) for op in copies] == [(2, 3, 1)]
        assert "if not " in recovered.source.partition(".kind")[2]
    else:
        assert not copies
        assert ".kind or (" in recovered.source
    assert not recovered.generated_functions
    assert compare_chunks(original, compiler.compile(recovered.source)).status == "exact"


@pytest.mark.parametrize(
    ("statement", "guard"),
    (
        ("if not result then result = item:flag() and 5 or 6 end", "if not "),
        ("if result then result = item.flag and 5 or 6 end", "if "),
        ("if not result then result = 'no' end", " or "),
    ),
)
def test_other_guarded_updates(compiler: Compiler, statement: str, guard: str) -> None:
    original = compiler.compile(
        f"{PREFIX}  local result = item.kind\n  {statement}\n  return result\nend"
    )
    recovered = reconstruct(original, strict=True)
    assert guard in recovered.source.partition(".kind")[2]
    assert compare_chunks(original, compiler.compile(recovered.source)).status == "exact"


HARNESS = """local token = {}
local function check(row_value, kind, flag, expected, trace)
  local reads = {}
  local function proxy(prefix, values)
    return setmetatable({}, {__index = function(_, key)
      reads[#reads + 1] = prefix .. key
      return values[key]
    end})
  end
  local item = row_value
  if row_value == true then
    item = proxy('item.', {kind = kind, flag = flag})
  end
  local function verify(...)
    assert(select('#', ...) == 1)
    assert((...) == expected)
  end
  verify(run(proxy('input.', {row = item})))
  assert(table.concat(reads, ',') == trace)
end
check(nil, nil, nil, nil, 'input.row')
check(false, nil, nil, nil, 'input.row')
check(true, token, true, token, 'input.row,item.kind')
check(true, 0, true, 0, 'input.row,item.kind')
check(true, '', true, '', 'input.row,item.kind')
check(true, nil, true, 'yes', 'input.row,item.kind,item.flag')
check(true, false, 0, 'yes', 'input.row,item.kind,item.flag')
check(true, false, false, 'no', 'input.row,item.kind,item.flag')
check(true, nil, nil, 'no', 'input.row,item.kind,item.flag')
"""


@pytest.mark.parametrize("body", (GUARDED, SELF_OR, INITIALIZER, DIRECT_RETURN))
def test_lazy_update_preserves_lookup_order(compiler: Compiler, body: str) -> None:
    try:
        vm = engine_path("lua54")
    except FileNotFoundError:
        pytest.skip("optional Lua 5.4 interpreter unavailable")
    original = compiler.dump(f"{PREFIX}  {body}\nend")
    recovered = reconstruct(load(original), strict=True).source
    for chunk in (original, compiler.dump(recovered)):
        escaped = "".join(f"\\{byte:03}" for byte in chunk)
        script = f'local run = assert(load("{escaped}", "=example", "b"))()\n{HARNESS}'
        assert execute([str(vm), "-"], script.encode()) == (b"", b"")
