"""Recover consecutive LuaJIT 2.0 record fields with elided reservations."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, listing, reconstruct

PROFILE = "luajit-2.0-2024-01-fr1"
FIRST = "local first={title='list',left={'X'},middle={'Y'},right={'Z'}}; "
SECOND = "local second={left={'a','x'},middle={'b','x'},right={'c','x'},title={'d','x'}}; "
PREFIX = "local second={left={'a','x'},middle={'b','x'},right={'c','x'}}; "
FINISH = "if flag then display(first,second) end; return second"


@pytest.fixture(params=("debug", "strip"))
def compiler(request):
    cc = Compiler("luajit", PROFILE, request.param)
    try:
        cc.provenance()
    except OSError:
        pytest.skip("optional historical LuaJIT 2.0 compiler")
    return cc


def check_runtime(compiler, original, recovered):
    binary = "".join(f"\\{byte:03d}" for byte in original)
    harness = f"""
local original = assert(loadstring("{binary}"))
local recovered = function() {recovered} end
local calls, observed
function display(first, second)
  calls = calls + 1
  assert(first.title == "list" and first.left[1] == "X")
  assert(first.middle[1] == "Y" and first.right[1] == "Z")
  assert(first.left ~= second.left)
  observed = second
end
local function run(make, enabled)
  flag, calls, observed = enabled, 0, nil
  local value = make()
  assert(calls == (enabled and 1 or 0))
  if enabled then assert(value == observed) end
  assert(value.left[1] == "a" and value.middle[1] == "b" and value.right[1] == "c")
  assert(value.title[1] == "d" and value.title[2] == "x")
  local keys = {{}}
  for key, child in pairs(value) do
    keys[#keys+1] = key .. "=" .. child[1]
    child[2] = "modified"
  end
  assert(value.left[2] == "modified")
  return table.concat(keys, ";")
end
for _, enabled in ipairs({{true, false}}) do
  assert(run(original, enabled) == run(recovered, enabled))
end
"""
    assert execute(runtime(compiler), harness.encode()) == (b"", b"")


def test_recover_interned_fields_before_fresh_field(compiler):
    source = FIRST + SECOND + FINISH
    original = compiler.compile(source)
    ops = listing(original, raw=True)["functions"][0]["instructions"]
    parent, child, first_store = ops[7:10]
    assert parent["name"] == child["name"] == "TDUP"
    assert parent["template"]["hash_entries"] == 0
    assert child["d"] < parent["d"]
    assert first_store["objects"] == ops[2]["objects"]
    child, fresh_store = ops[14:16]
    assert fresh_store["name"] == "TSETS" and child["d"] < fresh_store["objects"][0]
    result = reconstruct(original, strict=True)
    assert (
        '{left = {"a", "x"}, middle = {"b", "x"}, right = {"c", "x"}, title = {"d", "x"}}'
        in result.source
    )
    assert compare_chunks(original, compiler.compile(result.source)).status == "exact"
    if compiler.mode == "strip":
        assert compiler.dump(source) == compiler.dump(result.source)
    check_runtime(compiler, compiler.dump(source), result.source)


@pytest.mark.parametrize("prefix,field,child_pc", [(PREFIX, "title", 14), (SECOND, "other", 16)])
def test_keep_later_direct_assignment(compiler, prefix, field, child_pc):
    value = "d" if field == "title" else "e"
    source = FIRST + prefix + f"second.{field}={{'{value}','x'}}; " + FINISH
    original = compiler.compile(source)
    ops = listing(original, raw=True)["functions"][0]["instructions"]
    child, independent_store = ops[child_pc : child_pc + 2]
    assert independent_store["name"] == "TSETS" and independent_store["objects"][0] < child["d"]
    result = reconstruct(original, strict=True)
    assert f'.{field} = {{"{value}", "x"}}' in result.source
    assert compare_chunks(original, compiler.compile(result.source)).status == "exact"
    check_runtime(compiler, compiler.dump(source), result.source)


def test_keep_explicit_child_local(compiler):
    source = FIRST + SECOND + "do local child={'e','x'}; second.other=child end; " + FINISH
    original = compiler.compile(source)
    result = reconstruct(original, strict=True)
    if compiler.mode == "debug":
        assert 'local child = {"e", "x"}' in result.source
        assert "second.other = child" in result.source
    else:
        assert 'title = {"d", "x"}}' in result.source
        assert ".other = " in result.source
    assert compare_chunks(original, compiler.compile(result.source)).status == "exact"
    check_runtime(compiler, compiler.dump(source), result.source)


def test_child_local_at_witness_uses_debug_scope(compiler):
    source = FIRST + PREFIX + "do local child={'d','x'}; second.title=child end; " + FINISH
    result = reconstruct(compiler.compile(source), strict=True)
    if compiler.mode == "debug":
        assert 'local child = {"d", "x"}' in result.source
        assert "second.title = child" in result.source
    else:
        assert compiler.dump(source) == compiler.dump(FIRST + SECOND + FINISH)
    assert (
        compare_chunks(compiler.compile(source), compiler.compile(result.source)).status == "exact"
    )
    check_runtime(compiler, compiler.dump(source), result.source)
