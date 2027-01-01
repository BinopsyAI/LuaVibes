"""Synthetic LuaJIT 2.0 records with string constants beyond TSETS' range."""

from __future__ import annotations

import pytest

from luavibes import listing, load, reconstruct

# Import the selected package before the compiler tools adjust sys.path.
# isort: split
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute


@pytest.fixture(scope="module")
def writer() -> Compiler:
    compiler = Compiler("luajit", "luajit-2.0-2024-01-fr1", "strip")
    compiler.provenance()
    return compiler


def prefix(count: int) -> str:
    return "\n".join(f"g{i}()" for i in range(count)) + "\n"


def verify_runtime(writer: Compiler, source: str, raw: bytes, checks: str, count: int) -> None:
    binary = "".join(f"\\{byte:03d}" for byte in raw)
    program = f"""
    local calls = 0
    for i = 0, {count - 1} do
      _G["g" .. i] = function()
        assert(calls == i)
        calls = calls + 1
      end
    end
    local published
    function publish(t)
      assert(t.aa[1] == 1 and t.bb == nil)
      published = t
    end
    local original = assert(loadstring("{binary}"))
    local recovered = function() {source} end
    for _, load_module in ipairs({{original, recovered}}) do
      calls, published = 0, nil
      local read = load_module()
      assert(calls == {count})
      local t, alias = read()
      assert(read() == t)
      {checks}
    end
    """
    assert execute(runtime(writer), program.encode()) == (b"", b"")


@pytest.mark.parametrize("count", [253, 254, 260])
@pytest.mark.parametrize(
    "producer, setup, fields, checks",
    [
        (
            "TDUP",
            "",
            "aa={1,2},bb={2,3},cc={1,4}",
            "assert(t.aa[2] == 2 and t.bb[2] == 3 and t.cc[2] == 4 and t.aa ~= t.cc)",
        ),
        (
            "FNEW",
            "",
            "aa=function()return 1 end,bb=function()return 2 end,cc=function()return 3 end",
            "assert(t.aa() == 1 and t.bb() == 2 and t.cc() == 3 and t.aa ~= t.cc)",
        ),
        (
            "FNEW",
            "local x=12; ",
            "aa=function()return x end,bb=function()return x+1 end,cc=function()return x+2 end",
            "assert(t.aa() == 12 and t.bb() == 13 and t.cc() == 14 and t.aa ~= t.cc)",
        ),
    ],
)
def test_wide_constructor_keys(
    writer: Compiler, count: int, producer: str, setup: str, fields: str, checks: str
) -> None:
    source = prefix(count) + setup + f"local t={{{fields}}}; return function()return t end"
    raw = writer.dump(source)
    chunk = load(raw)
    result = reconstruct(chunk, strict=True, use_patterns=False)
    assert result.source_map is not None
    instructions = listing(chunk)["functions"][0]["instructions"]
    start = next(i for i, op in enumerate(instructions) if op["name"] == "TDUP")
    parent, *field_ops = instructions[start:-3]
    assert parent["name"] == "TDUP" and parent["template"]["hash_entries"] == 0
    first = 0
    if count == 253:
        assert field_ops[0]["name"] == producer
        assert field_ops[1]["name"] == "TSETS" and field_ops[1]["c"] == 255
        first = 2
    for value, key, store in zip(
        field_ops[first::3], field_ops[first + 1 :: 3], field_ops[first + 2 :: 3], strict=True
    ):
        assert (value["name"], key["name"], store["name"]) == (producer, "KSTR", "TSETV")
        assert key["d"] > 255 and value["d"] < key["d"]
        kind = "field" if producer == "FNEW" else "assign"
        assert any(
            row["function"] == "main"
            and row["kind"] == kind
            and row["start_pc"] <= value["pc"]
            and store["pc"] <= row["end_pc"]
            for row in result.source_map["lines"]
        )
    assert '["bb"] =' in result.source and '["cc"] =' in result.source
    assert '\n  ["bb"] =' in result.source or ', ["bb"] =' in result.source
    assert writer.dump(result.source) == raw
    verify_runtime(writer, result.source, raw, checks, count)


@pytest.mark.parametrize(
    "body, rendered, checks",
    [
        (
            "local t={seed=1}; t.aa={1,2}; return function()return t end",
            '\nlocal r0 = {seed = 1}\nr0["aa"] = {1, 2}',
            "assert(t.seed == 1 and t.aa[2] == 2)",
        ),
        (
            "local t={aa={1,2}}; t.aa={2,3}; return function()return t end",
            '\nr0["aa"] = {2, 3}',
            "assert(t.aa[1] == 2 and t.aa[2] == 3)",
        ),
        (
            "local t={seed=1}; local tmp={1,2}; t.aa=tmp; return function()return t,tmp end",
            '\nlocal r1 = {1, 2}\nr0["aa"] = r1',
            "assert(t.seed == 1 and t.aa == alias and alias[2] == 2)",
        ),
        (
            "local t={aa={1,2}}; publish(t); t.bb={2,3}; return function()return t end",
            '\npublish(r0)\nr0["bb"] = {2, 3}',
            "assert(t == published and t.bb[2] == 3)",
        ),
        (
            "local t={aa={1,2}}; t.bb=function()return t end; return function()return t end",
            '\nr0["bb"] = function()\n  return r0',
            "assert(t.aa[2] == 2 and t.bb() == t)",
        ),
        (
            "local x=12; local t={aa=function()return x end}; "
            "local f=function()return t end; t.bb=f; return function()return t end",
            '\nlocal function r2()\n  return r1\nend\nr1["bb"] = r2',
            "assert(t.aa() == 12 and t.bb() == t)",
        ),
    ],
)
def test_wide_explicit_stores(writer: Compiler, body: str, rendered: str, checks: str) -> None:
    count = 260
    raw = writer.dump(prefix(count) + body)
    result = reconstruct(load(raw), strict=True, use_patterns=False)
    assert rendered in result.source
    assert writer.dump(result.source) == raw
    verify_runtime(writer, result.source, raw, checks, count)
