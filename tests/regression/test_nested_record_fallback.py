"""Round-trip the operand-producing join inside a Lua 5.1 record."""

from __future__ import annotations

import pytest
from pattern_compilers import Compiler
from runtime_engines import engine_path
from validate import execute

from luavibes import compare_chunks, listing, load, reconstruct

SOURCE = """local api = ...
return function(rows)
  local found = {}
  for k, v in pairs(rows) do
    local valid = true
    table.insert(found, {
      name = k,
      key = v.key,
      label = api.get(v.label, string.format('%s:%s', v.ok and 'one' or 'two', k)) or v.label,
      x = v.x,
      y = v.y,
      z = v.z,
      ok = v.ok,
      test = v.test,
      valid = valid
    })
  end
  return found
end"""

LNUM = Compiler("lnum", "lnum32-float", "strip")
COMPILERS = (
    LNUM,
    Compiler("lnum", "lnum32-float", "debug"),
    Compiler("puc", "5.1.5", "strip"),
    Compiler("puc", "5.1.5", "debug"),
)


@pytest.mark.parametrize("compiler", COMPILERS, ids=lambda compiler: compiler.name)
def test_nested_fallback_rejoins_private_record_argument(compiler: Compiler) -> None:
    original = compiler.compile(SOURCE)
    recovered = reconstruct(original)
    assert compare_chunks(original, compiler.compile(recovered.source)).status == "exact"
    assert "    table.insert(" in recovered.source
    assert "        label = (" in recovered.source
    assert "        valid = " in recovered.source
    assert not recovered.generated_functions
    ops = listing(original)["functions"][1]["instructions"]
    assert [op["c"] for op in ops if op["name"] == "NEWTABLE"] == [0, 9]
    assert [op["b"] for op in ops if op["name"] == "CALL"] == [2, 4, 0, 3]


def run_lnum(chunk: bytes, harness: str) -> bytes:
    escaped = "".join(f"\\{byte:03}" for byte in chunk)
    script = f'local make = assert(loadstring("{escaped}"))\n{harness}'
    return execute([str(engine_path("lnum32-float")), "-"], script.encode())[0]


def test_lookup_order_fallback_and_open_argument_results() -> None:
    harness = """
local concat, insert = table.concat, table.insert
for _, mode in ipairs({'true', 'false', 'nil'}) do
  local events = {}
  local function note(event)
    events[#events + 1] = event
  end
  local function proxy(tag, read)
    return setmetatable({}, {__index = function(_, key)
      note(tag .. '.' .. key)
      return read(key)
    end})
  end
  local labels = 0
  local row = proxy('row', function(key)
    if key == 'ok' then return mode == 'true' end
    if key == 'label' then
      labels = labels + 1
      return 'label' .. labels
    end
    return key .. '-value'
  end)
  local api = proxy('api', function()
    return function(...)
      local label, formatted, extra = ...
      assert(select('#', ...) == 3)
      note('get:' .. label .. ':' .. formatted .. ':' .. extra)
      if mode == 'false' then return false, 'ignored' end
      if mode == 'nil' then return nil, 'ignored' end
      return 'winner', 'ignored'
    end
  end)
  string = proxy('string', function()
    return function(fmt, choice, name)
      assert(fmt == '%s:%s')
      note('format:' .. choice .. ':' .. name)
      return choice .. ':' .. name, 'extra'
    end
  end)
  table = proxy('table', function()
    return function(found, record, ...)
      assert(select('#', ...) == 0)
      note('insert:' .. record.label)
      insert(found, record)
    end
  end)
  local found = make(api)({k = row})
  local value = found[1]
  assert(#found == 1 and value.valid and value.name == 'k' and value.ok == (mode == 'true'))
  assert(value.key == 'key-value' and value.x == 'x-value' and value.y == 'y-value')
  assert(value.z == 'z-value' and value.test == 'test-value')
  print(concat(events, ','))
end
"""
    original = LNUM.dump(SOURCE)
    recovered = reconstruct(load(original)).source
    common = "table.insert,row.key,api.get,row.label,string.format,row.ok,"
    suffix = "row.x,row.y,row.z,row.ok,row.test,"
    truthy = common + "format:one:k,get:label1:one:k:extra," + suffix + "insert:winner\n"
    falsy = common + "format:two:k,get:label1:two:k:extra,row.label," + suffix + "insert:label2\n"
    expected = (truthy + falsy + falsy).encode()
    assert run_lnum(original, harness) == expected
    assert run_lnum(LNUM.dump(recovered), harness) == expected


@pytest.mark.parametrize(
    "source, evidence",
    (
        (
            """return function(v)
              local result = {name = v.name}
              local label = api.get(
                v.label, string.format('%s', v.ok and 'one' or 'two')
              ) or v.label
              result.label = label
              return sink(result, label)
            end""",
            ".label = r2\n  return sink(r1, r2)",
        ),
        (
            """return function(v)
              local result = {name = v.name}
              publish(result)
              local label = api.get(
                v.label, string.format('%s', v.ok and 'one' or 'two')
              ) or v.label
              result.label = label
              return sink(result)
            end""",
            "publish(r1)\n  local r2 =",
        ),
    ),
)
def test_completed_or_published_record_keeps_later_write(source: str, evidence: str) -> None:
    original = LNUM.compile(source)
    recovered = reconstruct(original).source
    assert evidence in recovered
    assert compare_chunks(original, LNUM.compile(recovered)).status == "exact"
