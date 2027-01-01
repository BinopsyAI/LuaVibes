import luavibes

# isort: split
import pytest
from pattern_compilers import Compiler
from runtime_engines import engine_path
from validate import execute

SOURCE = """return function(a, k)
  return { lib:fetch(a:key(k)..'x') or 7, lib:fetch(a:key(k)..'y') or '' }
end"""
LNUM = Compiler("lnum", "lnum32-float", "strip")


@pytest.mark.parametrize(
    "compiler",
    (LNUM, Compiler("lnum", "lnum32-float", "debug"), Compiler("puc", "5.1.5", "strip")),
)
def test_adjacent_conditional_list_elements_round_trip(compiler):
    original = compiler.compile(SOURCE)
    recovered = luavibes.reconstruct(original, source_map=True)
    report = luavibes.compare_chunks(original, compiler.compile(recovered.source))
    assert report.status == "exact", report
    assert "return {lib:fetch(" in recovered.source
    assert "local " not in recovered.source
    returned = recovered.source_map["lines"][1]
    assert (returned["kind"], returned["start_pc"], returned["pc"], returned["end_pc"]) == (
        "return",
        1,
        25,
        25,
    )


def run_lnum(chunk, harness):
    escaped = "".join(f"\\{byte:03}" for byte in chunk)
    program = f'local run = assert(loadstring("{escaped}"))()\n{harness}'
    return execute([str(engine_path("lnum32-float")), "-"], program.encode())[0]


def test_list_elements_keep_lookup_order_and_falsy_defaults():
    harness = """
local events = {}
local function note(event)
  events[#events + 1] = event
end
local function object(label, fetch)
  local obj
  obj = setmetatable({}, {__index = function(_, key)
    note(label .. '.' .. key)
    return function(self, value)
      assert(self == obj)
      note(label .. ':' .. value)
      return fetch(value)
    end
  end})
  return obj
end
local receiver = object('arg', function(value)
  return setmetatable({}, {__concat = function(_, suffix)
    note('concat:' .. suffix)
    return value .. suffix
  end})
end)
for i = 1, 2 do
  local second = object('second', function()
    if i == 2 then return nil end
    return 0
  end)
  lib = object('first', function()
    lib = second
    if i == 1 then return false end
    return 'first result'
  end)
  local result = run(receiver, 'k')
  print(result[1] == 7 and 'seven' or result[1], result[2] == '' and 'empty' or result[2])
  print(table.concat(events, ','))
  events = {}
end
"""
    original = LNUM.dump(SOURCE)
    recovered = luavibes.decompile(luavibes.load(original))
    baseline = run_lnum(original, harness)
    events = b"first.fetch,arg.key,arg:k,concat:x,first:kx,second.fetch,arg.key,arg:k,concat:y,second:ky\n"
    assert baseline == b"seven\t0\n" + events + b"first result\tempty\n" + events
    assert run_lnum(recovered.encode(), harness) == baseline


def test_public_temporary_and_alias_remain_available():
    source = """return function(a, b, seen)
  local first = a() or false
  local alias = function() return first end
  seen(alias)
  local second = b(alias) or nil
  return { first, second, first }, alias
end"""
    original = LNUM.compile(source)
    recovered = luavibes.decompile(original)
    assert "local function " in recovered
    assert "return {r3, r5, r3}, r4" in recovered
    assert luavibes.compare_chunks(original, LNUM.compile(recovered)).status == "exact"


def test_open_tail_is_kept_open():
    source = "return function() return { a() or false, b() or nil, tail() } end"
    original = LNUM.dump(source)
    recovered = luavibes.decompile(luavibes.load(original))
    harness = """
function a() return false end
function b() return nil end
function tail() return 3, 4, 5 end
local result = run()
print(tostring(result[1]), tostring(result[2]), result[3], result[4], result[5])
"""
    expected = b"false\tnil\t3\t4\t5\n"
    assert run_lnum(original, harness) == expected
    assert run_lnum(recovered.encode(), harness) == expected
    assert "return {r1, r2, tail()}" in recovered


def test_interleaved_record_effect_stays_between_list_producers():
    source = "return function() return { a() or false, stamp = tick(), b() or nil } end"
    original = LNUM.dump(source)
    recovered = luavibes.decompile(luavibes.load(original))
    harness = """
function a() print('a'); return nil end
function tick() print('tick'); return 23 end
function b() print('b'); return 10 end
local result = run()
print(tostring(result[1]), result[2], result.stamp)
"""
    expected = b"a\ntick\nb\nfalse\t10\t23\n"
    assert run_lnum(original, harness) == expected
    assert run_lnum(recovered.encode(), harness) == expected
