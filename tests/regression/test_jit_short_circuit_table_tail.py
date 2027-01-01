"""Recover a lazy result constructor in an operand-producing LuaJIT chain."""

import pytest
from build_dialects import OUT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import load, reconstruct

PROFILES = ("luajit-fr1", "luajit-2024-01-fr1")
SOURCE = """local lookup = ...
return function(dst, key, alt)
  local a,b,c,d,e
  a = read(key)
  b = alt
  c,d,e = compute(key)
  local chosen = (e and lookup(e.key)) or (c and lookup(c)) or {key=b or a or key}
  dst.id = a or key
  dst.name = chosen.key
  dst.entry = chosen
end
"""
EFFECTFUL = (
    SOURCE.replace("lookup(e.key)", "lookup(prepare(e.key))")
    .replace("lookup(c)", "lookup(prepare(c))")
    .replace("{key=b", "{key=fallback(b)")
)


@pytest.fixture(params=PROFILES)
def compiler(request):
    if not (OUT / request.param / "build.json").is_file():
        pytest.skip("optional LuaJIT compiler")
    writer = Compiler("luajit", request.param, "strip")
    writer.provenance()
    return writer


def replay(compiler, raw, source, harness):
    escaped = "".join(f"\\{byte:03d}" for byte in raw)
    script = f'local original = assert(loadstring("{escaped}"))\n'
    script += f"local recovered = function(...)\n{source}\nend\n"
    assert execute(runtime(compiler), (script + harness).encode()) == (b"", b"")


@pytest.mark.parametrize("program", (SOURCE, EFFECTFUL), ids=("local-values", "open-arguments"))
def test_rejoin_lazy_record(compiler, program):
    raw = compiler.dump(program)
    recovered = reconstruct(load(raw), strict=True).source
    assert " or {key = " in recovered
    assert "goto " not in recovered and "::L" not in recovered
    assert compiler.dump(recovered) == raw


def test_lazy_order_and_arity(compiler):
    raw = compiler.dump(EFFECTFUL)
    recovered = reconstruct(load(raw), strict=True).source
    replay(
        compiler,
        raw,
        recovered,
        """
local cases = {
  {e=true, c='c', e_value='hit', winner='e', key='K', a='A', name='e-key',
    trace='read,compute,input.key,prepare:e,lookup:e,id,result:e,name,entry'},
  {e=true, c='c', e_value=false, c_value='hit', winner='c', key='K', name='c-key',
    trace='read,compute,input.key,prepare:e,lookup:e,prepare:c,lookup:c,id,result:c,name,entry'},
  {e=true, c='c', c_value=false, key='K', alt=0, name=0,
    trace='read,compute,input.key,prepare:e,lookup:e,prepare:c,lookup:c,fallback,id,name,entry'},
  {e=false, c=false, key='K', a='A', alt=false, name='A',
    trace='read,compute,fallback,id,name,entry'},
  {c=false, key=false, a=false, name=false, trace='read,compute,fallback,id,name,entry'},
  {e=false, alt=false, trace='read,compute,fallback,id,name,entry'},
}
for _, case in ipairs(cases) do
  for _, make in ipairs({original, recovered}) do
    local events, hits = {}, {}
    local function note(event) events[#events + 1] = event end
    for _, label in ipairs({'e', 'c'}) do
      hits[label] = setmetatable({}, {__index = function(_, field)
        assert(field == 'key')
        note('result:' .. label)
        return label .. '-key'
      end})
    end
    function read(...)
      assert(select('#', ...) == 1 and (...) == case.key)
      note('read')
      return case.a, 'ignored'
    end
    function compute(...)
      assert(select('#', ...) == 1 and (...) == case.key)
      note('compute')
      local e = case.e
      if e then
        e = setmetatable({}, {__index = function(_, field)
          assert(field == 'key')
          note('input.key')
          return 'e'
        end})
      end
      return case.c, 'unused', e, 'extra'
    end
    function prepare(...)
      assert(select('#', ...) == 1)
      local label = ...
      note('prepare:' .. label)
      return label, nil, 'sentinel'
    end
    local function lookup(...)
      local label, missing, extra = ...
      assert(select('#', ...) == 3 and missing == nil and extra == 'sentinel')
      note('lookup:' .. label)
      local outcome = case[label .. '_value']
      if outcome == 'hit' then outcome = hits[label] end
      return outcome, 'ignored'
    end
    function fallback(...)
      assert(select('#', ...) == 1 and (...) == case.alt)
      note('fallback')
      return case.alt, 'ignored'
    end
    local dst = setmetatable({}, {__newindex = function(t, key, value)
      note(key)
      rawset(t, key, value)
    end})
    make(lookup)(dst, case.key, case.alt)
    assert(dst.id == (case.a or case.key) and dst.name == case.name)
    if case.winner then
      assert(dst.entry == hits[case.winner])
    else
      assert(getmetatable(dst.entry) == nil and rawget(dst.entry, 'key') == case.name)
    end
    assert(table.concat(events, ',') == case.trace, table.concat(events, ','))
  end
end
""",
    )


def test_keep_external_incoming_value(compiler):
    program = EFFECTFUL.replace(
        "local chosen = ", "local chosen = prior\n  if dst.keep then goto done end\n  chosen = "
    ).replace("  dst.id", "  ::done::\n  dst.id")
    raw = compiler.dump(program)
    recovered = reconstruct(load(raw), strict=True).source
    assert " or {key = " not in recovered
    replay(
        compiler,
        raw,
        recovered,
        """
prior = {key='untouched'}
function read(k) return k end
function compute(k) return 'c', nil, {key='e'} end
function prepare(k) return k end
function fallback(k) return k end
for _, make in ipairs({original, recovered}) do
  local calls = 0
  local function lookup(arg)
    calls = calls + 1
    assert(arg == 'e' or arg == 'c')
    return false
  end
  local run = make(lookup)
  local skip = {keep=true}
  run(skip, 'K', 'A')
  assert(calls == 0 and skip.entry == prior and skip.name == 'untouched')
  local apply = {}
  run(apply, 'K', 'A')
  assert(calls == 2 and apply.entry ~= prior and apply.name == 'A')
end
""",
    )


def test_published_table_write_stays_separate(compiler):
    program = SOURCE.replace(
        "local chosen", "local observed = {}; publish(observed)\n  local chosen"
    )
    program = program.replace("  dst.id", "  observed.key = chosen.key\n  dst.id")
    raw = compiler.dump(program)
    recovered = reconstruct(load(raw), strict=True).source
    assert " or {key = " in recovered
    assert ".key = " in recovered and compiler.dump(recovered) == raw
    replay(
        compiler,
        raw,
        recovered,
        """
local observed, writes
function publish(value)
  assert(next(value) == nil)
  observed = setmetatable(value, {__newindex=function(_, key, val)
    assert(key == 'key' and val == 'ALT')
    writes = writes + 1
  end})
end
function read(k) return false end
function compute(k) return false, nil, false end
for _, make in ipairs({original, recovered}) do
  writes = 0
  local dst = {}
  make(function() error('lookup skipped') end)(dst, 'K', 'ALT')
  assert(writes == 1 and dst.entry ~= observed and dst.name == 'ALT')
end
""",
    )
