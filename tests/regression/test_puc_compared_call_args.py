"""Lua 5.1 comparison guards with operand-valued call arguments."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct


@pytest.fixture(params=[("puc", "5.1.5"), ("lnum", "lnum32")])
def compiler(request, mode):
    writer = Compiler(*request.param, mode)
    writer.provenance()
    return writer


@pytest.fixture(params=["debug", "strip"])
def mode(request):
    return request.param


def round_trip(compiler, source, driver):
    original = compiler.compile(source)
    result = reconstruct(original, strict=True)
    assert grade(compiler, original, result) == "exact", result.source
    for body in (source, result.source):
        script = f"local function build(...)\n{body}\nend\n{driver}"
        assert execute(runtime(compiler), script.encode()) == (b"", b"")
    return result.source


def test_compound_guard_keeps_callee_before_argument(compiler):
    source = """
    local ref, hit=...
    return function(t)
      if predicate(t.value or fallback()) == ref and t.other then
        hit=true
        return false
      end
    end
    """
    driver = """
    local log
    local function record(letter) log=log..letter end
    local function first(v) record('C'); return v, 'ignored' end
    local function replacement() record('X'); return 99 end
    function fallback() record('F'); return 3, 'ignored' end
    local run=build(3, false)
    local function check(value, expected, success)
      log=''
      predicate=first
      local input=setmetatable({}, {__index=function(_, key)
        if key=='value' then
          record('V')
          predicate=replacement
          return value
        end
        assert(key=='other')
        record('O')
        return true
      end})
      local function collect(...)
        assert(select('#', ...)==(success and 1 or 0))
        if success then assert((...)==false) end
      end
      collect(run(input))
      assert(log==expected, log)
    end
    check(nil,'VFCO',true)
    check(false,'VFCO',true)
    check(3,'VCO',true)
    check(4,'VC',false)
    """
    assert "predicate(" in round_trip(compiler, source, driver)


def test_loop_body_restores_nested_comparison(compiler):
    source = """
    local items, tbl=...
    for _, v in pairs(items) do
      local k=v and v.key
      if k then
        if check(v.kind or 'v') == 'yes' then tbl[k]=true end
      end
    end
    """
    driver = """
    local seen={}
    function check(value)
      seen[value]=(seen[value] or 0)+1
      return value=='no' and 'no' or 'yes'
    end
    local items={false, {}, {key='a'}, {key='b',kind='b'}, {key='c',kind='no'}}
    local result={}
    build(items, result)
    assert(result.a and result.b and result.c==nil)
    assert(seen.v==1 and seen.b==1 and seen.no==1)
    """
    assert "check(" in round_trip(compiler, source, driver)


def test_reversed_comparison_keeps_evaluation_and_metamethod_order(compiler):
    source = """
    return function(item, info)
      if item.type.size >= convert(info.name.meta.value or 2)
        and item.type.time+2 > clock.now() then
        return true
      end
    end
    """
    driver = """
    local log, pass
    local function record(letter) log=log..letter end
    local left, right
    local meta={__le=function(a, b)
      assert(a==right and b==left)
      record('L')
      return pass
    end}
    left=setmetatable({}, meta)
    right=setmetatable({}, meta)
    function convert(v) assert(v==2); record('C'); return right end
    local itemtype=setmetatable({}, {__index=function(_, key)
      if key=='size' then record('S'); return left end
      assert(key=='time')
      record('T')
      return 5
    end})
    local item=setmetatable({}, {__index=function(_, key)
      assert(key=='type')
      record('I')
      return itemtype
    end})
    local info={name={meta=setmetatable({}, {__index=function(_, key)
      assert(key=='value')
      record('V')
      return nil
    end})}}
    clock={now=function() record('N'); return 4 end}
    local run=build()
    log, pass='',false
    assert(run(item, info)==nil and log=='ISVCL', log)
    log, pass='',true
    assert(run(item, info)==true and log=='ISVCLITN', log)
    """
    assert " >= convert(" in round_trip(compiler, source, driver)


def test_alias_and_multiple_fixed_arguments(compiler):
    source = """
    return function(input, ref, fn)
      local alias=fn
      if alias(2, input.value and fallback(), 3) ~= ref then return true end
      return false
    end
    """
    driver = """
    local calls=0
    function fallback() calls=calls+1; return 'yes', 'discarded' end
    local function fn(a, b, c)
      assert(a==2 and c==3)
      if b==false then return 4 end
      assert(b=='yes')
      return 5
    end
    local run=build()
    assert(run({value=false}, 4, fn)==false and calls==0)
    assert(run({value=true}, 4, fn)==true and calls==1)
    assert(run({value=true}, 5, fn)==false and calls==2)
    """
    round_trip(compiler, source, driver)


def test_explicit_alias_and_value_are_kept_before_skipped_comparison(compiler):
    source = """
    return function(gate, input, fn)
      local saved=fn
      local value=input.value or fallback()
      if gate and saved(value)==3 then return value end
      return value, saved
    end
    """
    driver = """
    local log
    local function fn(v) log=log..'C'; return v end
    function fallback() log=log..'F'; return 3 end
    local input=setmetatable({}, {__index=function(_, key)
      assert(key=='value')
      log=log..'V'
    end})
    local run=build()
    log=''
    local value, saved=run(false,input,fn)
    assert(value==3 and saved==fn and log=='VF', log)
    log=''
    assert(run(true,input,fn)==3 and log=='VFC', log)
    """
    round_trip(compiler, source, driver)


def test_comparison_setup_stays_inside_lazy_branch(compiler):
    source = """
    return function(gate, input, fn)
      if gate or fn(input.value or fallback()) == 3 then return true end
      return false
    end
    """
    driver = """
    local calls=0
    function fallback() calls=calls+1; return 3 end
    local function fn(v) calls=calls+10; return v end
    local run=build()
    assert(run(true,nil,fn)==true and calls==0)
    assert(run(false,{value=4},fn)==false and calls==10)
    assert(run(false,{},fn)==true and calls==21)
    """
    round_trip(compiler, source, driver)
