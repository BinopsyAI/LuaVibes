"""Conditional values consumed by a length test in a private register window."""

import re

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

JIT_RELEASES = ["luajit-2.0-2024-01-fr1", "luajit-v2.0", "luajit-fr1", "luajit-v2.1"]
INLINE = re.compile(r"(?m)^ +if [^\n]*#\(")
SAVED = re.compile(r"(?m)^ +local \w+ = [^\n]+ (?:or|and) ")
ASSIGNED = re.compile(r"(?m)^ +\w+ = [^\n]+ (?:or|and) ")
LENGTH = re.compile(r"(?m)^ +local \w+ = #\(")
BASIC = """return function(a)
 if #(a or {}) <= 500 then sink('small'); other('done'); return end
 emit(a)
end"""

TRACE = """
local trace={}
function sink(key) trace[#trace+1]=key end
function other(key) trace[#trace+1]=key end
function emit(a) trace[#trace+1]='emit'..#a end
local run=make()
run(false)
run(nil)
run(string.rep('x',500))
run(string.rep('x',501))
assert(table.concat(trace,',')=='small,done,small,done,small,done,emit501')
"""


@pytest.fixture(params=JIT_RELEASES)
def release(request):
    return request.param


@pytest.fixture(params=["debug", "strip"])
def compiler(request, release):
    result = Compiler("luajit", release, request.param)
    result.provenance()
    return result


def check(compiler, source, driver):
    original = compiler.compile(source)
    rebuilt = reconstruct(original, strict=True)
    assert grade(compiler, original, rebuilt) == "exact", rebuilt.source
    if compiler.family == "luajit" and compiler.mode == "strip":
        assert compiler.dump(source) == compiler.dump(rebuilt.source), rebuilt.source
    for body in (source, rebuilt.source):
        text = f"local function make(...)\n{body}\nend\n{driver}\n"
        assert execute(runtime(compiler), text.encode()) == (b"", b"")
    return rebuilt.source


def test_inline_length_in_comparison(compiler):
    assert INLINE.search(check(compiler, BASIC, TRACE))


@pytest.mark.parametrize("release", ["5.1.5", "5.4.8"])
@pytest.mark.parametrize("mode", ["debug", "strip"])
@pytest.mark.parametrize("after_length", ["", " and allowed(a)"], ids=["simple", "compound"])
def test_puc_call_reclaims_length_register(release, mode, after_length):
    compiler = Compiler("puc", release, mode)
    compiler.provenance()
    source = BASIC.replace("500 then", f"500{after_length} then")
    driver = "function allowed(a) return true end\n" + TRACE
    assert INLINE.search(check(compiler, source, driver))


@pytest.mark.parametrize(
    "condition,expected",
    [
        pytest.param("#(a or {}) <= 500", "body,body,emit", id="le"),
        pytest.param("500 >= #(a or {})", "body,body,emit", id="ge"),
        pytest.param("#(a or {}) == 500", "emit,body,emit", id="eq"),
        pytest.param("#(a or {}) > 500", "emit,emit,body", id="reverse-lt"),
        pytest.param("#(a or {}) <= bound", "body,body,emit", id="lower-register-bound"),
        pytest.param("#(a or {})", "body,body,body", id="truth-test"),
    ],
)
def test_comparison_forms(compiler, condition, expected):
    source = f"""return function(a,bound)
 if {condition} then sink('body'); return end
 emit(a)
end"""
    driver = f"""
local events={{}}
function sink(v) events[#events+1]=v end
function emit(a) events[#events+1]='emit' end
local run=make()
run(false,500)
run(string.rep('x',500),500)
run(string.rep('x',501),500)
assert(table.concat(events,',')=='{expected}')
"""
    assert INLINE.search(check(compiler, source, driver))


def test_guard_follows_live_locals_and_preceding_predicates(compiler):
    source = """local sink,emit=...
return function(a,allow,collect)
 local old=remember(a)
 local gate=ready(old,allow)
 if gate and #(a or {}) <= 500 and collect then
  sink(a,old)
  return
 end
 emit(a,old,gate)
end"""
    driver = """
local events={}
local sentinel={}
function remember(a) events[#events+1]='remember'; return sentinel end
function ready(old,allow)
 assert(old==sentinel)
 events[#events+1]='ready'
 return allow
end
local run=make(
 function(a,old) assert(a==nil and old==sentinel);events[#events+1]='sink' end,
 function(a,old,gate) assert(old==sentinel);events[#events+1]=tostring(gate) end
)
run(nil,true,true)
run(true,false,true)
run(false,true,false)
run(string.rep('x',501),true,true)
assert(table.concat(events,',')=='remember,ready,sink,remember,ready,false,remember,ready,true,remember,ready,true')
"""
    assert INLINE.search(check(compiler, source, driver))


def test_effectful_operands_stay_in_evaluation_order(compiler):
    source = """return function(a)
 if #(fetch(a) or fallback()) <= bound() then sink(a);return end
 emit(a)
end"""
    driver = """
local events={}
local function value(size)
 local object=newproxy(true)
 getmetatable(object).__len=function()
  events[#events+1]='len'
  return size
 end
 return object
end
local function note(event) events[#events+1]=event end
function fetch(a)
 note('fetch')
 return a, value(999)
end
function fallback()
 note('fallback')
 return value(2)
end
function bound() note('bound');return 500 end
function sink(a) note('sink') end
function emit(a) note('emit') end
local run=make()
run(nil)
run(false)
run(value(501))
assert(table.concat(events,',')=='fetch,fallback,len,bound,sink,fetch,fallback,len,bound,sink,fetch,len,bound,emit')
"""
    assert INLINE.search(check(compiler, source, driver))


def test_and_length_preserves_distinct_false_and_nil_values(compiler):
    source = """return function(a)
 if #(a and {}) <= 500 then sink(); return true end
 return false
end"""
    driver = """
local count=0
function sink() count=count+1 end
local run=make()
local yes,err=pcall(run,false)
assert(not yes and string.find(err,'boolean'))
local yes,err=pcall(run,nil)
assert(not yes and string.find(err,'nil'))
assert(run(true)==true and count==1)
"""
    assert INLINE.search(check(compiler, source, driver))


def test_capture_from_reused_slot_stays_closed(compiler):
    source = """local keep=...
return function(a)
 do local copy=a; keep(function() return copy end) end
 if #(a or {}) <= 500 then sink(a); return end
 emit(a)
end"""
    driver = """
local callbacks={}
local seen={}
local run=make(function(f) callbacks[#callbacks+1]=f end)
function sink(a) seen[#seen+1]=tostring(a) end
function emit(a) seen[#seen+1]='emit' end
run(false); run(nil);run('small');run(string.rep('x',501))
assert(#callbacks==4 and callbacks[1]()==false and callbacks[2]()==nil)
assert(callbacks[3]()=='small' and #callbacks[4]()==501)
assert(table.concat(seen,',')=='false,nil,small,emit')
"""
    assert INLINE.search(check(compiler, source, driver))


def test_alternate_path_reuses_slot_for_captured_local(compiler):
    source = """local sink,emit=...
return function(a,b)
 if #(a or {}) <= 500 then
  sink(a)
  return
 else
  local saved=other(b)
  emit(function() return saved end)
  return saved
 end
end"""
    driver = """
local callback
local marker={}
local run=make(function(a) assert(a==nil) end, function(f) callback=f end)
function other(b) assert(b==marker); return b end
assert(select('#',run(nil,marker))==0 and callback==nil)
assert(run(string.rep('x',501),marker)==marker)
assert(callback()==marker)
"""
    assert INLINE.search(check(compiler, source, driver))


@pytest.mark.parametrize(
    "before,condition,keep_pattern",
    [
        pytest.param("local saved=a or {}", "#saved <= 500", SAVED, id="saved-operand"),
        pytest.param("local n=#(a or {})", "n <= 500", LENGTH, id="saved-length"),
        pytest.param(
            "local saved; saved=a or {}",
            "#saved <= 500",
            ASSIGNED,
            id="assign-existing-operand",
        ),
        pytest.param(
            "local saved=a or {}; keep(function() return saved end)",
            "#saved <= 500",
            SAVED,
            id="live-closure",
        ),
    ],
)
def test_keeps_intentional_bindings(compiler, before, condition, keep_pattern):
    source = f"""return function(a)
 {before}
 if {condition} then sink('small'); other('done'); return end
 emit(a)
end"""
    driver = (
        """
local callbacks={}
function keep(f) callbacks[#callbacks+1]=f end
"""
        + TRACE
    )
    result = check(compiler, source, driver)
    assert keep_pattern.search(result), result
    assert not INLINE.search(result), result
