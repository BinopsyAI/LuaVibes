"""Restore historical template order without moving runtime field evaluations."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct
from luavibes.decompiler import jit_order
from luavibes.jit.reader import Table

WRAP = "wrap({run=function(a,b)return a+b end})"
ONE = f"f='a',cb='b',box={WRAP},iv='c',v='d'"
TWO = f"index='a',switch='b',f={WRAP},zen='c',yep='d',s=first('one')"
THREE = f"item=first('one'),x=second('two'),s='a',type='b',o={WRAP},k='c',box='d',yep='e',field='f'"
WIDE = f"k='a',y='b',map='c',iv='d',dst={WRAP},kind='e',v='f',a1='g',key='h'"


@pytest.fixture(params=["strip", "debug"])
def writer(request):
    compiler = Compiler("luajit", "luajit-2.0-2024-01-fr1", request.param)
    try:
        compiler.provenance()
    except OSError:
        pytest.skip("optional historical LuaJIT 2.0 compiler unavailable")
    return compiler


def check_runtime(writer, raw, source):
    bytecode = "".join(f"\\{item:03d}" for item in raw)
    driver = f"""
local original=assert(loadstring("{bytecode}"))
local recovered=function() {source} end
local token, mode, trace, tables = {{}}
function wrap(t)
    assert(t.run(6, 7) == 13)
    trace=trace..'W'
    return t
end
function first(label)
    assert(label=='one')
    trace=trace..'F'
    if mode then return false end
    return token
end
function second(label)
    assert(label=='two')
    trace=trace..'S'
    if mode then return nil end
    return 7
end
function build(t)
    trace=trace..'B'
    tables[#tables+1]=t
    return {{key=token}}
end
local function run(fn, flag)
    mode, trace, tables = flag, '', {{}}
    assert(fn().key == token)
    return trace, tables
end
for _,flag in ipairs({{false,true}}) do
    local trace1,a=run(original,flag)
    local trace2,b=run(recovered,flag)
    assert(trace1==trace2 and #a==#b)
    for i,t in ipairs(a) do
        for k,v in pairs(t) do
            if type(v)=='table' and v.run then
                assert(b[i][k].run(5,9)==v.run(5,9))
            else
                assert(b[i][k]==v)
            end
        end
        for k in pairs(b[i]) do assert(a[i][k]~=nil) end
    end
end
"""
    assert execute(runtime(writer), driver.encode()) == (b"", b"")


@pytest.mark.parametrize("fields", [ONE, TWO, THREE, WIDE], ids=["one", "two", "three", "wide"])
def test_unserialized_fields_keep_template_order(writer, fields):
    source = "local m=build({" + fields + "});return {key=m.key}"
    raw = writer.dump(source)
    original = writer.compile(source)
    result = reconstruct(original, strict=True)
    assert grade(writer, original, result) == "exact", result.source
    if writer.mode == "strip":
        assert writer.dump(result.source) == raw
    check_runtime(writer, raw, result.source)


def test_several_templates_in_one_frame(writer):
    source = (
        f"local a=build({{{ONE}}});local b=build({{{TWO}}});"
        f"local c=build({{{WIDE}}});return {{key=c.key}}"
    )
    raw = writer.dump(source)
    original = writer.compile(source)
    result = reconstruct(original, strict=True)
    assert grade(writer, original, result) == "exact", result.source
    if writer.mode == "strip":
        assert writer.dump(result.source) == raw
    rebased = writer.compile(result.source)
    tables = [obj.pairs for obj in original.main.objects if isinstance(obj, Table) and obj.pairs]
    assert len(tables) == 3
    assert tables == [
        obj.pairs for obj in rebased.main.objects if isinstance(obj, Table) and obj.pairs
    ]
    check_runtime(writer, raw, result.source)


def test_later_write_stays_after_observation(writer):
    source = f"local t={{priority=1,letter=2}}; inspect(t);t.cb={WRAP};return t"
    raw = writer.dump(source)
    original = writer.compile(source)
    result = reconstruct(original, strict=True)
    assert ".cb = wrap(" in result.source
    assert grade(writer, original, result) == "exact", result.source
    if writer.mode == "strip":
        assert writer.dump(result.source) == raw
    driver = """
local seen, count = nil, 0
function inspect(t)
    assert(t.priority==1 and t.letter==2 and t.cb==nil)
    seen=t
end
function wrap(t)
    count=count+1
    assert(seen.cb==nil and t.run(4,5)==9)
    return t
end
local out=(function() SOURCE end)()
assert(out==seen and count==1 and out.cb.run(1,2)==3)
"""
    assert execute(runtime(writer), driver.replace("SOURCE", result.source).encode()) == (b"", b"")


def test_live_order_keeps_loaded_traversal(writer, monkeypatch):
    def unexpected_search(*_args):
        pytest.fail("live reconstruction searched for a serialized template order")

    monkeypatch.setattr(jit_order.LegacyOrder, "_reorder_literals", unexpected_search)
    mixed = writer.compile("local m=build({" + THREE + "});return {key=m.key}")
    reconstruct(mixed, strict=True, jit_live_tables=True)
    source = "return {priority=1,letter=2}"
    raw = writer.dump(source)
    result = reconstruct(writer.compile(source), strict=True, jit_live_tables=True)
    bytecode = "".join(f"\\{item:03d}" for item in raw)
    driver = f"""
local loaded=assert(loadstring("{bytecode}"))()
local recovered=(function() {result.source} end)()
local function order(t)
    local keys={{}}
    for k in pairs(t) do keys[#keys+1]=k end
    return table.concat(keys,',')
end
assert(order(loaded)==order(recovered))
"""
    assert execute(runtime(writer), driver.encode()) == (b"", b"")


def test_failed_candidates_spend_frame_budget(monkeypatch):
    keys = [b"one", b"two", b"three", b"next"]
    constants = [0, 1, 2]
    frame = jit_order.LegacyOrder.__new__(jit_order.LegacyOrder)
    frame.order_budget = 3 * len(keys)
    calls = 0

    def unreachable_order(order, buckets):
        nonlocal calls
        calls += 1
        return [2, 1, 0, 3]

    monkeypatch.setattr(jit_order, "_nodes", unreachable_order)
    assert frame._reorder_literals(keys, constants) is None
    assert calls == 3
    assert frame.order_budget == 0
    assert frame._reorder_literals(keys, constants) is None
    assert calls == 3
