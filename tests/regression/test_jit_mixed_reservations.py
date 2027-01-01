"""Mixed LuaJIT records and stack slots reclaimed after constructors."""

import random

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct

PROFILES = ("luajit-v2.0", "luajit-fr1", "luajit-v2.1", "luajit-2.0-2024-01-fr1")
PRELUDE = """
local history={}
local function remember(k) history[#history+1]=k end
local function target()
  return setmetatable({}, {__index=function(_,k) remember(k); return k end})
end
first=target()
suffix="word"
function display(x,v) remember("display"); return v end
function assign(x,v) remember("assign") end
function flush(a,b) remember("flush"); return 4,5 end
local api={take=function(self,k) remember(k); return false end}
local row=target()
local function run(...)
SOURCE
end
local r,s=run(api,row)
if type(r)=="table" then
    print(r.title and type(r.title),r.kind,r.ready,r.key,r.constant)
    if r.first then print(r.first.name,r.first.id) end
    if r.nested then print(r.nested.label) end
    if r.obj then print(r.obj.one,r.obj.two,r.obj.three,r.obj.four,r.obj==obj) end
else
    print(r,s)
end
print(table.concat(history,","))
"""
CASES = [
    """local a,b=...
local unused=a:take('x') or {}
return flush(b)""",
    """obj={one=first.one,two=first.two,three=first.three or 30,four=first.four or 'default'}
return {ready=true,obj=obj}""",
    """return {title='item:' .. suffix, first={fields={{k=0},{k=1}}, flags={'hot'},priority=4}, second={flags={'low'},name='r',fields={{k=2}}}}""",
    """return {first={id=1,nested={title='a'},name='p'},last={nested={title='b'},id=2,name='q'},title='item:'..suffix}""",
    """local x,y=...
local v={a=y.a, kind='q', title={b=y.b}, nested={label='['..y.c..']'}}
return display(x,v)""",
    """local x,y=...
local rec={key=y.key, constant='first', other={n=y.n}}
assign(x,rec)
return rec""",
    """local a,b=...
local unused=a:take('x') or {}
return flush(unused,b)""",
]


def writer(profile):
    cc = Compiler("luajit", profile, "strip")
    cc.provenance()
    return cc


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize(
    "text",
    CASES,
    ids=[
        "unused-method-default",
        "adjacent-global-and-return",
        "first-concat",
        "last-concat",
        "same-name-before-literal",
        "nested-record",
        "used-method-default",
    ],
)
def test_table_window(profile, text):
    cc = writer(profile)
    before = cc.compile(text)
    rec = reconstruct(before, strict=True)
    assert compare_chunks(before, cc.compile(rec.source)).status == "exact", rec.source
    observed = []
    for body in (text, rec.source):
        out, err = execute(runtime(cc), PRELUDE.replace("SOURCE", body).encode())
        assert out and not err
        observed.append(out)
    assert observed[0] == observed[1]


NAMES = (
    "pear apple plum orange cherry apricot lemon kiwi grape berry almond star "
    "berryRed date fruit plant stalk leaf petal flower juice seed branch stem"
).split()


@pytest.mark.parametrize("size", [6, 8, 9, 12, 16])
@pytest.mark.parametrize("literals", [1, 2, 3, 4])
def test_materialized_and_reserved_field_order(size, literals):
    cc = writer("luajit-v2.0")
    for seed in range(12):
        rng = random.Random(2391 + size * 123 + literals * 872 + seed * 11)
        fields = rng.sample(NAMES, size)
        constants = set(rng.sample(range(1, size), literals))
        parts = []
        for j, f in enumerate(fields):
            if j in constants:
                value = str(j)
            elif j <= 2:
                value = "p" if not j else "q"
            else:
                value = f"pick({j}) or 0"
            parts.append(f"{f}={value}")
        source = "local p,q=...;return {" + ", ".join(parts) + "}"
        raw = cc.dump(source)
        before = cc.compile(source)
        result = reconstruct(before, strict=True)
        assert cc.dump(result.source) == raw, (source, result.source)
        # Moving a compile-time literal must preserve all runtime calls
        # in the same order, even when the first call returns false.
        if seed == 0:
            program = """
local calls={}
function pick(j) calls[#calls+1]=j;return j%2==0 and j end
local function run(...)
SOURCE
end
local result=run('p','q')
for _,k in ipairs({KEYS}) do print(k,result[k]) end
print(table.concat(calls,","))
""".replace("KEYS", ",".join(repr(k) for k in fields))
            observations = [
                execute(runtime(cc), program.replace("SOURCE", body).encode())
                for body in (source, result.source)
            ]
            assert observations[0] == observations[1]
