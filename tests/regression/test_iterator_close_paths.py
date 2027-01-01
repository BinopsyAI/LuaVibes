"""Lifetime and operand-order checks for PUC Lua 5.1 and LNUM."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct


@pytest.fixture(scope="module", params=[("puc", "5.1.5"), ("lnum", "lnum32-float")])
def compiler(request):
    cc = Compiler(*request.param, "strip")
    cc.provenance()
    return cc


def rebuild(compiler, source, exact=True):
    chunk = compiler.compile(source)
    recovered = reconstruct(chunk, strict=True)
    if exact:
        assert grade(compiler, chunk, recovered) == "exact", recovered.source
        assert not recovered.generated_functions
    return recovered.source


def exercise(compiler, source, recovered, setup, checks):
    for body in (source, recovered):
        program = f"{setup}\nlocal function run(...)\n{body}\nend\n{checks}\n"
        stdout, stderr = execute(runtime(compiler), program.encode())
        assert stdout == b"ok\n" and not stderr, body


FLAGS = """
local out = {}
for i, val in ipairs(rows) do
    if val then
        local a = false
        local b = true
        if i == 1 then
            a = true
            b = false
            add(function() return a, b, val end)
        elseif i == 2 then
            add(function() return a, b, val end)
        end
        out[i] = a ~= b
    end
end
return out
"""
SETUP = """
local saved={}
function add(f) saved[#saved+1]=f end
rows={{ok=true,n=11,m=21},{ok=true,n=12,m=22},{ok=false,n=13,m=23}}
"""


@pytest.mark.parametrize("overrides", ["a = true", "b = false", "a = true\n            b = false"])
def test_shared_close_for_both_captured_flags(compiler, overrides):
    source = FLAGS.replace("a = true\n            b = false", overrides)
    recovered = rebuild(compiler, source)
    state_a = "true" if "a = true" in overrides else "false"
    state_b = "false" if "b = false" in overrides else "true"
    exercise(
        compiler,
        source,
        recovered,
        SETUP,
        f"""
local flags=run()
assert(#saved==2)
local a,b,v=saved[1]()
assert(a=={state_a} and b=={state_b} and v==rows[1])
assert(flags[1]==(a~=b))
a,b,v=saved[2]()
assert(not a and b and v==rows[2] and flags[2] and flags[3])
print("ok")
""",
    )


def test_guard_closes_inside_loop_body_before_outer_local(compiler):
    source = """
for i, val in ipairs(rows) do
    local outer = val.n
    if val.ok then
        local inner = val.m
        add(function() return inner, outer end)
    end
end
"""
    exercise(
        compiler,
        source,
        rebuild(compiler, source),
        SETUP,
        """
run()
assert(#saved==2)
for i=1,2 do
  local inner,outer=saved[i]()
  assert(inner == 20+i and outer == 10+i)
end
print("ok")
""",
    )


LATER = """for _,v in ipairs(rows) do
    if v.ok then
        add(function(x) if x then v=x end; return v end)
    end
end
if include then
    local a,b,c,d=values()
    local later=pick(a,b,c,d)
    add(function(x) if x then later=x end; return later end)
end
consume()"""


@pytest.mark.parametrize("reassign", [False, True])
def test_iterator_and_later_call_use_different_cells(compiler, reassign):
    source = LATER.replace("if v.ok then", "if v.ok then v=v.new;") if reassign else LATER
    recovered = rebuild(compiler, source, exact=not reassign)
    exercise(
        compiler,
        source,
        recovered,
        SETUP
        + """
include=true
for _,r in ipairs(rows) do r.new={n=r.n} end
function values() return 1,2,3,4 end
function pick(a,b,c,d) return {n=a+b+c+d} end
function consume() end
""",
        f"""
run()
assert(#saved==3)
assert(saved[1]()==rows[1]{".new" if reassign else ""})
assert(saved[2]()==rows[2]{".new" if reassign else ""})
assert(saved[3]().n==10)
saved[1](13)
saved[3](14)
assert(saved[1]()==13 and saved[2]().n==12 and saved[3]()==14)
print("ok")
""",
    )


EARLY_EXIT = """
local selected
for _,v in ipairs(rows) do
    if v.ok then
        add(function(x) if x then v=x end; return v end)
        for _,w in ipairs(children) do
            v.extra = {index=w, label=w.name}
        end
        selected=v
        break
    end
end
return selected
"""


def test_break_closes_loop_variable_and_retains_constructor_order(compiler):
    recovered = rebuild(compiler, EARLY_EXIT)
    assert ".extra = {" in recovered
    exercise(
        compiler,
        EARLY_EXIT,
        recovered,
        SETUP
        + """
rows[1].ok=false
children={{name="a"},{name="b"}}
""",
        """
local picked=run()
assert(picked==rows[2] and #saved==1 and saved[1]()==picked)
assert(picked.extra.label=="b" and picked.extra.index==children[2])
assert(saved[1](17)==17 and saved[1]()==17 and picked==rows[2])
print("ok")
""",
    )


@pytest.mark.parametrize(
    "source",
    [
        """for _,v in ipairs(rows) do
    add(function() return v.n end)
    if v.n==12 then break end
    if v.n==13 then break end
end""",
        """for i=1,3 do
    add(function() return rows[i].n end)
    if i==2 then break end
end""",
    ],
)
def test_break_and_latch_use_separate_close_paths(compiler, source):
    exercise(
        compiler,
        source,
        rebuild(compiler, source),
        SETUP,
        """
run()
assert(#saved==2 and saved[1]()==11 and saved[2]()==12)
print("ok")
""",
    )


@pytest.mark.parametrize("saved", [False, True])
def test_captured_destination_after_metatable_read(compiler, saved):
    rhs = "{part=a,item=b.name}"
    source = "local t,a,b=...\nbind(function(x) t=x end)\n"
    source += ("local ref=" + rhs + "\nt.value=ref" if saved else "t.value=" + rhs) + "\nreturn t"
    recovered = rebuild(compiler, source)
    assert (".value = {" in recovered) is not saved
    exercise(
        compiler,
        source,
        recovered,
        """
local setter
function bind(f) setter=f end
""",
        """
local old,new={},{}
local arg=setmetatable({}, {__index=function() setter(new); return 23 end})
assert(run(old,4,arg)==new)
assert(old.value==nil and new.value.part==4 and new.value.item==23)
print("ok")
""",
    )


@pytest.mark.parametrize(
    "body",
    [
        """local t={name="list",a=a or "0",b=b or "0",c=c or "0",d=d or "0"}
    publish(function() return t end)""",
        """local t={}
    publish(function() return t end)
    t.a=a or "0";t.b=b or "0";t.c=c or "0";t.d=d or "0" """,
        """local t={}
    publish(function() return t end)
    local v=a or "0"
    t.a=v
    v=b or read(v)
    t.b=v""",
    ],
)
def test_testset_reclaims_a_slot_only_when_both_arms_replace_it(compiler, body):
    source = "local a,b,c,d=...\n" + body + "\nreturn t"
    recovered = rebuild(compiler, source)
    exercise(
        compiler,
        source,
        recovered,
        """
local f
function publish(g) f=g end
function read(x) return x end
""",
        f"""
local t=run(8,false,nil,4)
assert(t==f() and t.a==8 and t.b=={8 if "read(v)" in body else '"0"'})
if t.d then assert(t.d==4 and t.c=="0") end
print("ok")
""",
    )
