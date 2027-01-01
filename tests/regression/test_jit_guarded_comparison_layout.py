"""JIT jump frames differentiate a saved logical value and a temporary operand."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct


@pytest.fixture(params=["luajit-v2.0", "luajit-fr1", "luajit-v2.1", "luajit-2.0-2024-01-fr1"])
def writer(request):
    return request.param


def recover(release, source, driver):
    for mode in ("strip", "debug"):
        compiler = Compiler("luajit", release, mode)
        compiler.provenance()
        original = compiler.compile(source)
        rec = reconstruct(original, strict=True)
        assert grade(compiler, original, rec) == "exact", rec.source
        if mode == "strip":
            assert compiler.dump(source) == compiler.dump(rec.source)
        for body in (source, rec.source):
            script = f"local function make(...)\n{body}\nend\n{driver}\n"
            assert execute(runtime(compiler), script.encode()) == (b"", b"")


@pytest.mark.parametrize("saved", [False, True])
@pytest.mark.parametrize("comparison", ["< 1", "> 1", "<= 1", ">= 1", '== "one"', '~= "one"'])
def test_register_reuse_before_literal_comparison(writer, saved, comparison):
    init, operand = ("local v=x or 0", "v") if saved else ("", "(x or 0)")
    source = f"""return function(x)
 {init}
 if {operand} {comparison} then return 1 end
 return 2
end"""
    recover(
        writer,
        source,
        f"""
local test=make()
for _,value in ipairs({{false,0,1,2}}) do
 assert(test(value)==(((value or 0) {comparison}) and 1 or 2))
end
assert(test(nil)==((0 {comparison}) and 1 or 2))
""",
    )


@pytest.mark.parametrize("op", ["<", ">", "<=", ">=", "==", "~="])
def test_guarded_read_precedes_the_second_capture(writer, op):
    source = f"""local limit=...
return function(row)
 if (row.x or 0) {op} limit then return true end
 return false
end,function(v) limit=v end"""
    recover(
        writer,
        source,
        f"""
local check,put=make(0)
local count=0
local t=setmetatable({{}},{{__index=function(self,key)
 assert(key=="x")
 count=count+1
 put(2)
 return 0
end}})
assert(check(t)==(0 {op} 2))
assert(count==1)
put(0)
assert(check({{x=false}})==(0 {op} 0))
""",
    )


def test_separate_assignments_keep_their_observable_result(writer):
    source = """return function(row)
 local old=row.n or 0
 if old<1 then return old,1 end
 return old,2
end"""
    recover(
        writer,
        source,
        """
local query=make()
local n,z=query({n=0})
assert(n==0 and z==1)
n,z=query({n=11})
assert(n==11 and z==2)
""",
    )
