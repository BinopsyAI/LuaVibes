"""Literal numeric fields and captured field-chain defaults on PUC interpreters."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct
from luavibes.decompiler.ast import Expr
from luavibes.decompiler.fold import _record_key


@pytest.fixture(
    params=[("puc", "5.1.5"), ("lnum", "lnum32"), ("lnum", "lnum32-float"), ("lnum", "lnum64")]
)
def writer(request):
    return request.param


def check(writer, source, driver):
    for mode in ("strip", "debug"):
        c = Compiler(*writer, mode)
        c.provenance()
        original = c.compile(source)
        recovered = reconstruct(original, strict=True)
        assert grade(c, original, recovered) == "exact", recovered.source
        for body in (source, recovered.source):
            script = f"local function create(...)\n{body}\nend\n{driver}\n"
            assert execute(runtime(c), script.encode()) == (b"", b"")
    return recovered.source


def test_numeric_records_before_multiple_closures(writer):
    source = """
local selected=provided or settings.current
local sides={[-1]="left",[1]="right"}
local scale={[0]="a",[1.25]="b",[-0.5]="c",[3]="d"}
return function() return selected,sides,scale end,function()return selected end
"""
    check(
        writer,
        source,
        """
local count=0
settings=setmetatable({},{__index=function(_,key)
 count=count+1
 assert(key=="current")
 return {}
end})
provided=false
local first,second=create()
local pick,sides,scale=first()
assert(count==1 and pick==second())
assert(sides[-1]=="left" and sides[1]=="right")
assert(scale[0]=="a" and scale[1.25]=="b" and scale[-0.5]=="c" and scale[3]=="d")
provided=0
local alt,copy=create()
assert(count==1 and alt()==0 and copy()==0 and second()==pick)
""",
    )


@pytest.mark.parametrize("explicit", [True, False])
def test_captured_initializer_and_separate_assignment(writer, explicit):
    init = (
        "local x=provided; if not x then x=settings.next.entry end"
        if explicit
        else "local x=provided or settings.next.entry"
    )
    output = check(
        writer,
        init + "; local other=second;return function()return x,other end",
        """
settings={next={entry="fallback"}}
second=42
local read=create()
local value,n=read()
assert(value=="fallback" and n==42)
provided=true
assert(create()()==true and read()=="fallback")
""",
    )
    assert ("if not " in output) == explicit


@pytest.mark.parametrize(
    "key,canonical",
    [
        ("-1", "-1"),
        ("-1.0", "-1"),
        ("1.0", "1"),
        ("1.25", "1.25"),
        ("-0.0", "0"),
        ("-0.5", "-0.5"),
        ("0.0", "0"),
        ("(-2147483647 - 1)", None),
        ("nil", None),
    ],
)
def test_record_key_aliases_keep_literal_spelling(key, canonical):
    original = Expr("literal", key)
    field = Expr("index", args=(Expr("name", "t"), original))
    assert _record_key(field) == canonical
    assert field.args[1].text == key
