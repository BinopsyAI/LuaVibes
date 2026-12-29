"""Compiler and runtime checks for LuaJIT array borders and template order."""

from __future__ import annotations

from dataclasses import replace

import pytest
from build_dialects import NATIVE_JIT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, listing, load, reconstruct
from luavibes.jit.reader import JitPrototype, Table

PRODUCERS = [Compiler("luajit", name, mode) for name in NATIVE_JIT for mode in ("debug", "strip")]


@pytest.fixture(params=PRODUCERS, ids=lambda c: c.name)
def compiler(request: pytest.FixtureRequest) -> Compiler:
    cc = request.param
    try:
        cc.provenance()
    except OSError:
        pytest.skip(f"Optional compiler unavailable for {cc.name}")
    return cc


DRIVER = """
local make = assert(loadstring(io.read("*a")))
function tap(tag,x) print(tag,x); return x end
function multi() print("multi"); return 17,nil,19 end
function f() print("first"); return 2,3 end
function g() print("second"); return nil,4 end
local t=make(1,nil,3)
print("border",#t)
for i=0,12 do print(i,t[i]) end
print(t[true],t[false],t.x)
"""


@pytest.mark.parametrize(
    "source",
    [
        "return {nil,nil}",
        "return {f(),nil}",
        "return {nil,tap('value',4),nil}",
        "return {nil,3,x=nil}",
        "return {[tap('key',2)]=tap('value',3),nil}",
        "return {nil,[tap('key',2)]=nil,multi()}",
        "return {[tap('key',1)]=f(),[1]=nil,g()}",
        "return {f(),[1]=nil,g()}",
        "return {[1]=f(),[1]=nil,g()}",
        "return {[0]=nil,[2]=1,[1]=f(),g()}",
        "return {[3]=3,[2]=nil,[1]=nil,...}",
        "return {[4]=8,false,tap('last',4)}",
        "return {false,[4]=8,tap('last',4)}",
        "return {[1]=nil,[8]=8,[4]=8,nil,multi()}",
        "return {[8]=5,false,[6]=nil,multi()}",
        "return {[8]=5,[false]=tap('key',2),false,[6]=nil,multi()}",
        "return {[7]=7,[true]=1,[4]=4,[2]=1}",
        "return {[2]=3,x=nil,[4]=8,nil,[9]=nil,nil}",
        "local t={nil}; t[2]=f();return t",
        "local t={nil}; t[3]=nil;return t",
        "local t={tap('a',1),tap('b',2),tap('c',3),tap('d',4),nil,(tap('f',6))}; "
        "t[2]=nil; return t",
    ],
)
def test_template_array_and_hash_storage(compiler: Compiler, source: str) -> None:
    # Execute only these synthetic chunks. Loading the dump is significant
    # here because serialization can discard unused slots.
    data = compiler.dump(source)
    original = load(data)
    result = reconstruct(original)
    result.require_strict()
    assert result.source_map
    assert result.source == reconstruct(original, source_map=False).source
    rebuilt = compiler.dump(result.source)
    report = compare_chunks(original, load(rebuilt))
    assert report.status == "exact", (source, result.source, report.details)
    run = [*runtime(compiler)[:-1], "-e", DRIVER]
    assert execute(run, data) == execute(run, rebuilt)
    code = listing(original)["functions"][0]["instructions"]
    for op in code:
        if op["name"] in ("TDUP", "TSETM"):
            assert any(
                row["pc"] is not None and row["start_pc"] <= op["pc"] <= row["end_pc"]
                for row in result.source_map["lines"]
            )


@pytest.mark.parametrize("index", [255, 256, 257])
def test_open_tail_at_byte_key_limit(compiler: Compiler, index: int) -> None:
    source = "return {" + "nil," * (index - 1) + "tap('fixed',4),multi()}"
    chunk = compiler.compile(source)
    recovered = reconstruct(chunk)
    recovered.require_strict()
    assert recovered.generated_functions == 0
    assert compare_chunks(chunk, compiler.compile(recovered.source)).status == "exact"
    assert recovered.source_map
    code = listing(chunk)["functions"][0]["instructions"]
    field = next(op for op in code if op["name"] in ("TSETB", "TSETV"))
    assert field["name"] == ("TSETB" if index < 256 else "TSETV")
    assert any(
        r["kind"] == "field" and r["end_pc"] == field["pc"] for r in recovered.source_map["lines"]
    )


@pytest.mark.parametrize("value_first", [True, False])
def test_unreserved_field_and_later_mutation(compiler: Compiler, value_first: bool) -> None:
    fields = ["id=3", "description=lookup('item')"]
    if value_first:
        fields.reverse()
    chunk = compiler.compile("return {" + ", ".join(fields) + "}")
    p = chunk.main
    assert isinstance(p, JitPrototype)
    # Simulate a writer that omitted the uninitialized hash slot. Its
    # value expression still introduced constants before its field name.
    objects = [
        replace(t, pairs=tuple((k, v) for k, v in t.pairs if v is not None))
        if isinstance(t, Table)
        else t
        for t in p.objects
    ]
    older = replace(chunk, main=replace(p, objects=objects))
    result = reconstruct(older)
    result.require_strict()
    rebuilt = compiler.compile(result.source)
    if value_first:
        # The value entered the pool before the template itself.
        assert 'description = lookup("item")' in result.source
        assert ".description =" not in result.source
        assert compare_chunks(chunk, rebuilt).status == "exact"
    else:
        # An existing template can take a saved value without recreating
        # the missing reservation. This also preserves the older dump.
        assert ".description =" in result.source and 'lookup("item")' in result.source
        assert compare_chunks(older, rebuilt).status == "exact"
    later = compiler.compile("local t={id=3};t.description=lookup('item');return t")
    emitted = reconstruct(later).source
    assert ".description =" in emitted
    assert compare_chunks(later, compiler.compile(emitted)).status == "exact"


def test_overwritten_template_constant_is_marked(compiler: Compiler) -> None:
    chunk = compiler.compile("return {[2]=3,x=nil,[4]=8,nil,[9]=nil,nil}")
    result = reconstruct(chunk)
    notes = [issue for issue in result.diagnostics if issue.code == "template-overwrite"]
    if compiler.version == "2.0":
        assert "placeholder overwritten" in result.source
        assert len(notes) == 1 and notes[0].severity == "info"
        assert notes[0].pc == 1 and notes[0].function == "main"
        assert listing(chunk)["functions"][0]["instructions"][0]["name"] == "TDUP"
        assert result.source_map and notes[0].code in {
            issue["code"] for issue in result.source_map["diagnostics"]
        }
    else:
        assert not notes and "placeholder overwritten" not in result.source


def test_runtime_key_reads_after_captured_mutation(compiler: Compiler) -> None:
    text = """
        local k,x=2,7
        local function swap(n) k=n; x=x+1; print(n,x); return n,nil end
        local t={[2]=swap(2),[false]=swap(2),[k]=swap(4),[x]=nil}
        return t
    """
    original = compiler.dump(text)
    reconstructed = reconstruct(load(original))
    rebuilt = compiler.dump(reconstructed.source)
    run = [*runtime(compiler)[:-1], "-e", DRIVER]
    assert execute(run, original) == execute(run, rebuilt)
    assert compare_chunks(load(original), load(rebuilt)).passed
