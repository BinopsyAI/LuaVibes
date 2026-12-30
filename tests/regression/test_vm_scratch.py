"""Temporary storage is independent of the number of returned values."""

from __future__ import annotations

import pytest
from build_dialects import NATIVE_JIT
from pattern_compilers import Compiler
from targets import RELEASES

from luavibes import disassemble, listing, references
from luavibes.inspection.references import reference_text
from luavibes.jit.reader import FR2

COMPILERS = [
    Compiler("legacy", "5.0.3", "strip"),
    *(Compiler("target", pin[0], "strip") for pin in RELEASES.values()),
    *(Compiler("luajit", runtime, "strip") for runtime in NATIVE_JIT),
]


@pytest.mark.parametrize("compiler", COMPILERS, ids=lambda c: c.name)
def test_concat_and_iterator_storage(compiler: Compiler) -> None:
    try:
        compiler.provenance()
    except (OSError, ValueError):
        if compiler.family == "target":
            raise
        pytest.skip("optional compiler unavailable")
    c = compiler.compile(
        "local out=ready(); for x in f() do out=a..b..c end "
        "touch(1,2,3,4,5,6,7,8,9,10,11,12) return out"
    )
    frame = listing(c)["functions"][0]
    rows = frame["instructions"]
    refs = references(c)
    rendered = reference_text(refs)
    text = disassemble(c)
    cat = next(r for r in rows if r["name"] in ("CONCAT", "CAT"))
    step = next(r for r in rows if r["name"] in ("TFORCALL", "TFORLOOP", "ITERC"))
    width = (
        (4 if c.header.dump_flags & FR2 else 2) if c.is_jit else (3 if c.version >= "5.2" else 0)
    )
    start = max(cat["reads"]) + 1
    extra = tuple(range(start, start + width))
    assert cat["scratch_writes"] == tuple(r for r in cat["reads"] if r != cat["a"]) + extra
    assert set(cat["writes"]) == set(cat["reads"]) | set(extra) | {cat["a"]}
    assert {
        r["target"]
        for r in refs["functions"][0]["references"]
        if r["pc"] == cat["pc"] and r.get("condition") == "metamethod"
    } == {f"R{r}" for r in extra}
    a = step["a"]
    if c.is_jit:
        base = a + 1 + int(bool(c.header.dump_flags & FR2))
        expected = (base, base + 1)
        assert step["result_count"] == 1
    elif c.version == "5.0":
        expected = (a + 3, a + 4, a + 5)
    else:
        base = a + (4 if c.version == "5.4" else 3)
        expected = (base + 1, base + 2)
    assert step["scratch_writes"] == expected
    for row in (cat, step):
        assert row["comment"] in text and "scratch" in row["comment"]
        assert len(row["writes"]) == len(set(row["writes"]))
        assert max(row["writes"]) < frame["stack"]
        marked = [
            r["target"]
            for r in refs["functions"][0]["references"]
            if r["pc"] == row["pc"] and r.get("scratch")
        ]
        assert marked == [f"R{r}" for r in row["scratch_writes"]]
        assert all(f"write {slot} (scratch)" in rendered for slot in marked)
