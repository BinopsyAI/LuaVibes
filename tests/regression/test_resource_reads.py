"""Normal exits can read active Lua 5.4 and 5.5 resources implicitly."""

from __future__ import annotations

import pytest
from pattern_compilers import Compiler
from targets import RELEASES

from luavibes import disassemble, lifetimes, listing, references
from luavibes.inspection.references import reference_text


@pytest.fixture(params=["5.4", "5.5"])
def compiler(request: pytest.FixtureRequest) -> Compiler:
    return Compiler("target", RELEASES[request.param][0], "strip")


def check_closes(compiler: Compiler, text: str) -> list[tuple[str, tuple[int, ...]]]:
    c = compiler.compile(text)
    rows = listing(c)["functions"][0]["instructions"]
    refs = references(c)
    sites = refs["functions"][0]["references"]
    rendered = reference_text(refs)
    listing_text = disassemble(c)
    blocks = lifetimes(c, ssa=True)["functions"][0]["blocks"]
    ssa = {i["pc"]: i for b in blocks for i in b["instructions"]}
    result = []
    for row in rows:
        pc = row["pc"]
        reads = row.get("close_reads", ())
        flagged = [r["target"] for r in sites if r["pc"] == pc and r.get("may_close")]
        assert sorted(flagged) == sorted(f"R{r}" for r in reads)
        assert len(set(row["reads"])) == len(row["reads"])
        if not reads:
            assert "may close" not in row["comment"]
            continue
        result.append((row["name"], reads))
        assert "may close " + ", ".join(f"R{r}" for r in reads) in row["comment"]
        assert row["comment"] in listing_text
        for r in reads:
            assert f"read R{r} (may close)" in rendered
            assert r in row["reads"]
            assert any(value.startswith(f"R{r}.") for value in ssa[pc]["reads"])
    return result


def test_reverse_order_and_scope_exit(compiler: Compiler) -> None:
    body = (
        "local x <close> = f(); if a then local y <close> = g(); "
        "if stop then return y end end return x"
    )
    assert check_closes(compiler, body) == [
        ("RETURN", (1, 0)),
        ("CLOSE", (1,)),
        ("RETURN", (0,)),
    ]


def test_iterator_registration_survives_back_edges(compiler: Compiler) -> None:
    register = 3 if compiler.version.startswith("5.4") else 2
    body = "for k in iterator() do if k then return k end end return 9"
    assert check_closes(compiler, body) == [("RETURN", (register,)), ("CLOSE", (register,))]


@pytest.mark.parametrize(
    "body",
    [
        "local z <close> = false return 4",
        "local z <close> = nil return 4",
        "for k in next,t do a(k) end",
        "goto done do local a <close> = open() end ::done:: return 2",
        "local x = f() return function() return x end",
        "local x = f() g(function() return x end) return h()",
    ],
)
def test_no_unreachable_or_capture_only_resources(compiler: Compiler, body: str) -> None:
    assert check_closes(compiler, body) == []
