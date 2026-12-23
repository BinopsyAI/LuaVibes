"""Structural verification must distinguish observable call and return protocols."""

from __future__ import annotations

import pytest
from pattern_compilers import Compiler, native_compilers

from luadec import compare_chunks, reconstruct, verify

PRODUCERS = [
    c
    for c in native_compilers()
    if (
        c.release
        in (
            "5.0.3",
            "5.1.5",
            "5.2.4",
            "5.3.6",
            "5.4.9",
            "5.5.1",
            "lnum32",
            "lnum64",
            "luajit-v2.0",
            "luajit-v2.1",
        )
        and c.mode == "strip"
    )
    or (c.revision in (1, 7, 8, 13, 14) and c.mode == "O1g0c0")
]


def checked(c: Compiler) -> None:
    try:
        c.provenance()
    except (OSError, ValueError) as exc:
        pytest.skip(f"optional compiler unavailable {exc}")


@pytest.mark.parametrize("c", PRODUCERS, ids=lambda c: c.name)
def test_iterator_and_return_loss(c: Compiler) -> None:
    checked(c)
    pairs = [
        ("for k in iter do end", "local fn=iter"),
        ("if x then return end return x", "return x"),
        ("return nil,F()", "return F()"),
        ("return nil,nil,F()", "return nil,F()"),
    ]
    if c.version != "5.0":
        pairs.append(("return nil,...", "return ..."))
    for original, altered in pairs:
        raw = c.compile(original)
        check = compare_chunks(raw, c.compile(altered))
        assert not check.passed, (c.name, original, check)
        assert compare_chunks(raw, c.compile(reconstruct(raw).source)).passed


@pytest.mark.parametrize("revision", [7, 8, 13, 14])
def test_template_or_extended_literal_changes(revision: int) -> None:
    c = next(c for c in PRODUCERS if c.revision == revision)
    checked(c)
    examples = [
        ("return {a=1}", "return {a=2}"),
        ("return {unit='hello'}", "return {unit='goodbye'}"),
        ("return {a=1}", "return {b=1}"),
    ]
    if revision == 8:
        examples.append(("return 1i", "return 2i"))
    for original, altered in examples:
        raw = c.compile(original)
        assert not compare_chunks(raw, c.compile(altered)).passed
        assert not verify(raw, altered, prefer_exact=True).passed
    source = c.compile("return {a=1,b=2}")
    assert compare_chunks(source, c.compile(reconstruct(source).source)).passed


@pytest.mark.parametrize("build", ["luajit-v2.0", "luajit-v2.1"])
@pytest.mark.parametrize(
    "text",
    [
        "if nil then return 1 end",
        "if false then A=B+C end return 32",
        "if false then return x+1 else return x end",
        "if false then f() end return 32",
        "local q=a and (b or c) or d return q",
    ],
)
def test_dead_arms_and_forward_skips(build: str, text: str) -> None:
    c = Compiler("luajit", build, "strip")
    checked(c)
    raw = c.compile(text)
    recovered = reconstruct(raw)
    assert compare_chunks(raw, c.compile(recovered.source)).passed
