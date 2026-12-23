"""Luau-only lowering regressions. The VM receives local generated source, never user data."""

from __future__ import annotations

import pytest
from build_luau import PROFILES, TEST_VM, matches
from check_luau import compile_program, examples
from check_luau_behavior import PROGRAMS
from validate import execute

from luadec import load_luau, reconstruct, verify


@pytest.mark.parametrize("version", range(1, 15))
def test_luau_optimized_closure_and_maps(version: int) -> None:
    if not matches(PROFILES[version][0]):
        pytest.skip("optional Luau compiler not built")
    data, _ = compile_program(version, examples(version)["nested"], (2, 2, 1))
    c = load_luau(data)
    r = reconstruct(c, annotate=True)
    assert r.source_map
    protos = dict(c.main.walk())
    for row in r.source_map["lines"]:
        p = protos[row["function"]]
        if row["pc"] is not None:
            assert row["offset"] == p.code_offset + 4 * (row["pc"] - 1)
    assert verify(c, r, compiler=TEST_VM.parent / PROFILES[version][0] / "compile").passed


@pytest.mark.parametrize(
    "program",
    [
        "shadow",
        "cells",
        "inline",
        "captures",
        "pcall",
        "condition",
        "library",
        "recursive",
        "open",
        "state",
        "wide",
    ],
)
@pytest.mark.parametrize("settings", [(0, 0, 0), (2, 2, 1)])
def test_luau_behavior(program: str, settings: tuple[int, int, int]) -> None:
    if not matches("0.751") or not matches("0.751", runtime=True):
        pytest.skip("optional Luau tests not built")
    s = PROGRAMS[program].encode()
    c = load_luau(compile_program(14, s, settings)[0])
    r = reconstruct(c, annotate=True)
    assert execute([str(TEST_VM / "runtime")], s) == execute(
        [str(TEST_VM / "runtime")], r.source.encode()
    )


def test_protected_call_register_effects() -> None:
    from luadec import calls, listing

    if not matches("0.751"):
        pytest.skip("optional Luau compiler")
    c = load_luau(compile_program(14, b"local f,x=...;return pcall(f,x)", (1, 2, 0))[0])
    rows = listing(c)["functions"][0]["instructions"]
    fast = next(op for op in rows if op["name"] == "FASTPCALL")
    assert fast["reads"] == (3, 4) and fast["writes"] == (2, 3, 4)
    assert fast["fallback_pc"] == 8
    site = calls(c)["functions"][0]["sites"][0]
    assert site["kind"] == "protected" and site["register"] == 3
