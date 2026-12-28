"""Behavioral checks for generated code. Never use external chunks as the oracle."""

from __future__ import annotations

import pytest
from edge_programs import programs
from targets import ARTIFACTS, RELEASES
from validate import execute

from luavibes import decompile, load

CASES = programs()


@pytest.mark.parametrize("version", RELEASES)
@pytest.mark.parametrize("name", list(CASES))
def test_return_and_loop_shapes(version: str, name: str) -> None:
    base = ARTIFACTS / "x86_64" / version
    source = CASES[name]
    vm = [str(base / "lua"), "-"]
    reference = execute(vm, source, seconds=3)
    for strip in (False, True):
        compiler = [str(base / "luac"), *(["-s"] if strip else []), "-o", "-", "-"]
        binary = execute(compiler, source)[0]
        text = decompile(load(binary))
        back = execute(compiler, text.encode())[0]
        assert execute(vm, back, seconds=3) == reference
