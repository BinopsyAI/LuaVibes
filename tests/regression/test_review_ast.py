"""Keep generated expressions within each original Lua parser's limits."""

from __future__ import annotations

import pytest
from build_dialects import NATIVE_JIT, OUT
from check_dialects import check_jit
from targets import RELEASES
from test_review import compare

LONG_CHAINS = f"""
local x = 1
local y = x{"+1-2" * 550}
local a = {"- " * 145}x
local b = {"x^" * 145}x
local t = {{}}
t.x = t
print(y, a, b, t{".x" * 1050} == t)
print(x{"+1" * 1500}, y{"-1" * 1500})
"""

GROUPING = """
local x = 2
print(x - (x - 5), x / (x / 4), x + 3 * 5, (x + 3) * 5)
print((x^2)^3, x^2^3, (-x)^2, -x^2, 2^-x^2, - -x)
local t = {}
print("before"); (function() return t end)().x = 42
print(t.x)
"""


@pytest.mark.parametrize("version", RELEASES)
def test_expression_chains_and_grouping(version: str) -> None:
    compare(version, LONG_CHAINS + GROUPING)


@pytest.mark.parametrize("kind", NATIVE_JIT)
def test_jit_expression_chains_and_grouping(kind: str) -> None:
    if not (OUT / kind / "luajit").is_file():
        pytest.skip("Optional pinned LuaJIT compiler is unavailable")
    assert check_jit(kind, (LONG_CHAINS + GROUPING).encode()) == 2
