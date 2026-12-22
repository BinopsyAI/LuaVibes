"""An assignment can snapshot its base or a computed key across a call."""

from __future__ import annotations

import pytest
from targets import RELEASES
from test_review import compare

PROGRAMS = [
    """
    local x={a=1}
    local old=x
    local function change() x={a=2};return 10 end
    x.a,x=change(),x
    print(x.a,old.a)
    """,
    """
    local t={a=1,b=2}
    local key="a"
    local function change() key="b"; return 10 end
    t[key],key=change(),key
    print(key,t.a,t.b)
    """,
    """
    local x={a=1}
    local old=x
    local function change() x={a=2};return 10 end
    local function update() x.a,x=change(),x end
    update()
    print(x.a,old.a)
    """,
    """
    local x = { a = 1 }
    local old=x
    local rhs=setmetatable({}, {__add=function() x={a=2};return 10 end})
    x.a,x=rhs+3,x
    print(x.a,old.a)
    """,
]


@pytest.mark.parametrize("version", RELEASES)
@pytest.mark.parametrize("source", PROGRAMS, ids=["base", "key", "upvalue", "metamethod"])
def test_assignment_captures_old_binding(version: str, source: str) -> None:
    compare(version, source)


@pytest.mark.parametrize("version", RELEASES)
@pytest.mark.parametrize("expression", ["y + f()", "y == f()", "y < f()", "y .. f()"])
def test_saved_operand_across_call(version: str, expression: str) -> None:
    compare(
        version,
        f"""
    local function run()
        local x = 1
        local function f() x = 10; return 10 end
        local y = x
        return {expression}
    end
    print(run())
    """,
    )


@pytest.mark.parametrize("version", RELEASES)
def test_saved_upvalue_across_index_call(version: str) -> None:
    compare(
        version,
        """
    local x = {1}
    local function f() x = {2}; return 1 end
    local function run()
      local y = x
      return y[f()]
    end
    print(run())
    """,
    )
