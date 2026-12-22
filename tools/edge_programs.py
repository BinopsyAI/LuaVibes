"""Small self-contained programs for unusually shaped control flow and register frames."""

from __future__ import annotations

NESTED_EXITS = b"""
local function nested(n)
  local turn, total = 0, 0
  while turn < n do
    turn = turn + 1
    if turn % 2 == 0 then
      total = total + 5
    else
      local k = 0
      while true do
        k = k + 1
        if k <= 2 then
          if k > 1 then total = total + 3 else total = total - 2 end
        elseif k < 5 then
          total = total + turn
        elseif turn == 3 then
          total = total + 2
          break
        else
          total = total + 4
          break
        end
      end
    end
  end
  return total
end
for n = 1,9 do print(nested(n)) end
"""

EARLY_RETURN = b"""
local function relay(...) return select("#", ...), ... end
local function wrap(flag,...)
  if flag == 1 then return relay("early",...) end
  if flag == 2 then return "bar",relay(...) end
  local function captured() return flag end
  return relay(captured(),...)
end
for n = 1,3 do print(wrap(n,"left",nil,"right",nil)) end
"""

NIL_FIELDS = b"""
local t = {empty=nil, index=2, value=3}
local u = {}
u.field = nil
u.live = 4
print(t.empty, t.index, t.value, u.field, u.live)
"""


def wide(count: int, vararg: bool) -> bytes:
    """Multiple assignment with nil holes and an observable producer count."""
    if not 2 <= count <= 195:
        raise ValueError("expected between 2 and 195 local destinations")
    params = ", ".join(f"x{i}" for i in range(count))
    values = ", ".join("nil" if i % 7 == 1 else str(i) for i in range(count))
    results = f"x0,x1,x{count - 2},x{count - 1}"
    if vararg:
        return f"local function f(...) local {params} = ... return {results} end print(f({values}))".encode()
    return (
        f"local calls=0 local function f() calls=calls+1 return {values} end "
        f"local {params}=f() print(calls,{results})"
    ).encode()


def frame_limits() -> bytes:
    """Maximal parameter count and long, shallow arithmetic chains."""
    params = ",".join(f"p{i}" for i in range(200))
    chain = "+1-2" * 220
    return (
        f"local function f({params}) return p0 + 1, p199 end\nlocal x=3\nprint(x{chain}, f(2))\n"
    ).encode()


def programs() -> dict[str, bytes]:
    cases = {"threaded_exit": NESTED_EXITS, "early_return": EARLY_RETURN, "nil_fields": NIL_FIELDS}
    cases["frame_limits"] = frame_limits()
    for n in (65, 156, 162, 185, 195):
        cases[f"return_{n}"] = wide(n, False)
        cases[f"vararg_{n}"] = wide(n, True)
    return cases
