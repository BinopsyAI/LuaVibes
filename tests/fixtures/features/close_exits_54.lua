local function guard(tag)
  return setmetatable({}, { __close = function() print("close", tag) end })
end

local function bounded(n)
  local outer <close> = guard("outer")
  for i = 1, n do return i end
  for k, v in ipairs({}) do return v end
  print("after empty loop")
end
print(bounded(0))
print(bounded(1))

local n = 0
::again::
n = n + 1
local inner <close> = guard(n)
if n < 2 then goto again end
print("body")
