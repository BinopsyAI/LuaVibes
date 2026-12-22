local t = {1, 3}
t[1] = 4
print(t[1], t[2])

local function overwrite(key)
  local a = {10, 20, 30}
  a[key] = 42
  return a[1], a[2], a[3]
end
print(overwrite(2))

local state = {}
local show = print;
(function() return state end)().value = 42
show(state.value)
