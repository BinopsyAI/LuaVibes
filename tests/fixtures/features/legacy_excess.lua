local function iter(state, i)
  if i < 3 then return i + 1 end
end
local function extra()
  print("extra")
end
for x in iter, true, 0, extra() do
  local snapshot = x
  local function read() return x, snapshot end
  print(read())
end
