function append_values() print("original") end
select_values = 42
select = nil

local function build(...)
  local function observe() append_values() end
  local t = {x = 1, print(44), flag = print(45), ...}
  observe()
  print(t[2], t[3], t[4], select_values)
end
build(3, nil, 4)
