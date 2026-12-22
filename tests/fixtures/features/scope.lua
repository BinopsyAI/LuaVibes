local log = {}
local function push(v) log[#log+1] = tostring(v) end
local f = {}
for i = 1, 4 do
  local n = i*10
  f[i] = function(x)
    n = n + x
    return n+i
  end
end
for _,fn in ipairs(f) do push(fn(1)) end
for i = #f,1,-1 do push(f[i](3)) end
local outer
do
  local a = 1
  local function one() a = a + 1 return a end
  outer = function() return one() + a end
end
do
  local a = 9
  push(outer())
  push(a)
end
local g = {}
for i, s in ipairs({"abc","def","ghi"}) do
  g[i] = function() return s .. i end
end
push(g[1]()) push(g[2]()) push(g[3]())
print(table.concat(log, "|"))
