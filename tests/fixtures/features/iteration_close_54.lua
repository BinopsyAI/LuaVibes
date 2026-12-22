local events = {}
local function record(label)
  return setmetatable({id=label}, {__close=function(o) events[#events+1]=o.id end})
end
local function next_int(stop,i)
  i=i+1
  if i<=stop then return i,i*i end
end
local function values(n)
  return next_int, n, 0, record("closed")
end
for i,v in values(4) do
  local item <close> = record(i)
  if i==3 then break end
  events[#events+1]=v
end
print(table.concat(events,","))
