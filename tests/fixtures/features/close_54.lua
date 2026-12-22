local events = {}
local function new(tag)
  return setmetatable({tag=tag}, {__close=function(self, err)
    events[#events+1] = self.tag .. (err and "!" or ".")
  end})
end
local function use(flag)
  local outer <close> = new("outer")
  do
    local inner <close> = new("inner")
    if flag then return 42 end
  end
  for i=1,4 do
    local obj <close> = new("item"..i)
    if i == 2 then break end
  end
  events[#events+1] = "body"
  return "ok"
end
local function fail()
  local guard <close> = new("failed")
  error("bad",0)
end
print(use(true),use(false),pcall(fail))
print(table.concat(events,","))
