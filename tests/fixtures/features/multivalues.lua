local function three(prefix)
  return prefix, nil, "end", nil
end
local function report(...)
  print(select("#", ...), ...)
end
local function relay(...)
  return ...
end
local function last(x)
  return 4, (three("second")), relay(three(x))
end
local a,b,c,d,e = three(7)
report(a,b,c,d,e)
report(three(8), (three(9)), three(10))
report(last(11))
local list = {three(12), "x", relay(three(13))}
report(list[1], list[2], list[3], list[4], list[5], list[6])
local function test(o, ...)
  return o:run(3,...)
end
report(test({run=function(self,...) return 1, ... end},three(33)))
