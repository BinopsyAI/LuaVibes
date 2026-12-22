local log = {}
local function trace(x) log[#log+1]=x return x end
local methods = {run=function(self,x,y) return trace(x+y) end}
local obj = setmetatable({}, {__index=function(_,k) trace("field:"..k) return methods[k] end})
local function pick() trace("receiver") return obj end
local x,y = trace(1), trace(2)
x,y = trace(y), trace(x)
local value = pick():run(trace(4),trace(5))
local function branch(a,b,c)
  return a and trace(b) or trace(c)
end
print(branch(false,8,7), branch(true,6,5), x, y, value)
local t = {trace(1), name=trace("n"), [trace("k")]=trace("v"), trace(2)}
print(table.concat(log, ","), t.name, t.k)
