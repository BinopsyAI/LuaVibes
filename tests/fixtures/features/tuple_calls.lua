local x = 7
local function id(v) return v end
local function swap(a,b,c)
  a,b,c = id(c),id(a),id(b)
  return a,b,c
end
local function var(...)
  local function pick(i,...) return select(i, ...) end
  return (pick(1,...)),x,(...),pick(2,...)
end
local function p(...) print(select("#",...), ...) end
p(swap("x","y","z"))
p(var("a","b",nil,"d"))
p(var(1,nil))
p(var())
