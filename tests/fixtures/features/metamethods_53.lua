local function binary(tag)
  return function(a,b)
    return tag .. ":" .. tostring(a) .. ":" .. tostring(b)
  end
end
local meta = {__tostring=function() return "x" end, __add=binary("add"),
  __sub=binary("sub"), __mul=binary("mul"), __shl=binary("shl"),
  __shr=binary("shr"), __band=binary("and"), __bor=binary("or"),
  __bxor=binary("xor"), __le=function() return false end, __lt=function() return false end}
local x=setmetatable({},meta)
print(x+2,2+x,2-x,x-2,x-300.25,3*x,x*3)
print(x<<3,x>>2,2<<x,3>>x,1|x,7&x,2~x)
print(x<3, x>=3, not(x<=4), 4>x, 4<=x)
