local t,n={},0
while n < 4 do
  local x = n
  n = n+1
  t[n]=function() x=x+10 return x end
end
for i=1,4 do print(t[i](), t[i]()) end
local j = 0
repeat
  local y = j
  j = j+1
  t[j]=function() return y end
until j == 4
for i=1,4 do print(t[i]()) end
local nested = {}
for x=1,3 do
  local outer=x*2
  for y=1,3 do
    local z=x*y
    nested[#nested+1]=function() outer=outer+1 return x,y,z,outer end
  end
end
for _,f in ipairs(nested) do print(f()) end
