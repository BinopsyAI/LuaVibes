local function decide(a,b,c)
  return (a and b or c), (not (a and b)), (not (b or c)),
         (a or b) and c, a and (b or c), not (a or b and c)
end
local all = {false, true, 0, "x"}
for _,a in ipairs(all) do
  for _,b in ipairs(all) do
    for _,c in ipairs(all) do
      print(decide(a,b,c))
    end
  end
end
local s = 0
for i=1,5 do
  local n = i
  repeat
    if n % 3 == 0 then break end
    n = n - 1
    s = s + 1
  until n <= 0 or s >= 13
end
print(s)
