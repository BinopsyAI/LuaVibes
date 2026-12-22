-- The last MOVE in the else block reads a, which is also live on the outgoing edge.
local function swap_or_set(a, b, gate)
  if gate then
    b = a
  else
    a = b
    b = a
  end
  return a,b
end
print(swap_or_set(1,2,true))
print(swap_or_set(1,2,false))
local function decide(a,b,c,d)
  local i=0
  repeat
    i=i+1
    if a and b then
      if i ~= 1 then c = not c else break end
    else
      break
    end
    if b then d = not d else b=c end
  until i>=4 or ((d or (a and b)) and not c and (b or (a ~= c)))
  return a,b,c,d
end
print(decide(false,true,true,false))
print(decide(true,true,false,true))
