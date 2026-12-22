-- In 5.1 each break can jump directly to the outer test, bypassing its JMP.
local function nested(limit)
  local turn, total = 0, 0
  while turn < limit and total < 500 do
    turn = turn + 1
    if turn == 8 then break end
    local j = 0
    while true do
      j = j + 1
      if j > turn then break end
      total = total + turn * j
      if total % 5 == 3 then break end
    end
  end
  return total, turn
end
print(nested(0))
print(nested(4))
print(nested(10))
