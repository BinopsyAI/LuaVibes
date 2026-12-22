local function test(x)
  do return x + 1 end
  local function unreachable() return "preserve this closure" end
  print(unreachable())
end
print(test(4))
