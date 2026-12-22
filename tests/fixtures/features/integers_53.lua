local data = {0x123456789abcdef, 0x7fffffffffffffff, 0x8000000000000000,
              -0x123456789abcdef, 2.0, -1.0, 65539, 1e+60}
for i,v in ipairs(data) do print(i, math.type(v), tostring(v)) end
local function bits(a, b)
  return (a >> 2), (a << 2), (2 << a), (a ~ b), ~b, (a | 32), (a & b), (b // 3)
end
print(bits(7, 90210))
