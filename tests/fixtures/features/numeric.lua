-- Wire layout and byte strings.
local values = {0, -12.5, 1234567890, -1073741824, 1.25e-21, 3.125e+18, -0.0}
for i = 1, #values do
  print(i, string.format("%.16g", values[i]))
end
local text = "abc\000z\255\001\128"
local function shared() return text, "abc\000z\255\001\128" end
local a,b = shared()
print(#a,#b,a == b,string.byte(b,1,#b))
