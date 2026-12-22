local function power(n)
  return (-3)^n, -3^n, (-3.5)^n, 3^-n, (-n)^2, -(n^2)
end
print(power(2))
print(power(3))
local function chain(a,b,c,d)
  return a-(b-c), a/(b/c), (a^b)^c, a^(b^c), (a..b)..(c..d)
end
print(chain(2,3,2,4))
