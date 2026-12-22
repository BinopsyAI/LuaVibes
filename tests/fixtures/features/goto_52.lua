local n, total = 0,0
::retry::
n = n + 1
if n == 2 then goto retry end
for i=1,6 do
  if i == 3 then goto skip end
  if n == 5 then goto done end
  total = total + i*n
  ::skip::
end
if n <= 5 then goto retry end
::done::
print(n, total)
