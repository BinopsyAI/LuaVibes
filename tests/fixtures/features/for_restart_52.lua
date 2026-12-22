local n = 0
::restart::
for i = 1, 2 do
  n = n + 1
  if n < 3 then goto restart end
  print(i, n)
end
::restart_generic::
for j, v in ipairs({8, 9}) do
  n = n + 1
  if n < 6 then goto restart_generic end
  print(j, v, n)
end
