-- Adapted for deterministic testing, excluding elapsed time.

function fib(n)
  N = N + 1
  if n < 2 then
    return n
  else
    return fib(n - 1) + fib(n - 2)
  end
end
function cache(f)
  local c = {}
  return function(x)
    local y = c[x]
    if not y then
      y = f(x)
      c[x] = y
    end
    return y
  end
end
function test(s, f)
  N = 0
  
  local v = f(n)
  
  print(s, n, v, N)
end
n = 12
n = tonumber(n)
print("", "n", "value", "evals")
test("plain", fib)
fib = cache(fib)
test("cached", fib)
