local function virtual(x, ...rest)
  return x, rest.n, rest[1], rest[3], ...
end
local function changed(...args)
  local v = args
  v[2] = 14
  return args.n, ...
end
print(virtual(2, "first", nil, "last"))
print(changed("foo", 8, nil, "last"))
