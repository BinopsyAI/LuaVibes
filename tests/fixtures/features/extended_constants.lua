-- Two adjacent loads reserve room for the explicit extended-constant test.
local prefix = "prefix"
local message = "extended"
local unused = "unused"
local function sub(x) return x - 300.25 end
print(prefix, message, sub(400))
