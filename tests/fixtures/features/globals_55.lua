global print, pcall, error
global sample = 5
local function again()
  global sample = 7
end
local ok = pcall(again)
print(sample, ok)
error = function() print("replacement") end
local changed = pcall(again)
print(sample, changed)
