local function validate(a, b, c)
  if a > 0 then
    if b > 0 then
      if c > 0 then
        return "all_positive"
      end
      return "c_bad"
    end
    return "b_bad"
  end
  return "a_bad"
end
print(validate(1,2,3),validate(0,2,3),validate(1,0,3),validate(1,2,0))
