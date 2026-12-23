"""Small Lua 5.0 programs used to check every opcode and visible side effect."""

from collections.abc import Iterator

EXPRESSIONS = (
    "i<3",
    "true",
    "false",
    "i==0 or i==1",
    "i<3 and i~=1",
    "test(i) and i<4",
    "(i==0 or i==1) and i<3",
    "test(i) and test(i+1)",
    "test(i) or test(i-1)",
    "test(i) and (test(i-1) or test(i+1))",
    "(test(i) and test(i+1)) or (i==1 and test(i-1))",
)
PROGRAMS = {
    "continue_to_guard": """local i=0
while (i or 0)<3 do
    i=i+1
    if i==1 or i==2 then print(1) else print(2) end
end
print(i)""",
    "arithmetic": "local x,y=6,2;print(-x,x/y,x^y)",
    "recursive": "local function f(n) if n<1 then return 1 end return n*f(n-1) end print(f(5))",
    "mutating": "local x=1;local function f(v) x=x+v;return x end; print(f(3),f(7))",
    "holes": "function f(x,...) print(x,arg.n,arg[1],arg[2]); return arg.n end;print(f(2,3,nil,4))",
    "open": "function f() return 2,nil,3 end;local a={1,f()};print(a[1],a[2],a[3],a[4])",
    "capture": "local v={};for i=1,3 do v[i]=function()return i end end print(v[1](),v[2](),v[3]())",
    "capture_break": """local v={}
for i=1,5 do
  v[i]=function()return i end
  if i==3 then break end
end
print(v[1](),v[2](),v[3]())""",
    "pairs": "local s=0;for k,v in pairs({1,2,3})do s=s+v end; print(s)",
    "keys": "local s=0;for k in pairs({2,3,4})do s=s+k end; print(s)",
    "method": "local t={};function t:foo(x)return self.i+x end;t.i=2;print(t:foo(5))",
    "nested": "local s=0;for i=1,3 do for j=3,1,-1 do s=s+i*j end end;print(s)",
    "cells": """local function f()
  local x=5
  return function()x=x-1; return x end
end
local a,b=f(),f()
print(a(),b(),a())""",
    "parallel": "local a,b=true,false; a,b=b,a;print(a,b)",
    "logical": "local a,b=nil,0;local c=a or (b and 5); print(a,b,c)",
    "nested_while": "local a=0;while a<4 do local i=0;while i<3 do i=i+1 end a=a+i end print(a)",
    "negative_step": "local s=0;for i=3,1,-1 do if i==2 then break end s=s+i end print(s)",
    "generic_capture": """local t={}
for k,v in pairs({1,2,3}) do t[k]=function() return v end end
print(t[1](),t[2](),t[3]())""",
    "generic_break": """local t={}
for k,v in ipairs({1,2,3,4}) do
  t[k]=function() return v end
  if k==3 then break end
end
print(t[1](),t[2](),t[3]())""",
    "reuse": """local x=1
do local x=2; f=function() return x end end
do local x=3; g=function() return x end end
print(x,f(),g())""",
    "inner_if": "local i=0;while i<3 do i=i+1; if i==2 then print(i) end end",
    "elseif": "local a,b=1,3; if a<b then print(1) elseif a==b then print(0) else print(2) end",
    "argument": "local v=10;local function use(f) return f(v) end; print(use(function(x) return v+x end))",
    "open_assignment": "function f() return 1,nil,3 end; a,b,c=f(); print(a,b,c)",
    "each": """local t={}
local v=0
for i=1,5 do local k=i;t[i]=function()return k end;v=v+t[i]() end
print(v,t[1]())""",
    "reuse_loop": """local t={}
do local x=7; t[4]=function() return x end end
for i=1,3 do t[i]=function() return i end end
do local x=8; t[5]=function() return x end end
print(t[1](),t[2](),t[3](),t[4](),t[5]())""",
    "multi": "function g() return 1,2,3 end; local a,b,c = g();print(a,b,c)",
    "mixed": "function g(k) print(k) return k end;local t={g(1),x=g(2),g(3)};print(t[1],t[2],t.x)",
    "pack": "function pack(...) return arg end;local t=pack(nil,3,nil);print(t.n,t[1],t[2],t[3])",
    "repeat_local": "local x=2;repeat local y=x+2;x=y until x>4;print(x)",
}


def more() -> Iterator[tuple[str, bytes]]:
    for name, program in PROGRAMS.items():
        yield name, (program + "\n").encode()
    for i, expr in enumerate(EXPRESSIONS):
        for j, body in enumerate(
            ["i=i+1; if i==5 then break end", "i=i+1;print(i);if i>3 then break end"]
        ):
            yield (
                f"while_{i}_{j}",
                (
                    "function test(x) print(x) return x<3 end\n"
                    f"local i=0;while {expr} do {body} end;print(i)\n"
                ).encode(),
            )
