"""Small, local stack-language programs for matching historical compiler and VM pairs."""

from collections.abc import Iterator


def more_stack(version: str) -> Iterator[tuple[str, bytes]]:
    common = {
        "boolean_names": """true=41
false=73
function choose(a)
    local r
    if a then r=true else r=false end
    return r
end
print(choose(1),choose(nil))
""",
        "ordered": """function mark(x) print(x) return x end
local a,b=mark(1),mark(2)
a,b=mark(b),mark(a)
print(a,b)
""",
        "multi": """function f(x) return x, x+1, nil, x+3 end
function relay(x) return 8,f(x) end
local a,b,c,d,e=relay(3)
print(a,b,c,d,e)
""",
        "adjust": """local a,b,c,d=5,6
print(a,b,c,d)
a,b=1,2,3,4
print(a,b)
""",
        "nested": """local a,b=0,0
while a<4 do
    local j=0
    while j<3 do
        b=b+a*j
        j=j+1
    end
    a=a+1
end
print(a,b)
""",
        "logical": """function mark(x) print(x) return x end
local x,y=1,nil
print(mark(x) and mark(2) or mark(3), mark(y) or mark(x))
print(not y,not x,x~=y,x==y)
""",
        "relations": """function f(x,y)
    print(x<y,x<=y,x>y,x>=y,x==y,x~=y)
end
f(1,2)
f(3,3)
f(5,-1)
""",
        "arithmetic": """local x,y=7,2
print(x+y,x-y,x*y,x/y,x^y,-x,x*-y,1-(-y))
""",
        "chain": """local t={a={b={x=5}}}
local k="x"
t.a.b[k]=t.a.b[k]+4
print(t.a.b.x)
""",
        "snapshot": """local t={1,2,3}
local i=1
t[i],i=7,3
print(i,t[1],t[2],t[3])
i,t[i]=2,9
print(i,t[1],t[2],t[3])
""",
        "mixed": """local t={1,2,3; a=4,b=5}
print(t[2],t.a,t.b)
""",
        "self": """t={x=7}
function t:plus(n) return self.x+n end
print(t:plus(3))
""",
        "tail": """function sub(x,y) return x-y,x+y end
function f(x) return sub(x,3) end
local x,y=f(9)
print(x,y)
""",
        "gates": """local n=0
while n<4 and n~=3 do
    print(n)
    n=n+1
end
print(n)
""",
        "alternate": """function f(x)
    if x<0 then return -1 elseif x==0 then return 0 else return 1 end
end
print(f(-2),f(0),f(3))
""",
        "keys": """function key(x) print(x) return x end
local a={x=key(1),y=key(2),z=key(3)}
print(a.x,a.y,a.z)
""",
        "concat": """local x,y,z="a","b","c"
print(x..y..z,x..(y..z),(x..y)..z)
""",
        "large_list": "local t={"
        + ",".join(str(k) for k in range(1, 136))
        + "}\nprint(t[1],t[40],t[41],t[62],t[63],t[64],t[65],t[135])\n",
        "debug_lines": """function f(
x,
y
)
    local v=x+y
    return v
end
print(f(3,7))
""",
        "bool_loop": """local i=0
repeat i=i+1 until i>=5 or i==3
print(i)
""",
        "high_keys": "local t={"
        + ",".join("key" + str(i) + "=" + str(i) for i in range(1, 76))
        + "}\nprint(t.key1,t.key31,t.key32,t.key33,t.key75)\n",
        "strings": r"""print("hello", "one\ntwo", "a\tb", "c\\d", "e\"f")
""",
        "multi_store": """local a,b={},{}
a.x,b.y,a.z=2,3,4
print(a.x,b.y,a.z)
""",
        "drop": """function f(x) print(x) return x+1 end
local x=f(5),f(7)
print(x)
""",
    }
    if version >= "3.0":
        common["vararg_pair"] = """function f(x,...) return arg.n,x,arg[1],arg[2] end
local a,b,c,d=f(2,5,nil,9)
print(a,b,c,d)
"""
        common["calculated"] = """local x=3
local t={[x]=7,[x+1]=8,["ok"]=9}
print(t[3],t[4],t.ok)
"""
    if version >= "3.1":
        common.update(
            {
                "capture_value": """local x=3
local f=function(y) return %x+y end
x=9
print(f(4),x)
""",
                "capture_two": """function make(a,b)
    local x=11
    return function(y) return %a*y+%b+%x end
end
local f=make(2,3)
local g=make(3,9)
print(f(4),g(5))
""",
                "capture_loop": """local a={}
local i=1
while i<=4 do
    local value=2*i
    a[i]=function() return %value end
    i=i+1
end
print(a[1](),a[3](),a[4]())
""",
                "forward_capture": """function f(x)
    return function(y)
        local z=%x+y
        return function(q) return %z*q end
    end
end
print(f(2)(3)(4))
""",
                "empty": """local f=function() end
print(5)
f()
""",
                "shadow": """local x=3
do local x=7 print(x) end
print(x)
""",
                "global_capture": """g=4
local f=function(x) return %g+x end
g=99
print(f(1),g)
""",
                "method_value": """local t={x=5}
t.sum=function(self,b) return self.x+b end
print(t:sum(4))
""",
                "binary": r"""print("a\000b\255x\001","x\b\f\v")
""",
                "mixed_reverse": "local a={x=7,y=8; 11,22,33}\nprint(a.x,a.y,a[1],a[3])\n",
            }
        )
    if version >= "4":
        common.update(
            {
                "breaks": """local total=0
for i=1,8 do
    if i>3 then break end
    total=total+i
end
print(total)
""",
                "descending": """local s=0
for i=9,0,-2 do s=s+i end
print(s)
""",
                "zero": """local x=9
for i=3,2 do x=0 end
for k,v in {} do x=0 end
print(x)
""",
                "table_loop": """local t={a=1,b=2,c=3}
local s=0
for k,v in t do s=s+v end
print(s)
""",
                "for_cells": """local f={}
for i=1,3 do f[i]=function() return %i end end
print(f[1](),f[2](),f[3]())
""",
                "open_args": """function produce() return 1,nil,3 end
function pull(...) print(arg.n,arg[1],arg[2],arg[3]) return arg.n end
print(pull(produce()))
""",
                "for_nested": """local n=0
for i=1,3 do
    for k,v in {2,3,5} do n=n+i*v end
end
print(n)
""",
            }
        )
    for name, text in common.items():
        yield name, text.encode()
