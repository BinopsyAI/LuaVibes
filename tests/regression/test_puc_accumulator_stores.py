"""Private Lua 5.1 arithmetic operands and indices across short-circuit joins."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

CASES = [
    (
        "counters",
        """return function(s,t)
 local fmt='(%d+):(%d+):(%d+)'
 local one,two,three=string.match(s,fmt)
 t.one=t.one+(tonumber(one) or 0)
 t.two=t.two+(tonumber(two) or 0)
 t.three=t.three+(tonumber(three) or 0)
end""",
        """
local t={one=1,two=2,three=3}
make()('4:3:6',t)
make()('no match',t)
assert(t.one==5 and t.two==5 and t.three==9)
""",
    ),
    (
        "index",
        """local index=...
return function(t,a,b)
 local k=index(a,b)
 t[k]=(t[k] or 0)+1
end""",
        """
local t,n={x=false},0
local function index(a,b) n=n+1;assert(a==3 and b==5);return 'x' end
local f=make(index)
f(t,3,5)
f(t,3,5)
assert(t.x==2 and n==2)
""",
    ),
    (
        "lookup_order",
        """return function(t,k,a)
 t[k]=(t[k]or 0)+(read(a)or 0)
end""",
        """
local trace={}
local t=setmetatable({},{
 __index=function(_,k)trace[#trace+1]='get'..k; return 3 end,
 __newindex=function(_,k,x)trace[#trace+1]='set'..k; assert(x==8) end
})
function read(x) trace[#trace+1]='rhs';return x,17 end
make()(t,'n',5)
assert(table.concat(trace,',')=='getn,rhs,setn')
""",
    ),
    (
        "side_effecting_key",
        """return function(t,k,a)
 t[read(k)]=t[k]+(read(a)or 0)
 return t
end""",
        """
local log={}
function read(x) log[#log+1]=x;return x end
local t={n=3}
assert(make()(t,'n',5)==t and t.n==8)
assert(log[1]=='n' and log[2]==5 and #log==2)
""",
    ),
    (
        "new_receiver",
        """return function(t,k,a)
 local function save(new) t=new end
 t[k]=t[k]+(read(save,a)or 0)
 return t
end""",
        """
local a,b={n=5},{n=7}
function read(change,x) change(b);return x end
assert(make()(a,'n',3)==b)
assert(a.n==5 and b.n==8)
""",
    ),
    (
        "new_key",
        """return function(t,k,a)
 local function update(new) k=new end
 t[k]=t[k]+(read(update,a)or 0)
 return k
end""",
        """
local a={n=5}
function read(change,x) change('z');return x end
assert(make()(a,'n',3)=='z')
assert(a.n==5 and a.z==8)
""",
    ),
    (
        "saved_operand",
        """return function(t,k,a)
 local n=t[k]or 0
 t[k]=n+(read(a)or 0)
 return n
end""",
        """
function read(x)return x end
local t={n=3}
assert(make()(t,'n',7)==3 and t.n==10)
""",
    ),
    (
        "repeated_append",
        """return function(n)
 local t={}
 t[#t+1]={title=get('a'),tag=n or 'none'}
 t[#t+1]={title=get('b'),tag=n or 'none'}
 return t
end""",
        """
local n=0
function get(x) n=n+1; return x..n end
local f=make()
local a,b=f(false),f('b')
assert(a[1].title=='a1' and a[2].title=='b2' and a[1].tag=='none')
assert(b[2].title=='b4' and b[1].tag=='b' and n==4)
""",
    ),
    (
        "append_after_rebind",
        """return function(t,k,a)
 local function save(new) t=new end
 t[#t+1]={a=read(save,a),k=k or 2}
 return t
end""",
        """
local a,b={1,2},{}
function read(change,x) change(b);return x end
assert(make()(a,false,7)==b)
assert(a[3]==nil and b[1]==nil and b[3].k==2 and b[3].a==7)
""",
    ),
    (
        "saved_index_and_value",
        """return function(t,k,a)
 local key=#t+1
 local record={a=read(a),k=k or 2}
 t[key]=record
 return key,record
end""",
        """
function read(x) return x end
local t={false}
local k,r=make()(t,nil,9)
assert(k==2 and r==t[2] and r.a==9 and r.k==2)
""",
    ),
]


@pytest.mark.parametrize("profile", ["5.1.5", "lnum32", "lnum32-float", "lnum64"])
@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize(
    "source,driver", [(s, d) for _, s, d in CASES], ids=[k for k, _, _ in CASES]
)
def test_store_operands(profile, mode, source, driver):
    cc = Compiler("puc" if profile == "5.1.5" else "lnum", profile, mode)
    cc.provenance()
    original = cc.compile(source)
    rebuilt = reconstruct(original, strict=True)
    assert grade(cc, original, rebuilt) == "exact", rebuilt.source
    for body in {source, rebuilt.source}:
        text = f"local function make(...)\n{body}\nend\n{driver}\n"
        assert execute(runtime(cc), text.encode()) == (b"", b"")
