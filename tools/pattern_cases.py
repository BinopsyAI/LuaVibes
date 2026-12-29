"""Independent evaluation programs. These inputs never contribute to rule mining."""

from __future__ import annotations

import json
from collections.abc import Iterator

from pattern_compilers import Compiler
from targets import ROOT

FIXTURES = ROOT / "tests/fixtures/compiler-patterns.json"

# These are parse-only examples. No file, including a generated chunk, is ever run.
SNAPSHOTS = {
    "jit-helper": ("luajit/luajit-v2.1/x86_64/strip", "return {First(), [key]=Second(), Last()}"),
    "puc-helper": (
        "puc/5.1.5/x86_64/strip",
        "return {[index()]=mark('first'), take and mark('yes') or mark('no'), tail('last')}",
    ),
    **{
        f"method-{kind}": (
            f"luajit/{kind}/x86_64/strip",
            "return Build():render(Input()):finish(...)",
        )
        for kind in ("luajit-v2.0", "luajit-fr1", "luajit-v2.1")
    },
    "explicit-receiver": ("luajit/luajit-v2.1/x86_64/strip", "local t=... return t.render(t, ...)"),
    "mixed-50": ("legacy/5.0.3/x86_64/strip", "return {First(), tag=2, Last()}"),
    "mixed-51": ("puc/5.1.5/x86_64/strip", "return {First(), tag=2, Last()}"),
    "mixed-54": ("puc/5.4.9/x86_64/strip", "return {First(), tag=2, Last()}"),
    "mixed-luau": ("luau/luau-14/x86_64/O1g0c0", "return {First(), tag=2, Last()}"),
    "mixed-jit": ("luajit/luajit-v2.1/x86_64/strip", "return {First(), tag=2, Last()}"),
    "open-jit": ("luajit/luajit-fr1/x86_64/strip", "return {nil, First(), 7, Next(), ...}"),
    "closed-jit": ("luajit/luajit-v2.0/x86_64/strip", "return {First(), (Last())}"),
    "number32": ("float32/5.4.9/x86_64/strip", "return 16777217.0"),
    "numeric32-op": ("float32/5.2.4/x86_64/strip", "return Start()>Finish()"),
    "number64": ("puc/5.4.9/x86_64/strip", "return 16777217.0"),
    "early": ("legacy/2.4/x86/plain", "local x,y=Unit,17\nTotal=x*y"),
    "shared": ("legacy/2.5/x86_64/plain", "Total=7*9"),
    "stack": ("legacy/3.1/x86_64/plain", 'Total=Amounts["first"]'),
    "stack-text": ("legacy/3.2.1/x86_64/plain", 'Total=Amounts["first"]'),
    "stack-native": ("legacy/3.2.2/x86_64/native", 'Total=Amounts["first"]'),
    "negative": ("legacy/4.0.1/x86_64/strip", "Balance=Price-14"),
    "entry": ("legacy/5.0.3/x86_64/strip", "return Amount()>17"),
    "comparison": ("puc/5.1.5/x86_64/strip", "return Start()>Finish()"),
    "patch": ("puc/5.1.1/x86_64/strip", "return Amount()>17"),
    "left": ("puc/5.2.4/x86_64/strip", "return 17<Amount()"),
    "right": ("puc/5.2.4/x86_64/strip", "return Amount()>17"),
    "keep": ("puc/5.3.6/x86_64/strip", "local x,y=Unit,17\nreturn x*y"),
    "debug": ("puc/5.3.6/x86_64/debug", "local x,y=Unit,17\nreturn x*y"),
    "folded": ("puc/5.4.9/x86_64/strip", "return 17+25"),
    "float": ("puc/5.4.9/x86_64/strip", "return 42.0"),
    "unknown": ("puc/5.4.9/x86_64/strip", "return 718"),
    "instant": ("puc/5.4.9/x86_64/strip", "return Level-14"),
    "opposite": ("puc/5.4.9/x86_64/strip", "return Level+(-14)"),
    "shift": ("puc/5.5.1/x86_64/strip", "return Mask<<9"),
    "shift-negative": ("puc/5.5.1/x86_64/strip", "return Mask>>(-9)"),
    "nested": ("puc/5.5.1/x86_64/strip", "return function() return Begin()>=EndTime() end"),
    "effect": ("puc/5.5.1/x86_64/strip", "return Weight+Increase()"),
    "branch": ("puc/5.4.9/x86_64/strip", "local x=Rate\nif Cheap then x=Other end\nreturn x+8"),
    "arity": ("puc/5.4.4/x86_64/strip", "local x = Lookup()\nreturn x"),
    "tail": ("puc/5.4.4/x86_64/strip", "return Lookup()"),
    "lnum32": ("lnum/lnum32/x86_64/strip", "return Start()>Finish()"),
    "lnum64": ("lnum/lnum64/x86_64/strip", "return Start()>Finish()"),
    "compact": ("compact/5.4.9/x86_64/strip", "return Start()>Finish()"),
    "jit20": ("luajit/luajit-v2.0/x86_64/strip", "return Start()>Finish()"),
    "fr1": ("luajit/luajit-fr1/x86_64/strip", "return Start()>Finish()"),
    "fr2": ("luajit/luajit-v2.1/x86_64/strip", "return Start()>Finish()"),
    "luau": ("luau/luau-1/x86_64/O1g0c0", "return Start()>Finish()"),
    "brackets": ("luau/luau-14/x86_64/O1g0c0", 'return Amounts["first"]'),
    "copy": ("luau/luau-14/x86_64/O2g0c0", "local n=Unit\nreturn function() return n end"),
    "captured": (
        "luau/luau-14/x86_64/O2g0c0",
        "local n=Unit\nreturn function() n=n+2 return n end",
    ),
    "reuse": (
        "luau/luau-14/x86_64/O1g0c0",
        "local get\ndo local x=Data get=function() return x end end\nlocal nextValue=Next\nreturn get,nextValue",
    ),
    "experimental": ("luau/luau-100/x86_64/O1g0c0", "return math.abs(Offset)"),
}


def snapshots(matrix: dict[str, Compiler]) -> bytes:
    output = {}
    for name, (build, source) in SNAPSHOTS.items():
        compiler = matrix[build]
        compiler.provenance()
        output[name] = dict(producer=build, source=source, hex=compiler.dump(source).hex())
    return (json.dumps(output, indent=2, sort_keys=True) + "\n").encode()


def independent(c: Compiler) -> Iterator[tuple[str, str]]:
    legacy = c.family == "legacy" and c.version < "5"
    final = "Total = " if legacy else "return "
    for name, stmt in {
        "snapshot": "local cost=Rate\n@cost + Reprice()",
        "adjust": "local speed,step=Velocity,17\n@speed-step",
        "two-calls": "@ReadFirst() >= ReadLast()",
        "set": "local low,high=Lower(),Upper()\n@low < high",
        "literal": "@9 * 7",
        "fields": '@Messages["primary"]',
        "flip": "@GetWeight() > 73",
        "fold": "local a,b=17,29\n@a*b",
        "unary": "local operand=Signal\n@-operand",
        "pair": "@Factor * Coefficient",
        "before": "@Amount + Reprice()",
        "effectful": "@Subtotal() - Discount()",
        "nested": "function Ratio() local score = Grade\nreturn score / 17 end",
        "negative": "@Level + (-19)",
        "alias": "local temp=Get()\n@temp",
        "honor-key": "@Grid[Entry]",
        "order": "@64 < GetWeight()",
        "reuse": "local node=Value\nif Flag then node=Override end\n@node+7",
    }.items():
        yield name, stmt.replace("@", final)
    if legacy:
        return
    yield "rebase", "local pad=Begin()\nlocal size=Width\nreturn pad,size * 113"
    yield (
        "two-closures",
        "return function() return Start() > Finish() end, function() return Mass / Force end",
    )
    yield "scope", "local amount=Price\nreturn function() return amount end"
    yield "mutable", "local line=Record\nreturn function() line = Replace(line) return line end"
    yield "mixed-fields", "return {Open(), label=Name(), 2, Read()}"
    yield "methods", "return Builder():open(First()):close(Last())"
    yield "metacall", "return Read:fetch(12), Next:fetch(19)"
    if c.version >= "5.1" or c.family != "legacy":
        yield "vararg", "local value = ...\nreturn value - 93"
        yield "arity", "local function relay(...) return (...),... end\nreturn relay(Input())"
    if c.family in ("puc", "target", "compact", "float32") and c.version >= "5.3":
        yield "large-shift", "return Word << 19"
        yield "opposite-shift", "return Word >> (-19)"
        yield "wide", "local field=Flags\nreturn field & 0x1001"


# All runtime comparisons are restricted to this short, local text corpus.
# No command line file or compiler input can supply executable behavior.
def behaviors(c: Compiler) -> Iterator[tuple[str, str]]:
    yield (
        "order",
        """Price=27
function Reprice() print("right") Price=400 return 9 end
print(Price + Reprice(), Price)
""",
    )
    yield (
        "both",
        """function Open() print("open") return 7,8 end
function Close() print("close") return 3,4 end
print(Open() > Close())
print(Open() >= Close())
print(Open() - Close())
""",
    )
    yield (
        "read",
        """Amount=6
Count=9
local x,y=Amount,14
print(x*y,Amount+Count)
""",
    )
    yield (
        "key",
        """Box={first=8}
print(Box["first"],Box.first,7*9)
""",
    )
    yield (
        "short",
        """function Trigger() print("called") return 1 end
Empty=nil
print(Empty and Trigger() or 29)
""",
    )
    if c.family == "legacy" and c.version < "5":
        return
    yield (
        "mixed-fields",
        """function Trace(id) print(id) return id,nil,id+1 end
local row={Trace(1),label=Trace(2),3,Trace(4)}
print(row[1],row.label,row[2],row[3],row[4],row[5])
""",
    )
    yield (
        "saved",
        """Input=14
function Change() Input=42 return 7 end
local saved=Input
print(saved + Change(),Input)
""",
    )
    yield (
        "mutable",
        """local x=57
local function change() x=500 return 2 end
local function read() local snapshot=x return snapshot+change() end
print(read(),x)
""",
    )
    yield (
        "values",
        """local function read() return 3,nil,5,nil end
local function one() local saved=read() return saved end
print(one(),read())
""",
    )
    yield (
        "nan",
        """function First() print(1) return 0/0 end
function Last() print(2) return 4 end
print(First()>Last(),First()>=Last(),not(First()<Last()))
""",
    )
    yield (
        "capture",
        """Base=19
local function make(n) return function() return n end end
local a=make(Base)
Base=91
local b=make(Base)
print(a(),b())
""",
    )
    yield (
        "shadow",
        """local a,b
do local n=13 a=function() return n end end
do local m=41 b=function() return m end end
print(a(),b())
""",
    )
    if c.version >= "5.1" or c.family != "legacy":
        yield (
            "events",
            """local tags = {
  __lt=function(a,b) print("lt",a.id,b.id) return a.id<b.id end,
  __le=function(a,b) print("le",a.id,b.id) return a.id<=b.id end,
  __add=function(a,b) print("add",a.id,b.id) return a.id+b.id end
}
local function new(n) return setmetatable({id=n},tags) end
function L() print("L") return new(4) end
function R() print("R") return new(7) end
print(L()>R(),L()>=R(),L()+R())
""",
        )
        yield (
            "count",
            """local function receive(...) local n=... return n*17 end
local function feed(...) return receive(...),select('#',...),... end
print(feed(5,nil,31,nil))
""",
        )
    if c.family in ("puc", "target", "compact", "float32") and c.version >= "5.3":
        yield (
            "companion",
            """local t={
 __add=function(a,b) print("add",type(a),type(b)) return 11 end,
 __sub=function(a,b) print("sub",type(a),type(b)) return 12 end,
 __shl=function(a,b) print("shl",type(a),type(b)) return 13 end,
 __shr=function(a,b) print("shr",type(a),type(b)) return 14 end
}
Value=setmetatable({},t)
print(Value-9,Value+(-9),9+Value,Value<<3,Value>>(-3),3<<Value)
""",
        )
    if c.revision:
        yield (
            "loop-values",
            """local getters={}
for i=1,5 do local n=i*3 getters[i]=function() return n end end
print(getters[1](),getters[5]())
""",
        )
