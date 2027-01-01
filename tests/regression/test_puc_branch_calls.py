"""The first call's result can be a temporary or a write into a lower local."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

CASES = [
    """return function(flag)
 if flag then local v=first() or second();report(v) else other() end
end""",
    """return function(flag)
 local v
 if flag then v=first() or second() else v=other() end
 return v
end""",
    """return function(flag)
 local v
 if flag then v=first();if not v then v=second()end else v=other() end
 return v
end""",
    """return function(flag)
 local v
 if flag then v=first(); v=v or second() else v=other() end
 return v
end""",
    """return function(flag)
 local v
 if flag then v=first();if v then v=second()end else v=other() end
 return v
end""",
    """return function(flag)
 local v
 if flag then v=first() and second() else v=other() end
 return v
end""",
]
DRIVER = """
local function run(fn,flag,value)
 local sequence=''
 local function append(x)sequence=sequence..x end
 function first()append('a');return value,'extra' end
 function second()append('b');return 17,'extra' end
 function other()append('c');return 4 end
 function report(v)append(v==17 and 'y' or 'z') end
 local function record(...)return sequence,select('#',...),... end
 return record(fn(flag))
end
local a=(function() SOURCE end)()
local b=(function() REBUILT end)()
for _,flag in ipairs({true,false}) do
 for _,input in ipairs({true,false,0,'x'}) do
  local log,n,v=run(a,flag,input)
  local calls,count,result=run(b,flag,input)
  assert(log==calls and n==count and v==result)
 end
end
"""


@pytest.mark.parametrize("profile", ["5.1.5", "lnum32", "lnum64"])
@pytest.mark.parametrize("mode", ["debug", "strip"])
@pytest.mark.parametrize("source", CASES)
def test_distinguish_initializer_and_update(profile, mode, source):
    writer = Compiler("puc" if profile == "5.1.5" else "lnum", profile, mode)
    writer.provenance()
    original = writer.compile(source)
    result = reconstruct(original, strict=True)
    assert grade(writer, original, result) == "exact", result.source
    script = DRIVER.replace("SOURCE", source).replace("REBUILT", result.source)
    assert execute(runtime(writer), script.encode()) == (b"", b"")
