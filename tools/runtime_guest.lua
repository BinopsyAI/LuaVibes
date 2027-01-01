-- Trusted comparison driver. Only the disposable guest invokes this file.
-- Each process handles one side of one input. No Lua value crosses directly.
local read, write = io.read, io.write
local hook, unpack = debug.sethook, table.unpack or unpack
local format, byte, char = string.format, string.byte, string.char
local mode = read("*l")
local dump = string.dump
local initial_only = mode=="i" or mode=="n"
if initial_only then mode=mode=="i" and "I" or "N" end
local trace = mode=="I" or mode=="N"
if trace then mode=mode=="I" and "B" or "M" end
local size = tonumber(read("*l"))
assert(size and size >= 1 and size <= 1048576)
local body = assert(read(size))
assert(#body == size)
if jit then assert(not jit.status()) end

local denied, exhausted, unsupported, event_limit = {}, {}, {}, {}
local blocked = false
local dependency, opaque, anonymous = nil, false, 0
local allow_global_writes=false
local table_prototypes,module_cache=false,false
local prototypes, prototype_rows={},{}
local validate_prototype
local env, mocks = {}, {}
local invocations, pending = {}, {}
local event_targets, retained_events = {}, {}
local driver_source = debug.getinfo(1,"S").source
local events = {n=0}
local function deny()
  blocked = true
  error(denied, 0)
end
local function limit()
  hook()
  error(exhausted, 0)
end
local function pack(...)
  return {n=select("#", ...), ...}
end
-- Keep the cost of recording a callback independent of per-byte Lua
-- callback dispatch. The guest still counts all its own instructions.
local hex_bytes={}
for n=0,255 do hex_bytes[char(n)]=format("%02x",n) end
local function hex(s, framed)
  if #s > (framed and 122880 or 8192) then error(unsupported, 0) end
  return (s:gsub(".",hex_bytes))
end
local function scalar(v)
  local k = type(v)
  if k == "nil" then return "n" end
  if k == "boolean" then return v and "t" or "f" end
  if k == "string" then return "s" .. hex(v) end
  if k == "number" then
    if v ~= v then
      -- Decimal formatting discards the NaN payload. A caller can
      -- distinguish those bits when the interpreter supports packing.
      if not string.pack then error(unsupported,0) end
      return "dnan0x" .. hex(string.pack(">n",v))
    end
    if v == math.huge then return "dinf" end
    if v == -math.huge then return "d-inf" end
    -- LNUM lacks math.type. Subtracting a finite value from itself
    -- gives zero of its own kind. Negating it gives integer zero or
    -- floating negative zero, with opposite signs for the reciprocal.
    -- Avoid converting a wide LNUM integer through a float formatter.
    if (math.type and math.type(v) == "integer") or
       (not math.type and not jit and 1 / -(v-v) == math.huge) then
      return "i" .. tostring(v)
    end
    return "d" .. format("%.17g", v)
  end
  error(unsupported, 0)
end

-- Only use table keys whose identity comes from an explicit input
-- or a named recorder. Assigning IDs on first traversal would make
-- insertion order part of the comparison for otherwise equal tables.
local input_keys={}
local function key_token(k)
  if k==env then return "environment" end
  if type(k)=="table" then
    if input_keys[k] then return input_keys[k] end
    if mocks[k] then return mocks[k] end
  elseif type(k)=="function" and mocks[k] and mocks[k]:match("^c%d+$") then
    return mocks[k]
  end
  return scalar(k)
end

-- Deterministic ordering, including shared and cyclic tables. A key of an
-- unsupported type cannot silently disappear from a successful comparison.
-- Local references delimit each snapshot. Persistent identities let
-- a later callback distinguish the same argument from a fresh copy.
local identity, next_id = setmetatable({}, {__mode="k"}), 0
local published_tables, already_seen = {}, {}
local function encode(nodes, publish, final)
  local known, count = {}, 0
  local function value(v, depth)
    count = count + 1
    if depth > 12 or count > 2048 then error(unsupported, 0) end
    if v == env then return "environment" end
    local category = type(v)
    if (category=="function" or category=="table") and mocks[v] then return mocks[v] end
    -- A dependency may retain a callback, or a module may export it.
    -- Shapes alone are insufficient to label the run a behavioral match.
    if category=="function" and (dependency or invocations[1] or allow_global_writes) then
      if invocations[1] then pending[v]=true else opaque=true end
      anonymous=anonymous+1
      mocks[v]="opaque"..anonymous
      return mocks[v]
    end
    if category ~= "table" then return scalar(v) end
    if known[v] then return "@" .. known[v] end
    local has_meta=getmetatable(v)~=nil
    if has_meta and not prototypes[v] then error(unsupported, 0) end
    if not identity[v] then
      next_id = next_id + 1
      identity[v] = next_id
    end
    known[v] = identity[v]
    if publish and not already_seen[v] then
      -- A recipient can retain any table visible at publication,
      -- even when the binding or a nested field is later cleared.
      if #published_tables>=2048 then error(unsupported,0) end
      already_seen[v]=true
      published_tables[#published_tables+1]=v
    end
    local keys, order = {}, {}
    for k in next,v do
      if #keys >= 512 then error(unsupported,0) end
      local s = key_token(k)
      if order[s] ~= nil then error(unsupported,0) end
      keys[#keys+1] = s
      order[s] = k
    end
    table.sort(keys)
    local fields = {}
    if has_meta then
      local metadata=prototypes[v]
      -- A callback can read through the parent before the caller restores
      -- it. Include the metadata in this snapshot's identity graph. The
      -- reserved marker cannot equal any encoded scalar or input key.
      validate_prototype(metadata)
      fields[1]="^=" .. value(metadata,depth+1)
    end
    for _,s in ipairs(keys) do
      local key=order[s]
      -- A callback can inspect a table-valued key as well as the field.
      -- Bind the key to its input ordinal and snapshot its *current* graph.
      local label=s
      if input_keys[key] then label=s .. "~" .. value(key,depth+1) end
      fields[#fields+1] = label .. "=" .. value(rawget(v, key), depth + 1)
    end
    -- Sparse tables with identical contents may have different borders.
    return "{" .. known[v] .. "#" .. #v .. ":" .. table.concat(fields,",") .. "}"
  end
  local out = {}
  for j,items in ipairs(nodes) do
    local a = {}
    if items.n>256 then error(unsupported,0) end
    for i=1,items.n do
      if items==events and #items[i]>8192 then
        -- Each recorded argument has already passed the scalar limit.
        -- Its framed event includes hex data and can be longer.
        count=count+1
        if count>2048 then error(unsupported,0) end
        a[i]="s" .. hex(items[i],true)
      else
        a[i]=value(items[i],0)
      end
    end
    out[j] = items.n .. ":" .. table.concat(a,",")
  end
  if final then
    for _,t in ipairs(published_tables) do
      if not known[t] then
        out[#out+1]="1:" .. value(t,0)
      end
    end
  end
  local text = table.concat(out, "|")
  if #text > 245760 then error(unsupported,0) end
  return text
end

local allowed, watched = {}, {}
local function watch(name, t)
  local original={}
  for k,v in next,t do original[k]=v end
  watched[#watched+1]={name=name,live=t,original=original}
  return original
end
local function select_target(fn, path, retain)
  local owner
  for level,key in ipairs(path) do
    if type(fn)~="table" or fn==env or mocks[fn] or (getmetatable(fn)~=nil and not prototypes[fn]) then
      return nil
    end
    -- A table on the selected path can be detached before invocation.
    -- The event row already holds the first object.
    if retain and level>1 then retained_events[#retained_events+1]=pack(fn) end
    owner,fn=fn,rawget(fn,key)
  end
  return fn,owner
end
-- A registrar can retain an argument even if the program later replaces
-- it in its original table. Take the reference at the event, not at call
-- time. Keep the selected rows visible to subsequent snapshots as well.
local function retain_event(row)
  retained_events[#retained_events+1]=row
  for _,call in ipairs(event_targets[events.n]) do
    call.target,call.owner=select_target(row[call.result],call.path,true)
  end
end
local function note(event, ...)
  if events.n>=256 then error(event_limit,0) end
  events.n=events.n+1
  local row=pack(...)
  events[events.n]=event .. ":" .. encode({row},event=="publish")
  if event_targets[events.n] then retain_event(row) end
end
local next_proxy=0
local simulated, call_number, random_seed = nil, 0, nil
local callback
local function proxy()
  if next_proxy>=256 then error(unsupported,0) end
  next_proxy=next_proxy+1
  local id="p"..next_proxy
  local object, fields, written={},{},{}
  watch(id,object)
  local initial=watch(id..".fields",fields)
  mocks[object]=id
  return setmetatable(object,{
    __index=function(_,key)
      note(id..".read",key)
      if not written[key] then
        -- Reading a generated field already has a trace entry. Its
        -- initial value is not a write from the tested function.
        if dependency~=9 then fields[key]=proxy() end
        initial[key]=fields[key]
        written[key]=true
      end
      return fields[key]
    end,
    __newindex=function(_,key,v)
      note(id..".write",key,v)
      fields[key]=v
      written[key]=true
    end,
    __call=function(_,...)
      note(id..".call",...)
      if simulated then
        call_number=call_number+1
        local result=simulated[call_number]
        if result then return unpack(result,1,result.n) end
      end
      if not dependency or dependency==0 or dependency==9 then return nil end
      if dependency==1 then return false end
      if dependency==2 then return true end
      if dependency==3 then return 1 end
      if dependency==5 then return 0 end
      if dependency==6 then return "" end
      if dependency==7 then return {} end
      if dependency==8 then
        -- Each factory call returns a fresh one-row iterator and state.
        return callback(nil,nil,{{n=2,1,"item"}}),{},nil
      end
      return proxy()
    end,
  })
end

-- Inputs are typed data, never interpolated into the source.
-- A callback has a unique identity and a predetermined result. Snapshot
-- its argument values immediately, before the caller can mutate a table.
local callback_id = 0
callback=function(kind,results,sequence)
  callback_id = callback_id+1
  local name = "c" .. callback_id
  local step=0
  local function invoke(...)
    -- A 64-step iterator must be able to make its terminating call.
    -- Charge sequences to the same bounded log as dependency events.
    if events.n>=(sequence and 256 or 64) then error(event_limit,0) end
    local args=pack(...)
    events.n=events.n+1
    events[events.n]=name .. ":" .. encode({args})
    if event_targets[events.n] then retain_event(args) end
    if sequence then
      step=step+1
      local row=sequence[step]
      if not row then return nil end
      return unpack(row,1,row.n)
    end
    if results then return unpack(results,1,results.n) end
    if kind==0 then return nil end
    if kind==1 then return true end
    if kind==2 then return false end
    if kind==3 then return args[1] end
    if kind==4 then return args[1],nil,args.n end
    if kind==5 then return 1 end
    error(unsupported,0)
  end
  mocks[invoke]=name
  return invoke
end
local retained, duplicate_key = {n=0}, false
local function take(depth)
  assert(depth < 10)
  local token = assert(read("*l"))
  local tag, data = token:sub(1,1),token:sub(2)
  if token == "e" then return env end
  if token == "o" then return proxy() end
  if tag == "q" then
    local count = assert(tonumber(data))
    assert(count>=1 and count<=64 and count%1==0)
    local steps={}
    for i=1,count do
      local width=assert(tonumber(read("*l")))
      assert(width>=0 and width<=64 and width%1==0)
      local values={n=width}
      for j=1,width do values[j]=take(depth+1) end
      steps[i]=values
    end
    return callback(nil,nil,steps)
  end
  if tag == "u" then
    local count = assert(tonumber(data))
    assert(count>=0 and count<=64)
    local results = {n=count}
    for i=1,count do results[i]=take(depth+1) end
    return callback(nil,results)
  end
  if token:match("^h[0-5]$") then return callback(tonumber(data)) end
  if token == "n" then return nil end
  if token == "t" then return true end
  if token == "f" then return false end
  if tag == "s" then
    assert(#data%2 == 0 and not data:find("[^%da-f]"))
    return (data:gsub("..",function(code) return char(tonumber(code,16)) end))
  end
  if tag == "d" then
    local value = assert(tonumber(data))
    return value
  end
  if tag == "r" then return assert(retained[tonumber(data)]) end
  if tag == "m" then
    local n = assert(tonumber(data))
    assert(n>=0 and n<=256)
    local t, keys = {}, {}
    retained.n = retained.n+1
    retained[retained.n] = t
    input_keys[t] = "input"..retained.n
    for i=1,n do
      local key = take(depth+1)
      -- Two distinct integer spellings can round to the same key on
      -- a single-precision VM. Detect this even after an initial nil.
      if keys[key] then duplicate_key=true end
      keys[key]=true
      t[key] = take(depth+1)
    end
    return t
  end
  error("unknown test input")
end
local n = assert(tonumber(read("*l")))
assert(n>=0 and n<=64)
local args = {n=n}
for i=1,n do args[i]=take(0) end
local bindings, repeats, libraries, wide = {n=0}, 1, false, false
local global_inputs, module_inputs = {}, {}
local recorder_inputs,fixture_count={},0
-- Append-only IDs shared with RECORDER_KEYS. These names select input
-- records only. Never look them up on an interpreter or host library.
local recorder_names={"os.time","os.date","os.clock","os.difftime","io.open","io.lines",
                      "io.read","io.write","io.close","io.flush","package.seeall",
                      "string.split","string.trim","string.__mod","table.find","table.clone",
                      "os.getenv","os.remove","os.rename","os.tmpname","os.setlocale",
                      "io.input","io.output","io.tmpfile","io.type","os.execute","io.popen"}
local options=read("*l")
if options then
  local count, times, libs, table_mode=options:match("^O (%d+) ([1-4]) ([01]) ([01])$")
  bindings.n = assert(tonumber(count))
  assert(bindings.n<=255)
  repeats, libraries, wide=tonumber(times),libs=="1",table_mode=="1"
  for i=1,bindings.n do bindings[i]=take(0) end
  local extra=read("*l")
  if extra and extra:sub(1,1)=="D" then
    dependency=tonumber(assert(extra:match("^D([0-9])$")))
    extra=read("*l")
  end
  if extra and extra:sub(1,1)=="F" then
    assert(dependency and mode~="C")
    local g,m=extra:match("^F (%d+) (%d+)$")
    g,m=assert(tonumber(g)),assert(tonumber(m))
    assert(g+m>=1 and g+m<=64)
    fixture_count=g+m
    for i=1,g+m do
      local target=i<=g and global_inputs or module_inputs
      local key=take(0)
      assert(type(key)=="string" and #key<=128 and key:match("^[A-Za-z_][A-Za-z0-9_.%-]*$"))
      assert(not target[key])
      -- Preserve a supplied nil separately from an absent fixture.
      target[key]={value=take(0)}
    end
    extra=read("*l")
  end
  if extra and extra:sub(1,1)=="L" then
    local length=tonumber(assert(extra:match("^L(%d+)$")))
    assert(dependency and mode~="C" and length>=1 and length<=#recorder_names and fixture_count+length<=64)
    fixture_count=fixture_count+length
    for i=1,length do
      local k=tonumber(assert(read("*l")):match("^(%d+)$"))
      assert(k and recorder_names[k] and not recorder_inputs[k])
      local recorded=take(0)
      assert(type(recorded)=="function" and mocks[recorded])
      recorder_inputs[k]=recorded
    end
    extra=read("*l")
  end
  if extra and extra:sub(1,1)=="X" then
    local length=tonumber(assert(extra:match("^X(%d+)$")))
    assert(dependency and mode~="C" and length>=1 and fixture_count+length<=64)
    local reserved={["os.exit"]=true,["io.stdin"]=true,["io.stdout"]=true,["io.stderr"]=true}
    for _,name in ipairs(recorder_names) do reserved[name]=true end
    -- Also reserve standard members unavailable on some interpreter versions.
    local builtin={
      math="abs acos asin atan atan2 ceil cos cosh deg exp floor fmod frexp huge ldexp log log10 max maxinteger min mininteger mod modf pi pow rad random randomseed sin sinh sqrt tan tanh tointeger type ult",
      string="byte char dump find format gfind gmatch gsub len lower match pack packsize rep reverse sub unpack upper",
      table="clear concat create foreach foreachi getn insert maxn move new pack remove setn sort unpack"
    }
    for namespace,words in pairs(builtin) do
      for key in words:gmatch("%S+") do reserved[namespace.."."..key]=true end
    end
    for i=1,length do
      local name=take(0)
      assert(type(name)=="string" and not reserved[name])
      local ns,key=name:match("^(%a+)%.([A-Za-z][A-Za-z0-9_]*)$")
      assert((ns=="os" or ns=="io" or (libraries and builtin[ns])) and #key<=48)
      reserved[name]=true
      local recorded=take(0)
      assert(type(recorded)=="function" and mocks[recorded])
      -- Append only to this vector's private list. The member is the
      -- supplied recorder, with no lookup on any interpreter library.
      recorder_names[#recorder_names+1]=name
      recorder_inputs[#recorder_names]=recorded
    end
    extra=read("*l")
  end
  if extra and extra:sub(1,1)=="Y" then
    local flags=tonumber(assert(extra:match("^Y([123])$")))
    assert(dependency and mode~="C")
    table_prototypes=flags%2==1
    module_cache=flags>=2
    extra=read("*l")
  end
  if extra and extra:sub(1,1)=="P" then
    local length=tonumber(assert(extra:match("^P(%d+)$")))
    assert(dependency and mode~="C" and length>=1 and length<=64)
    simulated={}
    for i=1,length do
      local spec=assert(read("*l"))
      if spec~="-" then
        local width=tonumber(assert(spec:match("^(%d+)$")))
        assert(width<=64)
        local values={n=width}
        for j=1,width do values[j]=take(0) end
        simulated[i]=values
      end
    end
    extra=read("*l")
  end
  if extra and extra:sub(1,1)=="J" then
    random_seed=tonumber(assert(extra:match("^J(%d+)$")))
    assert(libraries and mode~="C" and random_seed<=65535)
    extra=read("*l")
  end
  if extra=="G" then
    assert(mode~="C")
    allow_global_writes=true
    extra=read("*l")
  end
  if extra then
    local total=tonumber(assert(extra:match("^V(%d+)$")))
    assert(total>=1 and total<=64 and repeats==1 and mode~="C")
    local supplied=retained.n
    for i=1,total do
      local spec=assert(read("*l"))
      local method=spec:sub(1,2)=="M "
      if method then spec=spec:sub(3) end
      local kind,source,rest=spec:match("^([ERT]) (%d+) (.+)$")
      local index,length,width=(rest or spec):match("^(%d+) ([0-4]) (%d+)$")
      local call={result=assert(tonumber(index)),path={},args={n=assert(tonumber(width))}}
      assert(call.result>=1 and call.result<=256 and call.args.n<=64)
      if method then
        assert(tonumber(length)>0 and call.args.n<=63)
        call.method=true
      end
      for j=1,tonumber(length) do
        local key=take(0)
        assert(type(key)=="string" or (type(key)=="number" and key%1==0))
        call.path[j]=key
      end
      for j=1,call.args.n do call.args[j]=take(0) end
      if kind=="E" then
        call.event=assert(tonumber(source))
        assert(call.event>=1 and call.event<=256)
        local targets=event_targets[call.event] or {}
        targets[#targets+1]=call
        event_targets[call.event]=targets
      elseif kind=="R" then
        call.from=assert(tonumber(source))
        assert(call.from>=1 and call.from<i)
      elseif kind=="T" then
        call.input_table=assert(tonumber(source))
        assert(call.input_table>=1 and call.input_table<=supplied and #call.path>0 and call.result==1)
      end
      invocations[i]=call
    end
    assert(not read(1))
  end
end

-- This is an in-guest whitelist, not the isolation boundary. The host
-- never runs this script. No module loading or external services.
local function subset(lib, names)
  local result={}
  for key in names:gmatch("%S+") do result[key]=lib[key] end
  return result
end
if libraries then
  allowed.type=type
  allowed.select=select
  allowed.next=next
  allowed.pairs=pairs
  allowed.ipairs=ipairs
  allowed.unpack=unpack
  allowed.assert=assert
  allowed.error=error
  allowed.tonumber=tonumber
  allowed.tostring=function(x)
    if type(x)=="table" or type(x)=="function" then error(unsupported,0) end
    return tostring(x)
  end
  allowed.rawequal=rawequal
  allowed.rawget=rawget
  allowed.rawset=function(t,k,v)
    if t==env or mocks[t] then return deny() end
    return rawset(t,k,v)
  end
  allowed.math=subset(math, "abs acos asin atan atan2 ceil cos cosh deg exp floor fmod frexp huge ldexp log log10 max maxinteger min mininteger modf pi pow rad sin sinh sqrt tan tanh tointeger type ult")
  allowed.string=subset(string, "byte char find format gmatch gsub len lower match rep reverse sub upper")
  allowed.table=subset(table,"concat insert maxn move pack remove sort unpack")
  allowed.bit=bit and subset(bit,"band bnot bor bxor lshift rshift arshift tobit rol ror bswap")
  if random_seed then
    math.randomseed(random_seed)
    allowed.math.random=function(...)
      local value=math.random(...)
      note("random",value,...)
      return value
    end
  end
end
-- Do not expose the driver's own libraries through string method lookup.
string.dump=nil
-- Optional, deterministic substitutes. Never look up actual libraries
-- or dispatch an operation based on a name supplied by the input.
local suppressed = {
  debug=true, io=true, os=true, jit=true, ffi=true, package=true, coroutine=true,
  load=true, loadstring=true, dofile=true, loadfile=true, collectgarbage=true,
  getmetatable=true, setmetatable=true, getfenv=true, setfenv=true, _G=true,
}
local published, assigned={},{}
if allow_global_writes and libraries then
  -- Keep all writes behind the environment's observer, including
  -- reassignments. Expose the public keys without returning its backing
  -- table as the state object of a generic iterator.
  allowed.rawget=function(t,k)
    if t==env then return rawget(published,k) end
    return rawget(t,k)
  end
  local function next_key(t,k)
    if t==env then return next(published,k) end
    return next(t,k)
  end
  allowed.next=next_key
  allowed.pairs=function(t)
    if t==env then return next_key,env,nil end
    return pairs(t)
  end
end
local package_fields, loaded, cache_write
if module_cache then
  local entries=0
  loaded={}
  cache_write=function(view,key,value)
    if type(key)~="string" or suppressed[key] then return deny() end
    if #key>8192 then error(unsupported,0) end
    local present=rawget(loaded,key)~=nil
    if value~=nil and not present and entries>=256 then error(unsupported,0) end
    if view~=nil then note("cache",key,value) end
    if value==nil and present then
      entries=entries-1
    elseif value~=nil and not present then
      entries=entries+1
    end
    rawset(loaded,key,value)
  end
  local cache=setmetatable({},{__index=loaded,__newindex=cache_write})
  package_fields={loaded=cache,path="",cpath=""}
  local package_view=setmetatable({}, {
    __index=function(_,key)
      local value=rawget(package_fields,key)
      if value==nil then return deny() end
      return value
    end,
    __newindex=function(_,key,value)
      if key=="path" or key=="cpath" then
        if type(value)~="string" then return deny() end
        if #value>8192 then error(unsupported,0) end
      elseif key~="seeall" or rawget(package_fields,key)==nil then
        return deny()
      end
      note("package",key,value)
      rawset(package_fields,key,value)
    end,
  })
  mocks[cache]="package.loaded"
  mocks[package_view]="recorder.package"
  allowed.package=package_view
  watch("package.loaded",loaded)
  watch("package.loaded.view",cache)
  if libraries then
    local views={[package_view]=package_fields,[cache]=loaded}
    local get,set,next_key,iterate=allowed.rawget,allowed.rawset,allowed.next,allowed.pairs
    local function view_next(t,key)
      return next_key(views[t] or t,key)
    end
    allowed.rawget=function(t,key) return get(views[t] or t,key) end
    allowed.rawset=function(t,key,value)
      if t==cache then
        cache_write(t,key,value)
        return t
      end
      return set(t,key,value)
    end
    allowed.next=view_next
    allowed.pairs=function(t)
      if views[t] then return view_next,t,nil end
      return iterate(t)
    end
    -- Older interpreters' table mutators may bypass __newindex.
    for _,key in ipairs({"insert","remove","sort"}) do
      local mutate=allowed.table[key]
      allowed.table[key]=function(t,...)
        if views[t] then return deny() end
        return mutate(t,...)
      end
    end
    local move=allowed.table.move
    if move then
      allowed.table.move=function(t,first,last,dest,target)
        if views[t] or views[target] then return deny() end
        return move(t,first,last,dest,target)
      end
    end
  end
end
-- OS, stream and package slots use fresh tables with no fallback. The
-- computational libraries can receive specific nonstandard methods.
if next(recorder_inputs) then
  local methods
  for i,label in ipairs(recorder_names) do
    if recorder_inputs[i] then
      local namespace,key=label:match("^(%a+)%.([%w_]+)$")
      local member=recorder_inputs[i]
      if namespace=="string" or namespace=="table" or namespace=="math" then
        assert(libraries and rawget(allowed[namespace],key)==nil)
      elseif not allowed[namespace] then
        local t=setmetatable({},{__index=deny,__newindex=deny})
        mocks[t]="recorder."..namespace
        allowed[namespace]=t
      end
      if label=="string.__mod" then
        -- Only the fixed callback can handle a string remainder operation.
        -- One process handles one side of a single vector.
        getmetatable("").__mod=member
      else
        rawset(namespace=="package" and package_fields or allowed[namespace],key,member)
        if namespace=="string" then
          -- Keep driver methods separate from the writable library copy.
          if not methods then
            methods={}
            for k,v in next,string do methods[k]=v end
            getmetatable("").__index=methods
          end
          methods[key]=member
        end
      end
    end
  end
end
for _,name in ipairs({"math","string","table","bit"}) do
  if allowed[name] then watch(name,allowed[name]) end
end
watch("environment",env)
local initial=watch("published",published)
for _,name in ipairs({"os","io","package"}) do
  if allowed[name] then watch("recorder."..name,allowed[name]) end
end
-- A data-only prototype can model inheritance between plain test
-- tables. Never install a program-supplied metatable or expose the
-- guest's own metatables. Keep the data graph observable after a call.
if table_prototypes then
  -- Set up the model only on request. Later proxy instances already
  -- carry entries in mocks, including every dynamically returned one.
  local protected_tables={}
  for _,item in ipairs(watched) do protected_tables[item.live]=true end
  local function plain(t)
    if type(t)~="table" or protected_tables[t] or mocks[t]
       or (getmetatable(t)~=nil and not prototypes[t]) then return deny() end
  end
  validate_prototype=function(meta)
    plain(meta)
    local count=0
    for key in next,meta do
      count=count+1
      if count>512 then error(unsupported,0) end
      if type(key)=="string" and key:sub(1,2)=="__" and key~="__index" then
        return deny()
      end
    end
    local parent=rawget(meta,"__index")
    if parent~=nil then plain(parent) end
    return parent
  end
  local function lookup(t,key)
    for level=1,64 do
      local meta=prototypes[t]
      if not meta then return nil end
      t=validate_prototype(meta)
      if not t then return nil end
      local v=rawget(t,key)
      if v~=nil then return v end
    end
    error(unsupported,0)
  end
  allowed.getmetatable=function(t)
    plain(t)
    if prototypes[t] then validate_prototype(prototypes[t]) end
    return prototypes[t]
  end
  allowed.setmetatable=function(t,...)
    if select("#",...)==0 then error(unsupported,0) end
    local meta=...
    plain(t)
    if prototypes[t] then validate_prototype(prototypes[t]) end
    if meta~=nil then validate_prototype(meta) end
    if #prototype_rows>=64 then error(event_limit,0) end
    note("prototype",t,meta)
    prototype_rows[#prototype_rows+1]=pack(t,meta)
    prototypes[t]=meta
    -- Only the trusted, bounded lookup is installed. A later metadata
    -- update can replace the parent but cannot add callable hooks.
    return setmetatable(t,meta and {__index=lookup} or nil)
  end
end
if package_fields then watch("package",package_fields) end
if dependency then
  local imports={}
  allowed.require=function(key)
    if type(key)~="string" or suppressed[key] then return deny() end
    note("import",key)
    if loaded then
      local value=rawget(loaded,key)
      if value then return value end
      local fixture=module_inputs[key]
      if fixture then value=fixture.value else value=proxy() end
      cache_write(nil,key,value)
      return value
    end
    if module_inputs[key] then return module_inputs[key].value end
    if not imports[key] then imports[key]=proxy() end
    return imports[key]
  end
  allowed.module=function(...) note("module",...) end
  allowed.print=function(...) note("print",...) end
end
-- A changed field may itself be an aliased table. Include current values
-- in the same graph as the results and inputs. Sort before assigning IDs.
-- Unchanged library functions have no serializable Lua representation.
local completed={}
local function snapshot(outcome)
  local rows={}
  if outcome then rows[1]=outcome end
  -- A later closure can mutate a table returned by an earlier one.
  -- Keep those references in the same identity graph as the new result.
  for _,values in ipairs(completed) do rows[#rows+1]=values end
  for _,values in ipairs(retained_events) do rows[#rows+1]=values end
  rows[#rows+1]=args
  if retained.n>2048 then error(unsupported,0) end
  if retained.n>256 then
    -- Preserve references after a callee detaches an input table. Keep
    -- the slices in one encode pass so aliases work across boundaries.
    for first=1,retained.n,256 do
      local part={n=math.min(256,retained.n-first+1)}
      for i=1,part.n do part[i]=retained[first+i-1] end
      rows[#rows+1]=part
    end
  elseif retained.n>0 then rows[#rows+1]=retained end
  if events.n>0 then rows[#rows+1]=events end
  local edits={n=1,"writes"}
  for _,item in ipairs(watched) do
    local keys,order={},{}
    local function changed(k)
      local key=key_token(k)
      if #keys>=256 or order[key]~=nil then error(unsupported,0) end
      keys[#keys+1]=key
      order[key]=k
    end
    for k,v in next,item.live do
      local old=item.original[k]
      if v~=old or (type(v)=="number" and scalar(v)~=scalar(old)) then changed(k) end
    end
    for k in next,item.original do
      if rawget(item.live,k)==nil then changed(k) end
    end
    table.sort(keys)
    for _,key in ipairs(keys) do
      if edits.n+3>256 then
        -- Group complete edits into bounded rows. The total graph and
        -- response limits still apply to the entire observation.
        rows[#rows+1]=edits
        edits={n=1,"writes"}
      end
      local k=order[key]
      edits[edits.n+1]=item.name
      edits[edits.n+2]=k
      edits[edits.n+3]=rawget(item.live,k)
      edits.n=edits.n+3
    end
  end
  if edits.n>1 then rows[#rows+1]=edits end
  for _,pair in ipairs(prototype_rows) do
    rows[#rows+1]=pair
  end
  return encode(rows,false,true)
end
setmetatable(env,{
  __index=function(_,k)
    if assigned[k] then return published[k] end
    if allowed[k]~=nil then return allowed[k] end
    if not dependency or suppressed[k] then return deny() end
    note("lookup",k)
    if global_inputs[k] then published[k]=global_inputs[k].value
    elseif dependency~=9 then published[k]=proxy() end
    initial[k]=published[k]
    assigned[k]=true
    return published[k]
  end,
  __newindex=function(_,k,v)
    if suppressed[k] or (not dependency and (not allow_global_writes or type(k)~="string")) then
      return deny()
    end
    note("publish",k,v)
    assigned[k]=true
    published[k]=v
  end
})
local function build()
  local is_dump = mode=="B" or mode=="M" or mode=="R"
  if is_dump ~= (byte(body,1)==27) then error(unsupported,0) end
  if not (is_dump or mode=="S" or mode=="T" or mode=="C") then error(unsupported,0) end
  local f
  if setfenv then
    f = loadstring(body,"=input")
    if f then setfenv(f,env) end
  else
    f = load(body, "=input", is_dump and "b" or "t", env)
  end
  if type(f)~="function" then error(unsupported,0) end
  if mode=="C" then return f end
  if mode=="T" or mode=="M" then
    if bindings.n~=0 or repeats~=1 then error(unsupported,0) end
    return f
  end
  if mode=="B" then
    -- Only the trusted driver can use the debug API. Install values in
    -- the original slot order, with the same object identities as the input.
    for i=1,bindings.n do
      if not debug.setupvalue(f,i,bindings[i]) then error(unsupported,0) end
    end
    return f
  end
  -- A selected child is emitted as a factory with no parameters.
  local result=pack(f())
  if result.n~=1 or type(result[1])~="function" then error(unsupported,0) end
  if bindings.n>0 then
    if wide then result=pack(result[1](bindings))
    else result=pack(result[1](unpack(bindings,1,bindings.n))) end
    if result.n~=1 or type(result[1])~="function" then error(unsupported,0) end
  end
  return result[1]
end
-- In an instrumented copy only, the selected frame has one debug
-- line per instruction. Do not attribute descendants or driver events to it.
local seen, target = {}, nil
local function line_event(event, line)
  if event=="count" then limit() end
  -- This hook receives only line and count events. A stripped
  -- descendant can have no current line. Keep the per-line cost low
  -- because the interpreter charges the hook to the same budget.
  if line and line>0 and debug.getinfo(2,"f").func==target then
    seen[line]=true
  end
end
local phase,steps,output_count="load",{},nil
-- Longer callback plans share the same total follow-up budget as three
-- full calls. The selected function keeps its original line-event budget.
local callback_budget=math.floor(150000/math.max(3,#invocations))
local function observe(f,values,budget,followup)
  phase="call"
  -- An explicit invocation can spend its budget handling line hooks,
  -- even when it never re-enters the selected frame. A retry can record
  -- only the initial call while still running and charging every callback.
  if trace and not (initial_only and followup) then
    hook(line_event,"l",budget)
  else
    hook(limit,"",budget)
  end
  local outcome=pack(f(unpack(values,1,values.n)))
  hook()
  phase="output"
  output_count=outcome.n
  steps[#steps+1]=snapshot(outcome)
  output_count=nil
  if invocations[1] then completed[#completed+1]=outcome end
end
local function run()
  if duplicate_key then error(unsupported,0) end
  hook(limit,"",50000)
  local f=build()
  -- Serialize the whole text chunk before running any of its code.
  -- Dumping a closure after binding it would lose upvalue state.
  if mode=="C" then return dump(f, true) end
  target=f
  for step=1,repeats do observe(f,args,50000) end
  -- Only follow explicit raw paths through returned data. A fresh call
  -- can change the exported table before the next path is resolved.
  for _,call in ipairs(invocations) do
    phase="resolve"
    local fn,owner=call.target,call.owner
    if call.input_table then
      fn,owner=select_target(retained[call.input_table],call.path)
    elseif not call.event then
      local results=completed[(call.from or 0)+1]
      fn,owner=select_target(results[call.result],call.path)
    end
    if type(fn)~="function" or pending[fn]==nil then error(unsupported,0) end
    local info=debug.getinfo(fn,"S")
    if info.what~="Lua" or info.source==driver_source then error(unsupported,0) end
    if call.method then
      -- Keep the receiver as an alias, including a table retained at
      -- registration time. Use the explicit width to preserve nils.
      if type(owner)~="table" then error(unsupported,0) end
      observe(fn,pack(owner,unpack(call.args,1,call.args.n)),callback_budget,true)
    else
      observe(fn,call.args,callback_budget,true)
    end
    pending[fn]=false
  end
  for _,unobserved in pairs(pending) do
    if unobserved then opaque=true end
  end
  return table.concat(steps,";")
end
local ok, result=pcall(run)
hook()
if trace then
  local pcs={}
  for pc in pairs(seen) do pcs[#pcs+1]=pc end
  table.sort(pcs)
  write("pc|",table.concat(pcs,","),"|")
end
-- A later call can stop before producing an observable result.
-- Preserve completed snapshots without attempting any further execution.
local function stopped(reason)
  write(reason)
  if steps[1] then write("|",table.concat(steps,";")) end
end
if blocked or result==denied then stopped("blocked")
elseif result==exhausted then stopped("limit")
elseif result==event_limit then stopped("event-limit")
elseif result==unsupported and phase=="resolve" then
  write("unavailable|",table.concat(steps,";"))
elseif result==unsupported and phase=="output" and output_count then
  write("unsupported-result|",output_count,"|",table.concat(steps,";"))
elseif result==unsupported then stopped("unsupported")
elseif ok and mode=="C" then write(result)
elseif ok then write(opaque and "opaque|" or "ok|",result)
elseif phase=="call" then
  local kind="other"
  if type(result)=="string" then
    -- Match the operation before Lua quotes a local or field name.
    -- Searching the entire diagnostic can turn a length failure on an
    -- upvalue named "index" into a misleading indexing failure.
    local message=result:gsub("^.-:%-?%d+: ","",1)
    local op=message:match("^attempt to ([%a]+)")
    if op=="perform" then
      if message:match("^attempt to perform arithmetic") then kind="arithmetic"
      elseif message:match("^attempt to perform bitwise") then kind="bitwise" end
    elseif op=="get" and message:match("^attempt to get length") then kind="length"
    elseif op=="call" or op=="index" or op=="compare" or op=="concatenate" then kind=op
    elseif message:match("^attempt to .* by zero$") then kind="zero"
    elseif message:match("^bad argument #") then kind="argument" end
  end
  -- A failed call can still mutate the caller's arguments.
  local recorded, effects=pcall(snapshot)
  steps[#steps+1]=recorded and effects or "?"
  write("error|",kind,"|",table.concat(steps,";"))
else write("invalid|",phase) end
