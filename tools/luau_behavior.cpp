// Test-only harness. Only use it with the fixed text programs in check_luau_behavior.py.
// No file loading, command line compilation options or bytecode inputs.
#include "Luau/Compiler.h"
#include "lua.h"
#include "lualib.h"
#include <cstdio>
#include <iostream>
#include <iterator>
#include <string>

int main() {
    std::string source(std::istreambuf_iterator<char>(std::cin), {});
    if (source.empty() || source.find('\0') != std::string::npos ||
        source.find('\033') != std::string::npos || source.size() > 1048576)
        return 2;

    lua_State* vm=luaL_newstate();
    if (!vm)
        return 2;
    luaL_openlibs(vm);
    luaL_sandbox(vm);
    luaL_sandboxthread(vm);
    std::string program=Luau::compile(source);
    int status=luau_load(vm, "=test", program.data(), program.size(), 0);
    if (!status)
        status=lua_pcall(vm, 0, 0, 0);
    if (status) {
        const char* error=lua_tostring(vm,-1);
        std::fprintf(stderr,"%s\n",error ? error : "Luau test failed");
    }
    lua_close(vm);
    return status ? 1 : 0;
}
