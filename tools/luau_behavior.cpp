// Test-only harness for the fixed, local language tests. Never accepts
// files or bytecode. The optional levels match the compiler-only fixture.
#include "Luau/Compiler.h"
#include "lua.h"
#include "lualib.h"
#include <cstdio>
#include <iostream>
#include <iterator>
#include <string>

int main(int argc, char** argv) {
    Luau::CompileOptions options;
    if (argc != 1) {
        if (argc != 4)
            return 2;
        for (int i = 1; i != argc; ++i)
            if (argv[i][0] < '0' || argv[i][0] > '2' || argv[i][1] != 0)
                return 2;
        options.optimizationLevel = argv[1][0] - '0';
        options.debugLevel = argv[2][0] - '0';
        options.coverageLevel = argv[3][0] - '0';
        options.vectorLib = "vector";
        options.vectorCtor = "create";
    }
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
    std::string program=Luau::compile(source, options);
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
