// Compile text and obtain the corresponding listing from the same builder.
// Only the compiler, AST and bytecode components are linked.
#include "Luau/Compiler.h"
#include "Luau/BytecodeBuilder.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iterator>
#include <string>

int main(int argc, char** argv) {
    if (argc < 4)
        return 2;
    for (int i=4; i<argc; ++i) {
        bool found=false;
        for (auto* flag=Luau::FValue<bool>::list; flag; flag=flag->next) {
            if (std::strcmp(flag->name,argv[i])==0) {
                flag->value=true;
                found=true;
            }
        }
        if (!found) {
            std::fprintf(stderr, "Unknown option %s\n", argv[i]);
            return 2;
        }
    }
    Luau::CompileOptions options;
    options.optimizationLevel=std::atoi(argv[1]);
    options.debugLevel=std::atoi(argv[2]);
    options.coverageLevel=std::atoi(argv[3]);
    options.vectorLib="vector";
    options.vectorCtor="create";
    try {
        Luau::BytecodeBuilder builder;
        builder.setDumpFlags(Luau::BytecodeBuilder::Dump_Code | Luau::BytecodeBuilder::Dump_Lines);
        std::string text(std::istreambuf_iterator<char>(std::cin), {});
        Luau::compileOrThrow(builder, text, options);
        const std::string& dump=builder.getBytecode();
        const std::string listing=builder.dumpEverything();
        if (std::fwrite(dump.data(), 1, dump.size(), stdout)!=dump.size())
            return 3;
        std::fwrite(listing.data(), 1, listing.size(), stderr);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n",e.what());
        return 1;
    }
}
