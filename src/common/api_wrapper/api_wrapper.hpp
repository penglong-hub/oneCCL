#pragma once

#include "oneapi/ccl/config.h"

#include "common/global/global.hpp"
#include "common/log/log.hpp"

namespace ccl {

typedef void* (*indirect_symbol_fn_t)();

typedef struct lib_info {
    std::string path;
    void* handle;
    void* ops;
    std::vector<std::string> fn_names;
    // All varialbes above are initialized in XX_api_init()
    // Libraries in direct mode load symbols by their names,
    // while libraries with direct == false (indirect),
    // user get functions that return pointer to the function
    // inside loaded library (indirect_symbol_fn_t)
    bool direct = true;
} lib_info_t;

void api_wrappers_init();
void api_wrappers_fini();

void load_library(lib_info_t& info);
void close_library(lib_info_t& info);

} //namespace ccl
