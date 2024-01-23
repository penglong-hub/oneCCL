#pragma once

#include "oneapi/ccl/config.h"

#include <string>
#include <vector>

#ifdef CCL_ENABLE_PMIX
#include <pmix.h>
#endif // CCL_ENABLE_PMIX

namespace ccl {

#ifdef CCL_ENABLE_PMIX
typedef struct pmix_lib_ops {
    decltype(::PMIx_Init) *PMIx_Init;
    decltype(::PMIx_Error_string) *PMIx_Error_string;
    decltype(::PMIx_Get) *PMIx_Get;
    decltype(::PMIx_Finalize) *PMIx_Finalize;
    decltype(::PMIx_Value_destruct) *PMIx_Value_destruct;
    decltype(::PMIx_Proc_construct) *PMIx_Proc_construct;
} pmix_lib_ops_t;

static std::vector<std::string> pmix_fn_names = { "PMIx_Init",
                                                  "PMIx_Error_string",
                                                  "PMIx_Get",
                                                  "PMIx_Finalize",
                                                  "PMIx_Value_destruct",
                                                  "PMIx_Proc_construct" };

extern ccl::pmix_lib_ops_t pmix_lib_ops;

#define PMIx_Init           ccl::pmix_lib_ops.PMIx_Init
#define PMIx_Error_string   ccl::pmix_lib_ops.PMIx_Error_string
#define PMIx_Get            ccl::pmix_lib_ops.PMIx_Get
#define PMIx_Finalize       ccl::pmix_lib_ops.PMIx_Finalize
#define PMIx_Value_destruct ccl::pmix_lib_ops.PMIx_Value_destruct
#define PMIx_Proc_construct ccl::pmix_lib_ops.PMIx_Proc_construct

bool get_pmix_local_coord(int *local_proc_idx, int *local_proc_count);
#endif // CCL_ENABLE_PMIX

void pmix_api_init();
void pmix_api_fini();

} //namespace ccl
