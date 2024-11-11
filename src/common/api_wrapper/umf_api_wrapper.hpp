#pragma once

#include "oneapi/ccl/config.h"

#include <string>
#include <vector>

#if defined(CCL_ENABLE_SYCL) && defined(CCL_ENABLE_ZE) && defined(CCL_ENABLE_UMF)
#include <umf.h>
#include <umf/ipc.h>
#include <umf/providers/provider_level_zero.h>
#include <umf/pools/pool_proxy.h>
// #include <umf/pools/pool_disjoint.h>
#include <umf/memory_provider.h>
namespace ccl {

typedef struct umf_lib_ops {
    decltype(umfGetIPCHandle) *umfGetIPCHandle;
    decltype(umfPutIPCHandle) *umfPutIPCHandle;
    decltype(umfOpenIPCHandle) *umfOpenIPCHandle;
    decltype(umfCloseIPCHandle) *umfCloseIPCHandle;
    decltype(umfPoolDestroy) *umfPoolDestroy;
    decltype(umfPoolCreate) *umfPoolCreate;
    decltype(umfPoolFree) *umfPoolFree;
    decltype(umfMemoryProviderCreate) *umfMemoryProviderCreate;
    decltype(umfLevelZeroMemoryProviderOps) *umfLevelZeroMemoryProviderOps;
    decltype(umfProxyPoolOps) *umfProxyPoolOps;
} umf_lib_ops_t;

static std::vector<std::string> umf_fn_names = {
    "umfGetIPCHandle",   "umfPutIPCHandle",         "umfOpenIPCHandle",
    "umfCloseIPCHandle", "umfPoolDestroy",          "umfPoolCreate",
    "umfPoolFree",       "umfMemoryProviderCreate", "umfLevelZeroMemoryProviderOps",
    "umfProxyPoolOps"
};

extern ccl::umf_lib_ops_t umf_lib_ops;

#define umfGetIPCHandle               ccl::umf_lib_ops.umfGetIPCHandle
#define umfPutIPCHandle               ccl::umf_lib_ops.umfPutIPCHandle
#define umfOpenIPCHandle              ccl::umf_lib_ops.umfOpenIPCHandle
#define umfCloseIPCHandle             ccl::umf_lib_ops.umfCloseIPCHandle
#define umfPoolDestroy                ccl::umf_lib_ops.umfPoolDestroy
#define umfPoolCreate                 ccl::umf_lib_ops.umfPoolCreate
#define umfPoolFree                   ccl::umf_lib_ops.umfPoolFree
#define umfMemoryProviderCreate       ccl::umf_lib_ops.umfMemoryProviderCreate
#define umfLevelZeroMemoryProviderOps ccl::umf_lib_ops.umfLevelZeroMemoryProviderOps
#define umfProxyPoolOps               ccl::umf_lib_ops.umfProxyPoolOps

bool umf_api_init();
void umf_api_fini();

} //namespace ccl
#endif // CCL_ENABLE_SYCL && CCL_ENABLE_ZE && CCL_ENABLE_UMF
