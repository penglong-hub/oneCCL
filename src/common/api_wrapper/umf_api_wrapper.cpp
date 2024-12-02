#include "common/api_wrapper/api_wrapper.hpp"
#include "common/api_wrapper/umf_api_wrapper.hpp"

#if defined(CCL_ENABLE_SYCL) && defined(CCL_ENABLE_ZE) && defined(CCL_ENABLE_UMF)
namespace ccl {

ccl::lib_info_t umf_lib_info;
umf_lib_ops_t umf_lib_ops;

bool umf_api_init() {
    bool ret = true;

    umf_lib_info.ops = &umf_lib_ops;
    umf_lib_info.fn_names = umf_fn_names;

    // lib_path specifies the name and full path to the level-umfro library
    // it should be absolute and validated path
    // pointing to desired UMF library
    umf_lib_info.path = ccl::global_data::env().umf_lib_path;

    if (umf_lib_info.path.empty()) {
        umf_lib_info.path = "libumf.so.0";
    }
    LOG_DEBUG("UMF lib path: ", umf_lib_info.path);

    int error = load_library(umf_lib_info);
    if (error != CCL_LOAD_LB_SUCCESS) {
        print_error(error, umf_lib_info);
        ret = false;
    }

    return ret;
}

void umf_api_fini() {
    LOG_DEBUG("close UMF lib: handle: ", umf_lib_info.handle);
    close_library(umf_lib_info);
}

} //namespace ccl
#endif // CCL_ENABLE_SYCL && CCL_ENABLE_ZE && CCL_ENABLE_UMF
