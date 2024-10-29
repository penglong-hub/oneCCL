#include "common/api_wrapper/api_wrapper.hpp"
#include "common/api_wrapper/openmp_wrapper.hpp"

#if defined(CCL_ENABLE_MPI)

namespace ccl {

lib_info_t openmp_lib_info;
openmp_lib_ops_t openmp_lib_ops;

bool openmp_api_init() {
    bool ret = true;

    openmp_lib_info.ops = &openmp_lib_ops;
    openmp_lib_info.fn_names = openmp_fn_names;
    openmp_lib_info.path = "libccl_openmp.so";
    openmp_lib_info.direct = false;

    load_library(openmp_lib_info);
    if (!openmp_lib_info.handle) {
        ret = false;
    }

    return ret;
}

void openmp_api_fini() {}

} // namespace ccl

#endif //CCL_ENABLE_MPI
