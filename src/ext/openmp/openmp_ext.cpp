#include "coll/coll_param.hpp"
#include "oneapi/ccl.hpp"
#include "oneapi/ccl/types.hpp"

#include <omp.h>

void allreduce_impl(const void* send_buf,
                    void* recv_buf,
                    size_t count,
                    ccl::datatype dtype,
                    ccl::reduction reduction,
                    const ccl_coll_attr& attr,
                    ccl_comm* comm,
                    const ccl_stream* stream,
                    const std::vector<ccl::event>& deps) {
    return;
}

extern "C" CCL_API void* ccl_openmp_allreduce() {
    return reinterpret_cast<void*>(&allreduce_impl);
}
