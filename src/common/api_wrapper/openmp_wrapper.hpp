#pragma once

#if defined(CCL_ENABLE_MPI)

#include "coll/coll_param.hpp"
#include "oneapi/ccl.hpp"
#include "oneapi/ccl/types.hpp"

namespace ccl {

typedef struct openmp_lib_ops {
    void (*init)(const std::string& omp_allreduce_num_threads);
    void (*allreduce)(const void* send_buf,
                      void* recv_buf,
                      size_t count,
                      ccl::datatype dtype,
                      ccl::reduction reduction,
                      const ccl_coll_attr& attr,
                      ccl_comm* comm,
                      const ccl_stream* stream,
                      const std::vector<ccl::event>& deps);
    void (*allgatherv)(const void* send_buf,
                       size_t send_len,
                       void* recv_buf,
                       const size_t* recv_lens,
                       const size_t* offsets,
                       const ccl_coll_attr& attr,
                       ccl_comm* comm,
                       const ccl_stream* stream,
                       const std::vector<ccl::event>& deps);
    int (*thread_num)();
} openmp_lib_ops_t;

static std::vector<std::string> openmp_fn_names = {
    // The name must contain `ccl` in order for the symbol
    // to be visible externally (i.e from libccl.so).
    // Please see ccl.map for more details.
    "ccl_openmp_init",
    "ccl_openmp_allreduce",
    "ccl_openmp_allgatherv",
    "ccl_openmp_thread_num"
};

extern openmp_lib_ops_t openmp_lib_ops;

bool openmp_api_init();
void openmp_api_fini();

} // namespace ccl

#endif //CCL_ENABLE_MPI
