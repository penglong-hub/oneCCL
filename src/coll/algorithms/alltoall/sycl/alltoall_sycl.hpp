#pragma once
#include "coll/algorithms/utils/sycl_coll_base.hpp"

#define SYCL_ALLTOALL_FUNCTIONS(MSGSIZE) \
    void init_alltoall_##MSGSIZE(ccl::datatype dtype, \
                                 sycl::queue& queue, \
                                 ccl_comm* comm, \
                                 ccl_stream* stream, \
                                 uint32_t rank_in, \
                                 uint32_t world_in); \
    ccl::event run_alltoall_##MSGSIZE(ccl::datatype dtype, \
                                      sycl::queue& q, \
                                      const void* send_buf, \
                                      size_t send_count, \
                                      void* rev_buf, \
                                      const ccl::vector_class<size_t>& recv_counts, \
                                      bool& done);

SYCL_ALLTOALL_FUNCTIONS(large)

namespace ccl {
namespace v1 {

ccl::event alltoall_sycl_single_node(sycl::queue& q,
                                     const void* send_buf,
                                     void* recv_buf,
                                     size_t count,
                                     ccl::datatype dtype,
                                     ccl_comm* comm,
                                     ccl_stream* global_stream,
                                     const vector_class<event>& deps,
                                     bool& done);

ccl::event alltoall_sycl(sycl::queue& q,
                         const void* send_buf,
                         void* recv_buf,
                         size_t count,
                         ccl::datatype dtype,
                         ccl_comm* comm,
                         ccl_stream* op_stream,
                         const alltoall_attr& attr,
                         const vector_class<event>& deps,
                         bool& done);
} // namespace v1
} // namespace ccl

ccl::event alltoall_large(const void* send_buf,
                          void* recv_buf,
                          size_t count,
                          ccl::datatype dtype,
                          ccl_comm* comm,
                          ccl_stream* global_stream,
                          const ccl::vector_class<ccl::event>& deps);
