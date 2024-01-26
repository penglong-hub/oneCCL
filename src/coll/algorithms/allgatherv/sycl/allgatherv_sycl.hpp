#pragma once

#define SYCL_ALLGATHERV_FUNCTIONS(MSGSIZE) \
    void init_allgatherv_##MSGSIZE(ccl::datatype dtype, \
                                   sycl::queue& queue, \
                                   ccl_comm* comm, \
                                   ccl_stream* stream, \
                                   uint32_t rank_in, \
                                   uint32_t world_in); \
    ccl::event run_allgatherv_##MSGSIZE(ccl::datatype dtype, \
                                        sycl::queue q, \
                                        const void* send_buf, \
                                        size_t send_count, \
                                        void* rev_buf, \
                                        const ccl::vector_class<size_t>& recv_counts, \
                                        bool& done);

SYCL_ALLGATHERV_FUNCTIONS(small)
SYCL_ALLGATHERV_FUNCTIONS(medium)

ccl::event allgatherv_impl(const void* send_buf,
                           size_t send_count,
                           void* recv_buf,
                           const ccl::vector_class<size_t>& recv_counts,
                           ccl::datatype dtype,
                           const ccl::communicator& comm,
                           const ccl::stream& op_stream,
                           const ccl::allgatherv_attr& attr,
                           const ccl::vector_class<ccl::event>& deps);

namespace ccl {
namespace v1 {

ccl::event allgather_sycl(sycl::queue q,
                          const void* send_buf,
                          size_t send_count,
                          void* recv_buf,
                          const ccl::vector_class<size_t>& recv_counts,
                          ccl::datatype dtype,
                          const ccl::communicator& comm,
                          const stream& op_stream,
                          const allgatherv_attr& attr,
                          const vector_class<event>& deps,
                          bool& done);
} // namespace v1
} // namespace ccl
