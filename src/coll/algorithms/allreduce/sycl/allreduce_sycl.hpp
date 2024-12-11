#pragma once

#define SYCL_ALLREDUCE_FUNCTIONS(MSGSIZE) \
    void init_allreduce_##MSGSIZE(ccl::datatype dtype, \
                                  sycl::queue& queue, \
                                  ccl_comm* comm, \
                                  ccl_stream* stream, \
                                  uint32_t rank_in, \
                                  uint32_t world_in); \
    ccl::event run_allreduce_##MSGSIZE(ccl::datatype dtype, \
                                       sycl::queue& q, \
                                       const void* in_buf, \
                                       void* out_buf, \
                                       size_t count, \
                                       const ccl::vector_class<ccl::event>& deps, \
                                       bool& done);

SYCL_ALLREDUCE_FUNCTIONS(small)
SYCL_ALLREDUCE_FUNCTIONS(medium)
SYCL_ALLREDUCE_FUNCTIONS(large)

namespace ccl {

namespace v1 {
event allreduce_sycl(sycl::queue& q,
                     const void* send_buf,
                     void* recv_buf,
                     size_t count,
                     datatype dtype,
                     reduction reduction,
                     ccl_comm* comm,
                     ccl_stream* op_stream,
                     const allreduce_attr& attr,
                     const vector_class<event>& deps,
                     bool& done);

} // namespace v1

} // namespace ccl

enum class allreduce_scaleout_algo { direct, rabenseifner, ring };

ccl::event allreduce_small(const void* send_buf,
                           void* recv_buf,
                           size_t count,
                           ccl::datatype dtype,
                           ccl::reduction reduction,
                           ccl_comm* comm,
                           ccl_stream* global_stream,
                           const ccl::vector_class<ccl::event>& deps);

ccl::event allreduce_large(const void* send_buf,
                           void* recv_buf,
                           size_t count,
                           ccl::datatype dtype,
                           ccl::reduction reduction,
                           ccl_comm* comm,
                           ccl_stream* global_stream,
                           const ccl::vector_class<ccl::event>& deps);

ccl::event allreduce_scaleout_sycl(sycl::queue& q,
                                   const void* send_buf,
                                   void* recv_buf,
                                   size_t count,
                                   ccl::datatype dtype,
                                   ccl::reduction reduction,
                                   ccl_comm* comm,
                                   const ccl::vector_class<ccl::event>& deps,
                                   allreduce_scaleout_algo algo,
                                   bool original_deps,
                                   bool& done,
                                   bool is_cpu_buffers = false);
