#pragma once

#define SYCL_ALLREDUCE_FUNCTIONS(MSGSIZE) \
    void init_allreduce_##MSGSIZE(ccl::datatype dtype, \
                                  sycl::queue& queue, \
                                  ccl_comm* comm, \
                                  ccl_stream* stream, \
                                  uint32_t rank_in, \
                                  uint32_t world_in); \
    ccl::event run_allreduce_##MSGSIZE( \
        ccl::datatype dtype, sycl::queue q, const void* in_buf, void* out_buf, size_t count);

SYCL_ALLREDUCE_FUNCTIONS(small)
SYCL_ALLREDUCE_FUNCTIONS(medium)
SYCL_ALLREDUCE_FUNCTIONS(large)

namespace ccl {

namespace v1 {

event allreduce_sycl(sycl::queue q,
                     const void* send_buf,
                     void* recv_buf,
                     size_t count,
                     datatype dtype,
                     reduction reduction,
                     const communicator& comm,
                     const stream& op_stream,
                     const allreduce_attr& attr,
                     const vector_class<event>& deps,
                     bool& done);

} // namespace v1

} // namespace ccl
