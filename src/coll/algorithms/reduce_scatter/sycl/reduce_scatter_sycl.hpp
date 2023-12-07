#pragma once

#define SYCL_REDUCE_SCATTER_FUNCTIONS(MSGSIZE) \
    void init_reduce_scatter_##MSGSIZE(ccl::datatype dtype, \
                                       sycl::queue &queue, \
                                       ccl_comm *comm, \
                                       ccl_stream *stream, \
                                       uint32_t rank_in, \
                                       uint32_t world_in); \
    ccl::event run_reduce_scatter_##MSGSIZE(ccl::datatype dtype, \
                                            sycl::queue q, \
                                            const void *send_buf, \
                                            void *rev_buf, \
                                            size_t recv_count, \
                                            bool &done);

SYCL_REDUCE_SCATTER_FUNCTIONS(small)
SYCL_REDUCE_SCATTER_FUNCTIONS(medium)
SYCL_REDUCE_SCATTER_FUNCTIONS(large)

namespace ccl {

namespace v1 {

ccl::event reduce_scatter_sycl(sycl::queue q,
                               const void *send_buf,
                               void *recv_buf,
                               size_t recv_count,
                               datatype dtype,
                               reduction reduction,
                               const ccl::communicator &comm,
                               const stream &op_stream,
                               bool &done);

}

} // namespace ccl
