#include "coll/algorithms/allgatherv/sycl/allgatherv_medium_sycl.hpp"

sycl_allgatherv_medium<sycl::half> agv_medium_fp16;
sycl_allgatherv_medium<sycl::_V1::ext::oneapi::bfloat16> agv_medium_bf16;
sycl_allgatherv_medium<float> agv_medium_fp32;
sycl_allgatherv_medium<int> agv_medium_int32;

#define SWITCH_INIT_TYPE(TYPE, ccl_type) \
    case ccl_type: \
        if (!agv_medium_##TYPE.inited()) { \
            LOG_INFO("invoking allgatherv medium kernel first time for datatype: ", ccl_type); \
            agv_medium_##TYPE.init(queue, comm, stream, rank_in, world_in); \
        } \
        break;

void init_allgatherv_medium(ccl::datatype dtype,
                            sycl::queue &queue,
                            ccl_comm *comm,
                            ccl_stream *stream,
                            uint32_t rank_in,
                            uint32_t world_in) {
    switch (dtype) {
        SWITCH_INIT_TYPE(fp16, ccl::datatype::float16)
        SWITCH_INIT_TYPE(bf16, ccl::datatype::bfloat16)
        SWITCH_INIT_TYPE(fp32, ccl::datatype::float32)
        SWITCH_INIT_TYPE(int32, ccl::datatype::int32)
        default: CCL_THROW("unsupported datatype for allgatherv"); assert(0);
    }
}

#define SWITCH_RUN_TYPE(TYPE, ccl_type) \
    case ccl_type: \
        e = agv_medium_##TYPE.allgatherv(queue, send_buf, send_count, recv_buf, recv_counts, done); \
        break;

ccl::event run_allgatherv_medium(ccl::datatype dtype,
                                 sycl::queue &queue,
                                 const void *send_buf,
                                 size_t send_count,
                                 void *recv_buf,
                                 const ccl::vector_class<size_t> &recv_counts,
                                 bool &done) {
    ccl::event e;
    switch (dtype) {
        SWITCH_RUN_TYPE(fp16, ccl::datatype::float16)
        SWITCH_RUN_TYPE(bf16, ccl::datatype::bfloat16)
        SWITCH_RUN_TYPE(fp32, ccl::datatype::float32)
        SWITCH_RUN_TYPE(int32, ccl::datatype::int32)
        default: CCL_THROW("unsupported datatype for allgatherv"); assert(0);
    }
    return e;
}
