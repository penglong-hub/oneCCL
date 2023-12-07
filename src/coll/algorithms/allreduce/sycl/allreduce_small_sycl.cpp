#include "coll/algorithms/allreduce/sycl/allreduce_small_sycl.hpp"

#define MAX_RANK 16

void *allreduce_small_buffer = NULL;
void *allreduce_small_buffers[MAX_RANK];
void *allreduce_small_sync_buffer[MAX_RANK];
size_t allreduce_small_offsets[MAX_RANK];
ze_ipc_mem_handle_t allreduce_small_ipc_handle[MAX_RANK];
int allreduce_small_buffer_index = 0;

#define SWITCH_INIT_TYPE(TYPE, ccl_type) \
    case ccl_type: \
        if (!ar_small_##TYPE.inited()) { \
            LOG_INFO("invoking small allreduce first time for datatype: ", ccl_type); \
            ar_small_##TYPE.init(queue, comm, stream, rank_in, world_in); \
        } \
        break;

#define SWITCH_RUN_TYPE(TYPE, ccl_type) \
    case ccl_type: \
        e = ar_small_##TYPE.allreduce(queue, in_buf, out_buf, count); \
        break;

#define SWITCH_TYPE_UNSUPPORTED(TYPE, ccl_type) \
    case ccl_type: \
        fprintf(stderr, "allreduce with bf16 not supported!\n"); \
        CCL_THROW("allreduce with bf16 not supported"); \
        break;

#if 1
#include "coll/algorithms/allreduce/sycl/allreduce_small_sycl.hpp"

sycl_allreducer_small<sycl::half> ar_small_fp16;
sycl_allreducer_small<sycl::_V1::ext::oneapi::bfloat16> ar_small_bf16;
sycl_allreducer_small<float> ar_small_fp32;
sycl_allreducer_small<int> ar_small_int32;

void init_allreduce_small(ccl::datatype dtype,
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
        default: CCL_THROW("unsupported datatype for allreduce"); assert(0);
    }
}

ccl::event run_allreduce_small(ccl::datatype dtype,
                               sycl::queue queue,
                               const void *in_buf,
                               void *out_buf,
                               size_t count) {
    ccl::event e;
    switch (dtype) {
        SWITCH_RUN_TYPE(fp16, ccl::datatype::float16)
        SWITCH_RUN_TYPE(bf16, ccl::datatype::bfloat16)
        SWITCH_RUN_TYPE(fp32, ccl::datatype::float32)
        SWITCH_RUN_TYPE(int32, ccl::datatype::int32)
        default: CCL_THROW("unsupported datatype for allreduce"); assert(0);
    }
    return e;
}

#else

#include "coll/algorithms/allreduce/allreduce_small_sycl_noesimd.hpp"

sycl_allreducer_small<sycl::half> ar_small_fp16;
sycl_allreducer_small<float> ar_small_fp32;
sycl_allreducer_small<int> ar_small_int32;

void init_allreduce_small(ccl::datatype dtype,
                          sycl::queue &queue,
                          ccl_comm *comm,
                          ccl_stream *stream,
                          uint32_t rank_in,
                          uint32_t world_in) {
    switch (dtype) {
        SWITCH_INIT_TYPE(fp16, ccl::datatype::float16)
        SWITCH_TYPE_UNSUPPORTED(bf16, ccl::datatype::bfloat16)
        SWITCH_INIT_TYPE(fp32, ccl::datatype::float32)
        SWITCH_INIT_TYPE(fp32, ccl::datatype::int32)
        default: CCL_THROW("unsupported datatype for allreduce"); assert(0);
    }
}

ccl::event run_allreduce_small(ccl::datatype dtype,
                               sycl::queue queue,
                               const void *in_buf,
                               void *out_buf,
                               size_t count) {
    ccl::event e;
    switch (dtype) {
        SWITCH_RUN_TYPE(fp16, ccl::datatype::float16)
        SWITCH_TYPE_UNSUPPORTED(bf16, ccl::datatype::bfloat16)
        SWITCH_RUN_TYPE(fp32, ccl::datatype::float32)
        SWITCH_RUN_TYPE(int32, ccl::datatype::int32)
        default: CCL_THROW("unsupported datatype for allreduce"); assert(0);
    }
    return e;
}

#endif
