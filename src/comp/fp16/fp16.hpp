#pragma once

#include "oneapi/ccl/types.hpp"

#ifdef CCL_FP16_TARGET_ATTRIBUTES
#ifdef CCL_FP16_AVX512FP16_COMPILER
__attribute__((target("avx512fp16,avx512bw,avx512vl,f16c")))
#else
__attribute__((target("avx512bw,avx512vl,f16c")))
#endif // CCL_FP16_AVX512FP16_COMPILER
void ccl_fp16_reduce(
    const void* in_buf,
    size_t in_cnt,
    void* inout_buf,
    size_t* out_cnt,
    ccl::reduction reduction_op);
__attribute__((target("f16c"))) void ccl_convert_fp32_to_fp16(const void* src, void* dst);
__attribute__((target("f16c"))) void ccl_convert_fp16_to_fp32(const void* src, void* dst);
#else // CCL_FP16_TARGET_ATTRIBUTES
void ccl_fp16_reduce(const void* in_buf,
                     size_t in_cnt,
                     void* inout_buf,
                     size_t* out_cnt,
                     ccl::reduction reduction_op);
void ccl_convert_fp32_to_fp16(const void* src, void* dst);
void ccl_convert_fp16_to_fp32(const void* src, void* dst);
#endif // CCL_FP16_TARGET_ATTRIBUTES
