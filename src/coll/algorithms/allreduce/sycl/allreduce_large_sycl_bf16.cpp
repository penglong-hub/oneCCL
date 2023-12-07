#include "coll/algorithms/allreduce/sycl/allreduce_large_sycl.hpp"

sycl_allreduce_large<sycl::_V1::ext::oneapi::bfloat16> ar_large_bf16;

ALLREDUCE_LARGE_API(bf16);
