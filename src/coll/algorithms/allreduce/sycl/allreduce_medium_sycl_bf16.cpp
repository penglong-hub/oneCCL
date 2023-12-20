#include "coll/algorithms/allreduce/sycl/allreduce_medium_sycl.hpp"

sycl_allreduce_medium<sycl::_V1::ext::oneapi::bfloat16> ar_medium_bf16;

ALLREDUCE_MEDIUM_API(bf16);
