#include "coll/algorithms/reduce_scatter/sycl/reduce_scatter_large_sycl.hpp"

sycl_reduce_scatter_large<sycl::_V1::ext::oneapi::bfloat16> rs_large_bf16;

REDUCE_SCATTER_LARGE_API(bf16);
