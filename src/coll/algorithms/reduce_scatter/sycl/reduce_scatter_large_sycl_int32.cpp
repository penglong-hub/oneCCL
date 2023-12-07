#include "coll/algorithms/reduce_scatter/sycl/reduce_scatter_large_sycl.hpp"

sycl_reduce_scatter_large<int32_t> rs_large_int32;

REDUCE_SCATTER_LARGE_API(int32);
