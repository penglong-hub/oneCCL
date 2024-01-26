#include "coll/algorithms/reduce_scatter/sycl/reduce_scatter_large_sycl.hpp"

sycl_reduce_scatter_large<sycl::half> rs_large_fp16;

REDUCE_SCATTER_LARGE_API(fp16);
