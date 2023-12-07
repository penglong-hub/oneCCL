#include "coll/algorithms/allreduce/sycl/allreduce_large_sycl.hpp"

sycl_allreduce_large<sycl::half> ar_large_fp16;

ALLREDUCE_LARGE_API(fp16);
