#include "coll/algorithms/allreduce/sycl/allreduce_medium_sycl.hpp"

sycl_allreduce_medium<sycl::half> ar_medium_fp16;

ALLREDUCE_MEDIUM_API(fp16);
