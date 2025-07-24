#pragma once

#include "coll/algorithms/utils/sycl_coll_base.hpp"

#define ARC_NUM (16)

#define LL256_BUF_SIZE    (32 * 1024 * 1024)
#define GATHER_BUF_OFFSET (LL256_BUF_SIZE / 2)

ccl::event arc_allreduce(const void *src,
                         void *dst,
                         size_t count,
                         ccl::datatype dtype,
                         ccl::reduction reduction,
                         ccl_comm *comm,
                         ccl_stream *global_stream);
