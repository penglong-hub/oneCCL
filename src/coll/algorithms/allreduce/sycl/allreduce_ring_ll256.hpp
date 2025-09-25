#pragma once

#include "coll/algorithms/utils/sycl_coll_base.hpp"

ccl::event arc_allreduce(const void *src,
                         void *dst,
                         size_t count,
                         ccl::datatype dtype,
                         ccl::reduction reduction,
                         ccl_comm *comm,
                         ccl_stream *global_stream);
