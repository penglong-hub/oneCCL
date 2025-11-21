#pragma once

#include "coll/algorithms/utils/sycl_coll_base.hpp"
#include "coll/algorithms/utils/sycl_selection.hpp"
#include "oneapi/ccl/config.h"
namespace ccl {
namespace v1 {

ccl::event send_sycl(sycl::queue q,
                     const void* send_buf,
                     size_t send_count,
                     ccl::datatype dtype,
                     int peer_rank,
                     ccl_comm* global_comm,
                     ccl_stream* global_stream,
                     const pt2pt_attr& attr,
                     const vector_class<event>& deps,
                     bool& done);

} // namespace v1
} // namespace ccl

ccl::event send_ll(const void* send_buf,
                   size_t send_count,
                   ccl::datatype dtype,
                   int peer_rank,
                   ccl_comm* comm,
                   ccl_stream* global_stream,
                   const ccl::vector_class<ccl::event>& deps,
                   bool& done);
