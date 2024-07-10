#pragma once
#include "oneapi/ccl/types.hpp"
#include "oneapi/ccl/environment.hpp"
#include "comm/comm.hpp"

#if defined(CCL_ENABLE_ZE) || defined(CCL_ENABLE_SYCL)
#include "comm/comm_interface.hpp"
#endif //#if defined(CCL_ENABLE_ZE) || defined(CCL_ENABLE_SYCL)

#include "common/global/global.hpp"
#include "coll/selection/selection.hpp"

std::vector<sycl::event> get_sycl_events(const ccl::vector_class<ccl::event>& deps);

ccl_selector_param create_ccl_selector_param(ccl_coll_type ctype,
                                             size_t count,
                                             ccl::datatype dtype,
                                             ccl_comm* comm,
                                             ccl_stream* stream,
                                             void* buf,
                                             ccl::reduction reduction = ccl::reduction::custom,
                                             bool is_vector_buf = false,
                                             bool is_sycl_buf = false,
                                             int peer_rank = CCL_INVALID_PEER_RANK_IDX,
                                             ccl_coll_algo hint_algo = {},
                                             bool is_scaleout = false);

bool can_use_sycl_kernels(const ccl_selector_param& param);
