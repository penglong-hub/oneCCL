#pragma once

#include "coll/selection/selector_wrapper.hpp"

bool ccl_is_direct_algo(const ccl_selector_param& param);
bool ccl_is_device_side_algo(const ccl_selector_param& param);
bool ccl_is_offload_pt2pt_algo(const ccl_selector_param& param);

bool ccl_can_use_topo_algo(const ccl_selector_param& param);

bool ccl_can_use_datatype(ccl_coll_algo algo, const ccl_selector_param& param);

// utils
// pt2pt: send or recv is considered like a unique "collective"
// operation, that's why send or recv has own selector, int this case
// we have to set the same env in send and recv
#if defined(CCL_ENABLE_SYCL) && defined(CCL_ENABLE_ZE)
void set_offload_pt2pt_mpi_env();
#endif // CCL_ENABLE_SYCL && CCL_ENABLE_ZE
bool use_pt2pt_offload_algo();
