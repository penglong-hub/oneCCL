
/*
*
*  (C) 2001 by Argonne National Laboratory.
*      See COPYRIGHT in top-level directory.
*/

#include "coll/algorithms/algorithms.hpp"
#include "coll/coll_util.hpp"
#include "sched/entry/factory/entry_factory.hpp"

ccl::status ccl_coll_build_direct_send(ccl_sched* sched,
                                       ccl_buffer buf,
                                       size_t count,
                                       const ccl_datatype& dtype,
                                       int peer_rank,
                                       ccl_comm* comm) {
    ccl::status status = ccl::status::success;

    LOG_DEBUG("build SEND: ", comm->rank(), ", count: ", count, ", peer_rank: ", peer_rank);
    CCL_THROW_IF_NOT(peer_rank > CCL_INVALID_PEER_RANK_IDX && peer_rank < comm->size(),
                     "invalid peer_rank: ",
                     peer_rank);
    entry_factory::create<send_entry>(sched, buf, count, dtype, peer_rank, comm);

    return status;
}

#if defined(CCL_ENABLE_SYCL) && defined(CCL_ENABLE_ZE)
ccl::status ccl_coll_build_topo_send(ccl_sched* sched,
                                     ccl_buffer buf,
                                     size_t count,
                                     const ccl_datatype& dtype,
                                     int peer_rank,
                                     ccl_comm* comm) {
    ccl::status status = ccl::status::success;
    CCL_THROW(std::string(__FUNCTION__) + " - not implemented");
    return status;
}
#endif // CCL_ENABLE_SYCL && CCL_ENABLE_ZE
