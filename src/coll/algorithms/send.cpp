
/*
*
*  (C) 2001 by Argonne National Laboratory.
*      See COPYRIGHT in top-level directory.
*/

#include "coll/algorithms/algorithms.hpp"
#include "coll/coll_util.hpp"
#include "common/utils/utils.hpp"
#include "sched/entry/factory/entry_factory.hpp"
#if defined(CCL_ENABLE_SYCL) && defined(CCL_ENABLE_ZE)
#include "sched/entry/ze/ze_dummy_entry.hpp"
#endif // CCL_ENABLE_SYCL && CCL_ENABLE_ZE

ccl::status ccl_coll_build_direct_send(ccl_sched* sched,
                                       ccl_buffer buf,
                                       size_t count,
                                       const ccl_datatype& dtype,
                                       int peer_rank,
                                       ccl_comm* comm) {
    ccl::status status = ccl::status::success;

    LOG_DEBUG("build direct SEND: ", comm->rank(), ", count: ", count, ", peer_rank: ", peer_rank);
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

    ccl_comm* node_comm = comm->get_node_comm().get();
    auto node_peer_rank = node_comm->get_rank_from_global(peer_rank);
    auto node_curr_rank = node_comm->rank();

    LOG_DEBUG("build topo SEND buf: ", buf.get_ptr(), " and peer_rank: ", node_peer_rank);
    CCL_THROW_IF_NOT(
        node_peer_rank > CCL_INVALID_PEER_RANK_IDX && node_peer_rank < node_comm->size(),
        "invalid peer_rank: ",
        node_peer_rank,
        " for send op");

    const std::vector<ze_handle_exchange_entry::mem_desc_t> buffer{
        { buf.get_ptr(), ccl::ze::ipc_mem_type::memory }, // 0 idx
    };

    std::vector<ze_event_handle_t> wait_events{};
    ze_event_handle_t out_event{};

    ccl::utils::pt2pt_handle_exchange_info info{ node_peer_rank,
                                                 ccl::utils::pt2pt_handle_exchange_role::sender };
    if (!ccl::global_data::env().ze_pt2pt_read) {
        info.role = ccl::utils::pt2pt_handle_exchange_role::receiver;
    }

    ccl::add_handle_exchange(sched,
                             node_comm,
                             wait_events,
                             out_event,
                             buffer,
                             ccl_comm::invalid_rank /*skip_rank*/,
                             nullptr,
                             0,
                             info);
    ccl::utils::clear_and_push_back(wait_events, out_event);   
    LOG_DEBUG("build SEND: add_handle_exchange is done");

    // Submit dummy ze_entry for earlier L0 submission of the workload
    entry_factory::create<ze_dummy_entry>(sched);

    // Dependencies output signal event has to be among wait events for comm_barrier
    if (!sched->is_deps_barrier() && sched->get_subsched_entry_parent_sched() &&
        sched->get_subsched_entry_parent_sched()->entries[0]->is_deps()) {
        wait_events.push_back(
            ((deps_entry*)(sched->get_subsched_entry_parent_sched()->entries[0].get()))->out_event);
    }

    // Submit comm_barrier to ensure synchronization for early submitted entries
    ccl::add_comm_barrier(sched, node_comm, wait_events, out_event);
    ccl::utils::clear_and_push_back(wait_events, out_event);

    ccl_sched_id_t pt2pt_ack_tag = node_comm->get_atl_comm()->tag_creator->get_pt2pt_ack_tag();

    if (!ccl::global_data::env().ze_pt2pt_read) {
        LOG_DEBUG("build SEND: write mode is enabled");
        entry_factory::create<copy_entry>(
            sched,
            buf,
            ccl_buffer(),
            count,
            dtype,
            copy_attr(node_peer_rank, 0, copy_direction::d2d, true /*pt2pt_op*/));
        LOG_DEBUG("build SEND: copy_entry is done");

        uint64_t ack_tag = node_comm->get_atl_comm()->tag_creator->create(
            node_curr_rank, node_comm->get_comm_id(), pt2pt_ack_tag, sched->get_op_id());
        ccl::utils::send_ack_to_peer(node_comm->get_atl_comm(), ack_tag, node_peer_rank);
    }
    else {
        uint64_t ack_tag = node_comm->get_atl_comm()->tag_creator->create(
            node_peer_rank, node_comm->get_comm_id(), pt2pt_ack_tag, sched->get_op_id());
        ccl::utils::recv_ack_from_peer(node_comm->get_atl_comm(), ack_tag, node_peer_rank);
        LOG_DEBUG("build SEND: recv_ack_from_peer is done with tag: ",
                  ack_tag,
                  ", comm_rank: ",
                  comm->rank(),
                  ", peer_rank: ",
                  node_peer_rank);
    }

    entry_factory::create<ze_execute_cmdlists_on_init_entry>(sched);
    return status;
}
#endif // CCL_ENABLE_SYCL && CCL_ENABLE_ZE
