#include "coll/algorithms/utils/sycl_selection.hpp"

#include "coll/algorithms/utils/sycl_coll_base.hpp"
#include "common/request/request.hpp"
#include "common/event/impls/host_event.hpp"
#include "sched/entry/ack_accept_entry.hpp"
#include "sched/entry/ack_report_entry.hpp"
#include "coll/algorithms/send/sycl/send_sycl.hpp"
#include "sched/entry/ze/ze_pt2pt_barrier_entry.hpp"

namespace ccl {
namespace v1 {

ccl::event send_sycl(sycl::queue& q,
                     const void* send_buf,
                     size_t send_count,
                     ccl::datatype dtype,
                     int peer_rank,
                     ccl_comm* comm,
                     ccl_stream* global_stream,
                     const pt2pt_attr& attr,
                     const vector_class<event>& deps,
                     bool& done) {
    ccl_comm* node_comm = comm->get_node_comm().get();
    auto node_peer_rank = node_comm->get_rank_from_global(peer_rank);
    auto node_curr_rank = node_comm->rank();

    LOG_DEBUG("build sycl SEND buf: ", send_buf, " and peer_rank: ", node_peer_rank);
    CCL_THROW_IF_NOT(
        node_peer_rank > CCL_INVALID_PEER_RANK_IDX && node_peer_rank < node_comm->size(),
        "invalid peer_rank: ",
        node_peer_rank,
        " for send op");

    const std::vector<ze_handle_exchange_entry::mem_desc_t> buffer{
        { (void*)send_buf, ccl::ze::ipc_mem_type::memory }, // 0 idx
    };

    int bytes = ccl::get_datatype_size(dtype) * send_count;
    std::vector<ze_event_handle_t> wait_events{};
    ze_event_handle_t out_event{};
    ccl::utils::pt2pt_handle_exchange_info info{ node_peer_rank,
                                                 ccl::utils::pt2pt_handle_exchange_role::sender };

    if (!ccl::global_data::env().sycl_pt2pt_read) {
        info.role = ccl::utils::pt2pt_handle_exchange_role::receiver;
    }

    ccl_coll_param param = ccl_coll_param::create_send_param(
        send_buf, send_count, dtype, peer_rank, attr, comm, global_stream, deps);
    ccl_coll_attr coll_attr{};
    ccl_sched* sched = ccl_sched::create(param, coll_attr);

    int skip_rank = ccl_comm::invalid_rank;

    ze_handle_exchange_entry* exchange_entry =
        new ze_handle_exchange_entry(sched, node_comm, buffer, skip_rank, info);
    exchange_entry->start();
    entry_factory::create<ze_pt2pt_barrier_entry>(sched, node_comm, info.peer_rank);

    while (!exchange_entry->is_completed()) {
        exchange_entry->update();
    }

    ccl_sched_id_t pt2pt_ack_tag = node_comm->get_atl_comm()->tag_creator->get_pt2pt_ack_tag();
    ccl::event ret_evt;

    if (!ccl::global_data::env().sycl_pt2pt_read) {
        LOG_DEBUG("build sycl SEND: write mode is enabled");
        ccl_buffer out_buf;
        sched->get_memory().handle_manager.get(
            0 /*rank must be 0*/, 0 /*handle_idx*/, out_buf, node_comm, true /*pt2pt_op*/);

        CCL_THROW_IF_NOT(out_buf.get_ptr(),
                         "Failed to get peer's pointer in write approach on sycl send side");

        std::vector<sycl::event> sycl_deps;

        sycl::event copy_event = q.memcpy(out_buf.get_ptr(), send_buf, bytes, sycl_deps);
        copy_event.wait();
        ret_evt = ccl::create_event(copy_event);

        entry_factory::create<ack_report_entry>(
            sched, pt2pt_ack_tag, node_peer_rank, node_curr_rank, node_comm);
    }
    else {
        LOG_DEBUG("build sycl SEND: read mode is enabled");
        entry_factory::create<ack_accept_entry>(sched, pt2pt_ack_tag, node_peer_rank, node_comm);
        LOG_DEBUG("build sycl SEND: ack_accept_entry is created");
        ret_evt = ccl::event();
    }

    done = true;
    return ret_evt;
}

} // namespace v1
} // namespace ccl
