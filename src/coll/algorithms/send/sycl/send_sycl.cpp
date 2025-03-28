#include "coll/algorithms/utils/sycl_selection.hpp"
#include "coll/algorithms/utils/sycl_coll_base.hpp"
#include "common/request/request.hpp"
#include "common/event/impls/host_event.hpp"
#include "coll/algorithms/send/sycl/send_sycl.hpp"
#include "sched/entry/ze/ze_pt2pt_barrier_entry.hpp"

namespace ccl {
namespace v1 {

static ccl::event send_sycl_single_node(sycl::queue& q,
                                        const void* send_buf,
                                        size_t send_count,
                                        ccl::datatype dtype,
                                        int peer_rank,
                                        ccl_comm* comm,
                                        ccl_stream* global_stream,
                                        const pt2pt_attr& attr,
                                        const std::vector<ccl::event>& deps,
                                        bool& done) {
    ccl_comm* node_comm = comm->get_node_comm().get();
    auto node_peer_rank = node_comm->get_rank_from_global(peer_rank);
    auto node_curr_rank = node_comm->rank();
    auto sycl_queue = global_stream->get_native_stream();

    LOG_DEBUG("send_sycl_single_node: send_buf=",
              send_buf,
              ", count=",
              send_count,
              ", peer_rank=",
              node_peer_rank);

    if (send_count == 0) {
        auto sycl_deps = get_sycl_events(deps);
        sycl::event barrier = submit_wait_on_events(sycl_queue, sycl_deps);

        ccl_sched_id_t pt2pt_ack_tag = node_comm->get_atl_comm()->tag_creator->get_pt2pt_ack_tag();
        sycl::event ack_event = post_host_task_ack(sycl_queue,
                                                   std::vector<sycl::event>{ barrier },
                                                   comm,
                                                   /*do_send_ack*/ false,
                                                   node_peer_rank,
                                                   pt2pt_ack_tag);
        done = true;
        return ccl::event::create_from_native(ack_event);
    }

    std::vector<ze_handle_exchange_entry::mem_desc_t> buffer{ { const_cast<void*>(send_buf),
                                                                ccl::ze::ipc_mem_type::memory } };

    ccl::utils::pt2pt_handle_exchange_info info{ node_peer_rank,
                                                 ccl::utils::pt2pt_handle_exchange_role::sender };
    if (!ccl::global_data::env().sycl_pt2pt_read) {
        info.role = ccl::utils::pt2pt_handle_exchange_role::receiver;
    }

    ccl_coll_param param = ccl_coll_param::create_send_param(
        send_buf, send_count, dtype, peer_rank, attr, comm, global_stream, deps);
    ccl_coll_attr coll_attr{};
    ccl_sched* sched = ccl_sched::create(param, coll_attr);

    auto* exchange_entry =
        new ze_handle_exchange_entry(sched, node_comm, buffer, ccl_comm::invalid_rank, info);
    exchange_entry->start();

    while (!exchange_entry->is_completed()) {
        exchange_entry->update();
    }

    ccl_sched_id_t pt2pt_ack_tag = node_comm->get_atl_comm()->tag_creator->get_pt2pt_ack_tag();

    ccl::event ret_evt;
    auto sycl_deps = get_sycl_events(deps);

    // Write mode => we do a device memcpy (local->remote) then ack-report
    if (!ccl::global_data::env().sycl_pt2pt_read) {
        LOG_DEBUG("send_sycl_single_node: write mode enabled");

        ccl_buffer out_buf;
        sched->get_memory().handle_manager.get(0, 0, out_buf, node_comm, /*pt2pt_op=*/true);

        CCL_THROW_IF_NOT(out_buf.get_ptr(), "no pointer from peer in write mode");

        int bytes = ccl::get_datatype_size(dtype) * send_count;
        sycl::event copy_event = sycl_queue.memcpy(out_buf.get_ptr(), send_buf, bytes, sycl_deps);

        sycl::event ack_event = post_host_task_ack(sycl_queue,
                                                   std::vector<sycl::event>{ copy_event },
                                                   comm,
                                                   /*do_send=*/true,
                                                   node_peer_rank,
                                                   pt2pt_ack_tag);

        ret_evt = ccl::event::create_from_native(ack_event);

        LOG_DEBUG("send_sycl_single_node: ack_report done, ack_tag=", pt2pt_ack_tag);
    }
    // Read mode => remote side will do the copy, we only do ack-accept
    else {
        LOG_DEBUG("send_sycl_single_node: read mode enabled");

        // in read mode we have to send sync confirmation to reader (reciever)
        // this is needed to avoid situation when receiver will read before the data is ready
        sycl::event sync_event = pt2pt_pre_sync(sycl_queue,
                                                sycl_deps,
                                                comm,
                                                /*do_send=*/true,
                                                node_peer_rank,
                                                pt2pt_ack_tag);

        sycl::event ack_event = post_host_task_ack(sycl_queue,
                                                   std::vector<sycl::event>{ sync_event },
                                                   comm,
                                                   /*do_send=*/false,
                                                   node_peer_rank,
                                                   pt2pt_ack_tag);

        ret_evt = ccl::event::create_from_native(ack_event);

        LOG_DEBUG("send_sycl_single_node: ack_accept done, ack_tag=", pt2pt_ack_tag);
    }

    done = true;
    return ret_evt;
}

static ccl::event send_mt_sycl_single_node(sycl::queue& q,
                                           const void* send_buf,
                                           size_t send_count,
                                           ccl::datatype dtype,
                                           int peer_rank,
                                           ccl_comm* comm,
                                           ccl_stream* global_stream,
                                           const pt2pt_attr& /*attr*/,
                                           const std::vector<ccl::event>& deps,
                                           bool& done) {
    done = false;

    auto& g_shared_res = *ccl::global_data::get().shared_data;
    auto node_comm = comm->get_node_comm();

    g_shared_res.do_ipc_exchangeExt(comm,
                                    g_shared_res.hash_table,
                                    global_stream,
                                    { const_cast<void*>(send_buf) },
                                    0 /*exchange_id*/);

    using arr_t = std::array<char*, 1>;
    arr_t remote_ptrs =
        g_shared_res.get_ipc_ptrsExt<char, 1>(node_comm,
                                              g_shared_res.hash_table,
                                              /*comm_index=*/0,
                                              /*handle_index=*/0,
                                              const_cast<void*>(send_buf), // local_ptr
                                              /*exchange_id=*/0);

    // the peer's pointer is remote_ptrs[peer_rank]
    char* peer_recv_ptr = remote_ptrs[peer_rank];

    // do q.memcpy(...) from send_buf => peer_recv_ptr
    auto sycl_deps = get_sycl_events(deps);
    size_t bytes = ccl::get_datatype_size(dtype) * send_count;
    sycl::event copy_event = q.memcpy(peer_recv_ptr, send_buf, bytes, sycl_deps);

    sycl::event barrier_event = q.submit([&](sycl::handler& cgh) {
        cgh.depends_on(copy_event);
        cgh.host_task([=, &g_shared_res]() {
            // We are inside the queue host task, guaranteed to run after memcpy
            pthread_barrier_wait(&g_shared_res.barrier_waits[comm->global_current_id]);
        });
    });

    done = true;
    return ccl::event::create_from_native(barrier_event);
}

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
    bool is_single_node = false;
    bool is_single_card = false;
    if (ccl::global_data::env().backend == backend_mode::native) {
        const ccl::topo_manager& topo_manager = comm->get_topo_manager();
        is_single_node = topo_manager.is_single_node;
        is_single_card = topo_manager.is_single_card;
    }

    if (is_single_card) {
        LOG_DEBUG("send_sycl: read mode enabled: tiles on the same card are detected");
        ccl::global_data::env().sycl_pt2pt_read = 1;
    }

    if (is_single_node) {
        if (comm->is_multi_thread_instance() == true) {
            return send_mt_sycl_single_node(
                q, send_buf, send_count, dtype, peer_rank, comm, global_stream, attr, deps, done);
        }
        else {
            return send_sycl_single_node(
                q, send_buf, send_count, dtype, peer_rank, comm, global_stream, attr, deps, done);
        }
    }
    else {
        done = false;
        CCL_THROW("send_sycl: multi-node case is not supported yet");
        return ccl::event();
    }
}

} // namespace v1
} // namespace ccl
