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

    auto* tagc = node_comm->get_atl_comm()->tag_creator.get();
    auto comm_id = comm->get_atl_comm()->get_comm_id();
    auto [sync_ready, sync_done] = tagc->get_pt2pt_sync_tags();
    uint64_t tag_ready = tagc->create(node_peer_rank, comm_id, sync_ready);
    uint64_t tag_done = tagc->create(node_peer_rank, comm_id, sync_done);

    if (send_count == 0 || comm->size() == 1) {
        LOG_DEBUG("send_sycl_single_node: count is 0 or comm size is 1, skipping send");
        auto sycl_deps = get_sycl_events(deps);
        sycl::event barrier = submit_wait_on_events(sycl_queue, sycl_deps);

        sycl::event ack_event = post_host_task_ack(sycl_queue,
                                                   std::vector<sycl::event>{ barrier },
                                                   comm,
                                                   /*do_send_ack*/ false,
                                                   node_peer_rank,
                                                   tag_done);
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

    comm->set_handle_exchange_data(std::shared_ptr<ze_handle_exchange_entry>(exchange_entry),
                                   std::shared_ptr<ccl_sched>(sched));

    ccl::event ret_evt;
    auto sycl_deps = get_sycl_events(deps);

    // Write mode => we do a device memcpy (local->remote) then ack-report
    if (!ccl::global_data::env().sycl_pt2pt_read) {
        LOG_DEBUG("send_sycl_single_node: write mode enabled");

        // in write mode we have to wait for confirmation from receiver to ensure readiness
        sycl::event sync_event = pt2pt_pre_sync(sycl_queue,
                                                sycl_deps,
                                                comm,
                                                /*do_send=*/false,
                                                node_peer_rank,
                                                tag_ready);

        ccl_buffer out_buf;
        sched->get_memory().handle_manager.get(0, 0, out_buf, node_comm, /*pt2pt_op=*/true);

        CCL_THROW_IF_NOT(out_buf.get_ptr(), "no pointer from peer in write mode");

        int bytes = ccl::get_datatype_size(dtype) * send_count;
        sycl::event copy_event = sycl_queue.memcpy(
            out_buf.get_ptr(), send_buf, bytes, std::vector<sycl::event>{ sync_event });

        sycl::event ack_event = post_host_task_ack(sycl_queue,
                                                   std::vector<sycl::event>{ copy_event },
                                                   comm,
                                                   /*do_send=*/true,
                                                   node_peer_rank,
                                                   tag_done);

        ret_evt = ccl::event::create_from_native(ack_event);

        LOG_DEBUG("send_sycl_single_node: ack_report done, ack_tag=", tag_done);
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
                                                tag_ready);

        sycl::event ack_event = post_host_task_ack(sycl_queue,
                                                   std::vector<sycl::event>{ sync_event },
                                                   comm,
                                                   /*do_send=*/false,
                                                   node_peer_rank,
                                                   tag_done);

        ret_evt = ccl::event::create_from_native(ack_event);

        LOG_DEBUG("send_sycl_single_node: ack_accept done, ack_tag=", tag_done);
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
    auto node_comm = comm->get_node_comm();
    auto& g_shared_res = *ccl::global_data::get().shared_data;

    // get the operation ID from the shared handshake
    thread_local int op_id = g_shared_res.get_shared_op_id(comm->global_current_id + node_comm->rank() * 10, true);

    // sycl::event recv_ready_event = g_shared_res.get_receiver_ready_event(op_id);

    auto sycl_deps = get_sycl_events(deps);
    // sycl_deps.push_back(recv_ready_event);

    sycl::queue queue = global_stream->get_native_stream();

    // auto& handshake = g_shared_res.handshakes[op_id];
    // LOG_INFO("handshake.recv_published == ", handshake.recv_published);
    // std::unique_lock<std::mutex> lk(handshake.m);
    // handshake.cv.wait(lk);

    char* peer_recv_ptr;
    size_t bytes = ccl::get_datatype_size(dtype) * send_count;
    // Wait for the host handshake that "recv_published" is set
    //if (!group_impl::is_group_active) 
    // завернуть всё в асинхронные sycl host таски
    // sycl::buffer<int, 1> dummy_buf(1);
    auto e = queue.submit([=, &g_shared_res, &peer_recv_ptr](sycl::handler &h) {
        h.depends_on(sycl_deps);
        h.host_task([=, &g_shared_res, &peer_recv_ptr]() {
            thread_local auto& handshake = g_shared_res.handshakes[op_id];
            LOG_INFO("global id send(): ", comm->global_current_id + node_comm->rank() * 10);
            LOG_INFO("node_comm->rank send(): ", node_comm->rank());
            LOG_INFO("peer rank send(): ", peer_rank);
            LOG_INFO("send op id: ", op_id);
            LOG_INFO("handshake.recv_published == ", handshake.recv_published);
            std::unique_lock<std::mutex> lk(handshake.m);
            // while (!handshake.recv_published) {
                // в общем и в целом с CVшками явно что-то не так. Надо разбираться
                // также вероятно какие-то проблемы с запуском второго сенд кёрнела
                handshake.cv_send.wait(lk);
            // }
            // handshake.recv_published = false;
            LOG_INFO("handshake done on send side");

    // publish local pointer if needed
    g_shared_res.do_ipc_exchangeExt(comm,
                                    g_shared_res.pt2pt_hash_table,
                                    global_stream,
                                    { const_cast<void*>(send_buf) },
                                    comm->global_current_id,
                                    true /* is_pt2pt */
    );

            LOG_INFO("send_mt_sycl_single_node: second host_task started");
            using arr_t = std::array<char*, 1>;
            arr_t remote_ptrs = g_shared_res.get_ipc_ptrsExt<char, 1>(node_comm,
                g_shared_res.hash_table,
                /*comm_index=*/0,
                /*handle_index=*/0,
                const_cast<void*>(send_buf),
                comm->global_current_id);
            LOG_INFO("send_mt_sycl_single_node: ipc exhange finished on send side");
            peer_recv_ptr = remote_ptrs[peer_rank];
            LOG_INFO("send_mt_sycl_single_node: received peer_recv_ptr");
            // pointer is correct, but somehow the crash happens later
            LOG_INFO("send_mt_sycl_single_node: recv buf from ipc exchange == ", (void *)peer_recv_ptr);
        });
        // auto acc = dummy_buf.get_access<sycl::access::mode::read_write>(h);
    });

    // Now we safely get the receiver pointer
    using arr_t = std::array<char*, 1>;
    arr_t remote_ptrs = g_shared_res.get_ipc_ptrsExt<char, 1>(node_comm,
                                                              g_shared_res.pt2pt_hash_table,
                                                              /*comm_index=*/0,
                                                              /*handle_index=*/0,
                                                              const_cast<void*>(send_buf),
                                                              comm->global_current_id);

    auto e2 = queue.submit([=, &g_shared_res](sycl::handler &h) {
        h.depends_on(e1);
        h.host_task([=, &g_shared_res]() {
            LOG_INFO("send_mt_sycl_single_node: third host_task started");
            auto& handshake = g_shared_res.handshakes[op_id];
            std::lock_guard<std::mutex> lk(handshake.m);
            handshake.copy_done = true;
            handshake.cv_recv.notify_one();
        });
    });

    done = true;

    // {
        // auto& handshake = g_shared_res.handshakes[op_id];
        // std::unique_lock<std::mutex> lk(handshake.m);
        // while (!handshake.recv_published) {
        //     handshake.cv.wait(lk);
        // }
        // handshake.recv_published = false;
    // }

    // publish local pointer if needed
    // g_shared_res.do_ipc_exchangeExt(comm,
    //                                 g_shared_res.hash_table,
    //                                 global_stream,
    //                                 { const_cast<void*>(send_buf) },
    //                                 comm->global_current_id,
    //                                 true /* is_pt2pt */
    // );

    // Wait for the "receiver_ready_event" from the global map
    // sycl::event recv_ready_event = g_shared_res.get_receiver_ready_event(op_id);

    // Now we safely get the receiver pointer
    // using arr_t = std::array<char*, 1>;
    // arr_t remote_ptrs = g_shared_res.get_ipc_ptrsExt<char, 1>(node_comm,
    //                                                           g_shared_res.hash_table,
    //                                                           /*comm_index=*/0,
    //                                                           /*handle_index=*/0,
    //                                                           const_cast<void*>(send_buf),
    //                                                           comm->global_current_id);

    // char* peer_recv_ptr = remote_ptrs[peer_rank];

    // do device memcpy, depending on the receiver’s event
    // auto sycl_deps = get_sycl_events(deps);
    // sycl_deps.push_back(recv_ready_event);
    // size_t bytes = ccl::get_datatype_size(dtype) * send_count;
    // sycl::event copy_event = q.memcpy(peer_recv_ptr, send_buf, bytes, sycl_deps);

    // store that event for the receiver
    // g_shared_res.copy_event = copy_event;
    g_shared_res.copy_event = e1;
    // signal "copy_done" if the receiver is waiting host-side
    // {
    //     auto& handshake = g_shared_res.handshakes[op_id];
    //     std::lock_guard<std::mutex> lk(handshake.m);
    //     handshake.copy_done = true;
    //     handshake.cv.notify_one();
    // }

    done = true;
    // return ccl::event::create_from_native(copy_event);
    return ccl::event::create_from_native(e1);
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
