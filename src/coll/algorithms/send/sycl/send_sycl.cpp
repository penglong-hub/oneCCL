#include "coll/algorithms/utils/sycl_selection.hpp"
#include "coll/algorithms/utils/sycl_coll_base.hpp"
#include "common/request/request.hpp"
#include "common/event/impls/host_event.hpp"
#include "coll/algorithms/send/sycl/send_sycl.hpp"
#include "sched/entry/ze/ze_pt2pt_barrier_entry.hpp"
#include "coll/group/group.hpp"
#include <chrono>
#include <memory>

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
                                           bool& done)
{
    auto node_comm = comm->get_node_comm();
    auto& g = *ccl::global_data::get().shared_data;
    sycl::queue queue = global_stream->get_native_stream();

    const int src = node_comm->rank();
    const int dst = peer_rank;
    const uint64_t dir_key = ccl::make_key(comm->global_current_id, src, dst);
    LOG_INFO("send_mt_sycl key data: ", comm->global_current_id, ' ', src, ' ', dst, " key: ", dir_key);

    LOG_DEBUG("send_mt_sycl: src=", src, " dst=", dst, " key=", dir_key);

    // Check if group API is active
    if (group_impl::is_group_active) {
        LOG_DEBUG("send_mt_sycl: using group API path");
        
        // Try immediate lookup for pre-registered buffer
        // void* peer_recv_ptr = g.get_recv_buffer(dir_key);
        // if (peer_recv_ptr) {
        //     LOG_INFO("1ST CASE");
        //     LOG_DEBUG("send_mt_sycl: using fast path, ptr=", peer_recv_ptr);
        //     auto sycl_deps = get_sycl_events(deps);
        //     size_t bytes = ccl::get_datatype_size(dtype) * send_count;
        //     sycl::event e = queue.memcpy(peer_recv_ptr, send_buf, bytes, sycl_deps);
        //     queue.submit([=, &g](sycl::handler &h) {
        //         // h.depends_on(deps);
        //         h.host_task([=, &g]() {
        //             // std::unique_lock<std::mutex> lk(g.group_buffers[dir_key].mutex);
        //             g.group_buffers[dir_key].copy_done++;
        //             // g.group_buffers[dir_key].cv_done.notify_all(); // notify receiver if it's waiting for copy done
        //             LOG_INFO("send_mt_sycl: notified receiver for key=", dir_key);
        //         });
        //     });
        //     done = true;
        //     return ccl::event::create_from_native(e);
        // }

        // Wait for receiver to publish buffer (with timeout)
        LOG_DEBUG("send_mt_sycl: waiting for receiver buffer");
        printf("DEBUG: send waiting for key=%llu\n", (unsigned long long)dir_key);
        fflush(stdout);
        void* peer_recv_ptr;
        if (g.wait_for_group_buffer(src, dst, &peer_recv_ptr, /*timeout_ms*/ 10000)) {
            LOG_INFO("2ND CASE");
            LOG_DEBUG("send_mt_sycl: using slow path, ptr=", peer_recv_ptr);
            auto sycl_deps = get_sycl_events(deps);
            size_t bytes = ccl::get_datatype_size(dtype) * send_count;
            sycl::event e = queue.memcpy(peer_recv_ptr, send_buf, bytes, sycl_deps);
            e.wait();
            LOG_INFO("sender sycl queue address is: ", &global_stream);
            // auto e1 = queue.submit([=, &g](sycl::handler &h) {
                // h.depends_on(deps);
                // h.host_task([=, &g]() {
                    // std::unique_lock<std::mutex> lk(g.group_buffers[dir_key].mutex);
                {
                    std::lock_guard<std::mutex> global_lock(g.group_buffers_global_mutex);
                    LOG_INFO("SENDER SIDE g.group_buffers[", dir_key, "].copy_done was ", g.group_buffers_vec[src][dst].copy_done);
                    g.group_buffers_vec[src][dst].copy_done++;
                    LOG_INFO("SENDER SIDE g.group_buffers[", dir_key, "].copy_done now is ", g.group_buffers_vec[src][dst].copy_done);
                    LOG_INFO("SENDER SIDE g.group_buffers[", dir_key, "] address is: ", &g.group_buffers_vec[src][dst]);
                    // g.group_buffers[dir_key].cv_done.notify_all(); // notify receiver if it's waiting for copy done
                    LOG_INFO("send_mt_sycl: notified receiver for key=", dir_key);
                }
                // });
            // });
            done = true;
            return ccl::event::create_from_native(e);
            // return ccl::event::create_from_native(e1);
        }

        // LOG_INFO("ERROR CASE");
        // // Error case: couldn't find receiver buffer
        // LOG_ERROR("send_mt_sycl: timeout waiting for receiver buffer, key=", dir_key);
        // printf("DEBUG: send timeout for key=%llu\n", (unsigned long long)dir_key);
        // fflush(stdout);
        // done = false;
        return ccl::event();
    }
    else {
        auto node_comm = comm->get_node_comm();
        auto& g_shared_res = *ccl::global_data::get().shared_data;

        // get the operation ID from the shared handshake
        int op_id = g_shared_res.get_shared_op_id(comm->global_current_id, true);

    // Host task: wait for recv_published and fetch peer ptr
    auto e0 = queue.submit([&g, peer_ptr_shared, op_id, comm, global_stream, send_buf, dst, sycl_deps, node_comm](sycl::handler& h) {
        h.depends_on(sycl_deps);
        h.host_task([&g, peer_ptr_shared, op_id, comm, global_stream, send_buf, dst, node_comm]() {
            auto& hs = g.handshakes[op_id];
            LOG_INFO("send: waiting for recv_published, op_id=", op_id);
            std::unique_lock<std::mutex> lk(hs.m);
            hs.cv_send.wait(lk, [&]{ return hs.recv_published; });
            lk.unlock();

            // publish my send buffer
            g.do_ipc_exchangeExt(comm, g.hash_table, global_stream,
                                 { const_cast<void*>(send_buf) },
                                 comm->global_current_id, true);

    // publish local pointer if needed
    g_shared_res.do_ipc_exchangeExt(comm,
                                    g_shared_res.pt2pt_hash_table,
                                    global_stream,
                                    { const_cast<void*>(send_buf) },
                                    comm->global_current_id,
                                    true /* is_pt2pt */
    );

            int recv_exchange_id = comm->global_current_id + 1000000 + peer_rank;
            using arr_t = std::array<char*, 1>;
            auto remote_ptrs = g.get_ipc_ptrsExt<char, 1>(node_comm, g.hash_table,
                                                          0, 0,
                                                          const_cast<void*>(send_buf),
                                                          recv_exchange_id);
            *peer_ptr_shared = remote_ptrs[dst];
            LOG_INFO("send: got peer ptr=", (void*)*peer_ptr_shared);
        });
    });

    // Now we safely get the receiver pointer
    using arr_t = std::array<char*, 1>;
    arr_t remote_ptrs = g_shared_res.get_ipc_ptrsExt<char, 1>(node_comm,
                                                              g_shared_res.pt2pt_hash_table,
                                                              /*comm_index=*/0,
                                                              /*handle_index=*/0,
                                                              const_cast<void*>(send_buf),
                                                              comm->global_current_id);

    // notify receiver
    auto e2 = queue.submit([&g, op_id, e1](sycl::handler& h) {
        h.depends_on(e1);
        h.host_task([&g, op_id]() {
            auto& hs = g.handshakes[op_id];
            {
                std::lock_guard<std::mutex> lk(hs.m);
                hs.copy_done = true;
            }
            handshake.recv_published = false;
        }

        // publish local pointer if needed
        g_shared_res.do_ipc_exchangeExt(comm,
                                        g_shared_res.hash_table,
                                        global_stream,
                                        { const_cast<void*>(send_buf) },
                                        comm->global_current_id,
                                        true /* is_pt2pt */
        );

        // Wait for the "receiver_ready_event" from the global map
        sycl::event recv_ready_event = g_shared_res.get_receiver_ready_event(op_id);

        // Now we safely get the receiver pointer
        using arr_t = std::array<char*, 1>;
        arr_t remote_ptrs = g_shared_res.get_ipc_ptrsExt<char, 1>(node_comm,
                                                                g_shared_res.hash_table,
                                                                /*comm_index=*/0,
                                                                /*handle_index=*/0,
                                                                const_cast<void*>(send_buf),
                                                                comm->global_current_id);

        char* peer_recv_ptr = remote_ptrs[peer_rank];

        // do device memcpy, depending on the receiver’s event
        auto sycl_deps = get_sycl_events(deps);
        sycl_deps.push_back(recv_ready_event);
        size_t bytes = ccl::get_datatype_size(dtype) * send_count;
        sycl::event copy_event = q.memcpy(peer_recv_ptr, send_buf, bytes, sycl_deps);

        // store that event for the receiver
        g_shared_res.copy_event = copy_event;

        // signal "copy_done" if the receiver is waiting host-side
        {
            auto& handshake = g_shared_res.handshakes[op_id];
            std::lock_guard<std::mutex> lk(handshake.m);
            handshake.copy_done = true;
            handshake.cv.notify_one();
        }

        done = true;
        return ccl::event::create_from_native(copy_event);
    }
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
