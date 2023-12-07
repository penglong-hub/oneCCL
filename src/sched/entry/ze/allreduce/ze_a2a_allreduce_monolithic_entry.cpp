#include "common/stream/stream.hpp"
#include "comp/comp.hpp"
#include "sched/entry/ze/allreduce/ze_a2a_allreduce_monolithic_entry.hpp"
#include "sched/entry/ze/ze_primitives.hpp"
#include "sched/queue/queue.hpp"

#include <string>
#include <sstream>

using namespace ccl;
using namespace ccl::ze;

ze_a2a_allreduce_monolithic_entry::ze_a2a_allreduce_monolithic_entry(
    ccl_sched* sched,
    ccl_buffer send_buf,
    ccl_buffer recv_buf,
    size_t cnt,
    const ccl_datatype& dtype,
    reduction op,
    ccl_comm* comm,
    const std::vector<ze_event_handle_t>& wait_events,
    size_t peer_buf_offset)
        : ze_base_entry(sched, wait_events, comm, 5 /* request additional events */),
          send_buf(send_buf),
          recv_buf(recv_buf),
          cnt(cnt),
          dtype(dtype),
          op(op),
          buf_size_bytes(dtype.size() * cnt),
          buf_offset_bytes(dtype.size() * peer_buf_offset) {}

void ze_a2a_allreduce_monolithic_entry::init_ze_hook() {
    /* create kernels */
    ccl_buffer right_send_buf;
    ccl_buffer right_recv_buf;

    send_buf_ptr = send_buf.get_ptr();
    recv_buf_ptr = recv_buf.get_ptr();

    size_t peer_count = comm->size() - 1;

    //TODO: update kernel.cl to add more peers
    main_kernel_name = "allreduce_monolithic_kernel_" + std::to_string(peer_count) + "_";
    main_kernel_name += to_string(dtype.idx()) + "_" + ccl_reduction_to_str(op);
    LOG_DEBUG("get kernel: name: ", main_kernel_name);

    global_data::get().ze_data->cache->get(context, device, "kernels.spv", &module);

    /* get peer buffers */
    std::vector<ccl_buffer> peer_send_bufs(peer_count);
    std::vector<ccl_buffer> peer_recv_bufs(peer_count);

    //TODO: pass buf_idx as parameters to the entry
    size_t send_buf_idx = 0, recv_buf_idx = 1;

    for (size_t i = 0; i < peer_count; i++) {
        int peer_rank = (comm_rank + i + 1) % comm->size();

        sched->get_memory().handle_manager.get(peer_rank, send_buf_idx, peer_send_bufs[i], comm);
        CCL_THROW_IF_NOT(peer_send_bufs[i].get_ptr(), "null IPC buffer is received");
        peer_send_bufs[i] = peer_send_bufs[i] + buf_offset_bytes;

        sched->get_memory().handle_manager.get(peer_rank, recv_buf_idx, peer_recv_bufs[i], comm);
        CCL_THROW_IF_NOT(peer_recv_bufs[i].get_ptr(), "null IPC buffer is received");
        peer_recv_bufs[i] = peer_recv_bufs[i] + buf_offset_bytes;
    }

    LOG_DEBUG("allreduce monolithic algorithm");

    // use recv_buf_ptr instead of right_recv_buf_ptr since we cannot make sure
    // right_recv_buf_ptr got using ipc has the same alignment as remote recv_buf_ptr.
    // we assume local recv_buf_ptr and remote recv_buf_ptr has the same alignment
    unsigned long pre_align_offset_byte = ccl::utils::get_aligned_offset_byte(
        recv_buf_ptr, buf_size_bytes, ccl::global_data::env().kernel_mem_align);

    // first kernel starts from location 0 to pre_align_offset_byte
    // and the second kernel starts from location pre_align_offset_byte to the rest
    constexpr int kernel_count = (int)ccl::utils::align_kernels::count;
    const unsigned long offsets[kernel_count] = { 0, pre_align_offset_byte };
    const unsigned long counts[kernel_count] = { pre_align_offset_byte / dtype.size(),
                                                 cnt - pre_align_offset_byte / dtype.size() };
    ze_event_handle_t events[kernel_count];
    size_t start_kernel_idx = 0;
    size_t end_kernel_idx = kernel_count;
    bool use_single_kernel = false;
    // when counts[0] is 0, only aligned kernel is needed
    if (counts[(int)ccl::utils::align_kernels::unaligned] == 0) {
        use_single_kernel = true;
        start_kernel_idx++;
    }
    // when counts[1] is 0, aligned kernel is not needed
    if (counts[(int)ccl::utils::align_kernels::aligned] == 0) {
        use_single_kernel = true;
        end_kernel_idx--;
    }

    // if the initial data is aligned, we need only one kernel
    // otherwise run two kernels, one for unaligned and one for aligned data
    CCL_ASSERT(kernel_count == 2);
    for (size_t i = start_kernel_idx; i < end_kernel_idx; i++) {
        void* send_buf_ptr_tmp = static_cast<char*>(send_buf_ptr) + offsets[i];
        void* recv_buf_ptr_tmp = static_cast<char*>(recv_buf_ptr) + offsets[i];
        std::vector<void*> peer_send_ptrs(peer_count), peer_recv_ptrs(peer_count);

        for (size_t j = 0; j < peer_count; j++) {
            peer_send_ptrs[j] = (peer_send_bufs[j] + offsets[i]).get_ptr();
            peer_recv_ptrs[j] = (peer_recv_bufs[j] + offsets[i]).get_ptr();
        }

        ze_kernel_args_t main_kernel_args{ &comm_rank,        &comm_size,        &counts[i],
                                           &send_buf_ptr_tmp, &recv_buf_ptr_tmp, peer_send_ptrs,
                                           peer_recv_ptrs };
        ze_kernel kernel(module, main_kernel_name, main_kernel_args, counts[i], worker_idx);

        events[i] =
            (use_single_kernel) ? ze_base_entry::entry_event : ze_base_entry::create_event();

        ZE_APPEND_CALL(ze_cmd_launch_kernel,
                       ze_base_entry::get_comp_list(),
                       std::move(kernel),
                       events[i],
                       wait_events);
    }

    // use a barrier to combine the events of the unalinged and aligned kernel
    if (!use_single_kernel) {
        ZE_APPEND_CALL(ze_cmd_barrier,
                       ze_base_entry::get_comp_list(),
                       ze_base_entry::entry_event,
                       ze_events_t({ events[0], events[1] }));
    }
}

void ze_a2a_allreduce_monolithic_entry::finalize_ze_hook() {}

void ze_a2a_allreduce_monolithic_entry::start() {
    ze_base_entry::start();
}

void ze_a2a_allreduce_monolithic_entry::update() {
    ze_base_entry::update();
}

std::string ze_a2a_allreduce_monolithic_entry::name_ext() const {
    std::stringstream out;
    out << name() << ":" << cnt * dtype.size();
    return out.str();
}

void ze_a2a_allreduce_monolithic_entry::dump_detail(std::stringstream& str) const {
    ccl_logger::format(str,
                       "dt ",
                       ccl::global_data::get().dtypes->name(dtype),
                       ", cnt ",
                       cnt,
                       ", send_buf ",
                       send_buf,
                       ", recv_buf ",
                       recv_buf,
                       ", op ",
                       ccl_reduction_to_str(op),
                       ", comm ",
                       comm->to_string(),
                       ", context ",
                       context,
                       "\n");
}
