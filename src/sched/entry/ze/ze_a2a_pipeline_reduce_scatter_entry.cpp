#include "common/stream/stream.hpp"
#include "comp/comp.hpp"
#include "sched/entry/ze/ze_a2a_pipeline_reduce_scatter_entry.hpp"
#include "sched/entry/ze/ze_primitives.hpp"
#include "sched/entry/ze/ze_cache.hpp"
#include "sched/queue/queue.hpp"
#include "coll/coll_util.hpp"
#include "sched/entry/factory/entry_factory.hpp"
#include <string>
#include <sstream>

using namespace ccl;
using namespace ccl::ze;

ze_read_write_reduce_entry::ze_read_write_reduce_entry(ccl_sched* sched,
                                                       ccl_comm* comm,
                                                       ccl_buffer send_buf,
                                                       std::vector<ccl_buffer> tmp_bufs,
                                                       size_t tmp_buf_idx_start,
                                                       size_t count,
                                                       const ccl_datatype& dtype,
                                                       ccl::reduction op,
                                                       std::vector<ze_event_handle_t>& wait_events)
        : ze_base_entry(sched, comm, 1 /* request additional events */, wait_events),
          send_buf(send_buf),
          tmp_bufs(tmp_bufs),
          tmp_buf_idx_start(tmp_buf_idx_start),
          count(count),
          dtype(dtype),
          op(op),
          wait_events(wait_events) {}

void ze_read_write_reduce_entry::init_ze_hook() {
    global_data::get().ze_data->cache->get(context, device, "kernels.spv", &module);

    ccl_comm* pair_comm = comm->get_pair_comm().get();
    ccl_comm* even_comm = comm->get_even_comm().get();

    size_t base_count = count / pair_comm->size();
    size_t pair_comm_offset_bytes = base_count * pair_comm->rank() * dtype.size();
    if (pair_comm->rank() == pair_comm->size() - 1)
        base_count += count % pair_comm->size();

    size_t main_block_count = base_count / even_comm->size();
    size_t block_count = main_block_count;
    size_t block_count_last_rank = block_count;
    block_count_last_rank += base_count % even_comm->size();

    kernel_name = "reduce_read_write_kernel_" + std::to_string(even_comm->size() - 1) + "_" +
                  to_string(dtype.idx()) + "_" + ccl_reduction_to_str(op);
    kernels.emplace_back(module, kernel_name, worker_idx);

    LOG_DEBUG("reduce_read_write kernel name: ", kernel_name);

    auto fill_vec = [&](std::vector<void*>& vec, void* base_ptr) {
        for (int idx = 0; idx < even_comm->size(); idx++) {
            auto even_comm_offset_bytes = main_block_count * idx * dtype.size();
            vec[idx] =
                static_cast<char*>(base_ptr) + pair_comm_offset_bytes + even_comm_offset_bytes;
        }
    };

    std::vector<void*> local_send_bufs(even_comm->size());
    fill_vec(local_send_bufs, send_buf.get_ptr());

    // mdfi
    ccl_buffer mdfi_buf_ptr;
    int pair_peer_rank = (pair_comm->rank() + 1) % pair_comm->size();
    if (pair_peer_rank != pair_comm->rank()) {
        ccl_buffer buf;
        sched->get_memory().handle_manager.get(pair_peer_rank, 0, buf, pair_comm);
        CCL_THROW_IF_NOT(buf.get_ptr(), "null IPC buffer is received");
        mdfi_buf_ptr = buf;
    }

    std::vector<void*> mdfi_bufs(even_comm->size());
    fill_vec(mdfi_bufs, mdfi_buf_ptr.get_ptr());

    std::vector<void*> tmp_buf_ptrs(even_comm->size());
    for (int idx = 0; idx < even_comm->size(); idx++) {
        int even_peer_rank = (even_comm->rank() + idx + 1) % even_comm->size();
        if (even_peer_rank != even_comm->rank()) {
            ccl_buffer buf;
            sched->get_memory().handle_manager.get(
                even_peer_rank, tmp_buf_idx_start + even_comm->rank(), buf, even_comm);
            CCL_THROW_IF_NOT(buf.get_ptr(), "null IPC buffer is received");
            tmp_buf_ptrs[even_peer_rank] = buf.get_ptr();
        }
        else {
            tmp_buf_ptrs[even_peer_rank] = tmp_bufs[even_comm->rank()].get_ptr();
        }
    }

    ze_kernel_arg_t send_bufs_arg(local_send_bufs.data(), local_send_bufs.size());
    ze_kernel_arg_t mdfi_bufs_arg(mdfi_bufs.data(), mdfi_bufs.size());
    ze_kernel_arg_t tmp_bufs_arg(tmp_buf_ptrs.data(), tmp_buf_ptrs.size());

    kernels.back().set_args(
        { send_bufs_arg, mdfi_bufs_arg, tmp_bufs_arg, &block_count, &block_count_last_rank });
    kernels.back().calculate_group_size(block_count);

    ZE_CALL(zeCommandListAppendLaunchKernel,
            (ze_base_entry::get_comp_list(),
             kernels.back().get_kernel(),
             kernels.back().get_group_count(),
             ze_base_entry::entry_event,
             0,
             nullptr));
}

void ze_read_write_reduce_entry::finalize_ze_hook() {
    ccl::global_data::get().ze_data->cache->push(
        worker_idx, module, kernel_name, kernels.back().get_kernel());
}

std::string ze_read_write_reduce_entry::name_ext() const {
    std::stringstream out;
    out << name();
    return out.str();
}

void ze_read_write_reduce_entry::dump_detail(std::stringstream& str) const {
    ccl_logger::format(str,
                       "dt ",
                       ccl::global_data::get().dtypes->name(dtype),
                       ", send_bufs ",
                       &send_buf,
                       ", comm ",
                       comm->to_string(),
                       ", context ",
                       context,
                       "\n");
}

ze_local_reduce_entry::ze_local_reduce_entry(ccl_sched* sched,
                                             ccl_comm* comm,
                                             ccl_buffer recv_buf,
                                             std::vector<ccl_buffer> tmp_bufs,
                                             size_t count,
                                             const ccl_datatype& dtype,
                                             ccl::reduction op,
                                             std::vector<ze_event_handle_t>& wait_events)
        : ze_base_entry(sched, comm, 1 /* request additional events */, wait_events),
          recv_buf(recv_buf),
          tmp_bufs(tmp_bufs),
          count(count),
          dtype(dtype),
          op(op),
          wait_events(wait_events) {}

void ze_local_reduce_entry::init_ze_hook() {
    global_data::get().ze_data->cache->get(context, device, "kernels.spv", &module);

    ccl_comm* pair_comm = comm->get_pair_comm().get();
    ccl_comm* even_comm = comm->get_even_comm().get();

    size_t base_count = count / pair_comm->size();
    size_t pair_comm_offset_bytes = base_count * pair_comm->rank() * dtype.size();
    if (pair_comm->rank() == pair_comm->size() - 1)
        base_count += count % pair_comm->size();

    size_t main_block_count = base_count / even_comm->size();
    size_t block_count = main_block_count;
    if (even_comm->rank() == even_comm->size() - 1)
        block_count += base_count % even_comm->size();

    kernel_name = "local_reduce_kernel_" + std::to_string(even_comm->size() - 1) + "_" +
                  to_string(dtype.idx()) + "_" + ccl_reduction_to_str(op);
    kernels.emplace_back(module, kernel_name, worker_idx);
    LOG_DEBUG("local_reduce kernel name: ", kernel_name);

    std::vector<void*> tmp_buf_ptrs;
    tmp_buf_ptrs.reserve(even_comm->size());
    for (const auto& buf : tmp_bufs) {
        tmp_buf_ptrs.push_back(buf.get_ptr());
    }

    auto even_comm_offset_bytes = main_block_count * even_comm->rank() * dtype.size();
    void* recv_buf_ptr =
        static_cast<char*>(recv_buf.get_ptr()) + pair_comm_offset_bytes + even_comm_offset_bytes;
    ze_kernel_arg_t tmp_bufs_arg(tmp_buf_ptrs.data(), tmp_buf_ptrs.size());
    kernels.back().set_args({ &block_count, tmp_bufs_arg, &(recv_buf_ptr) });
    kernels.back().calculate_group_size(block_count);

    ZE_CALL(zeCommandListAppendLaunchKernel,
            (ze_base_entry::get_comp_list(),
             kernels.back().get_kernel(),
             kernels.back().get_group_count(),
             ze_base_entry::entry_event,
             0,
             nullptr));
}

void ze_local_reduce_entry::finalize_ze_hook() {
    ccl::global_data::get().ze_data->cache->push(
        worker_idx, module, kernel_name, kernels.back().get_kernel());
}

std::string ze_local_reduce_entry::name_ext() const {
    std::stringstream out;
    out << name();
    return out.str();
}

void ze_local_reduce_entry::dump_detail(std::stringstream& str) const {
    ccl_logger::format(str,
                       "dt ",
                       ccl::global_data::get().dtypes->name(dtype),
                       ", recv_bufs ",
                       &recv_buf,
                       ", comm ",
                       comm->to_string(),
                       ", context ",
                       context,
                       "\n");
}

void ze_gatherv(ccl_sched* sched,
                ccl_comm* comm,
                ccl_buffer recv_buf,
                const size_t count,
                const ccl_datatype& dtype,
                const int root,
                const size_t recv_buf_idx,
                std::vector<ze_event_handle_t>& wait_events) {
    ccl_comm* pair_comm = comm->get_pair_comm().get();
    ccl_comm* even_comm = comm->get_even_comm().get();

    size_t base_count = count;
    size_t pair_comm_offset = 0;
    size_t pair_comm_offset_bytes = 0;

    base_count = count / pair_comm->size();
    pair_comm_offset = base_count * pair_comm->rank();
    pair_comm_offset_bytes = pair_comm_offset * dtype.size();

    if (pair_comm->rank() == pair_comm->size() - 1)
        base_count += count % pair_comm->size();

    size_t main_block_count = base_count / even_comm->size();
    size_t block_count = main_block_count;
    if (even_comm->rank() == even_comm->size() - 1) {
        block_count += base_count % even_comm->size();
    }
    size_t even_comm_offset_bytes = main_block_count * even_comm->rank() * dtype.size();
    size_t offset = (pair_comm_offset_bytes + even_comm_offset_bytes) / dtype.size();

    int root_card_idx = root / pair_comm->size();
    copy_direction cd =
        even_comm->rank() != root_card_idx ? copy_direction::d2d : copy_direction::t2t;

    auto entry_copy =
        entry_factory::create<ze_copy_entry>(sched,
                                             recv_buf, // src
                                             comm->rank() == root ? recv_buf : ccl_buffer(), //dst
                                             block_count,
                                             dtype,
                                             copy_attr(root, recv_buf_idx, cd, comm, 0, offset),
                                             wait_events);
    wait_events.push_back(entry_copy->entry_event);
}

namespace ze_utils {
void alloc_tmp_bufs(ccl_sched* sched,
                    ccl_comm* comm,
                    std::vector<ccl_buffer>& tmp_bufs,
                    std::vector<ze_handle_exchange_entry::mem_desc_t>& in_buffers,
                    size_t& tmp_buf_idx_start,
                    size_t count,
                    const ccl_datatype& dtype) {
    ccl_comm* pair_comm = comm->get_pair_comm().get();
    ccl_comm* even_comm = comm->get_even_comm().get();

    tmp_bufs.resize(even_comm->size());
    size_t base_count = count / pair_comm->size();
    if (pair_comm->rank() == pair_comm->size() - 1) {
        base_count += count % pair_comm->size();
    }
    size_t main_block_count = base_count / even_comm->size();
    size_t block_count = main_block_count;
    if (even_comm->rank() == even_comm->size() - 1) {
        block_count += base_count % even_comm->size();
    }
    for (int idx = 0; idx < even_comm->size(); idx++) {
        ccl::alloc_param alloc_tmp_param(
            block_count * dtype.size(), ccl::buffer_type::ze, ccl::buffer_place::device);
        tmp_bufs[idx] = sched->alloc_buffer(alloc_tmp_param);
    }
    tmp_buf_idx_start = in_buffers.size();
    in_buffers.reserve(tmp_buf_idx_start + tmp_bufs.size());
    for (const auto& buf : tmp_bufs) {
        in_buffers.push_back({ buf.get_ptr(), ccl::ze::ipc_mem_type::memory });
    }
}
} // namespace ze_utils

