#include <algorithm>
#include <numeric>
#include <sstream>

#include "coll/algorithms/algorithm_utils.hpp"
#include "common/log/log.hpp"
#include "sched/entry/factory/entry_factory.hpp"

const char* ccl_coll_type_to_str(ccl_coll_type type) {
    auto type_str = "undefined";
    switch (type) {
        case ccl_coll_allgatherv: return "allgatherv";
        case ccl_coll_allreduce: return "allreduce";
        case ccl_coll_alltoall: return "alltoall";
        case ccl_coll_alltoallv: return "alltoallv";
        case ccl_coll_barrier: return "barrier";
        case ccl_coll_bcast: return "bcast";
        case ccl_coll_recv: return "recv";
        case ccl_coll_reduce: return "reduce";
        case ccl_coll_reduce_scatter: return "reduce_scatter";
        case ccl_coll_send: return "send";
        case ccl_coll_partial: return "partial";
        case ccl_coll_undefined: return type_str;
        default: type_str = "unknown";
    }
    return type_str;
}

void ccl_get_segment_sizes(size_t dtype_size,
                           size_t elem_count,
                           size_t requested_seg_size,
                           std::vector<size_t>& seg_sizes) {
    seg_sizes.clear();

    if (dtype_size * elem_count == 0) {
        return;
    }
    else if (dtype_size >= requested_seg_size) {
        seg_sizes.resize(elem_count, 1);
    }
    else {
        size_t seg_size = (requested_seg_size + dtype_size - 1) / dtype_size;
        size_t total_seg_count = std::max((elem_count + seg_size - 1) / seg_size, 1UL);
        size_t regular_seg_size = elem_count / total_seg_count;
        size_t large_seg_size = regular_seg_size + ((elem_count % total_seg_count) != 0);
        size_t regular_seg_count = total_seg_count * large_seg_size - elem_count;

        seg_sizes.resize(total_seg_count, regular_seg_size);
        std::fill(seg_sizes.begin() + regular_seg_count, seg_sizes.end(), large_seg_size);

        size_t sum =
            std::accumulate(seg_sizes.begin(), seg_sizes.end(), ccl::utils::initial_count_value);
        if (sum != elem_count) {
            std::stringstream ss;
            for (size_t idx = 0; idx < seg_sizes.size(); idx++) {
                ss << seg_sizes[idx] << " ";
            }
            CCL_THROW_IF_NOT(false,
                             "unexpected sum of seg_sizes ",
                             sum,
                             ", expected ",
                             elem_count,
                             ", total_seg_count ",
                             total_seg_count,
                             ", regular_seg_count ",
                             regular_seg_count,
                             ", regular_seg_size ",
                             regular_seg_size,
                             ", large_seg_size ",
                             large_seg_size,
                             ", all seg_sizes: ",
                             ss.str());
        }
    }
}

bool ccl_is_ptr_aligned(uintptr_t ptr, size_t alignment) {
    return (ptr % alignment) == 0;
}

#if defined(CCL_ENABLE_ZE) && defined(CCL_ENABLE_SYCL)
static bool is_reorderable_algo(const char* algo_name) {
    const char* reordable_algo_prefixes[] = {
        "ALLREDUCE_PIPE",
        "ALLGATHERV_PIPE",
        "REDUCE_PIPE",
        "REDUCE_SCATTER_PIPE",
    };
    for (auto& reordable_algo_prefix : reordable_algo_prefixes) {
        if (0 == strncmp(algo_name, reordable_algo_prefix, strlen(reordable_algo_prefix))) {
            return true;
        }
    }
    return false;
}

// Reorders commands to minimize wait time
//
// Sample case before submission, 3-stage command split into 2 chunks:
//      chunk_0.0 chunk_0.1 chunk_0.2 chunk_1.0 chunk_1.1 chunk_1.2
//
// Problem: each command within chunk depends on its predecessor, serial execution
//
// Submission order within this function:
//      chunk_0.0 chunk_1.0 chunk_0.1 chunk_1.1 chunk_0.2 chunk_1.2
// allows parallel execution of e.g. chunk_0.0 and chunk_1.1
//
// Reordering only happens for entries that have a name that matches `is_reorderable_algo`
//
// Opportunity for micro-optimization and simplification: compare enum instead of strings
uint32_t ccl_submit_ze_commands_in_subsched_entries(ccl_sched* sched) {
    std::vector<subsched_entry*> subsched_chunks;
    for (auto& entry : sched->entries) {
        if (is_reorderable_algo(entry->name())) {
            subsched_chunks.push_back(static_cast<subsched_entry*>(entry.get()));
        }
        else {
            LOG_DEBUG("entry: ", entry->name(), "is NOT reorderable algo")
        }
    }

    auto chunk_count = subsched_chunks.size();
    LOG_DEBUG("chunk_count ", chunk_count);

    std::vector<size_t> next_entry(chunk_count, 0);
    bool done = false;
    uint32_t command_count = 0;
    int cmd_idx = 0;
    // iterate over each stage
    while (!done) {
        done = true;
        // iterate over each chunk
        for (size_t chunk_idx = 0; chunk_idx < chunk_count; ++chunk_idx) {
            LOG_DEBUG("cmd_idx=",
                      cmd_idx,
                      ", chunk_idx=",
                      chunk_idx,
                      ", | ",
                      subsched_chunks[chunk_idx]->name(),
                      ", entries.size=",
                      subsched_chunks[chunk_idx]->get_subsched()->entries.size(),
                      ", next_entry=",
                      next_entry[chunk_idx]);
            if (next_entry[chunk_idx] <
                subsched_chunks[chunk_idx]->get_subsched()->entries.size()) {
                LOG_DEBUG("cmd_idx=", cmd_idx, ", chunk_idx=", chunk_idx, ", submitting commands");
                command_count += subsched_chunks[chunk_idx]
                                     ->get_subsched()
                                     ->entries[next_entry[chunk_idx]++]
                                     ->ze_commands_submit();
                done = false;
            }
            LOG_DEBUG("cmd_idx=", cmd_idx, ", chunk_idx=", chunk_idx, ", done=", done);
        }
        ++cmd_idx;
    }

    return command_count;
}

// checks if pipelining is enabled and returns pipelining parameters
// output params:
//  - main_chunk_count: number of elements in the "standard" chunk, i.e. not counting the remainder
//  - mem_align: alignment required for each chunk
bool ccl_is_pipe_enabled(size_t count,
                         size_t dtype_size,
                         size_t chunk_count,
                         size_t& main_chunk_count,
                         size_t& mem_align) {
    bool ret = true;
    // Note about cache lines and pipelining: The same cache line must contain
    // a single chunk only.
    //
    // If the same cache line contains two chunks (or more), and we parallelize
    // the instructions required for both chunks, a conflict (race condition)
    // may appear between the copy-out for the scaleout portion and the
    // reduce_scatter phase.
    //
    // The easiest way to avoid that race condition is to require that each
    // cache line contains a single entry. If that is not the case, we must not
    // parallelize the instructions for different chunks.

    bool is_pipe = chunk_count > 1 && ccl::global_data::env().enable_ze_single_list;

    // TODO: why does oneCCL have CACHELINE_SIZE *and* CCL_KERNEL_MEM_ALIGN?
    mem_align = ccl::global_data::env().kernel_mem_align;
    size_t buf_size_bytes = count * dtype_size;

    // First, determine if we need to fallback to non-pipelined algorightm.
    // Such a fallback may happen in cases such as (1) the user requests it,
    // (2) message fits into a cache line, or (3) the cache line size is not
    // divisible by the data type size.

    size_t number_of_cache_lines_per_chunk =
        is_pipe ? std::max(mem_align, buf_size_bytes / chunk_count) / mem_align : 1;
    size_t main_chunk_size_bytes = mem_align * number_of_cache_lines_per_chunk;
    main_chunk_count = main_chunk_size_bytes / dtype_size;

    bool is_dtype_divisible = ((main_chunk_size_bytes % dtype_size) == 0);
    bool is_msg_bigger_than_cache_line = buf_size_bytes > main_chunk_size_bytes;

    bool is_singleworker =
        !ccl::global_data::env().ze_multi_workers || (ccl::global_data::env().worker_count <= 1);

    if (!is_pipe) {
        LOG_DEBUG("Pipelining code disabled");
        ret = false;
    }
    else {
        if (!is_dtype_divisible) {
            LOG_INFO("Running without pipelining because datatype size (",
                     dtype_size,
                     ") is not divisible by cache line size (",
                     mem_align,
                     ")");
            ret = false;
        }
        if (!is_msg_bigger_than_cache_line) {
            LOG_INFO("Running without pipelining because message size (",
                     buf_size_bytes,
                     ") is smaller than a cache line (",
                     mem_align,
                     ") or than main_chunk_size_bytes (",
                     main_chunk_size_bytes,
                     ")");
            ret = false;
        }
        if (!is_singleworker) {
            LOG_INFO("Running without pipelining because ze_multi_workers was requested with ",
                     ccl::global_data::env().worker_count,
                     " workers, which is more than one worker ");
            ret = false;
        }
    }

    return ret;
}

#endif // CCL_ENABLE_ZE && CCL_ENABLE_SYCL
