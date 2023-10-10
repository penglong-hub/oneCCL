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

#if defined(CCL_ENABLE_ZE) && defined(CCL_ENABLE_SYCL)
static bool is_reorderable_algo(const char* algo_name) {
    const char* reordable_algo_prefixes[] = {
        "ALLREDUCE_PIPE",
        "ALLGATHERV_PIPE",
    };
    for (auto& reordable_algo_prefix : reordable_algo_prefixes) {
        if (0 == strncmp(algo_name, reordable_algo_prefix, strlen(reordable_algo_prefix))) {
            return true;
        }
    }
    return false;
}

/*
 * Reorders commands to minimize wait time
 *
 * Sample case before submission, 3-stage command split into 2 chunks:
 *
 * chunk_0.0 chunk_0.1 chunk_0.2 chunk_1.0 chunk_1.1 chunk_1.2
 *
 * Problem: each command within chunk depends on its predecessor, serial execution
 *
 * Submission order within this function:
 *
 * chunk_0.0 chunk_1.0 chunk_0.1 chunk_1.1 chunk_0.2 chunk_1.2
 *
 * this allows parallel execution of e.g. chunk_0.0 and chunk_1.1
 *
 * This only happens for entries that have particular name
 *
 * Opportunity for micro-optimization and simplification: compare enum instead of strings
 */
uint32_t submit_ze_commands_in_subsched_entries(ccl_sched* sched) {
    std::vector<subsched_entry*> subsched_chunks;
    for (auto& entry : sched->entries) {
        if (is_reorderable_algo(entry->name())) {
            subsched_chunks.push_back(static_cast<subsched_entry*>(entry.get()));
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

#endif // CCL_ENABLE_ZE && CCL_ENABLE_SYCL
