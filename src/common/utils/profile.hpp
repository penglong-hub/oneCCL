#pragma once

#include <map>

namespace ccl {
namespace profile {

class metrics_manager {
    void finalize_metrics(const std::map<size_t, size_t> &pipe_nonparallel_calls_per_count,
                          const std::map<size_t, size_t> &pipe_parallel_calls_per_count,
                          const char *collective_name);

public:
    std::map<size_t, size_t> allreduce_pipe_nonparallel_calls_per_count,
        allreduce_pipe_parallel_calls_per_count;
    std::map<size_t, size_t> allgatherv_pipe_nonparallel_calls_per_count,
        allgatherv_pipe_parallel_calls_per_count;
    std::map<size_t, size_t> reduce_pipe_nonparallel_calls_per_count,
        reduce_pipe_parallel_calls_per_count;
    std::map<size_t, size_t> reduce_scatter_pipe_nonparallel_calls_per_count,
        reduce_scatter_pipe_parallel_calls_per_count;

    void init();
    ~metrics_manager();
};

} // namespace profile
} // namespace ccl
