#include "common/utils/utils.hpp"
#include "common/log/log.hpp"

ccl::profile::metrics_manager::~metrics_manager() {
    finalize_metrics(this->allreduce_pipe_nonparallel_calls_per_count,
                     this->allreduce_pipe_parallel_calls_per_count,
                     "allreduce");
    finalize_metrics(this->allgatherv_pipe_nonparallel_calls_per_count,
                     this->allgatherv_pipe_parallel_calls_per_count,
                     "allgatherv");
    finalize_metrics(this->reduce_pipe_nonparallel_calls_per_count,
                     this->reduce_pipe_parallel_calls_per_count,
                     "reduce");
    finalize_metrics(this->reduce_scatter_pipe_nonparallel_calls_per_count,
                     this->reduce_scatter_pipe_parallel_calls_per_count,
                     "reduce_scatter");
}

void ccl::profile::metrics_manager::init() {
    allreduce_pipe_nonparallel_calls_per_count.clear();
    allreduce_pipe_parallel_calls_per_count.clear();
    allgatherv_pipe_nonparallel_calls_per_count.clear();
    allgatherv_pipe_parallel_calls_per_count.clear();
}

void ccl::profile::metrics_manager::finalize_metrics(
    const std::map<size_t, size_t> &pipe_nonparallel_calls_per_count,
    const std::map<size_t, size_t> &pipe_parallel_calls_per_count,
    const char *collective_name) {
    std::string pipe_metrics;

    for (auto calls_per_count : pipe_nonparallel_calls_per_count) {
        pipe_metrics += "nonparallel_calls_per_count[" + std::to_string(calls_per_count.first) +
                        "]=" + std::to_string(calls_per_count.second) + ",\n";
    }

    for (auto calls_per_count : pipe_parallel_calls_per_count) {
        pipe_metrics += "   parallel_calls_per_count[" + std::to_string(calls_per_count.first) +
                        "]=" + std::to_string(calls_per_count.second) + ",\n";
    }

    if (!pipe_metrics.empty()) {
        LOG_INFO(collective_name, "_pipe_metrics: [\n", pipe_metrics, "]");
    }
}
