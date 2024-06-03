#pragma once

#include <map>
#include <string>
#include <cstddef>
#include <vector>

namespace ccl {
namespace profile {

class metrics_counter {
    const char *collective_name;

public:
    std::map<size_t, size_t> nonparallel_calls_per_count, parallel_calls_per_count;
    metrics_counter(const char *collective_name) : collective_name(collective_name){};
    void init();
    ~metrics_counter();
    metrics_counter(const metrics_counter &) = delete;
    metrics_counter &operator=(const metrics_counter &) = delete;
};

class metrics_manager {
public:
    metrics_counter allreduce_pipe{ "allreduce" };
    metrics_counter reduce_pipe{ "reduce" };
    metrics_counter reduce_scatter_pipe{ "reduce_scatter" };
    metrics_counter allgatherv_pipe{ "allgatherv" };

    void init();
};

class timestamp_manager {
    void finalize();
    std::vector<std::pair<std::string, size_t *>> recorded_timestamps;

public:
    void add_timestamp(std::string text, uint64_t *timestamp_ptr);
    void init();

    timestamp_manager() {}
    timestamp_manager(const timestamp_manager &other) = delete;
    timestamp_manager &operator=(const timestamp_manager &other) = delete;
    ~timestamp_manager();
};

} // namespace profile
} // namespace ccl
