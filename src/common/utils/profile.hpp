#pragma once

#include <map>

namespace ccl {
namespace profile {

class metrics_manager {
    void finalize();

public:
    std::map<size_t, size_t> allreduce_pipe_nonparallel_calls_per_count,
        allreduce_pipe_parallel_calls_per_count;

    void init();
    ~metrics_manager();
};

} // namespace profile
} // namespace ccl
