#pragma once

#include <chrono>
#include <string>

#ifdef CCL_ENABLE_ITT
#include "ittnotify.h"
#include "coll/algorithms/algorithm_utils.hpp"
#endif // CCL_ENABLE_ITT

#if defined(CCL_ENABLE_SYCL) && defined(CCL_ENABLE_ZE)
#include "common/api_wrapper/ze_api_wrapper.hpp"
#endif

namespace ccl {

class sched_timer {
public:
    sched_timer() = default;
    void start();
    void update();
    void reset();
    bool is_started() const;

    long double get_elapsed_usec() const;

private:
    bool started{};
    long double time_usec{};
    std::chrono::high_resolution_clock::time_point start_time{};
};

std::string to_string(const sched_timer& timer);

#ifdef CCL_ENABLE_ITT

namespace profile {
namespace itt {

void set_thread_name(const std::string& name);

enum class task_type : int {
    sched_create = 1,
    sched_new = 2,
    sched_cached = 3,
    coll_build = 4,
    deps = 5,
    collective_execution = 6,
    barrier = 7,
#if defined(CCL_ENABLE_SYCL) && defined(CCL_ENABLE_ZE)
    gpu_submission = 10,
    ze_handles_exchange = 11
#endif // CCL_ENABLE_SYCL && CCL_ENABLE_ZE
};

void task_start(task_type type);
void task_start(const char* name);
void task_end(task_type type);
void task_end(const char* name);

} // namespace itt
} // namespace profile

#endif // CCL_ENABLE_ITT

} //namespace ccl