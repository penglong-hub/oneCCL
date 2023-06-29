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
    operation = 0,
    api_call = 1,
    sched_create = 2,
    sched_new = 3,
    sched_cached = 4,
    coll_build = 5,
    deps = 6,
    collective_execution = 7,
    barrier = 8,
#if defined(CCL_ENABLE_SYCL) && defined(CCL_ENABLE_ZE)
    preparation = 10,
    device_work = 11,
    deps_handling = 12,
    completion = 13,
    gpu_submission = 14,
    ze_handles_exchange = 15
#endif // CCL_ENABLE_SYCL && CCL_ENABLE_ZE
};

void task_start(task_type type);
void task_start(const char* name);
void task_end(task_type type);
void task_end();

__itt_event event_create(const char* name);
__itt_event coll_event_create(ccl_coll_type ctype);
void event_start(__itt_event event);
void event_end(__itt_event event);

} // namespace itt
} // namespace profile

#endif // CCL_ENABLE_ITT

} //namespace ccl