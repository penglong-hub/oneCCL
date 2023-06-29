#include <iomanip>
#include <numeric>
#include <sstream>

#include "common/global/global.hpp"
#include "common/log/log.hpp"
#include "sched_timer.hpp"

#ifdef CCL_ENABLE_ITT
#include "ittnotify.h"
#endif // CCL_ENABLE_ITT

namespace ccl {

void sched_timer::start() {
    start_time = std::chrono::high_resolution_clock::now();
    started = true;
}

void sched_timer::update() {
    CCL_THROW_IF_NOT(started, "timer is not started, but update is requested");
    auto current_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::micro> time_span = current_time - start_time;
    time_usec += time_span.count();
    start_time = current_time;
}

void sched_timer::reset() {
    time_usec = 0;
    started = false;
}

bool sched_timer::is_started() const {
    return started;
}

long double sched_timer::get_elapsed_usec() const {
    return time_usec;
}

std::string to_string(const sched_timer& timer) {
    std::stringstream ss;
    ss.precision(2);
    ss << std::fixed << timer.get_elapsed_usec();
    return ss.str();
}

#if defined(CCL_ENABLE_ITT)

namespace profile {
namespace itt {

static __itt_domain* get_domain() {
    static __itt_domain* domain = __itt_domain_create("ccl");
    return domain;
}

static __itt_string_handle* get_operation_handle() {
    static __itt_string_handle* handle = __itt_string_handle_create("ccl_operation");
    return handle;
}

static __itt_string_handle* get_api_call_handle() {
    static __itt_string_handle* handle = __itt_string_handle_create("ccl_api_call");
    return handle;
}

static __itt_string_handle* get_sched_create_handle() {
    static __itt_string_handle* handle = __itt_string_handle_create("sched::build");
    return handle;
}

static __itt_string_handle* get_sched_new_handle() {
    static __itt_string_handle* handle = __itt_string_handle_create("sched::new");
    return handle;
}

static __itt_string_handle* get_sched_cached_handle() {
    static __itt_string_handle* handle = __itt_string_handle_create("sched::cached");
    return handle;
}

static __itt_string_handle* get_coll_entry_build_sched_handle() {
    static __itt_string_handle* handle = __itt_string_handle_create("coll::build");
    return handle;
}

static __itt_string_handle* get_deps_handle() {
    static __itt_string_handle* handle = __itt_string_handle_create("deps");
    return handle;
}

static __itt_string_handle* get_entry_handle(const char* name) {
    __itt_string_handle* handle = __itt_string_handle_create(name);
    return handle;
}

static __itt_string_handle* get_barrier_handle() {
    static __itt_string_handle* handle = __itt_string_handle_create("barrier");
    return handle;
}

#if defined(CCL_ENABLE_SYCL) && defined(CCL_ENABLE_ZE)

static __itt_string_handle* get_preparation_handle() {
    static __itt_string_handle* handle = __itt_string_handle_create("ccl_init");
    return handle;
}

static __itt_string_handle* get_device_work_handle() {
    static __itt_string_handle* handle = __itt_string_handle_create("gpu_execution");
    return handle;
}

static __itt_string_handle* get_deps_handling_handle() {
    static __itt_string_handle* handle = __itt_string_handle_create("ccl_deps_handling");
    return handle;
}

static __itt_string_handle* get_completion_handle() {
    static __itt_string_handle* handle = __itt_string_handle_create("ccl_finalize");
    return handle;
}

static __itt_string_handle* get_gpu_submission_handle() {
    static __itt_string_handle* handle = __itt_string_handle_create("gpu_submission");
    return handle;
}

static __itt_string_handle* get_ze_handles_exchange_handle() {
    static __itt_string_handle* handle = __itt_string_handle_create("ze_handles_exchange");
    return handle;
}

static __itt_string_handle* get_collective_execution_handle() {
    static __itt_string_handle* handle = __itt_string_handle_create("collective_execution");
    return handle;
}

#endif // CCL_ENABLE_SYCL && CCL_ENABLE_ZE

void set_thread_name(const std::string& name) {
    __itt_thread_set_name(name.c_str());
}

static __itt_string_handle* get_handle_for_type(task_type type) {
    switch (type) {
        case task_type::operation: return get_operation_handle();
        case task_type::api_call: return get_api_call_handle();
        case task_type::sched_create: return get_sched_create_handle();
        case task_type::sched_new: return get_sched_new_handle();
        case task_type::sched_cached: return get_sched_cached_handle();
        case task_type::coll_build: return get_coll_entry_build_sched_handle();
        case task_type::deps: return get_deps_handle();
        case task_type::collective_execution: return get_collective_execution_handle();
        case task_type::barrier: return get_barrier_handle();
#if defined(CCL_ENABLE_SYCL) && defined(CCL_ENABLE_ZE)
        case task_type::preparation: return get_preparation_handle();
        case task_type::device_work: return get_device_work_handle();
        case task_type::deps_handling: return get_deps_handling_handle();
        case task_type::completion: return get_completion_handle();
        case task_type::gpu_submission: return get_gpu_submission_handle();
        case task_type::ze_handles_exchange: return get_ze_handles_exchange_handle();
#endif // CCL_ENABLE_SYCL && CCL_ENABLE_ZE
        default: CCL_THROW("invalid task type: ", (int)type);
    }
}

void task_start(const char* name) {
    if (ccl::global_data::env().itt_level == 0)
        return;

    auto* handle = get_entry_handle(name);
    __itt_task_begin(get_domain(), __itt_null, __itt_null, handle);
}

void task_start(task_type type) {
    if (ccl::global_data::env().itt_level == 0)
        return;

    auto* handle = get_handle_for_type(type);
    __itt_task_begin(get_domain(), __itt_null, __itt_null, handle);
}

void task_end(task_type type) {
    if (ccl::global_data::env().itt_level == 0)
        return;

    // ignore for now, use only to identify the task that's being ended
    (void)type;
    __itt_task_end(get_domain());
}

void task_end() {
    if (ccl::global_data::env().itt_level == 0)
        return;

    __itt_task_end(get_domain());
}

__itt_event event_create(const char* name) {
    if (ccl::global_data::env().itt_level < 2)
        return 0;

    return __itt_event_create(name, strlen(name));
}

__itt_event coll_event_create(ccl_coll_type ctype) {
    if (ccl::global_data::env().itt_level < 2)
        return 0;

    // We should add max coll length or something
    char event_name[64] = "ccl_coll_create::";
    return __itt_event_create(strcat(event_name, ccl_coll_type_to_str(ctype)), strlen(event_name));
}

void event_start(__itt_event event) {
    if (ccl::global_data::env().itt_level < 2)
        return;

    __itt_event_start(event);
}

void event_end(__itt_event event) {
    if (ccl::global_data::env().itt_level < 2)
        return;

    __itt_event_end(event);
}

} // namespace itt
} // namespace profile

#endif // CCL_ENABLE_ITT

} // namespace ccl