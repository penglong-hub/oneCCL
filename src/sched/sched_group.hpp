#pragma once

#include <cstddef>

#include "common/api_wrapper/ze_api_wrapper.hpp"
#include "common/utils/sync_object.hpp"

class ccl_sched;
class ccl_comm;

class sched_group {
private:
    static size_t last_group_id;

    const size_t id;
    size_t chunks_count = 0;
    size_t submitted_chunks = 0;

    ccl_sched* sched = nullptr;
    ccl_comm* comm = nullptr;

    bool is_parallel = true;
    bool last_chunk_barrier_enabled = true;

    size_t alloc_count = 0;
    void* memory_context = nullptr;
    void* memory_context_base = nullptr;
    size_t memory_context_size = 0;

    std::shared_ptr<sync_object> sync{};
    std::mutex allocation_mutex{};

#if defined(CCL_ENABLE_ZE) && defined(CCL_ENABLE_SYCL)
    std::vector<ze_event_handle_t> events{};
#endif // CCL_ENABLE_SYCL && CCL_ENABLE_ZE
public:
    sched_group() = delete;
    sched_group(const sched_group&);
    sched_group(ccl_sched* sched, ccl_comm* comm, void* memory_context, size_t memory_context_size);

    // Delete copy assignment operator
    sched_group operator=(const sched_group) = delete;
    sched_group& operator=(const sched_group&) = delete;

    // Delete move copy constructor and move assignment operator
    sched_group(const sched_group&&) = delete;
    sched_group& operator=(sched_group&&) = delete;

    bool operator==(const sched_group& other) const;

    ~sched_group() {}

    size_t get_id() const;
    void* allocate(size_t bytes, size_t alignment);
    bool parallelizable();
    bool is_pointer_within_memory_context(void* ptr) const;
    void set_sync_obj(std::shared_ptr<sync_object>);
    void disable_parallel_execution();
    void disable_last_chunk_barrier();
    void increase_chunk_count();
    void register_chunk_start(ccl_sched* subsched);
    void register_chunk_end(ccl_sched* subsched);

#if defined(CCL_ENABLE_ZE) && defined(CCL_ENABLE_SYCL)
    void register_chunk_end(ccl_sched* subsched, ze_event_handle_t event);
#endif // CCL_ENABLE_SYCL && CCL_ENABLE_ZE
};
