#pragma once

#include "common/log/log.hpp"
#include "common/utils/hash.hpp"
#include "sched/entry/ze/ze_primitives.hpp"

#include <unordered_map>

namespace ccl {
namespace ze {

class device_mem_cache {
public:
    device_mem_cache() = default;
    ~device_mem_cache();

    void clear();

    void get(ze_context_handle_t context,
             ze_device_handle_t device,
             const ze_device_mem_alloc_desc_t& device_mem_alloc_desc,
             size_t bytes,
             size_t alignment,
             void** pptr);

    void push(ze_context_handle_t context,
              ze_device_handle_t device,
              const ze_device_mem_alloc_desc_t& device_mem_alloc_desc,
              size_t bytes,
              size_t alignment,
              void* ptr);

private:
    using key_t = typename std::tuple<ze_context_handle_t,
                                      ze_device_handle_t,
                                      size_t,
                                      ze_device_mem_alloc_flags_t,
                                      uint32_t>;
    using value_t = void*;
    std::unordered_multimap<key_t, value_t, utils::tuple_hash> cache;
    std::mutex mutex;
};

} // namespace ze
} // namespace ccl

