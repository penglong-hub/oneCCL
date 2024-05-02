#pragma once

#include "common/stream/stream.hpp"
#include "sched/entry/ze/ze_primitives.hpp"

#include "common/api_wrapper/ze_api_wrapper.hpp"

namespace ccl {

namespace ze {

class ipc_event_pool_manager {
public:
    ipc_event_pool_manager() = default;
    ipc_event_pool_manager(const ipc_event_pool_manager&) = delete;
    ipc_event_pool_manager& operator=(const ipc_event_pool_manager&) = delete;
    ~ipc_event_pool_manager() {
        clear();
    }

    void init(const ccl_stream* init_stream);
    void clear();
    static void check_ipc_event_count(ccl_coll_type ctype,
                                      const size_t& ipc_event_count,
                                      const size_t& max_ipc_event_count);
    ze_event_pool_handle_t create(size_t event_count);

private:
    ze_context_handle_t context{};
    std::vector<std::pair<ze_event_pool_handle_t, ze_event_pool_desc_t>> event_pool_info{};
};

} // namespace ze
} // namespace ccl
