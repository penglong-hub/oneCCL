#pragma once

#include <list>

#ifdef CCL_ENABLE_SYCL
#include <CL/sycl.hpp>
#endif // CCL_ENABLE_SYCL

class ccl_request;

namespace ccl {

class recycle_storage {
public:
    recycle_storage() = default;
    ~recycle_storage() = default;
    recycle_storage(const recycle_storage&) = delete;
    recycle_storage& operator=(const recycle_storage&) = delete;

    void recycle_events(size_t threshold = 0, size_t limit = 0);
    void recycle_requests(size_t threshold = 0, size_t limit = 0);

#ifdef CCL_ENABLE_SYCL
    void can_recycle_sync_event(std::shared_ptr<sycl::event> event);
    void can_recycle_output_event(std::shared_ptr<sycl::event> event);

    void store_events(ze::dynamic_event_pool* pool,
                      const std::shared_ptr<sycl::event>& sync_event,
                      const std::shared_ptr<sycl::event>& output_event);
    void store_request(ccl_request* request);
#endif // CCL_ENABLE_SYCL

private:
#ifdef CCL_ENABLE_SYCL
    std::list<ze::dynamic_event_pool*> ze_pools;
    std::list<std::shared_ptr<sycl::event>> sync_sycl_events;
    std::list<std::shared_ptr<sycl::event>> output_sycl_events;
    std::list<ccl_request*> requests;
    const size_t critical_threshold = 1000;
#endif // CCL_ENABLE_SYCL
};

} // namespace ccl
