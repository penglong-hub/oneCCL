#include "coll/coll_util.hpp"
#include "coll/group/group.hpp"
#include "common/global/global.hpp"

thread_local bool group_impl::is_group_active = false;
thread_local bool group_impl::first_group_op = false;
thread_local std::vector<std::pair<ccl_coll_type, std::function<ccl::event()>>>
    group_impl::operation_storage;
std::mutex group_impl::group_mutex;

void group_impl::start() {
    std::lock_guard<std::mutex> lock(group_mutex);
    LOG_INFO("group operation is started");
    operation_storage.clear();
    is_group_active = true;
    ccl::enable_direct_fallback_for_pt2pt();
}

void group_impl::end() {
    std::lock_guard<std::mutex> lock(group_mutex);
    if (is_group_active) {
#ifdef CCL_ENABLE_SYCL
        auto store_ze_pt2pt_read = ccl::global_data::env().ze_pt2pt_read;
        // currently for group API only ze_pt2pt_read = 1 is supported
        ccl::global_data::env().ze_pt2pt_read = 1;
#endif // CCL_ENABLE_SYCL
        first_group_op = true;
        for (const auto& operation : operation_storage) {
            // this for sanity check, but main check is in add_operation
            if (operation.first != ccl_coll_send && operation.first != ccl_coll_recv) {
                CCL_THROW(ccl_coll_type_to_str(operation.first),
                          " - is not supported for group API."
                          "Only send and recv operations are allowed.");
            }
            operation.second();
            first_group_op = false;
        }
        first_group_op = false; // needed in case operation_storage is empty
#ifdef CCL_ENABLE_SYCL
        ccl::global_data::env().ze_pt2pt_read = store_ze_pt2pt_read;
#endif // CCL_ENABLE_SYCL
    }
    ccl::restore_pt2pt_fallback_table();
    LOG_INFO("group operation is ended");
    is_group_active = false;
    operation_storage.clear();
}

void group_impl::add_operation(ccl_coll_type ctype, std::function<ccl::event()> operation) {
    if (is_group_active) {
        if (ctype != ccl_coll_send && ctype != ccl_coll_recv) {
            CCL_THROW(ccl_coll_type_to_str(ctype),
                      " - is not supported for group API."
                      "Only send and recv operations are allowed.");
        }
        operation_storage.push_back(std::make_pair(ctype, std::move(operation)));
    }
    else {
        CCL_THROW("group_impl is not actived");
    }
}
