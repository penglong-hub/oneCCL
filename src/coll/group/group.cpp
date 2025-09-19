#include "coll/coll_util.hpp"
#include "coll/group/group.hpp"
#include "common/global/global.hpp"

thread_local bool group_impl::is_group_active = false;
thread_local bool group_impl::first_group_op = false;
thread_local std::vector<std::pair<ccl_coll_type, std::function<ccl::event()>>>
    group_impl::operation_storage;
thread_local std::vector<std::function<bool(atl_req_t&, bool)>> group_impl::post_processing_steps;
#ifdef CCL_ENABLE_SYCL
thread_local sycl::queue group_impl::sycl_queue;
#endif // CCL_ENABLE_SYCL
std::mutex group_impl::group_mutex;

void group_impl::start() {
    LOG_DEBUG("group operation is started");
    operation_storage.clear();
    is_group_active = true;

    // if shared_data is not initialized, assume non-multi-thread instance
    if (ccl::global_data::get().shared_data) {
        auto& g = *ccl::global_data::get().shared_data;
        if (!g.is_multi_thread_instance) {
            ccl::enable_direct_fallback_for_pt2pt();
        }
    }
    else {
        ccl::enable_direct_fallback_for_pt2pt();
    }
}

void group_impl::end() {
    if (!is_group_active) {
        if (ccl::global_data::get().shared_data) {
            auto& g = *ccl::global_data::get().shared_data;
            if (!g.is_multi_thread_instance) {
                ccl::restore_pt2pt_fallback_table();
            }
        } else {
            ccl::restore_pt2pt_fallback_table();
        }
        return;
    }

#ifdef CCL_ENABLE_SYCL
    auto store_ze = ccl::global_data::env().ze_pt2pt_read;
    auto store_sy = ccl::global_data::env().sycl_pt2pt_read;
    ccl::global_data::env().ze_pt2pt_read = 1;
    ccl::global_data::env().sycl_pt2pt_read = 1;
#endif

    first_group_op = true;
    auto& g = *ccl::global_data::get().shared_data;

    // === Phase 1: buffer discovery (all recvs register) ===
    LOG_DEBUG("group: Phase 1 - Buffer discovery phase");
    // g.group_discovery_phase_map[ccl_comm->current_global_id] = true;
    for (const auto& op : operation_storage) {
        if (op.first == ccl_coll_recv) {
            (void)op.second();
            first_group_op = false;
        }
    }
    // g.group_discovery_phase_map[ccl_comm->current_global_id] = false;

    sycl_queue.wait();

    // === Phase 2: execution (all sends + recvs) ===
    LOG_DEBUG("group: Phase 2 - Execution phase");
    std::vector<ccl::event> evs;
    evs.reserve(operation_storage.size());
    for (const auto& op : operation_storage) {
        evs.emplace_back(op.second());
        first_group_op = false;
    }
    for (auto& e : evs) { e.wait(); }

    LOG_DEBUG("group: Phase 2 completed, cleaning up");

    // === Post-processing steps ===
    if (post_processing_steps.size()) {
#ifdef CCL_ENABLE_SYCL
        sycl_queue.submit([=](sycl::handler& h){
            h.host_task([=](){
#endif
                std::vector<atl_req_t> reqs(post_processing_steps.size());
                bool init = true;
                while (true) {
                    bool all_done = true;
                    for (size_t i = 0; i < post_processing_steps.size(); i++) {
                        if (!post_processing_steps[i](reqs[i], init)) {
                            all_done = false;
                        }
                    }
                    init = false;
                    if (all_done) break;
                }
#ifdef CCL_ENABLE_SYCL
            });
        }).wait();
#endif
    }

    // Small delay to allow other threads to access group buffers
    // std::this_thread::sleep_for(std::chrono::milliseconds(100));
    // === Clean group buffers - moved after post-processing ===
    // g.clear_group_buffers();

#ifdef CCL_ENABLE_SYCL
    ccl::global_data::env().ze_pt2pt_read = store_ze;
    ccl::global_data::env().sycl_pt2pt_read = store_sy;
#endif

    if (ccl::global_data::get().shared_data) {
        auto& g = *ccl::global_data::get().shared_data;
        if (!g.is_multi_thread_instance) {
            ccl::restore_pt2pt_fallback_table();
        }
        // TODO: Reset the multi-thread flag for next group operation
        // g.is_multi_thread_instance = false;
    }
    else {
        ccl::restore_pt2pt_fallback_table();
    }
    LOG_DEBUG("group operation is ended");

    is_group_active = false;
    operation_storage.clear();
    post_processing_steps.clear();
    // g.clear_group_buffers();
}

void group_impl::add_operation(ccl_coll_type ctype, std::function<ccl::event()> operation) {
    if (is_group_active) {
        operation_storage.push_back(std::make_pair(ctype, std::move(operation)));
    }
    else {
        CCL_THROW("group API is not active");
    }
}

void group_impl::add_post_processing_step(std::function<bool(atl_req_t&, bool)> step) {
    if (is_group_active) {
        post_processing_steps.push_back(std::move(step));
    }
    else {
        CCL_THROW("group API is not active");
    }
}

#ifdef CCL_ENABLE_SYCL
void group_impl::set_sycl_queue(sycl::queue q) {
    if (is_group_active) {
        sycl_queue = q;
    }
    else {
        CCL_THROW("group API is not active");
    }
}
#endif // CCL_ENABLE_SYCL
