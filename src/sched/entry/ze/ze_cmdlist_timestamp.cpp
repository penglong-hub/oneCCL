#include "sched/entry/ze/ze_cmdlist_timestamp.hpp"

ze_cmdlist_timestamp::ze_cmdlist_timestamp(ccl_sched* sched,
                                           ccl_comm* comm,
                                           std::string text,
                                           const std::vector<ze_event_handle_t>& wait_events)
        : ze_base_entry(sched, wait_events, comm, 0 /* request additional events */),
          text(std::move(text)) {
    CCL_THROW_IF_NOT(sched, "no sched");
    CCL_THROW_IF_NOT(comm, "no comm");
}

void ze_cmdlist_timestamp::init_ze_hook() {
    uint64_t* timestamp_ptr = nullptr;
    ze_device_mem_alloc_desc_t device_desc{};
    ze_host_mem_alloc_desc_t host_desc{};

    device_allocate_shared(context, device_desc, host_desc, 8, 8, device, (void**)&timestamp_ptr);
    ZE_APPEND_CALL(ze_cmd_timestamp, get_comp_list(), timestamp_ptr, entry_event, wait_events);
    ccl::global_data::get().timestamp_manager->add_timestamp(text, timestamp_ptr);
}
