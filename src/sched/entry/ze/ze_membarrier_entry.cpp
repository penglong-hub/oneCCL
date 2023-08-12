#include "common/api_wrapper/ze_api_wrapper.hpp"
#include "sched/entry/ze/ze_membarrier_entry.hpp"
#include "sched/entry/ze/ze_base_entry.hpp"
#include "sched/entry/ze/ze_primitives.hpp"

ze_membarrier_entry::ze_membarrier_entry(ccl_sched* sched,
                                         size_t range_size,
                                         const void* range,
                                         const std::vector<ze_event_handle_t>& wait_events)
        : ze_membarrier_entry(sched,
                              std::vector<size_t>({ range_size }),
                              std::vector<const void*>({ range }),
                              wait_events) {}

ze_membarrier_entry::ze_membarrier_entry(ccl_sched* sched,
                                         const std::vector<size_t>& range_sizes,
                                         const std::vector<const void*>& ranges,
                                         const std::vector<ze_event_handle_t>& wait_events)
        : ze_base_entry(sched,
                        wait_events,
                        nullptr /*comm*/,
                        1 /*add_event_count*/,
                        true /*is_nonblocking*/),
          range_sizes(range_sizes),
          ranges(ranges) {
    CCL_THROW_IF_NOT(sched, "no sched");
}

void ze_membarrier_entry::init_ze_hook() {
    ze_command_list_handle_t list = ze_base_entry::get_copy_list();

    ZE_APPEND_CALL(ze_cmd_mem_range_barrier,
                   list,
                   range_sizes,
                   ranges,
                   ze_base_entry::entry_event,
                   wait_events);
}

std::string ze_membarrier_entry::name_ext() const {
    return name();
}
