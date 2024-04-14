#include "common/api_wrapper/ze_api_wrapper.hpp"
#include "sched/entry/ze/ze_dummy_entry.hpp"
#include "sched/entry/ze/ze_base_entry.hpp"

ze_dummy_entry::ze_dummy_entry(ccl_sched* sched, const std::vector<ze_event_handle_t>& wait_events)
        : ze_base_entry(sched, wait_events, nullptr /*comm*/, 1 /*add_event_count*/) {
    CCL_THROW_IF_NOT(sched, "no sched");
}

void ze_dummy_entry::update() {
    ZE_CALL(zeEventHostSignal, (ze_base_entry::entry_event));
    ze_base_entry::update();
}

std::string ze_dummy_entry::name_ext() const {
    return name();
}
