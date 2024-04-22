#pragma once

#include "sched/entry/ze/ze_base_entry.hpp"

class ze_cmdlist_event_signal_entry : public ze_base_entry {
public:
    static constexpr const char* class_name() noexcept {
        return "ZE_CMDLIST_EVENT_SIGNAL_ENTRY";
    }

    const char* name() const noexcept override {
        return class_name();
    }

    ze_cmdlist_event_signal_entry() = delete;
    explicit ze_cmdlist_event_signal_entry(ccl_sched* sched,
                                           ccl_comm* comm,
                                           ze_event_handle_t signal_event,
                                           const std::vector<ze_event_handle_t>& wait_events);

    void init_ze_hook() override;

private:
    ze_event_handle_t signal_event{};
};
