#pragma once

#include "sched/entry/ze/ze_base_entry.hpp"

class ze_cmdlist_timestamp : public ze_base_entry {
private:
    std::string text{};

public:
    static constexpr const char* class_name() noexcept {
        return "ZE_CMDLIST_TIMESTAMP";
    }

    const char* name() const noexcept override {
        return class_name();
    }

    ze_cmdlist_timestamp() = delete;
    explicit ze_cmdlist_timestamp(ccl_sched* sched,
                                  ccl_comm* comm,
                                  std::string text,
                                  const std::vector<ze_event_handle_t>& wait_events);

    void init_ze_hook() override;
};
