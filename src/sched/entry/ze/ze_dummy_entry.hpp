#pragma once

#include "sched/entry/factory/entry_factory.hpp"

class ze_dummy_entry : public ze_base_entry {
public:
    static constexpr const char* class_name() noexcept {
        return "ZE_DUMMY";
    }

    const char* name() const override {
        return class_name();
    }

    virtual std::string name_ext() const override;

    void update() override;

    explicit ze_dummy_entry(ccl_sched* sched,
                            const std::vector<ze_event_handle_t>& wait_events = {});
};
