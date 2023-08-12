#pragma once

#include "sched/entry/factory/entry_factory.hpp"

class ze_membarrier_entry : public ze_base_entry {
public:
    static constexpr const char* class_name() noexcept {
        return "ZE_MEMBARRIER";
    }

    const char* name() const override {
        return class_name();
    }

    virtual std::string name_ext() const override;

    explicit ze_membarrier_entry(ccl_sched* sched,
                                 const std::vector<size_t>& range_sizes,
                                 const std::vector<const void*>& ranges,
                                 const std::vector<ze_event_handle_t>& wait_events = {});

    explicit ze_membarrier_entry(ccl_sched* sched,
                                 size_t size,
                                 const void* range,
                                 const std::vector<ze_event_handle_t>& wait_events = {});

    void init_ze_hook() override;

private:
    std::vector<size_t> range_sizes;
    std::vector<const void*> ranges;
};
