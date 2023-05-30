#pragma once

#include "sched/entry/ze/ze_primitives.hpp"
#include "sched/entry/ze/ze_base_entry.hpp"

class execute_cmdlists_entry : public ze_base_entry {
public:
    static constexpr const char* class_name() noexcept {
        return "EXEC_CMDLIST";
    }
    const char* name() const override {
        return class_name();
    }

    execute_cmdlists_entry(ccl_sched* sched) : ze_base_entry(sched, {}) {}

    void init() override {
        LOG_DEBUG("execute cmdlists entry");
        if (sched->use_single_list && !sched->get_ze_commands_bypass_flag()) {
            // submit commands to command lists
            sched->ze_commands_submit();

            // once command lists have commands, execute their associated cmdqueues
            sched->get_memory().list_manager->execute(this);

            sched->set_submitted_to_gpu(true);
        }
        is_initialized = true;
    }

    void update() override {
        ZE_CALL(zeEventHostSignal, (ze_base_entry::entry_event));
        ze_base_entry::update();
    }
};
