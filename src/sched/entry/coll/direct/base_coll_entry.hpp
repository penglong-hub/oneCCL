#pragma once

#include "sched/entry/entry.hpp"
#include "sched/queue/queue.hpp"

class base_coll_entry : public sched_entry {
public:
    base_coll_entry() = delete;
    base_coll_entry(ccl_sched* sched, bool is_nonblocking = false)
            : sched_entry(sched, false /*is_barrier*/, false /*is_urgent*/, is_nonblocking) {
        sched->strict_order = true;
    }

    bool is_strict_order_satisfied() override {
        return (status == ccl_sched_entry_status_started || is_completed());
    }
};
