#pragma once

#include "sched/entry/entry.hpp"
#include "sched/entry/ze/ze_base_entry.hpp"

class ze_pt2pt_barrier_entry : public sched_entry {
public:
    static constexpr const char* class_name() noexcept {
        return "ZE_PT2PT_BARRIER";
    }

    const char* name() const override {
        return class_name();
    }

    virtual std::string name_ext() const override;

    explicit ze_pt2pt_barrier_entry(ccl_sched* sched, ccl_comm* comm, int peer_rank);

    void start() override;
    void update() override;

private:
    ccl_comm* comm;
    int peer_rank;
};
