#pragma once

#include "common/utils/buffer.hpp"
#include "comp/comp.hpp"
#include "sched/entry/ze/ze_base_entry.hpp"

#include <atomic>
#include <sstream>

class ze_alltoallv_entry : public ze_base_entry {
public:
    static constexpr const char* class_name() noexcept {
        return "ZE_ALLTOALLV";
    }

    const char* name() const noexcept override {
        return class_name();
    }

    virtual std::string name_ext() const override;

    ze_alltoallv_entry() = delete;
    explicit ze_alltoallv_entry(ccl_sched* sched,
                                std::vector<ccl_buffer> send_bufs,
                                std::vector<ccl_buffer> recv_bufs,
                                std::vector<size_t> counts,
                                size_t buf_idx_start,
                                const ccl_datatype& dtype,
                                ccl_comm* comm,
                                std::vector<ze_event_handle_t> wait_events = {});

    void init_ze_hook() override;
    void finalize_ze_hook() override;

    void start() override;
    void update() override;

protected:
    void dump_detail(std::stringstream& str) const override;

private:
    std::vector<ccl_buffer> send_bufs;
    std::vector<ccl_buffer> recv_bufs;

    std::vector<size_t> counts;

    size_t buf_idx_start;

    const ccl_datatype dtype;

    std::vector<ze_kernel> kernels;
    std::string kernel_name;
};
