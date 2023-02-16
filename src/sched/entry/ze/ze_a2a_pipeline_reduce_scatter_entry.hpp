#pragma once

#include "common/utils/buffer.hpp"
#include "comp/comp.hpp"
#include "sched/entry/ze/ze_base_entry.hpp"

#include <atomic>
#include <sstream>

class ze_read_write_reduce_entry : public ze_base_entry {
public:
    static constexpr const char* class_name() noexcept {
        return "ZE_READ_WRITE_REDUCE";
    }

    const char* name() const noexcept override {
        return class_name();
    }

    virtual std::string name_ext() const override;

    ze_read_write_reduce_entry() = delete;
    explicit ze_read_write_reduce_entry(ccl_sched* sched,
                                        ccl_comm* comm,
                                        ccl_buffer send_buf,
                                        std::vector<ccl_buffer> tmp_bufs,
                                        size_t tmp_buf_idx_start,
                                        size_t count,
                                        const ccl_datatype& dtype,
                                        ccl::reduction op);

    void init_ze_hook() override;
    void finalize_ze_hook() override;

protected:
    void dump_detail(std::stringstream& str) const override;

private:
    ccl_buffer send_buf;
    std::vector<ccl_buffer> tmp_bufs;

    size_t tmp_buf_idx_start;
    size_t count;

    const ccl_datatype dtype;
    ccl::reduction op;

    std::vector<ze_kernel> kernels;
    std::string kernel_name;
};

class ze_local_reduce_entry : public ze_base_entry {
public:
    static constexpr const char* class_name() noexcept {
        return "ZE_LOCAL_SCATTER";
    }

    const char* name() const noexcept override {
        return class_name();
    }

    virtual std::string name_ext() const override;

    ze_local_reduce_entry() = delete;
    explicit ze_local_reduce_entry(ccl_sched* sched,
                                   ccl_comm* comm,
                                   ccl_buffer recv_buf,
                                   std::vector<ccl_buffer> tmp_bufs,
                                   size_t count,
                                   const ccl_datatype& dtype,
                                   ccl::reduction op);

    void init_ze_hook() override;
    void finalize_ze_hook() override;

protected:
    void dump_detail(std::stringstream& str) const override;

private:
    ccl_buffer recv_buf;
    std::vector<ccl_buffer> tmp_bufs;

    size_t count;

    const ccl_datatype dtype;
    ccl::reduction op;

    std::vector<ze_kernel> kernels;
    std::string kernel_name;
};

void ze_gatherv(ccl_sched* sched,
                ccl_comm* comm,
                ccl_buffer recv_buf,
                const size_t count,
                const ccl_datatype& dtype,
                const int root,
                const size_t recv_buf_idx,
                std::vector<ze_event_handle_t>& wait_events);
