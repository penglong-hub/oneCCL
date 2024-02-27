#pragma once

#include "sched/entry/coll/direct/base_coll_entry.hpp"

class allgather_entry : public base_coll_entry {
public:
    static constexpr const char* class_name() noexcept {
        return "ALLGATHER";
    }

    allgather_entry() = delete;
    allgather_entry(ccl_sched* sched,
                    const ccl_buffer send_buf,
                    ccl_buffer recv_buf,
                    size_t cnt,
                    const ccl_datatype& dtype,
                    ccl_comm* comm)
            : base_coll_entry(sched),
              send_buf(send_buf),
              recv_buf(recv_buf),
              cnt(cnt),
              dtype(dtype),
              comm(comm) {}

    void start() override {
        size_t dt_size = dtype.size();
        bytes = cnt * dt_size;

        LOG_DEBUG("ALLGATHER entry req ", req, ", bytes ", bytes);
        atl_status_t atl_status = comm->get_atl_comm()->allgather(
            sched->bin->get_atl_ep(), send_buf.get_ptr(bytes), recv_buf.get_ptr(bytes), bytes, req);

        if (unlikely(atl_status != ATL_STATUS_SUCCESS)) {
            CCL_THROW("ALLGATHER entry failed. atl_status: ", atl_status_to_str(atl_status));
        }
        else
            status = ccl_sched_entry_status_started;
    }

    void update() override {
        atl_status_t atl_status = comm->get_atl_comm()->check(sched->bin->get_atl_ep(), req);

        if (unlikely(atl_status != ATL_STATUS_SUCCESS)) {
            CCL_THROW("ALLGATHER entry failed. atl_status: ", atl_status_to_str(atl_status));
        }

        if (req.is_completed) {
            status = ccl_sched_entry_status_complete;
        }
    }

    const char* name() const override {
        return class_name();
    }

protected:
    void dump_detail(std::stringstream& str) const override {
        ccl_logger::format(str,
                           "dt ",
                           ccl::global_data::get().dtypes->name(dtype),
                           ", send_buf ",
                           send_buf,
                           ", recv_buf ",
                           recv_buf,
                           ", cnt ",
                           cnt,
                           ", comm_id ",
                           comm->get_comm_id(),
                           ", req ",
                           req,
                           "\n");
    }

private:
    const ccl_buffer send_buf;
    const ccl_buffer recv_buf;
    const size_t cnt;
    int bytes{ ccl::utils::invalid_bytes_value };
    const ccl_datatype dtype;
    const ccl_comm* comm;
    atl_req_t req{};
};
