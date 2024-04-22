#pragma once

struct allgather_strategy_impl {
    static constexpr const char* class_name() {
        return "allgather";
    }

    size_t get_send_multiplier() {
        return 1;
    }

    size_t get_recv_multiplier() {
        return transport_data::get_comm_size();
    }

    static const ccl::allgather_attr& get_op_attr(const bench_exec_attr& bench_attr) {
        return bench_attr.get_attr<ccl::allgather_attr>();
    }

    template <class Dtype, class... Args>
    void start_internal(ccl::communicator& comm,
                        size_t count,
                        const Dtype send_buf,
                        Dtype recv_buf,
                        const bench_exec_attr& bench_attr,
                        req_list_t& reqs,
                        Args&&... args) {
        auto send_buf_adjusted = send_buf;
        if (send_buf == nullptr) {
            // In-place operation
            size_t offset_count = count * comm.rank();
            send_buf_adjusted = recv_buf + offset_count;
        }
        reqs.push_back(ccl::allgather(send_buf_adjusted,
                                      recv_buf,
                                      count,
                                      get_ccl_dtype<Dtype>(),
                                      comm,
                                      std::forward<Args>(args)...));
    }
};
