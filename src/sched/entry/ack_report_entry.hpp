#pragma once

#include "sched/entry/entry.hpp"
#include "common/utils/utils.hpp"

class ack_report_entry : public sched_entry {
public:
    static constexpr const char* class_name() noexcept {
        return "REPORT_ACK";
    }

    ack_report_entry() = delete;
    ack_report_entry(ccl_sched* sched,
                     ccl_sched_id_t pt2pt_ack_tag,
                     int node_peer_rank,
                     int node_curr_rank,
                     ccl_comm* node_comm)
            : sched_entry(sched, true /* is_barrier */),
              pt2pt_ack_tag(pt2pt_ack_tag),
              node_comm(node_comm),
              node_peer_rank(node_peer_rank),
              node_curr_rank(node_curr_rank) {}

    void start() override {
        uint64_t ack_tag = node_comm->get_atl_comm()->tag_creator->create(
            node_curr_rank, node_comm->get_comm_id(), pt2pt_ack_tag, sched->get_op_id());
        ccl::utils::send_ack_to_peer(node_comm->get_atl_comm(), ack_tag, node_peer_rank);
        status = ccl_sched_entry_status_started;
    }

    void update() override {
        status = ccl_sched_entry_status_complete;
    }

    const char* name() const override {
        return class_name();
    }

protected:
    void dump_detail(std::stringstream& str) const override {
        ccl_logger::format(
            str, "node_peer_rank ", node_peer_rank, ", pt2pt_ack_tag ", pt2pt_ack_tag, "\n");
    }

private:
    ccl_sched_id_t pt2pt_ack_tag{};
    ccl_comm* node_comm{};
    int node_peer_rank{ ccl::utils::invalid_rank };
    int node_curr_rank{ ccl::utils::invalid_rank };
};
