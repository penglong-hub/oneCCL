#include "sched/entry/coll/direct/base_coll_entry.hpp"
#include "sched/entry/ze/ze_pt2pt_barrier_entry.hpp"
#include "sched/entry/ze/ze_primitives.hpp"

#include <string>

using namespace ccl;
using namespace ccl::ze;

ze_pt2pt_barrier_entry::ze_pt2pt_barrier_entry(ccl_sched* sched, ccl_comm* comm, int peer_rank)
        : sched_entry(sched),
          comm(comm),
          peer_rank(peer_rank) {}

void ze_pt2pt_barrier_entry::start() {
    LOG_DEBUG("ze_pt2pt_barrier_entry is strated");
    status = ccl_sched_entry_status_started;
}

void ze_pt2pt_barrier_entry::update() {
    if (sched->coll_param.ctype == ccl_coll_recv) {
        ccl::utils::send_ack_to_peer(comm->get_atl_comm(), ccl_comm::pt2pt_ack_tag1, peer_rank);
        ccl::utils::recv_ack_from_peer(comm->get_atl_comm(), ccl_comm::pt2pt_ack_tag2, peer_rank);
        LOG_DEBUG("recv side: first_tag: ",
                  ccl_comm::pt2pt_ack_tag1,
                  ", second_tag: ",
                  ccl_comm::pt2pt_ack_tag2);
    }

    if (sched->coll_param.ctype == ccl_coll_send) {
        ccl::utils::recv_ack_from_peer(comm->get_atl_comm(), ccl_comm::pt2pt_ack_tag1, peer_rank);
        ccl::utils::send_ack_to_peer(comm->get_atl_comm(), ccl_comm::pt2pt_ack_tag2, peer_rank);
        LOG_DEBUG("send side: first_tag: ",
                  ccl_comm::pt2pt_ack_tag1,
                  ", second_tag: ",
                  ccl_comm::pt2pt_ack_tag2);
    }
    LOG_DEBUG("ze_pt2pt_barrier_entry is complete");
    status = ccl_sched_entry_status_complete;
}

std::string ze_pt2pt_barrier_entry::name_ext() const {
    std::stringstream out;
    out << name() << "rank:" << comm->rank() << ", peer_rank: " << peer_rank;
    return out.str();
}
