#pragma once

#include "atl/atl_base_comm.hpp"

#include <errno.h>
#include <fcntl.h>
#include <memory>
#include <sys/socket.h>
#include <sys/un.h>

namespace ccl {
namespace utils {
bool allgather(const std::shared_ptr<atl_base_comm>& comm,
               const void* send_buf,
               void* recv_buf,
               size_t bytes,
               bool sync = true);
bool allgatherv(const std::shared_ptr<atl_base_comm>& comm,
                const void* send_buf,
                void* recv_buf,
                const std::vector<size_t>& recv_bytes,
                bool sync = true);

void check(const std::shared_ptr<atl_base_comm>& comm, atl_req_t& req);
bool check_async(const std::shared_ptr<atl_base_comm>& comm, atl_req_t& req);

atl_req_t recv(const std::shared_ptr<atl_base_comm>& comm,
               void* buf,
               int count,
               int peer_rank,
               uint64_t tag,
               bool sync = true);

atl_req_t send(const std::shared_ptr<atl_base_comm>& comm,
               void* buf,
               int count,
               int peer_rank,
               uint64_t tag,
               bool sync = true);

atl_req_t send_ack_to_peer(const std::shared_ptr<atl_base_comm>& comm,
                           uint64_t tag,
                           int peer_rank,
                           bool sync = true);
atl_req_t recv_ack_from_peer(const std::shared_ptr<atl_base_comm>& comm,
                             uint64_t tag,
                             int peer_rank,
                             bool sync = true);

int check_msg_retval(std::string operation_name,
                     ssize_t bytes,
                     struct iovec iov,
                     struct msghdr msg,
                     size_t union_size,
                     int sock,
                     int fd);
void sendmsg_fd(int sock, int fd, void* payload, int payload_len);
void recvmsg_fd(int sock, int* fd, void* payload, int payload_len);

void sendmsg_call(int sock, int fd, void* payload, int payload_len, const int rank);
void recvmsg_call(int sock, int* fd, void* payload, int payload_len, const int rank);

} // namespace utils
} // namespace ccl
