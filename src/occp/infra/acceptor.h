#pragma once

#include "socket.h"

constexpr int MAX_PENDING_ACCEPTS =
    1024; // maximum length to which the queue of pending connections may grow.

// server socket
class acceptor_t : public async_socket_t {
public:
    virtual int io_event(uint32_t events) override; // for accept() only

public:
    acceptor_t(socket_op_notify_t& n, asio_t* a) : async_socket_t(n, a) {
        events_ = EPOLLIN | EPOLLONESHOT;
    } // for accept

    bool listen(const sockaddr_t& addr, int backlog = MAX_PENDING_ACCEPTS);

    virtual std::string str() const override;

protected:
    bool accept();

private:
    virtual bool send(const void*, size_t) override {
        return false;
    }
    virtual bool recv(void*, size_t) override {
        return false;
    }
};
