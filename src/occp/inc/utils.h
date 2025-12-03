#pragma once

#include <chrono>
#include <string>
#include <functional>
#include <thread>

#include "defines.h"
#include "log.h"

#define NOW std::chrono::steady_clock::now

#define SLEEP_FOR(ms) std::this_thread::sleep_for(std::chrono::milliseconds((ms)))

using condition_t = std::function<bool()>;

#define COND(func) \
    [&, this]() { \
        return (func); \
    }

static inline bool wait_condition(const condition_t& cond,
                                  uint32_t timeout_sec,
                                  const std::string& reason,
                                  uint32_t retry_ms = 100) {
    auto expired = NOW() + std::chrono::seconds(timeout_sec);
    while (!cond()) {
        if (NOW() >= expired) {
            COORD_ERR("operation: {} timeout ({}) expired while waiting for condition",
                      reason,
                      timeout_sec);
            return false;
        }
        SLEEP_FOR(retry_ms);
    }
    return true;
}
