#pragma once

#include <atomic>
#include <immintrin.h>
#include "oneapi/ccl/config.h"

class ccl_spinlock {
public:
    ccl_spinlock();
    ccl_spinlock(const ccl_spinlock&) = delete;
    ~ccl_spinlock() = default;

    ccl_spinlock& operator=(const ccl_spinlock& src) = delete;

    CCL_API void lock();
    CCL_API bool try_lock();
    CCL_API void unlock();

private:
    std::atomic_flag flag;
};
