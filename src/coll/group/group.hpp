#pragma once

#include "coll/algorithms/algorithm_utils.hpp"
#include "common/env/env.hpp"

#include <vector>
#include <functional>
#include <mutex>
#include <thread>
#include <iostream>

class group_impl {
public:
    static void start();
    static void end();
    static void add_operation(ccl_coll_type ctype, std::function<ccl::event()> operation);

    static thread_local bool is_group_active;
    static thread_local bool first_group_op;
    static thread_local std::vector<std::pair<ccl_coll_type, std::function<ccl::event()>>>
        operation_storage;

private:
    static std::mutex group_mutex;
};
