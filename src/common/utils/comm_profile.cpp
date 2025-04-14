#include "common/utils/comm_profile.hpp"
#include <chrono>

comm_profile comm_profiles;

std::chrono::time_point<std::chrono::high_resolution_clock> get_profile_time() {
    auto now = std::chrono::high_resolution_clock::now();
    return now;
}

comm_profile_key get_profile_key(int comm_id,
                                 int rank,
                                 int comm_size,
                                 std::string op_name,
                                 ccl::reduction reduction,
                                 ccl::datatype dtype,
                                 size_t count) {
    comm_profile_key profile_key(comm_id, rank, comm_size, op_name, reduction, dtype, count);
    return profile_key;
}

bool is_profiling_enabled() {
    return ccl::global_data::env().enable_profiling;
}

bool skip_profiling(int rank) {
    bool is_rank_profiled = true; // TODO: add a way to filter out certain ranks

    if (!is_rank_profiled || !is_profiling_enabled()) {
        return true;
    }
    return false;
}
