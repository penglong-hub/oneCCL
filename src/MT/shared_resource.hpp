#pragma once

#include <vector>
#include <unordered_map>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <atomic>
#include <array>

#ifdef CCL_ENABLE_SYCL
#include <sycl/sycl.hpp>
#endif // CCL_ENABLE_SYCL

#include "atl/atl_base_comm.hpp"
#include "comm/comm.hpp"
#include "topology/topo_manager.hpp"

namespace ccl {

// do the counter for each pair of ranks (meaning rank 0 gets separate counter for each peer rank)
// === Simple group-based key generation ===
inline uint64_t make_key(int comm_id, int src_rank, int dst_rank) {
    return ((uint64_t)comm_id << 32) | ((uint64_t)src_rank << 16) | (uint64_t)dst_rank;
}

// comm_id
// src_rank
// dst_rank

static std::atomic<int> next_op_id{ 0 };

// === Handshake data for non-group operations ===
struct handshake_data {
    std::mutex m;
    std::condition_variable cv_recv, cv_send;
    bool recv_published = false;
    bool send_ready     = false;
    bool copy_done      = false;
    std::condition_variable cv;
#ifdef CCL_ENABLE_SYCL
    sycl::event copy_event;
#endif
};

struct op_id_entry {
    std::mutex m;
    std::condition_variable cv;
    int id    = -1;
    bool ready = false;
};

// === Simplified group buffer management ===
struct group_buffer_entry { // this is already unique for the pair of ranks
    group_buffer_entry() {
        LOG_INFO("GROUP_BUFFER_ENTRY CONSTRUCTOR");
    }

    void* buffer_ptr = nullptr;
    std::atomic<bool> ready{false};
    std::mutex mutex;
    // std::condition_variable cv, cv_done;
    bool group_discovery_phase{true};
    std::atomic<int> copy_done{0}, reg_done{0}; //signaling counters
    int counter = 1, reg_counter = 1; // checking counters

    // int 
    //sender waits for receiver to register buffer (reg_done == reg_counter)
    //receiver waits for sender to do copy (copy_done == counter)
};

class shared_resources {
private:
    std::unordered_map<int, std::mutex> resource_mutexes;
    std::unordered_map<int, int> barrier_initialized_flags;

public:
    std::unordered_map<int, rank_info_vec_t> rank_info_vec_globs;
    std::unordered_map<int, std::vector<char>> all_hostnames_raw_globs;
    std::unordered_map<int, std::unordered_map<int, std::vector<void *>>> hash_table;
    std::unordered_map<int, std::unordered_map<int, std::vector<void *>>> pt2pt_hash_table;
#ifdef CCL_ENABLE_SYCL
    sycl::event copy_event;
#endif // CCL_ENABLE_SYCL

    std::unordered_map<int, handshake_data> handshakes;
    std::unordered_map<uint64_t, op_id_entry> op_id_map;
    std::mutex gc_mutex;

    // === Simplified group buffer management ===
    // std::unordered_map<uint64_t, group_buffer_entry> group_buffers;
    std::vector<std::vector<group_buffer_entry>> group_buffers_vec;
    std::mutex group_buffers_global_mutex;

    // bool group_discovery_phase = false;
    // std::unordered_map<int, bool> group_discovery_phase_map; // per global_id
    bool is_multi_thread_instance = false;
    int current_global_id = ccl_comm::invalid_id;
    std::unordered_map<int, pthread_barrier_t> barrier_waits;

    // === Hash table synchronization ===
    std::mutex hash_table_wait_mutex;
    std::condition_variable hash_table_cv;

    shared_resources() = default;
    shared_resources(const shared_resources&) = delete;
    shared_resources& operator=(const shared_resources&) = delete;

    ~shared_resources() {
        hash_table.clear();
        pt2pt_hash_table.clear();
        barrier_waits.clear();
        rank_info_vec_globs.clear();
        barrier_initialized_flags.clear();
        resource_mutexes.clear();
        all_hostnames_raw_globs.clear();
        // group_buffers.clear();
    }

#ifdef CCL_ENABLE_SYCL
    void set_receiver_ready_event(int op_id, const sycl::event &evt) {
        // Simplified: not used in new approach
    }

    sycl::event get_receiver_ready_event(int op_id) {
        // Simplified: not used in new approach
        return sycl::event();
    }
#endif // CCL_ENABLE_SYCL

    void resize_rank_info_vec_glob(size_t new_size, int global_id) {
        std::lock_guard<std::mutex> lock(get_resource_mutex(global_id));
        rank_info_vec_globs[global_id].resize(new_size);
    }

    void resize_all_hostnames_raw(size_t new_size, int global_id) {
        std::lock_guard<std::mutex> lock(get_resource_mutex(global_id));
        all_hostnames_raw_globs[global_id].resize(new_size);
    }

    std::mutex& get_resource_mutex(int global_id) {
        static std::mutex mu;
        std::lock_guard<std::mutex> guard(mu);
        return resource_mutexes[global_id];
    }

    std::vector<char>& get_all_hostnames_raw_glob(int global_id) {
        std::lock_guard<std::mutex> lock(get_resource_mutex(global_id));
        return all_hostnames_raw_globs[global_id];
    }

    rank_info_vec_t& get_rank_info_vec_glob(int global_id) {
        std::lock_guard<std::mutex> lock(get_resource_mutex(global_id));
        return rank_info_vec_globs[global_id];
    }

    void init_barrier_wait(int threads_num, int global_id) {
        std::mutex &mutex = get_resource_mutex(global_id);

        mutex.lock();

        if (barrier_initialized_flags.find(global_id) == barrier_initialized_flags.end() ||
            !barrier_initialized_flags[global_id]) {
            pthread_barrier_init(&barrier_waits[global_id], NULL, threads_num);
            barrier_initialized_flags[global_id] = true;
        }

        mutex.unlock();

        pthread_barrier_wait(&barrier_waits[global_id]);
    }

    void do_ipc_exchangeExt(
        ccl_comm *comm,
        std::unordered_map<int, std::unordered_map<int, std::vector<void *>>> &hash_table,
        ccl_stream *stream,
        std::vector<void *> ptrs,
        int exchange_id = 0,
        bool is_pt2pt = false) {
        {
            static std::mutex hash_table_mutex;
            std::lock_guard<std::mutex> guard(hash_table_mutex);
            hash_table[exchange_id][comm->rank()] = ptrs;
        }
        notify_buffer_published();

        if (!is_pt2pt) {
            pthread_barrier_wait(&barrier_waits[comm->global_current_id]);
        }
    }

    int get_node_rank(int ranks[2], int pair_comm_size) {
        return ranks[0] * pair_comm_size + ranks[1];
    }

    template <typename T, int N>
    std::array<T *, N> get_ipc_ptrsExt(
        std::shared_ptr<ccl_comm> comm,
        std::unordered_map<int, std::unordered_map<int, std::vector<void *>>> &hash_table,
        const int comm_index,
        const int handle_index,
        void *local_ptr,
        int exchange_id = 0,
        std::shared_ptr<ccl_comm> even_comm = nullptr,
        std::shared_ptr<ccl_comm> pair_comm = nullptr) {
        std::array<T *, N> remote_ptrs = {};
        const int rank = comm->rank();
        const int size = comm->size();

        remote_ptrs[rank] = (T *)local_ptr;
        for (int i = 1; i < size; i++) {
            int peer_rank = (rank + i) % size;
            int peer_rank_node = peer_rank;
            if (comm_index > 0) {
                int ranks[2] = { even_comm->rank(), pair_comm->rank() };
                ranks[comm_index - 1] = peer_rank;
                peer_rank_node = get_node_rank(ranks, pair_comm->size());
            }
            if (hash_table.find(exchange_id) != hash_table.end() &&
                hash_table[exchange_id].find(peer_rank_node) != hash_table[exchange_id].end()) {
                const auto &ptr = hash_table[exchange_id][peer_rank_node][handle_index];
                remote_ptrs[peer_rank] = (T *)ptr;
            }
            CCL_ASSERT(remote_ptrs[peer_rank] != NULL);
        }
        return remote_ptrs;
    }

    void notify_buffer_published() {
        std::lock_guard<std::mutex> lock(hash_table_wait_mutex);
        hash_table_cv.notify_all();
    }

    // === Simplified group buffer management ===
    void register_recv_buffer(uint64_t src, uint64_t dst, void* recv_buf) {
        std::lock_guard<std::mutex> global_lock(group_buffers_global_mutex);
        auto& entry = group_buffers_vec[src][dst];
        
        // std::lock_guard<std::mutex> entry_lock(entry.mutex);
        entry.buffer_ptr = recv_buf;
        // entry.ready.store(true, std::memory_order_release);
        LOG_INFO("RECIEVER SIDE g.group_buffers[", src, " ", dst, "].reg_done was ", entry.reg_done);
        entry.reg_done++;
        LOG_INFO("RECIEVER SIDE g.group_buffers[", src, " ", dst, "].reg_done now is ", entry.reg_done);
        LOG_INFO("RECIEVER SIDE g.group_buffers[", src, " ", dst, "] address is: ", &entry);
        // entry.cv.notify_all();
        
        // Add debug logging
        // static std::mutex debug_mutex;
        // std::lock_guard<std::mutex> debug_lock(debug_mutex);
        // printf("DEBUG: register_recv_buffer key=%llu ptr=%p\n", 
        //        (unsigned long long)unique_key, recv_buf);
        // fflush(stdout);
    }

    // void* get_recv_buffer(uint64_t unique_key) {
    //     std::lock_guard<std::mutex> global_lock(group_buffers_global_mutex);
    //     auto it = group_buffers.find(unique_key);
    //     if (it != group_buffers.end() && it->second.ready.load(std::memory_order_acquire)) {
    //         return it->second.buffer_ptr;
    //     }
    //     return nullptr;
    // }

    bool wait_for_group_buffer(uint64_t src, uint64_t dst, void** out_ptr, int timeout_ms = 1000) {
        // LOG_INFO("key is already in the map: ", group_buffers.find(unique_key) != group_buffers.end());
        // while (group_buffers.find(unique_key) == group_buffers.end()) {
        //     // LOG_INFO("wait for receiver: waiting for key=", unique_key);
        //     // std::this_thread::sleep_for(std::chrono::milliseconds(100));
        // }
        group_buffer_entry* entry = nullptr;
        {
            std::lock_guard<std::mutex> global_lock(group_buffers_global_mutex);
            entry = &group_buffers_vec[src][dst];
        }
        // {
        //     std::lock_guard<std::mutex> global_lock(group_buffers_global_mutex);
        //     entry = &group_buffers[unique_key];
        //     // If already ready, return immediately
        //     if (entry->ready.load(std::memory_order_acquire)) {
        //         if (out_ptr) {
        //             *out_ptr = entry->buffer_ptr;
        //         }
        //         return true;
        //     }
        // }
        
        // std::unique_lock<std::mutex> lk(entry->mutex);
        // auto ready = [entry] { return entry->ready.load(std::memory_order_acquire); };
        
        // bool success;
        // if (timeout_ms > 0) {
        //     success = entry->cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), ready);
        // } else {
        //     entry->cv.wait(lk, ready);
        //     success = true;
        // }

        LOG_INFO("SENDER SIDE g.group_buffers[", src, " ", dst, "] address: ", &entry);
        LOG_INFO("SENDER SIDE g.group_buffers[", src, " ", dst, "].reg_done value is: ", entry->reg_done.load());
        while (entry->reg_done.load() < entry->reg_counter) {
            LOG_INFO("SENDER SIDE g.group_buffers[", src, " ", dst, "].reg_done value is: ", entry->reg_done.load());
            sleep(1);
        }
        LOG_INFO("SENDER SIDE g.group_buffers[", src, " ", dst, "].reg_done value reached: ", entry->reg_done.load());
        entry->reg_counter++;
            
        if (out_ptr) {
            // entry.ready.store(false, std::memory_order_release);
            *out_ptr = entry->buffer_ptr;
        }
        return true;
    }

    // void clear_group_buffers() {
    //     std::lock_guard<std::mutex> global_lock(group_buffers_global_mutex);
    //     // Notify all waiting threads before clearing
    //     LOG_INFO("Clearing buffers, notifying all waiting threads");
    //     for (auto& pair : group_buffers) {
    //         auto& entry = pair.second;
    //         {
    //             std::lock_guard<std::mutex> entry_lock(entry.mutex);
    //             // Don't change the ready flag, just notify
    //         }
    //         // entry.cv.notify_all();
    //     }
    //     group_buffers.clear();
    // }

    // === Non-group handshaking methods ===
    int get_shared_op_id(uint64_t dir_key, bool is_sender) {
        auto& entry = op_id_map[dir_key];

        if (is_sender) {
            std::unique_lock<std::mutex> lk(entry.m);
            if (!entry.ready) {
                int new_id = next_op_id.fetch_add(1, std::memory_order_relaxed);
                entry.id = new_id;
                entry.ready = true;
                lk.unlock();
                entry.cv.notify_all();
                return new_id;
            } else {
                return entry.id;
            }
        }
        else {
            std::unique_lock<std::mutex> lk(entry.m);
            if (!entry.ready) {
                int new_id = next_op_id.fetch_add(1, std::memory_order_relaxed);
                entry.id = new_id;
                entry.ready = true;
                lk.unlock();
                entry.cv.notify_all();
                return new_id;
            } else {
                return entry.id;
            }
        }
    }

    void release_op_id(uint64_t dir_key) {
        std::lock_guard<std::mutex> lock(gc_mutex);
        auto it = op_id_map.find(dir_key);
        if (it != op_id_map.end()) {
            int op_id = it->second.id;
            op_id_map.erase(it);
            handshakes.erase(op_id);
        }
    }

};

} // namespace ccl
