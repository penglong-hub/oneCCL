#pragma once
#include "oneapi/ccl.hpp"
#include "common/global/global.hpp"
#include "coll/algorithms/utils/sycl_kernels.hpp"
#include "coll/algorithms/utils/sycl_coll_base.hpp"

template <typename T, int N>
inline void gather_kernel(std::array<void*, MAX_NODE_RANKS> out,
                          std::array<void*, MAX_NODE_RANKS> in,
                          size_t idx) {
    T tmp_arr[N];

#pragma unroll
    // copy from remote to local array
    for (int i = 0; i < N; i++) {
        tmp_arr[i] = ((T*)in[i])[idx];
    }

#pragma unroll
    // copy from local array to output
    for (int i = 0; i < N; i++) {
        ((T*)out[i])[idx] = tmp_arr[i];
    }
}

template <typename T, int N, int vec_size, int use_block, int use_local_barrier, int use_global_barrier>
void inline gather(const void* send,
                   void* tmp,
                   std::array<void*, MAX_NODE_RANKS> out,
                   std::array<void*, MAX_NODE_RANKS> in,
                   size_t* sync_ptr,
                   const ccl_barrier_data barrier_data,
                   const size_t count,
                   const sycl::nd_item<1> it) {
    const size_t idx = it.get_global_linear_id();
    using AT = sycl::vec<T, vec_size>;

    const size_t packed_count = count / vec_size;

    if (use_local_barrier) {
        // copy data from send buffer to tmp buffer
        if (use_block && idx < packed_count) {
            ((AT*)tmp)[idx] = ((AT*)send)[idx];
        }
        else {
            const size_t new_idx = idx + (vec_size - 1) * packed_count;
            if (new_idx < count) {
                ((T*)tmp)[new_idx] = ((T*)send)[new_idx];
            }
        }

        // local barrier within gpu
        kernel_barrier(sync_ptr, it);
    }

    if (use_global_barrier) {
        // global communication barrier across ranks
        comm_barrier(barrier_data, it);
    }

    // reset local barrier counter
    if (use_local_barrier && idx == 0) {
        *sync_ptr = 0;
    }

    if (use_block && idx < packed_count) {
        gather_kernel<AT, N>(out, in, idx);
    }
    else {
        const size_t new_idx = idx + (vec_size - 1) * packed_count;
        if (new_idx < count) {
            gather_kernel<T, N>(out, in, new_idx);
        }
    }
}

// NE is the number of ranks in even_comm and
// NP is the number of ranks in pair_comm
template <typename T, int NE, int NP>
ccl::event allgatherv_small_impl(const void* send_buf,
                                 size_t send_count,
                                 void* recv_buf,
                                 const ccl::vector_class<size_t>& recv_counts,
                                 ccl::datatype dtype,
                                 ccl_comm* comm,
                                 ccl_stream* global_stream,
                                 const ccl::vector_class<ccl::event>& deps) {
    constexpr int N = NE * NP;
    sycl::queue q = global_stream->get_native_stream();

    auto ccl_dtype = ccl::global_data::get().dtypes->get(dtype);
    const size_t dsize = ccl_dtype.size();

    const size_t count = send_count;

    // TODO: which communicator to use for scaleout
    std::shared_ptr<ccl_comm> node_comm = comm->get_node_comm();
    const int comm_size = node_comm->size();
    const int comm_rank = node_comm->rank();

    size_t hw_threads = get_total_threads(q);

    // as data size increases, increase the vector size and subgroup size
    // to reduce the overhead of atomic increment in local sync phase
    const size_t sec_1 = std::min(2048ul, hw_threads) * 8;
    const size_t sec_2 = sec_1 * 2;
    const size_t sec_3 = sec_2 * 2;

    const bool use_full_vector = can_use_full_vector(send_buf, recv_buf, count * dsize);
    const bool use_cpu_barrier = ccl::global_data::env().sycl_ccl_barrier;
    const bool use_kernel_sync = ccl::global_data::env().sycl_kernel_sync;

    auto [local_tmp_buf, remote_ptrs] = node_comm->get_all_tmp_bufs(true);

    std::vector<sycl::event> dep_events = get_sycl_events(deps);
    sycl::event kernel_event;

    // VS : vec_size, SGS : sub_group_size, LB : use_local_barrier, GB : use_global_barrier
    auto gather_invoke = [=, &q]<int VS, int SGS, int LB, int GB>(std::vector<sycl::event> sycl_deps) {
        constexpr int use_block = 1;
        constexpr int vec_size = VS, wg_size = SGS, sg_size = SGS;
        const size_t kernel_threads = count / vec_size + count % vec_size;
        const size_t kernel_size = ((kernel_threads + wg_size - 1) / wg_size) * wg_size;

        // total number of hw threads is a multiple of sub_group
        CCL_THROW_IF_NOT(hw_threads % SGS == 0);
        // if synchronization is there, make sure sycl threads can be contained within hw threads
        if (LB == 1 || GB == 1) {
            if (kernel_size > hw_threads) {
                CCL_THROW("sycl threads : ",
                          kernel_size,
                          " > hw threads : ",
                          hw_threads,
                          " is not allowed in allgatherv small for count :",
                          count);
            }
        }

        std::array<void*, MAX_NODE_RANKS> out_ptrs;
        // TODO: is it better to only pass recv_buf to the kernel and do this calculation there
        for (int i = 0; i < comm_size; i++) {
            out_ptrs[i] = (char*)recv_buf + i * count * dsize;
        }

        size_t* sync_ptr = get_sync_ptr(true);
        ccl_barrier_data barrier_data = GB ? node_comm->barrier_inc() : node_comm->barrier_data();

        sycl::event local_event = q.submit([=](sycl::handler& h) {
            h.depends_on(sycl_deps);
            h.parallel_for(
                sycl::nd_range<1>(kernel_size, wg_size),
                [=](sycl::nd_item<1> it) [[intel::reqd_sub_group_size(sg_size)]] {
                    gather<T, N, VS, use_block, LB, GB>(
                        send_buf, local_tmp_buf, out_ptrs, remote_ptrs, sync_ptr, barrier_data, count, it);
                });
        });
        return local_event;
    };

    auto memcpy_gather = [=, &q]<int VS>() {
        sycl::event memcpy_event = q.submit([=](sycl::handler& h) {
            h.depends_on(dep_events);
            h.memcpy(local_tmp_buf, send_buf, dsize * count);
        });

        sycl::event barrier_event = invoke_barrier(node_comm, q, { memcpy_event }, use_cpu_barrier);

        sycl::event local_event = gather_invoke.template operator()<VS, 32, 0, 0>({ barrier_event });

        return local_event;
    };

    if (count == 0) {
        kernel_event = submit_wait_on_events(q, dep_events);
    }
    else if (use_cpu_barrier || !use_kernel_sync) {
        if (use_full_vector) {
            constexpr int vec_size = get_num_elements<T, 8>();
            kernel_event = memcpy_gather.template operator()<vec_size>();
        }
        else {
            // for unaligned data use vector size of 1
            kernel_event = memcpy_gather.template operator()<1>();
        }
    }
    // for unaligned data use vector size of 1
    else if (!use_full_vector) {
        // if sycl threads are not more than hw threads we can
        // use single kernel that executes barrier internally
        if (count <= hw_threads) {
            // <vec_size, sub_group_size, use_local_barrier, use_global_barrier>
            kernel_event = gather_invoke.template operator()<1, 32, 1, 1>(dep_events);
        }
        else {
            kernel_event = memcpy_gather.template operator()<1>();
        }
    }
    else if (count * dsize <= sec_1) {
        constexpr int vec_size = get_num_elements<T, 8>();
        // <vec_size, sub_group_size, use_local_barrier, use_global_barrier>
        kernel_event = gather_invoke.template operator()<vec_size, 32, 1, 1>(dep_events);
    }
    else if (count * dsize <= sec_2) {
        constexpr int vec_size = get_num_elements<T, 16>();
        // <vec_size, sub_group_size, use_local_barrier, use_global_barrier>
        kernel_event = gather_invoke.template operator()<vec_size, 32, 1, 1>(dep_events);
    }
    else if (count * dsize <= sec_3) {
        constexpr int vec_size = get_num_elements<T, 32>();
        // <vec_size, sub_group_size, use_local_barrier, use_global_barrier>
        kernel_event = gather_invoke.template operator()<vec_size, 16, 1, 1>(dep_events);
    }
    else {
        constexpr int vec_size = get_num_elements<T, 8>();
        kernel_event = memcpy_gather.template operator()<vec_size>();
    }

    return ccl::event::create_from_native(kernel_event);
}
