#pragma once
#include "oneapi/ccl.hpp"
#include "common/global/global.hpp"
#include "coll/algorithms/utils/sycl_kernels.hpp"
#include "coll/algorithms/reduce_scatter/sycl/reduce_scatter_large_sycl_ring.hpp"

#define USE_PARALLEL_FOR 1

template <typename T>
sycl::event allreduce_large_su_ring(const void *send_buf,
                                    void *recv_buf,
                                    size_t count,
                                    ccl::datatype dtype,
                                    ccl::reduction reduction,
                                    ccl_comm *comm,
                                    ccl_stream *global_stream,
                                    sycl_ptrs_type &sycl_ptrs,
                                    const ccl::vector_class<ccl::event> &deps) {
    const bool is_cpu_barrier = ccl::global_data::env().sycl_ccl_barrier;
    auto ccl_dtype = ccl::global_data::get().dtypes->get(dtype);
    const size_t dsize = ccl_dtype.size();
    sycl::queue q = global_stream->get_native_stream();

    constexpr int use_full_vector = true;
    constexpr int vec_size = get_num_elements<T, 16, use_full_vector>();

#if !USE_PARALLEL_FOR
    static auto exe_bndl_cp =
        syclexp::get_kernel_bundle<copy_kernel_wrap<T, vec_size>, sycl::bundle_state::executable>(
            q.get_context());
    static sycl::kernel k_func_cp =
        exe_bndl_cp.template ext_oneapi_get_kernel<copy_kernel_wrap<T, vec_size>>();

    static auto exe_bndl_rs =
        syclexp::get_kernel_bundle<reduce_kernel_wrap<T, vec_size>, sycl::bundle_state::executable>(
            q.get_context());
    static sycl::kernel k_func_rs =
        exe_bndl_rs.template ext_oneapi_get_kernel<reduce_kernel_wrap<T, vec_size>>();

    static auto exe_bndl_rc =
        syclexp::get_kernel_bundle<reduce_copy_kernel_wrap<T, vec_size>,
                                   sycl::bundle_state::executable>(q.get_context());
    static sycl::kernel k_func_rc =
        exe_bndl_rc.template ext_oneapi_get_kernel<reduce_copy_kernel_wrap<T, vec_size>>();
#endif

    std::shared_ptr<ccl_comm> node_comm = comm->get_node_comm();
    const int N = node_comm->size();
    const int rank = node_comm->rank();
    const int peer_rank = (rank + 1) % N;

    assert(count % N == 0);

    const size_t count_per_rank = count / N;
    T *peer_send = (T *)(sycl_ptrs.node_ptrs_rd[peer_rank]);
    T *peer_recv = (T *)(sycl_ptrs.node_ptrs_wr[peer_rank]);

    const bool use_memcpy = ccl::global_data::env().sycl_copy_engine;
    const size_t work_group_size = 64;
    const size_t sub_group_size = 16;
    const size_t kernel_threads = count_per_rank / vec_size + count_per_rank % vec_size;
    const size_t kernel_size =
        ((kernel_threads + work_group_size - 1) / work_group_size) * work_group_size;
    sycl::nd_range<1> nd_range(kernel_size, work_group_size);

    std::vector<sycl::event> dep_events = get_sycl_events(deps);
    sycl::event work_event;

    // reduce_scatter
    if (ccl::global_data::env().reduce_scatter_topo_read &&
        ccl::global_data::env().allgatherv_topo_read) {
        invoke_barrier(node_comm, q, dep_events, is_cpu_barrier);

        // reduce_scatter
        int s = (rank + 2) % N;
        for (int i = 0; i < N - 1; i++) {
            const size_t offset_count = count_per_rank * s;
            T *in1 = ((i == 0) ? peer_send : peer_recv) + offset_count;
            T *in2 = (T *)send_buf + offset_count;
            T *out = (T *)recv_buf + offset_count;
#if USE_PARALLEL_FOR
            q.parallel_for(
                nd_range, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    reduce_kernel_wrap<T, vec_size>(out, in1, in2, count_per_rank);
                });
#else
            syclexp::nd_launch(q, nd_range, k_func_rs, out, in1, in2, count_per_rank);
#endif
            invoke_barrier(node_comm, q, {}, is_cpu_barrier);
            s = (s + 1) % N;
        }

        // allgather
        s = (rank + 1) % N;
        for (int i = 0; i < N - 1; i++) {
            const size_t offset_count = count_per_rank * s;
            T *src = peer_recv + offset_count;
            T *dst = (T *)recv_buf + offset_count;
            if (use_memcpy) {
                q.memcpy(dst, src, count_per_rank * dsize);
            }
            else {
#if USE_PARALLEL_FOR
                q.parallel_for(
                    nd_range, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                        copy_kernel_wrap<T, vec_size>(dst, src, count_per_rank);
                    });
#else
                syclexp::nd_launch(q, nd_range, k_func_cp, dst, src, count_per_rank);
#endif
            }
            invoke_barrier(node_comm, q, {}, is_cpu_barrier);
            s = (s + 1) % N;
        }
    }
    else if (!ccl::global_data::env().reduce_scatter_topo_read &&
             !ccl::global_data::env().allgatherv_topo_read) {
        constexpr int pipeline_size = ccl_large_tmp_bufs::buf_count;
        std::array<void *, pipeline_size> l_remote_work_ptrs, l_work_ptrs;

        const size_t offset_count = count_per_rank * rank;
        const size_t recv_count = count_per_rank;
        const size_t recv_bytes = recv_count * dsize;
        void *recv_buf_rank_offset = (T *)recv_buf + offset_count;
        void *peer_recv_buf_rank_offset = (T *)peer_recv + offset_count;
        const size_t chunk_size = get_tmp_buf_size_per_rank();
        const size_t rem_chunk_size = recv_bytes % chunk_size;
        const size_t num_chunks = recv_bytes / chunk_size + (rem_chunk_size != 0);

        std::array<void *, pipeline_size> work_bufs;
        std::array<void *, pipeline_size> remote_work_bufs;
        for (int i = 0; i < pipeline_size; i++) {
            work_bufs[i] = get_tmp_buf(i, comm);
            remote_work_bufs[i] = get_remote_node_tmp_buf(i, comm)[peer_rank];
        }

        invoke_barrier(node_comm, q, dep_events, is_cpu_barrier);

        for (size_t nc = 0; nc < num_chunks; nc++) {
            const size_t chunk_offset = nc * chunk_size;
            const size_t data_count =
                ((nc < recv_bytes / chunk_size) ? chunk_size : rem_chunk_size) / dsize;

            // starting indexes
            int s = (rank - 1 + N) % N;
            int r = (s - 1 + N) % N;

            for (int i = 0; i < N - 1; i++) {
                void *out1 = (i == N - 2) ? (char *)recv_buf_rank_offset + chunk_offset
                                          : work_bufs[i % pipeline_size];
                void *in1 = (char *)send_buf + r * recv_bytes + chunk_offset;
                void *in2 = work_bufs[i % pipeline_size];
                void *out2 = (i == N - 2) ? (char *)peer_recv_buf_rank_offset + chunk_offset
                                          : remote_work_bufs[(i + 1) % pipeline_size];

                const size_t kernel_threads = data_count / vec_size + data_count % vec_size;
                const size_t kernel_size =
                    ((kernel_threads + work_group_size - 1) / work_group_size) * work_group_size;
                sycl::nd_range<1> nd_range_l(kernel_size, work_group_size);

                // copy to remote
                if (i == 0) {
                    void *src = (char *)send_buf + s * recv_bytes + chunk_offset;
                    void *dst = remote_work_bufs[i % pipeline_size];
                    if (use_memcpy) {
                        q.memcpy(dst, src, data_count * dsize);
                    }
                    else {
#if USE_PARALLEL_FOR
                        q.parallel_for(
                            nd_range_l, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                                copy_kernel_wrap<T, vec_size>(dst, src, data_count);
                            });
#else
                        syclexp::nd_launch(q, nd_range_l, k_func_cp, dst, src, data_count);
#endif
                    }
                }

                // barrier
                invoke_p2p_barrier(node_comm, q, {}, is_cpu_barrier);

                // local reduce + remote write
                if (use_memcpy) {
#if USE_PARALLEL_FOR
                    q.parallel_for(
                        nd_range_l, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                            reduce_kernel_wrap<T, vec_size>(out1, in1, in2, data_count);
                        });
#else
                    syclexp::nd_launch(q, nd_range_l, k_func_rs, out1, in1, in2, data_count);
#endif
                    q.memcpy(out2, out1, data_count * dsize);
                }
                else {
#if USE_PARALLEL_FOR
                    q.parallel_for(
                        nd_range_l, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                            reduce_copy_kernel_wrap<T, vec_size>(out1, in1, in2, out2, data_count);
                        });
#else
                    syclexp::nd_launch(q, nd_range_l, k_func_rc, out1, in1, in2, out2, data_count);
#endif
                }

                s = r;
                r = (s - 1 + N) % N;
            }
        }

        // allgather
        invoke_p2p_barrier(node_comm, q, {}, is_cpu_barrier);
        int s = rank;
        for (int i = 1; i < N - 1; i++) {
            s = (s - 1 + N) % N;
            const size_t offset_count = count_per_rank * s;
            T *src = (T *)recv_buf + offset_count;
            T *dst = peer_recv + offset_count;
            if (use_memcpy) {
                q.memcpy(dst, src, count_per_rank * dsize);
            }
            else {
#if USE_PARALLEL_FOR
                q.parallel_for(
                    nd_range, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                        copy_kernel_wrap<T, vec_size>(dst, src, count_per_rank);
                    });
#else
                syclexp::nd_launch(q, nd_range, k_func_cp, dst, src, count_per_rank);
#endif
            }
            invoke_p2p_barrier(node_comm, q, {}, is_cpu_barrier);
        }
    }

    {
        std::vector<sycl::event> evts;
        work_event = submit_wait_on_events(q, evts);
    }

    return work_event;
}
