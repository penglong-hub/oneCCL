#pragma once
#include "oneapi/ccl.hpp"
#include "common/global/global.hpp"
#include "coll/algorithms/utils/sycl_kernels.hpp"
//#include "coll/algorithms/utils/sycl_ll256.hpp"
#include "coll/algorithms/utils/tvisa/include/gen_visa_templates.hpp"

#define USE_PARALLEL_FOR 1

#if defined(CCL_SYCL_ENABLE_ARCB)
constexpr static auto CommReadCacheCtrl = CacheCtrl::L1UC_L3C;
constexpr static auto CommWriteCacheCtrl = CacheCtrl::L1WB_L3WB;
#endif

using message_t = sycl::vec<uint32_t, 4>;
#if defined(__SYCL_DEVICE_ONLY__)
using inner_t = uint32_t __attribute__((ext_vector_type(4)));
#endif

template <typename T>
void inline copy_kernel(void *dst_ptr, void *src_ptr, size_t idx) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__) && defined(CCL_SYCL_ENABLE_ARCB)
    message_t v;
    if (sizeof(T) == 16) {
        lscLoad<16, CommReadCacheCtrl>(v, ((message_t *)src_ptr) + idx);
        lscStore<16, CommWriteCacheCtrl>(((message_t *)dst_ptr) + idx, v);
    }
    else {
        ((T *)dst_ptr)[idx] = ((T *)src_ptr)[idx];
    }
#else
    ((T *)dst_ptr)[idx] = ((T *)src_ptr)[idx];
#endif
}

template <typename T, int vec_size>
void inline copy(void *dst_ptr,
                 void *src_ptr,
                 const size_t count,
                 const size_t offset,
                 const sycl::nd_item<1> it) {
    const size_t idx = it.get_global_linear_id() + offset;
    const size_t packed_count = count / vec_size;

    if (idx < packed_count) {
        using AT = sycl::vec<T, vec_size>;
        copy_kernel<AT>(dst_ptr, src_ptr, idx);
    }
    else {
        const size_t new_idx = idx + (vec_size - 1) * packed_count;
        if (new_idx < count) {
            copy_kernel<T>(dst_ptr, src_ptr, new_idx);
        }
    }
}

template <typename T>
inline void reduce_kernel(void *out, void *in1, void *in2, size_t idx) {
    ((T *)out)[idx] = ((T *)in1)[idx] + ((T *)in2)[idx];
}

template <typename T, int vec_size>
void inline reduce(void *out,
                   void *in1,
                   void *in2,
                   const size_t count,
                   const size_t offset,
                   const sycl::nd_item<1> it) {
    const size_t idx = it.get_global_linear_id() + offset;
    const size_t packed_count = count / vec_size;

    if (idx < packed_count) {
        using AT = sycl::vec<T, vec_size>;
        reduce_kernel<AT>(out, in1, in2, idx);
    }
    else {
        const size_t new_idx = idx + (vec_size - 1) * packed_count;
        if (new_idx < count) {
            reduce_kernel<T>(out, in1, in2, new_idx);
        }
    }
}

template <typename T>
inline void reduce_copy_kernel(void *out1, void *in1, void *in2, void *out2, size_t idx) {
    reduce_kernel<T>(out1, in1, in2, idx);
    copy_kernel<T>(out2, out1, idx);
}

template <typename T, int vec_size>
void inline reduce_copy(void *out1,
                        void *in1,
                        void *in2,
                        void *out2,
                        const size_t count,
                        const size_t offset,
                        const sycl::nd_item<1> it) {
    const size_t idx = it.get_global_linear_id() + offset;
    const size_t packed_count = count / vec_size;

    if (idx < packed_count) {
        using AT = sycl::vec<T, vec_size>;
        reduce_copy_kernel<AT>(out1, in1, in2, out2, idx);
    }
    else {
        const size_t new_idx = idx + (vec_size - 1) * packed_count;
        if (new_idx < count) {
            reduce_copy_kernel<T>(out1, in1, in2, out2, new_idx);
        }
    }
}

template <typename T, int vec_size>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void inline copy_kernel_wrap(void *dst_ptr, void *src_ptr, const size_t count) {
    const sycl::nd_item<1> it = syclext::this_work_item::get_nd_item<1>();
    const size_t num_threads = it.get_global_range(0);
    const size_t req_threads = count / vec_size + count % vec_size;

#pragma unroll
    for (size_t offset = 0; offset < req_threads; offset += num_threads) {
        copy<T, vec_size>(dst_ptr, src_ptr, count, offset, it);
    }
}

template <typename T, int vec_size>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void inline reduce_kernel_wrap(void *out, void *in1, void *in2, const size_t count) {
    const sycl::nd_item<1> it = syclext::this_work_item::get_nd_item<1>();
    const size_t num_threads = it.get_global_range(0);
    const size_t req_threads = count / vec_size + count % vec_size;

#pragma unroll
    for (size_t offset = 0; offset < req_threads; offset += num_threads) {
        reduce<T, vec_size>(out, in1, in2, count, offset, it);
    }
}

template <typename T, int vec_size>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void inline reduce_copy_kernel_wrap(void *out1, void *in1, void *in2, void *out2, const size_t count) {
    const sycl::nd_item<1> it = syclext::this_work_item::get_nd_item<1>();
    const size_t num_threads = it.get_global_range(0);
    const size_t req_threads = count / vec_size + count % vec_size;

#pragma unroll
    for (size_t offset = 0; offset < req_threads; offset += num_threads) {
        reduce_copy<T, vec_size>(out1, in1, in2, out2, count, offset, it);
    }
}

template <typename T>
sycl::event reduce_scatter_large_su_ring(const void *send_buf,
                                         void *recv_buf,
                                         size_t recv_count,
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

    static auto exe_bndl_cp =
        syclexp::get_kernel_bundle<copy_kernel_wrap<T, vec_size>, sycl::bundle_state::executable>(q.get_context());
    static sycl::kernel k_func_cp = exe_bndl_cp.template ext_oneapi_get_kernel<copy_kernel_wrap<T, vec_size>>();

    static auto exe_bndl_rs =
        syclexp::get_kernel_bundle<reduce_kernel_wrap<T, vec_size>, sycl::bundle_state::executable>(
            q.get_context());
    static sycl::kernel k_func_rs = exe_bndl_rs.template ext_oneapi_get_kernel<reduce_kernel_wrap<T, vec_size>>();

    static auto exe_bndl_rc =
        syclexp::get_kernel_bundle<reduce_copy_kernel_wrap<T, vec_size>, sycl::bundle_state::executable>(
            q.get_context());
    static sycl::kernel k_func_rc =
        exe_bndl_rc.template ext_oneapi_get_kernel<reduce_copy_kernel_wrap<T, vec_size>>();

    //size_t num_threads = ccl::global_data::env().sycl_num_threads;

    std::shared_ptr<ccl_comm> node_comm = comm->get_node_comm();
    const int N = node_comm->size();
    const int rank = node_comm->rank();
    const int dest_rank = (rank + 1) % N;

    constexpr int pipeline_size = ccl_large_tmp_bufs::buf_count;

    std::array<void *, pipeline_size> l_remote_work_ptrs, l_work_ptrs;

    const size_t recv_bytes = recv_count * dsize;
    const size_t chunk_size = get_tmp_buf_size_per_rank();
    const size_t rem_chunk_size = recv_bytes % chunk_size;
    const size_t num_chunks = recv_bytes / chunk_size + (rem_chunk_size != 0);

    std::array<void *, pipeline_size> work_bufs;
    std::array<void *, pipeline_size> remote_work_bufs;
    for (int i = 0; i < pipeline_size; i++) {
        work_bufs[i] = get_tmp_buf(i, comm);
        remote_work_bufs[i] = get_remote_node_tmp_buf(i, comm)[dest_rank];
    }

    std::vector<sycl::event> dep_events = get_sycl_events(deps);
    sycl::event work_event;

    invoke_barrier(node_comm, q, dep_events, is_cpu_barrier);

    const bool use_memcpy = ccl::global_data::env().sycl_copy_engine;
    const size_t wg_size = 64;
    const size_t sg_size = 16;

    for (size_t nc = 0; nc < num_chunks; nc++) {
        const size_t chunk_offset = nc * chunk_size;
        const size_t data_count = ((nc < recv_bytes / chunk_size) ? chunk_size : rem_chunk_size) / dsize;

        // starting indexes
        int s = (rank - 1 + N) % N;
        int r = (s - 1 + N) % N;

        for (int i = 0; i < N - 1; i++) {
            void *out1 = (i == N - 2) ? (char *)recv_buf + chunk_offset : work_bufs[i % pipeline_size];
            void *in1 = (char *)send_buf + r * recv_bytes + chunk_offset;
            void *in2 = work_bufs[i % pipeline_size];
            void *out2 = remote_work_bufs[(i + 1) % pipeline_size];

            const size_t kernel_threads = data_count / vec_size + data_count % vec_size;
            const size_t kernel_size = ((kernel_threads + wg_size - 1) / wg_size) * wg_size;
            sycl::nd_range<1> nd_range(kernel_size, wg_size);

            // copy to remote
            if (i == 0) {
                void *src = (char *)send_buf + s * recv_bytes + chunk_offset;
                void *dst = remote_work_bufs[i % pipeline_size];
                if (use_memcpy) {
                    q.memcpy(dst, src, data_count * sizeof(T));
                }
                else {
#ifdef USE_PARALLEL_FOR
                    q.parallel_for(
                        nd_range, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                            copy_kernel_wrap<T, vec_size>(dst, src, data_count);
                        });
#else
                    syclexp::nd_launch(q, nd_range, k_func_cp, dst, src, data_count);
#endif
                }
            }

            // barrier
            invoke_p2p_barrier(node_comm, q, {}, is_cpu_barrier);

            // local reduce
            if (i < N - 2) {
                sycl::nd_range<1> nd_range(kernel_size, wg_size);
                if (use_memcpy) {
                    syclexp::nd_launch(q, nd_range, k_func_rs, out1, in1, in2, data_count);
                    q.memcpy(out2, out1, data_count * sizeof(T));
                }
                else {
#ifdef USE_PARALLEL_FOR
                    q.parallel_for(
                        nd_range, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                            reduce_copy_kernel_wrap<T, vec_size>(out1, in1, in2, out2, data_count);
                        });
#else
                    syclexp::nd_launch(q, nd_range, k_func_rc, out1, in1, in2, out2, data_count);
#endif
                }
            }
            else {
#ifdef USE_PARALLEL_FOR
                q.parallel_for(
                    nd_range, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                        reduce_kernel_wrap<T, vec_size>(out1, in1, in2, data_count);
                    });
#else
                syclexp::nd_launch(q, nd_range, k_func_rs, out1, in1, in2, data_count);
#endif
            }

            s = r;
            r = (s - 1 + N) % N;
        }
    }

    if (reduction == ccl::reduction::avg) {
        std::vector<sycl::event> evs;
        evs.push_back(work_event);
        work_event = sycl_average(q, recv_buf, recv_count, comm->size(), dtype, evs);
    }
    else {
        std::vector<sycl::event> evts;
        work_event = submit_wait_on_events(q, evts);
    }

    return work_event;
}
