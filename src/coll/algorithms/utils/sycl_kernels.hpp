#pragma once

#include "common/global/global.hpp"
// for ccl_kernel_barrier_data and ccl_comm_barrier_data definitions
#include "coll/algorithms/utils/sycl_coll_base.hpp"
#include "comm/comm.hpp"

namespace ccl::v1 {
struct impl_dispatch {
    template <class Object>
    const typename Object::impl_value_t &operator()(const Object &obj) const {
        return obj.get_impl();
    }
};
}; // namespace ccl::v1

struct sycl_ptrs_type {
    void *mdfi_ptr_rd{ nullptr }, *mdfi_ptr_wr{ nullptr };
    std::array<void *, MAX_GPUS> xelink_ptrs_rd, xelink_ptrs_wr;
    std::array<void *, MAX_NODE_RANKS> node_ptrs_rd, node_ptrs_wr;
};

template <typename T, int N, int vec_size>
inline void copy_data(std::array<void *, MAX_GPUS> dst,
                      std::array<void *, MAX_GPUS> src,
                      const size_t count,
                      const sycl::nd_item<1> it) {
    const size_t idx = it.get_global_linear_id();
    const size_t packed_count = count / vec_size;

    sycl::sub_group sg = it.get_sub_group();
    const size_t sgSize = sg.get_local_range()[0];

    int base = (idx / sgSize) * sgSize * vec_size;
    const long rem_elem_count = count - base;

    if (idx < packed_count) {
        using AT = sycl::vec<T, vec_size>;
#pragma unroll
        for (int i = 0; i < N; i++) {
            ((AT *)dst[i])[idx] = ((AT *)src[i])[idx];
        }
    }
    else {
        const size_t new_idx = idx + (vec_size - 1) * packed_count;
        if (new_idx < count) {
#pragma unroll
            for (int i = 0; i < N; i++) {
                ((T *)dst[i])[new_idx] = ((T *)src[i])[new_idx];
            }
        }
    }
}

template <typename T, int vec_size, int M>
inline void copy_data(void *dst, const void *src, const size_t count, const sycl::nd_item<1> it) {
    const size_t idx = it.get_global_linear_id();
    using AT = sycl::vec<T, vec_size>;

    constexpr int vec_size_cp = vec_size * M;
    const size_t packed_count = count / vec_size_cp;

    if (idx < packed_count) {
        using MAT = sycl::marray<AT, M>;
        ((MAT *)dst)[idx] = ((MAT *)src)[idx];
    }
    else {
        const size_t new_idx = idx + (vec_size_cp - 1) * packed_count;
        if (new_idx < count) {
            ((T *)dst)[new_idx] = ((T *)src)[new_idx];
        }
    }
}

// local barrier within gpu similar to q.ext_oneapi_submit_barrier()
inline void kernel_barrier(size_t *sync_ptr, const sycl::nd_item<1> it) {
    sycl::sub_group sg = it.get_sub_group();
    const size_t sidx = sg.get_local_id();
    if (sidx == 0) {
        // number of subgroups = global_size / sg_size
        const size_t num_sg = it.get_global_range()[0] / sg.get_local_range()[0];
        sycl::atomic_ref<size_t,
                         sycl::memory_order::relaxed,
                         sycl::memory_scope::device,
                         sycl::access::address_space::global_space>
            atomic_p(*sync_ptr);
        atomic_p += 1;

        size_t val = atomic_p.load();
        while (val < num_sg) {
            val = atomic_p.load();
        }
    }
}

// communication barrier across ranks (gpus)
inline void comm_barrier(ccl_comm_barrier_data barrier_data,
                         const sycl::nd_item<1> it,
                         const bool use_gpu = true,
                         const bool gpu_counter_increase = false) {
    if (!use_gpu)
        return;

    const size_t idx = it.get_global_linear_id();
    sycl::sub_group sg = it.get_sub_group();
    const size_t sidx = sg.get_local_id();

    const int comm_rank = barrier_data.rank();
    const int comm_size = barrier_data.size();

    if (gpu_counter_increase) {
        if (idx == 0) {
            barrier_data.inc_gpu(1);
        }
        // this works because there is only a single workgroup
        // the barrier does not work between workgroups
        // and multiple workgroups yield incorrect results
        it.barrier();
    }

    const size_t barrier_count =
        gpu_counter_increase ? barrier_data.count_gpu() : barrier_data.count();
    const int buffer_idx = gpu_counter_increase ? barrier_data.slot_gpu() : barrier_data.slot();
    std::array<size_t *, MAX_NODE_RANKS> sync_remote_ptrs =
        gpu_counter_increase ? barrier_data.remote_ptrs_gpu() : barrier_data.remote_ptrs();

    // increment count in all remote ranks
    if (idx < (size_t)comm_size) {
        const size_t i = idx;
        sycl::atomic_ref<size_t,
                         sycl::memory_order::relaxed,
                         sycl::memory_scope::device,
                         sycl::access::address_space::global_space>
            atomic_p(sync_remote_ptrs[i][buffer_idx]);
        atomic_p += 1;
    }

    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::device);

    // wait for all remote ranks to update the local count
    if (sidx == 0) {
        sycl::atomic_ref<size_t,
                         sycl::memory_order::relaxed,
                         sycl::memory_scope::device,
                         sycl::access::address_space::global_space>
            atomic_p(sync_remote_ptrs[comm_rank][buffer_idx]);

        size_t val = atomic_p.load();
        size_t counter_full = barrier_count * comm_size;
        while (val < counter_full) {
            val = atomic_p.load();
        }
    }
}

static inline sycl::event kernel_memcpy(sycl::queue &q,
                                        const void *send_buf,
                                        void *recv_buf,
                                        int *send_buf_idx_ptr,
                                        int *recv_buf_idx_ptr,
                                        size_t count,
                                        size_t dsize,
                                        const std::vector<sycl::event> &dep_events) {
    constexpr size_t wg_size = 32;
    constexpr size_t sg_size = 32;
    const size_t bytes = dsize * count;
    bool upsize = ccl::global_data::env().sycl_kernel_memcpy_upsize;
    if (upsize) {
        auto ptr_to_datasize = [](const void *ptr) {
            const size_t mod8 = reinterpret_cast<uintptr_t>(ptr) % 8;
            switch (mod8) {
                case 0:
                    // uint64_t
                    return 8;
                case 4:
                    // uint32_t
                    return 4;
                case 2:
                case 6:
                    // uint16_t
                    return 2;
                default:
                    // uint8_t
                    return 1;
            }
        };
        auto kernel_memcpy_captured_typed =
            [&q, &dep_events, recv_buf, send_buf_idx_ptr, recv_buf_idx_ptr]<typename Type>(
                const Type *send_buf, size_t bytes) {
                const size_t items = bytes / sizeof(Type);
                const size_t nof_workgroups = items / wg_size + 1;
                const size_t loop_size = nof_workgroups * wg_size;
                return q.submit([=](sycl::handler &h) {
                    h.depends_on(dep_events);
                    h.parallel_for(
                        sycl::nd_range<1>(loop_size, wg_size),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(sg_size)]] {
                            size_t idx = it.get_global_linear_id();
                            if (idx < items) {
                                size_t offset_recv_items =
                                    (recv_buf_idx_ptr ? *recv_buf_idx_ptr : 0) *
                                    ccl_tmp_bufs::buf_size / sizeof(Type);
                                size_t offset_send_items =
                                    (send_buf_idx_ptr ? *send_buf_idx_ptr : 0) *
                                    ccl_tmp_bufs::buf_size / sizeof(Type);
                                Type *recv_buf_offset =
                                    static_cast<Type *>(recv_buf) + offset_recv_items;
                                const Type *send_buf_offset =
                                    static_cast<const Type *>(send_buf) + offset_send_items;
                                *(recv_buf_offset + idx) = *(send_buf_offset + idx);
                            }
                        });
                });
            };
        auto kernel_memcpy_captured = [ptr_to_datasize, &kernel_memcpy_captured_typed](
                                          const void *send_buf, void *recv_buf, size_t bytes) {
            const void *send_ptr_end = (static_cast<const uint8_t *>(send_buf) + bytes);
            size_t start_send_size = ptr_to_datasize(send_buf);
            size_t end_send_size = ptr_to_datasize(send_ptr_end);
            const void *recv_ptr_end = (static_cast<const uint8_t *>(recv_buf) + bytes);
            size_t start_recv_size = ptr_to_datasize(recv_buf);
            size_t end_recv_size = ptr_to_datasize(recv_ptr_end);
            size_t min_size = start_send_size;
            if (end_send_size < min_size) {
                min_size = end_send_size;
            }
            if (start_recv_size < min_size) {
                min_size = start_recv_size;
            }
            if (end_recv_size < min_size) {
                min_size = end_recv_size;
            }
            switch (min_size) {
                case 8:
                    return kernel_memcpy_captured_typed(static_cast<const uint64_t *>(send_buf),
                                                        bytes);
                case 4:
                    return kernel_memcpy_captured_typed(static_cast<const uint32_t *>(send_buf),
                                                        bytes);
                case 2:
                    return kernel_memcpy_captured_typed(static_cast<const uint16_t *>(send_buf),
                                                        bytes);
                default:
                    return kernel_memcpy_captured_typed(static_cast<const uint8_t *>(send_buf),
                                                        bytes);
            }
        };
        return kernel_memcpy_captured(send_buf, recv_buf, bytes);
    }
    else {
        const size_t nof_workgroups = bytes / wg_size + 1;
        const size_t loop_size = nof_workgroups * wg_size;
        return q.submit([=](sycl::handler &h) {
            h.depends_on(dep_events);
            h.parallel_for(
                sycl::nd_range<1>(loop_size, wg_size),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(sg_size)]] {
                    size_t idx = it.get_global_linear_id();
                    if (idx < bytes) {
                        size_t offset_recv_bytes =
                            (recv_buf_idx_ptr ? *recv_buf_idx_ptr : 0) * ccl_tmp_bufs::buf_size;
                        size_t offset_send_bytes =
                            (send_buf_idx_ptr ? *send_buf_idx_ptr : 0) * ccl_tmp_bufs::buf_size;
                        void *recv_buf_offset = static_cast<void *>(
                            static_cast<uint8_t *>(recv_buf) + offset_recv_bytes);
                        const void *send_buf_offset = static_cast<const void *>(
                            static_cast<const uint8_t *>(send_buf) + offset_send_bytes);
                        *(static_cast<uint8_t *>(recv_buf_offset) + idx) =
                            *(static_cast<const uint8_t *>(send_buf_offset) + idx);
                    }
                });
        });
    }
}

// reduction operations supporting different data types

// Trait for bfloat16
template <typename T>
struct is_sycl_bfloat16 : std::false_type {};
template <>
struct is_sycl_bfloat16<sycl::ext::oneapi::bfloat16> : std::true_type {};
template <typename T>
constexpr bool is_sycl_bfloat16_v = is_sycl_bfloat16<T>::value;

// Trait for floating-point types (float, double, half, bfloat16)
template <typename T>
struct is_sycl_floating_point
        : std::integral_constant<bool,
                                 std::is_floating_point_v<T> || std::is_same_v<T, sycl::half> ||
                                     std::is_same_v<T, sycl::ext::oneapi::bfloat16>> {};
template <typename T>
constexpr bool is_sycl_floating_point_v = is_sycl_floating_point<T>::value;

// Trait for integer types, excluding bfloat16
template <typename T>
constexpr bool is_sycl_integer_v = std::is_integral_v<T> && !is_sycl_bfloat16_v<T>;

struct max_op {
    template <typename T>
    T operator()(const T &a, const T &b) const {
        if constexpr (is_sycl_bfloat16_v<T>) {
            // Use sycl::ext::oneapi::experimental::fmax for bfloat16
            return sycl::ext::oneapi::experimental::fmax(a, b);
        }
        else if constexpr (is_sycl_floating_point_v<T>) {
            // Use sycl::fmax for all other floating-point types
            return sycl::fmax(a, b);
        }
        else if constexpr (is_sycl_integer_v<T>) {
            // Use sycl::max for integer types
            return sycl::max(a, b);
        }
        else if constexpr (sycl::detail::is_vec_v<T> || sycl::detail::is_marray_v<T>) {
            // Recursively apply max_op elementwise for vectors and marrays
            T result;
            for (size_t i = 0; i < a.size(); ++i)
                result[i] = (*this)(a[i], b[i]);
            return result;
        }
        else {
            // Fallback
            return a < b ? b : a;
        }
    }
};

struct min_op {
    template <typename T>
    T operator()(const T &a, const T &b) const {
        if constexpr (is_sycl_bfloat16_v<T>) {
            // Use sycl::ext::oneapi::experimental::fmin for bfloat16
            return sycl::ext::oneapi::experimental::fmin(a, b);
        }
        else if constexpr (is_sycl_floating_point_v<T>) {
            // Use sycl::fmin for all other floating-point types
            return sycl::fmin(a, b);
        }
        else if constexpr (is_sycl_integer_v<T>) {
            // Use sycl::min for integer types
            return sycl::min(a, b);
        }
        else if constexpr (sycl::detail::is_vec_v<T> || sycl::detail::is_marray_v<T>) {
            // Recursively apply min_op elementwise for vectors and marrays
            T result;
            for (size_t i = 0; i < a.size(); ++i)
                result[i] = (*this)(a[i], b[i]);
            return result;
        }
        else {
            // Fallback
            return a < b ? a : b;
        }
    }
};

// sum_op and prod_op can remain as before (just use + and *)
struct sum_op {
    template <typename T>
    T operator()(const T &a, const T &b) const {
        return a + b;
    }
};

struct prod_op {
    template <typename T>
    T operator()(const T &a, const T &b) const {
        return a * b;
    }
};

// avg_op is the same as sum_op, but we will handle averaging separately
// in the reduce_average function, so we can keep it simple here
struct avg_op {
    template <typename T>
    T operator()(const T &a, const T &b) const {
        return a + b;
    }
};

struct ccl_reduction_data {
    ccl::reduction op_type{};
};

struct any_op {
    template <typename T>
    T operator()(const ccl_reduction_data &reduction, const T &a, const T &b) const {
        if (reduction.op_type == ccl::reduction::min) {
            return min_op()(a, b);
        }
        else if (reduction.op_type == ccl::reduction::max) {
            return max_op()(a, b);
        }
        else if (reduction.op_type == ccl::reduction::prod) {
            return prod_op()(a, b);
        }
        else if (reduction.op_type == ccl::reduction::avg) {
            return avg_op()(a, b);
        }
        else {
            /* ccl::reduction::custom, ccl::reduction::none, or unknown */
            return a;
        }
    }
};

template <typename T, typename ReduceOp>
inline T apply_reduction(const ccl_reduction_data &reduction, const T &a, const T &b) {
    if constexpr (std::is_same_v<ReduceOp, sum_op>) {
        return sum_op()(a, b);
    }
    else {
        return ReduceOp()(reduction, a, b);
    }
}

inline ccl_reduction_data make_reduction_operation(ccl::reduction op) {
    if (op == ccl::reduction::none || op == ccl::reduction::custom) {
        CCL_THROW("Unsupported reduction operation type: none or custom");
    }
    return ccl_reduction_data{ op };
}

/* different reusable kernels implementation used in SYCL collectives */

template <typename T>
inline void reduce_average_kernel(void *buf, const size_t n, size_t idx) {
    ((T *)buf)[idx] /= n;
}

template <typename T, int VS>
inline void reduce_average(void *reduce_buf,
                           const size_t count,
                           const size_t average_divisor,
                           const sycl::nd_item<1> it) {
    const size_t idx = it.get_global_linear_id();
    const size_t packed_count = count / VS;
    if (idx < packed_count) {
        using AT = sycl::vec<T, VS>;
        reduce_average_kernel<AT>(reduce_buf, average_divisor, idx);
    }
    else {
        const size_t new_idx = VS * packed_count + idx - packed_count;
        if (new_idx < count) {
            reduce_average_kernel<T>(reduce_buf, average_divisor, new_idx);
        }
    }
}

template <typename T, int VS, int SGS>
inline sycl::event reduce_average_invoke(sycl::queue &q,
                                         void *reduce_buf,
                                         const size_t reduce_count,
                                         const size_t average_divisor,
                                         const std::vector<sycl::event> &dep_events) {
    constexpr int wg_size = SGS;
    constexpr int sg_size = SGS;
    int kernel_threads = reduce_count / VS + reduce_count % VS;
    int kernel_size = (kernel_threads + wg_size - 1) / wg_size * wg_size;
    sycl::event e = q.submit([=](sycl::handler &h) {
        h.depends_on(dep_events);
        h.parallel_for(sycl::nd_range<1>(kernel_size, wg_size), [=](sycl::nd_item<1> it) {
            reduce_average<T, VS>(reduce_buf, reduce_count, average_divisor, it);
        });
    });
    return e;
}

/* REDUCE PAIR (2 BUFFERS) KERNEL*/

template <typename T, typename ReduceOp>
inline void reduce_pair_kernel(const void *in1_,
                               const void *in2_,
                               void *out_,
                               size_t idx,
                               const ccl_reduction_data reduction) {
    T *i1 = (T *)in1_;
    T *i2 = (T *)in2_;
    T *out = (T *)out_;
    out[idx] = apply_reduction<T, ReduceOp>(reduction, i1[idx], i2[idx]);
}

template <typename T>
inline void reduce_pair_dispatch(const void *in1,
                                 const void *in2,
                                 void *out,
                                 size_t idx,
                                 const ccl_reduction_data reduction) {
    if (reduction.op_type == ccl::reduction::sum) {
        reduce_pair_kernel<T, sum_op>(in1, in2, out, idx, reduction);
    }
    else {
        reduce_pair_kernel<T, any_op>(in1, in2, out, idx, reduction);
    }
}

// Generic reduction kernel for two input buffers, used in scale-out path
template <typename T, int VS>
inline void reduce_pair(const void *in1,
                        const void *in2,
                        void *out,
                        const size_t count,
                        const sycl::nd_item<1> it,
                        const ccl_reduction_data reduction) {
    const size_t idx = it.get_global_linear_id();
    using AT = sycl::vec<T, VS>;
    const size_t packed_count = count / VS;
    if (idx < packed_count) {
        reduce_pair_dispatch<AT>(in1, in2, out, idx, reduction);
    }
    else {
        const size_t new_idx = VS * packed_count + idx - packed_count;
        if (new_idx < count) {
            reduce_pair_dispatch<T>(in1, in2, out, new_idx, reduction);
        }
    }
}

template <typename T, int VS, int SGS>
inline sycl::event reduce_pair_invoke(sycl::queue &q,
                                      void *in1,
                                      void *in2,
                                      void *out,
                                      size_t reduce_count,
                                      const ccl_reduction_data reduction,
                                      const std::vector<sycl::event> &dep_events) {
    constexpr int wg_size = SGS, sg_size = SGS;
    const size_t kernel_threads = reduce_count / VS + reduce_count % VS;
    const size_t kernel_size = ((kernel_threads + wg_size - 1) / wg_size) * wg_size;
    return q.submit([=](sycl::handler &h) {
        h.depends_on(dep_events);
        h.parallel_for(sycl::nd_range<1>(kernel_size, wg_size), [=](sycl::nd_item<1> it) {
            reduce_pair<T, VS>(in1, in2, out, reduce_count, it, reduction);
        });
    });
}

/* REDUCE KERNEL */

template <typename T, typename ReduceOp, int N, int read_all>
inline void reduce_base_kernel(void *recv,
                               std::array<void *, MAX_NODE_RANKS> in,
                               std::array<void *, MAX_NODE_RANKS> out,
                               size_t idx,
                               const ccl_reduction_data reduction) {
    T tmp_arr[N];
    // copy from remote to local array
    T reduce_val = ((T *)in[0])[idx];
#pragma unroll
    for (int i = 1; i < N; i++) {
        tmp_arr[i] = ((T *)in[i])[idx];
    }

    // reduce from local array
    for (int i = 1; i < N; i++) {
        reduce_val = apply_reduction<T, ReduceOp>(reduction, reduce_val, tmp_arr[i]);
    }

    // write to local recv buffer
    if constexpr (read_all) {
        ((T *)recv)[idx] = reduce_val;
    }
    // write back to remote tmp buffers
    else {
#pragma unroll
        for (int i = 0; i < N; i++) {
            ((T *)out[i])[idx] = reduce_val;
        }
    }
}

template <typename T, int N, int read_all>
inline void reduce_base_dispatch(void *recv,
                                 std::array<void *, MAX_NODE_RANKS> in,
                                 std::array<void *, MAX_NODE_RANKS> out,
                                 size_t idx,
                                 const ccl_reduction_data reduction) {
    if (reduction.op_type == ccl::reduction::sum) {
        reduce_base_kernel<T, sum_op, N, read_all>(recv, in, out, idx, reduction);
    }
    else {
        reduce_base_kernel<T, any_op, N, read_all>(recv, in, out, idx, reduction);
    }
}

template <typename T,
          int N,
          int vec_size,
          int use_block,
          int use_local_barrier,
          int use_global_barrier,
          int read_all = 1,
          int M = 1,
          typename AT = sycl::vec<T, vec_size>>
inline void reduce_base(const void *send,
                        void *recv,
                        void *tmp,
                        std::array<void *, MAX_NODE_RANKS> in,
                        std::array<void *, MAX_NODE_RANKS> out,
                        ccl_kernel_barrier_data kernel_barrier_data,
                        const ccl_comm_barrier_data comm_barrier_data,
                        const size_t count,
                        const sycl::nd_item<1> it,
                        const ccl_reduction_data reduction) {
    const size_t idx = it.get_global_linear_id();

    const size_t packed_count = count / vec_size;

    if (use_local_barrier) {
        // copy data from send buffer to tmp buffer
        if (use_block && idx < packed_count) {
            using MAT = sycl::marray<AT, M>;
            ((MAT *)tmp)[idx] = ((MAT *)send)[idx];
        }
        else {
            const size_t new_idx = idx + (vec_size - 1) * packed_count;
            if (new_idx < count) {
                using MT = sycl::marray<T, M>;
                ((MT *)tmp)[new_idx] = ((MT *)send)[new_idx];
            }
        }

        // local barrier within gpu
        kernel_barrier(kernel_barrier_data.get_sync_ptr(), it);
    }

    if (use_global_barrier) {
        // global communication barrier across ranks
        comm_barrier(comm_barrier_data, it);
    }

    // reset local barrier counter
    if (use_local_barrier && idx == 0) {
        kernel_barrier_data.reset_sync_data();
    }

    if (use_block && idx < packed_count) {
        reduce_base_dispatch<AT, N, read_all>(recv, in, out, idx, reduction);
    }
    else {
        const size_t new_idx = idx + (vec_size - 1) * packed_count;
        if (new_idx < count) {
            reduce_base_dispatch<T, N, read_all>(recv, in, out, new_idx, reduction);
        }
    }
}

/* REDUCE GENERAL KERNEL */

template <typename T,
          int N,
          int vec_size,
          int use_block,
          int use_local_barrier,
          int use_global_barrier,
          int read_all,
          int M>
inline void reduce_base_general(const void *send,
                                void *recv,
                                void *tmp,
                                std::array<void *, MAX_NODE_RANKS> in,
                                std::array<void *, MAX_NODE_RANKS> out,
                                ccl_kernel_barrier_data kernel_barrier_data,
                                const ccl_comm_barrier_data comm_barrier_data,
                                const size_t count_cp,
                                const size_t count_red,
                                const sycl::nd_item<1> it,
                                const ccl_reduction_data reduction) {
    const size_t idx = it.get_global_linear_id();
    using AT = sycl::vec<T, vec_size>;

    if (use_local_barrier) {
        // copy data from send buffer to local temp buffer
        copy_data<T, vec_size, M>(tmp, send, count_cp, it);

        // local barrier within gpu
        kernel_barrier(kernel_barrier_data.get_sync_ptr(), it);
    }

    if (use_global_barrier) {
        // global communication barrier across ranks
        comm_barrier(comm_barrier_data, it);
    }

    // reset local barrier counter
    if (use_local_barrier && idx == 0) {
        kernel_barrier_data.reset_sync_data();
    }

    const size_t packed_count = count_red / vec_size;

    // reduce data from all ranks
    if (idx < packed_count) {
        reduce_base_dispatch<AT, N, read_all>(recv, in, out, idx, reduction);
    }
    else {
        const size_t new_idx = idx + (vec_size - 1) * packed_count;
        if (new_idx < count_red) {
            reduce_base_dispatch<T, N, read_all>(recv, in, out, new_idx, reduction);
        }
    }
}

/* READ-REDUCE-WRITE KERNEL*/

template <typename T, typename ReduceOp, int N>
inline void read_reduce_write_kernel(std::array<void *, MAX_GPUS> pair_ptrs,
                                     std::array<void *, MAX_GPUS> local_ptrs,
                                     std::array<void *, MAX_GPUS> even_ptrs,
                                     const bool is_multi_tile,
                                     size_t idx,
                                     const ccl_reduction_data reduction) {
    if (is_multi_tile) {
#pragma unroll
        for (int i = 0; i < N; i++) {
            const T pair_val = ((T *)pair_ptrs[i])[idx];
            const T local_val = ((T *)local_ptrs[i])[idx];
            ((T *)even_ptrs[i])[idx] = apply_reduction<T, ReduceOp>(reduction, pair_val, local_val);
        }
    }
    else {
#pragma unroll
        for (int i = 0; i < N; i++) {
            ((T *)even_ptrs[i])[idx] = ((T *)local_ptrs[i])[idx];
        }
    }
}

template <typename T, int N>
inline void read_reduce_write_dispatch(std::array<void *, MAX_GPUS> pair_ptrs,
                                       std::array<void *, MAX_GPUS> local_ptrs,
                                       std::array<void *, MAX_GPUS> even_ptrs,
                                       const bool is_multi_tile,
                                       size_t idx,
                                       const ccl_reduction_data reduction) {
    if (reduction.op_type == ccl::reduction::sum) {
        read_reduce_write_kernel<T, sum_op, N>(
            pair_ptrs, local_ptrs, even_ptrs, is_multi_tile, idx, reduction);
    }
    else {
        read_reduce_write_kernel<T, any_op, N>(
            pair_ptrs, local_ptrs, even_ptrs, is_multi_tile, idx, reduction);
    }
}

template <typename T, int N, int vec_size>
inline void read_reduce_write(std::array<void *, MAX_GPUS> pair_ptrs,
                              std::array<void *, MAX_GPUS> local_ptrs,
                              std::array<void *, MAX_GPUS> even_ptrs,
                              const bool is_multi_tile,
                              const size_t count,
                              const sycl::nd_item<1> it,
                              const ccl_reduction_data reduction) {
    const size_t idx = it.get_global_linear_id();

    const size_t packed_count = count / vec_size;

    if (idx < packed_count) {
        using AT = sycl::vec<T, vec_size>;
        read_reduce_write_dispatch<AT, N>(
            pair_ptrs, local_ptrs, even_ptrs, is_multi_tile, idx, reduction);
    }
    else {
        const size_t new_idx = idx + (vec_size - 1) * packed_count;
        if (new_idx < count) {
            read_reduce_write_dispatch<T, N>(
                pair_ptrs, local_ptrs, even_ptrs, is_multi_tile, new_idx, reduction);
        }
    }
}

/* READ-WRITE KERNEL*/

template <typename T, int N>
inline void read_write_kernel(std::array<void *, MAX_GPUS> even_ptrs,
                              std::array<void *, MAX_GPUS> local_ptrs,
                              std::array<void *, MAX_GPUS> pair_ptrs,
                              const bool is_multi_tile,
                              const size_t idx) {
#pragma unroll
    for (int i = 0; i < N; i++) {
        const T val = ((T *)even_ptrs[i])[idx];
        if (is_multi_tile) {
            ((T *)pair_ptrs[i])[idx] = val;
        }
        ((T *)local_ptrs[i])[idx] = val;
    }
}

template <typename T, int N, int vec_size>
inline void read_write(std::array<void *, MAX_GPUS> even_ptrs,
                       std::array<void *, MAX_GPUS> local_ptrs,
                       std::array<void *, MAX_GPUS> pair_ptrs,
                       const bool is_multi_tile,
                       const size_t count,
                       const sycl::nd_item<1> it) {
    const size_t idx = it.get_global_linear_id();
    const size_t packed_count = count / vec_size;

    sycl::sub_group sg = it.get_sub_group();
    const size_t sgSize = sg.get_local_range()[0];

    int base = (idx / sgSize) * sgSize * vec_size;
    const long rem_elem_count = count - base;

    if (idx < packed_count) {
        using AT = sycl::vec<T, vec_size>;
        read_write_kernel<AT, N>(even_ptrs, local_ptrs, pair_ptrs, is_multi_tile, idx);
    }
    else {
        const size_t new_idx = idx + (vec_size - 1) * packed_count;
        if (new_idx < count) {
            read_write_kernel<T, N>(even_ptrs, local_ptrs, pair_ptrs, is_multi_tile, new_idx);
        }
    }
}
