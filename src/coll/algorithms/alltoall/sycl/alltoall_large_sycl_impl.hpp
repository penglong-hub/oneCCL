#pragma once
#include <cstdint>
#include "coll/algorithms/utils/sycl_coll_base.hpp"
#include "common/global/global.hpp"
#include "common/log/log.hpp"

// calculates highest power-of-two alignment of ptr, up to 8 bytes
size_t ptr_to_align(uintptr_t ptr) {
    // calculate modulo once, then use lookup table
    size_t temp = ptr % 8;

    // mapping:
    // 0 -> 8-byte
    // 4 -> 4-byte
    // 2, 6 -> 2-byte
    // 1, 3, 5, 7 -> 1-byte
    switch (temp) {
        case 0: {
            return 8;
        }
        case 4: {
            return 4;
        }
        case 2:
        case 6: {
            return 2;
        }
        default: {
            return 1;
        }
    }

    return 1;
}

// calculate highest possible vec size, up to 8 bytes, given the alignment of the buffers
//
// "sycl::vec [...] are aligned to the size of the element type in bytes multiplied by the number of elements"
//
// constraints - sycl alignment requirements: https://github.khronos.org/SYCL_Reference/iface/vector-types.html#memory-layout-and-alignment
template <typename DataType, size_t N_RANKS>
size_t calculate_vec_size(const std::array<DataType *, N_RANKS> &send_bufs,
                          const std::array<DataType *, N_RANKS> &recv_bufs,
                          size_t count) {
    size_t worst_align = 8;
    for (DataType *ptr : send_bufs) {
        size_t start_align = ptr_to_align(reinterpret_cast<uintptr_t>(ptr));
        if (start_align < worst_align) {
            worst_align = start_align;
        }
        size_t end_align = ptr_to_align(reinterpret_cast<uintptr_t>(&ptr[count]));
        if (end_align < worst_align) {
            worst_align = end_align;
        }
    }
    for (DataType *ptr : recv_bufs) {
        size_t start_align = ptr_to_align(reinterpret_cast<uintptr_t>(ptr));
        if (start_align < worst_align) {
            worst_align = start_align;
        }
        size_t end_align = ptr_to_align(reinterpret_cast<uintptr_t>(&ptr[count]));
        if (end_align < worst_align) {
            worst_align = end_align;
        }
    }

    size_t vec_size = worst_align / sizeof(DataType);

    // it has been experimentally verified that PVC accepts data with half the required alignment
    // for vectors of size 2 and datatypes of 4 bytes or lower
    // if (vec_size == 1 && sizeof(DataType) < sizeof(uint64_t)) {
    //     LOG_DEBUG(
    //         "increasing vec size by 2 for performance; "
    //         "this causes undefined behavior but has been experimentally validated that it works");
    //     vec_size = 2;
    // }
    if (vec_size == 0) {
        // further execution might or might not cause SIGBUS/other issues
        // print warning and continue
        LOG_WARN(
            "vec size calculated to be 0; "
            "user-supplied buffers might not meet alignment requirements for the underlying datatype; "
            "selecting vec_size 1 and continuing execution");
        vec_size = 1;
    }

    return vec_size;
}

template <typename DataType, size_t N_RANKS>
std::vector<sycl::event> alltoall_memcpy_write(sycl::queue &queue,
                                               const std::array<DataType *, N_RANKS> &send_bufs,
                                               std::array<DataType *, N_RANKS> &recv_bufs,
                                               size_t per_rank_count,
                                               size_t rank,
                                               sycl::event &dep) {
    std::vector<sycl::event> events;
    events.reserve(recv_bufs.size());

    DataType *send_buf = send_bufs[rank];

    for (size_t buffer_index = 0; buffer_index < N_RANKS; ++buffer_index) {
        DataType *recv_buf = recv_bufs[buffer_index];

        size_t recv_offset = rank * per_rank_count;
        size_t send_offset = buffer_index * per_rank_count;

        events.push_back(queue.memcpy(
            recv_buf + recv_offset, send_buf + send_offset, per_rank_count * sizeof(DataType)));
    }

    return events;
}

template <typename DataType, size_t N_RANKS>
std::vector<sycl::event> alltoall_memcpy_read(sycl::queue &queue,
                                              const std::array<DataType *, N_RANKS> &send_bufs,
                                              std::array<DataType *, N_RANKS> &recv_bufs,
                                              size_t per_rank_count,
                                              size_t rank,
                                              sycl::event &dep) {
    std::vector<sycl::event> events;
    events.reserve(send_bufs.size());
    DataType *recv_buf = recv_bufs[rank];

    for (size_t buffer_index = 0; buffer_index < N_RANKS; ++buffer_index) {
        DataType *send_buf = send_bufs[buffer_index];

        size_t recv_offset = buffer_index * per_rank_count;
        size_t send_offset = rank * per_rank_count;

        events.push_back(queue.memcpy(
            recv_buf + recv_offset, send_buf + send_offset, per_rank_count * sizeof(DataType)));
    }

    return events;
}

template <size_t vec_size, typename DataType, size_t N_RANKS>
std::vector<sycl::event> alltoall_vec_write(sycl::queue &queue,
                                            const std::array<DataType *, N_RANKS> &send_bufs,
                                            std::array<DataType *, N_RANKS> &recv_bufs,
                                            size_t per_rank_count,
                                            size_t rank,
                                            sycl::event &dep) {
    assert(vec_size > 0);

    return { queue.submit([&](sycl::handler &cgh) {
        cgh.depends_on(dep);
        // start and end are properly aligned, the internals are a multiple of sycl_vec size
        // therefore, there is no remainder to handle
        cgh.parallel_for(sycl::range<1>(per_rank_count / vec_size), [=](sycl::id<1> idx) {
            size_t start_idx = idx * vec_size;
#pragma unroll
            for (size_t buffer_index = 0; buffer_index < N_RANKS; ++buffer_index) {
                sycl::vec<DataType, vec_size> data = *static_cast<sycl::vec<DataType, vec_size> *>(
                    (void *)&send_bufs[rank][buffer_index * per_rank_count + start_idx]);
                *(sycl::vec<DataType, vec_size> *)static_cast<void *>(
                    &recv_bufs[buffer_index][rank * per_rank_count + start_idx]) = data;
            }
        });
    }) };
}

template <size_t vec_size, typename DataType, size_t N_RANKS>
std::vector<sycl::event> alltoall_vec_read(sycl::queue &queue,
                                           const std::array<DataType *, N_RANKS> &send_bufs,
                                           std::array<DataType *, N_RANKS> &recv_bufs,
                                           size_t per_rank_count,
                                           size_t rank,
                                           sycl::event &dep) {
    assert(vec_size > 0);

    return { queue.submit([&](sycl::handler &cgh) {
        cgh.depends_on(dep);
        // start and end are properly aligned, the internals are a multiple of sycl_vec size
        // therefore, there is no remainder to handle
        cgh.parallel_for(sycl::range<1>(per_rank_count / vec_size), [=](sycl::id<1> idx) {
            size_t start_idx = idx * vec_size;
#pragma unroll
            for (size_t buffer_index = 0; buffer_index < N_RANKS; ++buffer_index) {
                sycl::vec<DataType, vec_size> data = *static_cast<sycl::vec<DataType, vec_size> *>(
                    (void *)&send_bufs[buffer_index][rank * per_rank_count + start_idx]);

                *static_cast<sycl::vec<DataType, vec_size> *>(
                    (void *)&recv_bufs[rank][buffer_index * per_rank_count + start_idx]) = data;
            }
        });
    }) };
}

template <size_t vec_size, typename DataType, size_t N_RANKS>
std::vector<sycl::event> alltoall_large_vec_size_impl(
    sycl::queue &queue,
    const std::array<DataType *, N_RANKS> &send_bufs,
    std::array<DataType *, N_RANKS> &recv_bufs,
    size_t count,
    size_t rank,
    sycl::event &dep) {
    constexpr size_t desired_vec_size_bytes = 8; // for performance reasons
    if (vec_size * sizeof(DataType) >= desired_vec_size_bytes && false) {
        switch (ccl::global_data::env().sycl_alltoall_protocol) {
            case ccl_sycl_alltoall_protocol::read: {
                return alltoall_vec_read<vec_size>(queue, send_bufs, recv_bufs, count, rank, dep);
            }
            case ccl_sycl_alltoall_protocol::write: {
                return alltoall_vec_write<vec_size>(queue, send_bufs, recv_bufs, count, rank, dep);
            }
            default: {
                CCL_THROW("unknown alltoall protocol type");
                break;
            }
        }
    }
    else {
        // std::cout << "unaligned data, fallback to sched" << std::endl;
        // memcpy requires out-of-order queue to work efficiently
        sycl::queue out_of_order_q(queue.get_context(), queue.get_device());
        std::cout << "Is in order: " << out_of_order_q.is_in_order() << std::endl;
        switch (ccl::global_data::env().sycl_alltoall_protocol) {
            case ccl_sycl_alltoall_protocol::read: {
                return alltoall_memcpy_read(out_of_order_q, send_bufs, recv_bufs, count, rank, dep);
            }
            case ccl_sycl_alltoall_protocol::write: {
                return alltoall_memcpy_write(
                    out_of_order_q, send_bufs, recv_bufs, count, rank, dep);
            }
            default: {
                CCL_THROW("unknown alltoall protocol type");
                break;
            }
        }
    }
    CCL_THROW("unknown alltoall protocol type");
}

template <typename T, size_t N_RANKS>
ccl::event alltoall_large_impl(const void *send_buf,
                               void *recv_buf,
                               size_t count,
                               ccl::datatype dtype,
                               ccl_comm *comm,
                               ccl_stream *global_stream,
                               const ccl::vector_class<ccl::event> &deps) {
    std::vector<sycl::event> dep_events = get_sycl_events(deps);

    auto node_comm = comm->get_node_comm();
    const bool is_cpu_barrier = ccl::global_data::env().sycl_ccl_barrier;

    sycl::queue q = global_stream->get_native_stream();

    std::vector<void *> ptrs{ (void *)send_buf, (T *)recv_buf }; // index 0 and 1
    size_t rank = node_comm->rank();

    auto [sched, exchange_entry] = do_ipc_exchange(comm, global_stream, ptrs);
    auto send_pointers = get_ipc_ptrs<T, N_RANKS>(node_comm, 0, (void *)send_buf, sched);
    auto recv_pointers = get_ipc_ptrs<T, N_RANKS>(node_comm, 1, (void *)recv_buf, sched);

    auto dep = invoke_barrier(node_comm, q, dep_events, is_cpu_barrier);

    const size_t vec_size = calculate_vec_size(send_pointers, recv_pointers, count);

    LOG_DEBUG("choosing vec_size: ", vec_size);

    std::vector<sycl::event> kernel_events;

    // convert runtime constant to compile-time constant
    switch (vec_size) {
        case 8: {
            kernel_events =
                alltoall_large_vec_size_impl<8>(q, send_pointers, recv_pointers, count, rank, dep);
            break;
        }
        case 4: {
            kernel_events =
                alltoall_large_vec_size_impl<4>(q, send_pointers, recv_pointers, count, rank, dep);
            break;
        }
        case 2: {
            kernel_events =
                alltoall_large_vec_size_impl<2>(q, send_pointers, recv_pointers, count, rank, dep);
            break;
        }
        default: {
            kernel_events =
                alltoall_large_vec_size_impl<1>(q, send_pointers, recv_pointers, count, rank, dep);
            break;
        }
    }

    sycl::event barrier_event2 = invoke_barrier(node_comm, q, kernel_events, is_cpu_barrier);

    return ccl::event::create_from_native(barrier_event2);
}
