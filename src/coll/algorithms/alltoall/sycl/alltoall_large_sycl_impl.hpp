#pragma once
#include "coll/algorithms/utils/sycl_coll_base.hpp"
#include "common/global/global.hpp"
#include "common/log/log.hpp"

template <typename DataType, size_t N_RANKS>
sycl::event alltoall_vec_write(sycl::queue &queue,
                               const std::array<DataType *, N_RANKS> &send_bufs,
                               std::array<DataType *, N_RANKS> &recv_bufs,
                               size_t count_bytes,
                               size_t rank,
                               sycl::event &dep) {
    size_t per_rank_count = count_bytes / N_RANKS;
    assert(per_rank_count * N_RANKS == count_bytes); // case not handled

    const size_t vec_size = 8 / sizeof(DataType);
    assert(vec_size > 0);

    return queue.submit([&](sycl::handler &cgh) {
        cgh.depends_on(dep);
        cgh.parallel_for(sycl::range<1>(per_rank_count / vec_size + 1), [=](sycl::id<1> idx) {
            size_t start_idx = idx * vec_size;
            if (start_idx + vec_size <= per_rank_count) {
#pragma unroll
                for (size_t buffer_index = 0; buffer_index < N_RANKS; ++buffer_index) {
                    sycl::vec<DataType, vec_size> data =
                        *static_cast<sycl::vec<DataType, vec_size> *>(
                            (void *)&send_bufs[rank][buffer_index * per_rank_count + start_idx]);
                    *(sycl::vec<DataType, vec_size> *)static_cast<void *>(
                        &recv_bufs[buffer_index][rank * per_rank_count + start_idx]) = data;
                }
            }
            else {
                for (size_t act_idx = start_idx; act_idx < per_rank_count; ++act_idx)
#pragma unroll
                    for (size_t buffer_index = 0; buffer_index < N_RANKS; ++buffer_index) {
                        recv_bufs[buffer_index][rank * per_rank_count + act_idx] =
                            send_bufs[rank][buffer_index * per_rank_count + act_idx];
                    }
            }
        });
    });
}

template <typename DataType, size_t N_RANKS>
sycl::event alltoall_vec_read(sycl::queue &queue,
                              const std::array<DataType *, N_RANKS> &send_bufs,
                              std::array<DataType *, N_RANKS> &recv_bufs,
                              size_t count_bytes,
                              size_t rank,
                              sycl::event &dep) {
    size_t per_rank_count = count_bytes / N_RANKS;
    assert(per_rank_count * N_RANKS == count_bytes); // case not handled

    const size_t vec_size = 8 / sizeof(DataType);
    assert(vec_size > 0);

    return queue.submit([&](sycl::handler &cgh) {
        cgh.depends_on(dep);
        cgh.parallel_for(sycl::range<1>(per_rank_count / vec_size + 1), [=](sycl::id<1> idx) {
            size_t start_idx = idx * vec_size;
            if (start_idx + vec_size <= per_rank_count) {
#pragma unroll
                for (size_t buffer_index = 0; buffer_index < N_RANKS; ++buffer_index) {
                    sycl::vec<DataType, vec_size> data =
                        *static_cast<sycl::vec<DataType, vec_size> *>(
                            (void *)&send_bufs[buffer_index][rank * per_rank_count + start_idx]);

                    *static_cast<sycl::vec<DataType, vec_size> *>(
                        (void *)&recv_bufs[rank][buffer_index * per_rank_count + start_idx]) = data;
                }
            }
            else {
                for (size_t act_idx = start_idx; act_idx < per_rank_count; ++act_idx) {
#pragma unroll
                    for (size_t buffer_index = 0; buffer_index < N_RANKS; ++buffer_index) {
                        recv_bufs[rank][buffer_index * per_rank_count + act_idx] =
                            send_bufs[buffer_index][rank * per_rank_count + act_idx];
                    }
                }
            }
        });
    });
}

template <typename T, size_t N_RANKS>
sycl::event alltoall_large_write_impl(const void *send_buf,
                                      void *recv_buf,
                                      size_t count,
                                      ccl::datatype dtype,
                                      ccl_comm *comm,
                                      ccl_stream *global_stream,
                                      sycl::event &dep) {
    std::vector<void *> ptrs{ (void *)send_buf, recv_buf }; // index 0 and 1
    auto node_comm = comm->get_node_comm();
    auto [sched, exchange_entry] = do_ipc_exchange(comm, global_stream, ptrs);
    auto send_pointers = get_ipc_ptrs<T, N_RANKS>(node_comm, 0, (void *)send_buf, sched);
    auto recv_pointers = get_ipc_ptrs<T, N_RANKS>(node_comm, 1, (void *)recv_buf, sched);
    sycl::queue q = global_stream->get_native_stream();

    return alltoall_vec_write<T, N_RANKS>(
        q, send_pointers, recv_pointers, count, comm->get_node_comm()->rank(), dep);
}

template <typename T, size_t N_RANKS>
sycl::event alltoall_large_read_impl(const void *send_buf,
                                     void *recv_buf,
                                     size_t count,
                                     ccl::datatype dtype,
                                     ccl_comm *comm,
                                     ccl_stream *global_stream,
                                     sycl::event &dep) {
    std::vector<void *> ptrs{ (void *)send_buf, (T *)recv_buf }; // index 0 and 1
    auto node_comm = comm->get_node_comm();
    auto [sched, exchange_entry] = do_ipc_exchange(comm, global_stream, ptrs);
    auto send_pointers = get_ipc_ptrs<T, N_RANKS>(node_comm, 0, (void *)send_buf, sched);
    auto recv_pointers = get_ipc_ptrs<T, N_RANKS>(node_comm, 1, (void *)recv_buf, sched);
    sycl::queue q = global_stream->get_native_stream();
    return alltoall_vec_read<T>(
        q, send_pointers, recv_pointers, count, comm->get_node_comm()->rank(), dep);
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

    sycl::event barrier_event1 = invoke_barrier(node_comm, q, dep_events, is_cpu_barrier);
    sycl::event kernel_event;

    switch (ccl::global_data::env().sycl_alltoall_protocol) {
        case ccl_sycl_alltoall_protocol::read: {
            kernel_event = alltoall_large_read_impl<T, N_RANKS>(
                send_buf, recv_buf, count * N_RANKS, dtype, comm, global_stream, barrier_event1);

            break;
        }
        case ccl_sycl_alltoall_protocol::write: {
            kernel_event = alltoall_large_write_impl<T, N_RANKS>(
                send_buf, recv_buf, count * N_RANKS, dtype, comm, global_stream, barrier_event1);

            break;
        }
        default: {
            CCL_THROW("unknown alltoall protocol type");
            break;
        }
    }

    sycl::event barrier_event2 = invoke_barrier(node_comm, q, { kernel_event }, is_cpu_barrier);

    return ccl::event::create_from_native(barrier_event2);
}
