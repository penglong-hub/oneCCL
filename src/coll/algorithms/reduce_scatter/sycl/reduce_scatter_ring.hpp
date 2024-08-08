#pragma once

#include "coll/algorithms/utils/sycl_coll_base.hpp"
#include "coll/algorithms/reduce_scatter/sycl/reduce_scatter_sycl.hpp"

namespace ccl {
namespace v1 {

template <typename T>
inline void reduce_kernel(const void *in1_, const void *in2_, void *out_, size_t idx) {
    T *i1 = (T *)in1_;
    T *i2 = (T *)in2_;
    T *out = (T *)out_;
    out[idx] = i1[idx] + i2[idx];
}

template <typename T, int vec_size>
void inline reduce_pair(const void *in1,
                        const void *in2,
                        void *out,
                        const size_t count,
                        const sycl::nd_item<1> it) {
    const size_t idx = it.get_global_linear_id();
    using AT = sycl::vec<T, vec_size>;
    const size_t packed_count = count / vec_size;
    if (idx < packed_count) {
        reduce_kernel<AT>(in1, in2, out, idx);
    }
    else {
        const size_t new_idx = vec_size * packed_count + idx - packed_count;
        if (new_idx < count) {
            reduce_kernel<T>(in1, in2, out, new_idx);
        }
    }
}

//#define PRINT_TIMING

// blocking algorithm calls MPI GPU pipelining directly
template <typename T>
sycl::event reduce_scatter_ring_blocking(sycl::queue &q,
                                         const void *send_buf,
                                         void *recv_buf,
                                         size_t recv_count,
                                         datatype dtype,
                                         reduction reduction,
                                         ccl_comm *comm,
                                         const vector_class<event> &deps,
                                         bool &done) {
    sycl::event sycl_e;
    int world = comm->size();
    int rank = comm->rank();

    done = true;

    auto ccl_dtype = ccl::global_data::get().dtypes->get(dtype);
    size_t recv_size = recv_count * ccl_dtype.size();
    size_t buf_size = recv_size;

    bool in_place = ((char *)send_buf + recv_count * ccl_dtype.size() * rank == recv_buf);

    void *buffers[2] = { NULL };
    int to_free = 0;
    if (world > 2 || in_place) {
        if (buf_size <= comm->get_scaleout_device_buf_size() / 2) {
            buffers[0] = comm->get_scaleout_device_buf(q);
        }
        else {
            buffers[0] = sycl::malloc_device(buf_size * 2, q);
            to_free = 1;
        }
        buffers[1] = (char *)buffers[0] + buf_size;
    }

    // blocking
    q.wait();

    auto reduce_invoke = [=, &q]<int VS, int SGS>(
                             void *in1, void *in2, void *out, std::vector<sycl::event> l_dep_events) {
        constexpr int vec_size = VS, wg_size = SGS, sg_size = SGS;
        const size_t kernel_threads = recv_count / vec_size + recv_count % vec_size;
        const size_t kernel_size = ((kernel_threads + wg_size - 1) / wg_size) * wg_size;
        sycl::event local_event = q.submit([=](sycl::handler &h) {
            h.depends_on(l_dep_events);
            h.parallel_for(sycl::nd_range<1>(kernel_size, wg_size), [=](sycl::nd_item<1> it) {
                reduce_pair<T, vec_size>(in1, in2, out, recv_count, it);
            });
        });
        return local_event;
    };

    int right = (rank + 1) % world;
    int left = (rank - 1 + world) % world;

    std::shared_ptr<atl_base_comm> atl_comm = comm->get_atl_comm();
    // send my buffer
    void *send_ptr, *recv_ptr, *out_ptr;
    ccl_sched_id_t sched_id = comm->get_atl_comm()->tag_creator->get_pt2pt_sched_id();
    int64_t tag = atl_comm->tag_creator->create(0 /* rank */, comm->get_comm_id(), sched_id, 0);
    int s = (rank - 1 + world) % world;
    int r = (s - 1 + world) % world;
    int ep_idx = 0;
    int count = 0;
    int index = 0;
    while (count < world - 1) {
        // recv -> reduce -> send
        if (count == 0)
            send_ptr = (char *)send_buf + s * recv_size;
        // for the last iteration, reduce directly to the recv_buf
        if (count == world - 2) {
            recv_ptr = !in_place ? recv_buf : buffers[index];
            out_ptr = recv_buf;
        }
        else {
            recv_ptr = buffers[index];
            out_ptr = recv_ptr;
        }

#ifdef PRINT_TIMING
        cpu_timer<1> ctimer;
        ctimer.start(0);
#endif // PRINT_TIMING

        atl_req_t send_req, recv_req;
        ATL_CALL_THROW_IF_ERROR(atl_comm->recv(ep_idx, recv_ptr, recv_size, left, tag, recv_req));
        ATL_CALL_THROW_IF_ERROR(atl_comm->send(ep_idx, send_ptr, recv_size, right, tag, send_req));
        ATL_CALL_THROW_IF_ERROR(atl_comm->wait(ep_idx, recv_req));

#ifdef PRINT_TIMING
        ctimer.stop(0);
        printf(
            "[%d] sendrecv takes: iter: %d size: %ld  takes: %f us\n", rank, count, recv_size, ctimer.get_us(0));
        // do reduce on recv_ptr and send_buf + r
        // sycl kernel or MPI_Reduce_local
        ctimer.start(0);
#endif // PRINT_TIMING

        if ((size_t)((char *)send_buf + r * recv_size) % 4 == 0 && (size_t)recv_ptr % 4 == 0) {
            constexpr int vec_size = 8 / sizeof(T);
            sycl_e = reduce_invoke.template operator()<vec_size, 16>(
                (char *)send_buf + r * recv_size, recv_ptr, out_ptr, {});
        }
        else {
            constexpr int vec_size = 4 / sizeof(T);
            sycl_e = reduce_invoke.template operator()<vec_size, 64>(
                (char *)send_buf + r * recv_size, recv_ptr, out_ptr, {});
        }
        sycl_e.wait();

#ifdef PRINT_TIMING
        ctimer.stop(0);
        printf("[%d] Reduce_local iter: %d recv_count: %ld takes: %f us\n",
               rank,
               count,
               recv_count,
               ctimer.get_us(0));
#endif // PRINT_TIMING

        // wait for send to finish is not time critical
        ATL_CALL_THROW_IF_ERROR(atl_comm->wait(ep_idx, send_req));
        send_ptr = recv_ptr;
        index = index ^ 1;
        s = r;
        r = (r - 1 + world) % world;
        count++;
    }

    if (world > 2 || in_place) {
        if (to_free) {
            sycl::free(buffers[0], q);
        }
        else {
            comm->put_scaleout_device_buf(buffers[0]);
        }
    }

    return sycl_e;
}

template <typename T>
sycl::event reduce_scatter_ring_nonblocking(sycl::queue q,
                                            const void *send_buf,
                                            void *recv_buf,
                                            size_t recv_count,
                                            datatype dtype,
                                            reduction reduction,
                                            ccl_comm *comm,
                                            const vector_class<event> &deps,
                                            bool &done) {
    sycl::event sycl_e;
    int world = comm->size();
    int rank = comm->rank();

    done = true;

    auto ccl_dtype = ccl::global_data::get().dtypes->get(dtype);
    size_t recv_size = recv_count * ccl_dtype.size();
    //size_t buf_size = ( recv_size + 3 ) / 4 * 4; // align by 4
    size_t buf_size = recv_size;

    bool in_place = ((char *)send_buf + recv_count * ccl_dtype.size() * rank == recv_buf);

    void *buffers[2] = { NULL };
    int to_free = 0;
    if (world > 2 || in_place) {
        if (buf_size <= comm->get_scaleout_device_buf_size() / 2) {
            buffers[0] = comm->get_scaleout_device_buf(q);
        }
        else {
            buffers[0] = sycl::malloc_device(buf_size * 2, q);
            to_free = 1;
        }
        buffers[1] = (char *)buffers[0] + buf_size;
    }

    // use an out-of-order queue
    static sycl::queue q_worker(q.get_device());

    std::vector<sycl::event> dep_events = get_sycl_events(deps);

    auto reduce_invoke =
        [=]<int VS, int SGS>(
            sycl::queue q, void *in1, void *in2, void *out, std::vector<sycl::event> l_dep_events) {
            constexpr int vec_size = VS, wg_size = SGS, sg_size = SGS;
            const size_t kernel_threads = recv_count / vec_size + recv_count % vec_size;
            const size_t kernel_size = ((kernel_threads + wg_size - 1) / wg_size) * wg_size;
            return q.submit([=](sycl::handler &h) {
                h.depends_on(l_dep_events);
                h.parallel_for(sycl::nd_range<1>(kernel_size, wg_size),
                               //[=](sycl::nd_item<1> it) [[intel::reqd_sub_group_size(sg_size)]] {
                               [=](sycl::nd_item<1> it) {
                                   reduce_pair<T, vec_size>(in1, in2, out, recv_count, it);
                               });
            });
        };

    int right = (rank + 1) % world;
    int left = (rank - 1 + world) % world;

    std::shared_ptr<atl_base_comm> atl_comm = comm->get_atl_comm();
    void *send_ptr, *recv_ptr, *out_ptr;
    int s = (rank - 1 + world) % world;
    int r = (s - 1 + world) % world;
    ccl_sched_id_t sched_id = comm->get_atl_comm()->tag_creator->get_pt2pt_sched_id();
    int64_t tag = atl_comm->tag_creator->create(0 /* rank */, comm->get_comm_id(), sched_id, 0);
    int index = 0;
    int count = 0;
    sycl::event sendrecv_e;
    // calculate the number of chunks required for pipeline
    size_t nchunks;
    pipe_prep(recv_count, recv_count, ccl_dtype.size(), nchunks);

    while (count < world - 1) {
        // recv -> reduce -> send
        if (count == 0) {
            send_ptr = (char *)send_buf + s * recv_size;
        }
        // for the last iteration, reduce directly to the recv_buf
        if (count == world - 2) {
            recv_ptr = !in_place ? recv_buf : buffers[index];
            out_ptr = recv_buf;
        }
        else {
            recv_ptr = buffers[index];
            out_ptr = recv_ptr;
        }

        sendrecv_e = pipe_sendrecv(q_worker,
                                   send_ptr,
                                   recv_count,
                                   right,
                                   tag,
                                   recv_ptr,
                                   recv_count,
                                   left,
                                   tag,
                                   dtype,
                                   nchunks,
                                   comm,
                                   dep_events,
                                   ccl::global_data::env().sycl_enable_pipeline_gpu_rdma); // GPU RDMA

        // sycl kernel or MPI_Reduce_local
        if ((size_t)((char *)send_buf + r * recv_size) % 4 == 0 && (size_t)recv_ptr % 4 == 0 &&
            (size_t)out_ptr % 4 == 0) {
            constexpr int vec_size = 8 / sizeof(T);
            sycl_e = reduce_invoke.template operator()<vec_size, 16>(
                q_worker, (char *)send_buf + r * recv_size, recv_ptr, out_ptr, { sendrecv_e });
        }
        else {
            constexpr int vec_size = 4 / sizeof(T);
            sycl_e = reduce_invoke.template operator()<vec_size, 64>(
                q_worker, (char *)send_buf + r * recv_size, recv_ptr, out_ptr, { sendrecv_e });
        }

        dep_events.clear();
        dep_events.push_back(std::move(sycl_e));
        send_ptr = recv_ptr;
        index = index ^ 1;
        s = r;
        r = (r - 1 + world) % world;
        count++;
    }

    // submit to in-order queue
    sycl_e = q.submit([=](sycl::handler &h) {
        h.depends_on(dep_events);
        h.single_task([]() {});
    });

    if (world > 2 || in_place) {
        if (to_free) {
            sycl_e = q.submit([=](sycl::handler &h) {
                h.host_task([=]() {
                    sycl::free(buffers[0], q);
                });
            });
        }
        else {
            comm->put_scaleout_device_buf(buffers[0]);
        }
    }

    return sycl_e;
}

sycl::event reduce_scatter_ring(sycl::queue &q,
                                const void *send_buf,
                                void *recv_buf,
                                size_t recv_count,
                                datatype dtype,
                                reduction reduction,
                                ccl_comm *comm,
                                const vector_class<event> &deps,
                                bool &done) {
    auto lambda = [&]<typename T>() {
        if (!ccl::global_data::env().enable_op_sync) {
            return reduce_scatter_ring_nonblocking<T>(
                q, send_buf, recv_buf, recv_count, dtype, reduction, comm, deps, done);
        }
        else {
            return reduce_scatter_ring_blocking<T>(
                q, send_buf, recv_buf, recv_count, dtype, reduction, comm, deps, done);
        }
    };

    return invoke_scaleout(lambda, dtype);
}

} // namespace v1
} // namespace ccl
