#include "coll/algorithms/utils/sycl_coll_base.hpp"
#include "common/api_wrapper/mpi_api_wrapper.hpp"

#if defined(CCL_ENABLE_ZE) || defined(CCL_ENABLE_SYCL)
#include "coll/algorithms/reduce_scatter/sycl/reduce_scatter_sycl.hpp"
#endif // defined(CCL_ENABLE_ZE) || defined(CCL_ENABLE_SYCL)

namespace ccl {
namespace v1 {

ccl::event reduce_scatter_sycl_single_node(sycl::queue& q,
                                           const void* send_buf,
                                           void* recv_buf,
                                           size_t recv_count,
                                           datatype dtype,
                                           reduction reduction,
                                           ccl_comm* comm,
                                           ccl_stream* global_stream,
                                           const vector_class<event>& deps,
                                           bool& done) {
    ccl::event e;
    done = true;

    uint32_t world = comm->get_node_comm()->size();
    int rank = comm->get_node_comm()->rank();

    auto ccl_dtype = ccl::global_data::get().dtypes->get(dtype);

    if (world == 1) {
        sycl::event sycl_e;
        if (send_buf != recv_buf) {
            sycl_e = q.memcpy(recv_buf, send_buf, recv_count * ccl_dtype.size());
        }
        return ccl::event::create_from_native(sycl_e);
    }

    const bool is_single_tile = comm->get_pair_comm()->size() == 1;
    const bool has_all_vertices_connected = comm->get_topo_manager().has_all_vertices_connected();
    LOG_DEBUG("|CCL_SYCL| has_all_vertices_connected", has_all_vertices_connected);

    if (!ccl::global_data::env().sycl_esimd) {
        if (recv_count * world * ccl_dtype.size() <= ccl::global_data::env().sycl_reduce_scatter_small_threshold) {
#ifdef CCL_ENABLE_ITT
            __itt_event coll_create_itt_event = ccl::profile::itt::event_get("CCL_REDUCE_SCATTER_SMALL");
            ccl::profile::itt::event_start(coll_create_itt_event);
#endif // CCL_ENABLE_ITT
            LOG_DEBUG("invoking small reduce_scatter: recv_count:", recv_count, " datatype: ", dtype);
            e = reduce_scatter_small(send_buf, recv_buf, recv_count, dtype, reduction, comm, global_stream, deps);
#ifdef CCL_ENABLE_ITT
            ccl::profile::itt::event_end(coll_create_itt_event);
#endif // CCL_ENABLE_ITT
        }
        else {
#ifdef CCL_ENABLE_ITT
            __itt_event coll_create_itt_event = ccl::profile::itt::event_get("CCL_REDUCE_SCATTER_LARGE");
            ccl::profile::itt::event_start(coll_create_itt_event);
#endif // CCL_ENABLE_ITT
            LOG_DEBUG("invoking large reduce_scatter: recv_count:", recv_count, " datatype: ", dtype);
            e = reduce_scatter_large(send_buf, recv_buf, recv_count, dtype, reduction, comm, global_stream, deps);
#ifdef CCL_ENABLE_ITT
            ccl::profile::itt::event_end(coll_create_itt_event);
#endif // CCL_ENABLE_ITT
        }

        return e;
    }

    // ESIMD
    if (recv_count * world * ccl_dtype.size() <= ccl::global_data::env().sycl_reduce_scatter_small_threshold &&
        has_all_vertices_connected) {
        init_reduce_scatter_small(dtype, q, comm, global_stream, rank, world);

#ifdef CCL_ENABLE_ITT
        __itt_event coll_create_itt_event = ccl::profile::itt::event_get("CCL_REDUCE_SCATTER_SMALL");
        ccl::profile::itt::event_start(coll_create_itt_event);
#endif // CCL_ENABLE_ITT
        LOG_DEBUG("|CCL_SYCL| reduce_scatter selects small kernel, recv_count:", recv_count, " datatype: ", dtype);
        e = run_reduce_scatter_small(dtype, q, send_buf, recv_buf, recv_count, done);
        LOG_DEBUG("|CCL_SYCL| reduce_scatter selects small kernel, recv_count:",
                  recv_count,
                  " datatype: ",
                  dtype,
                  "done");
#ifdef CCL_ENABLE_ITT
        ccl::profile::itt::event_end(coll_create_itt_event);
#endif // CCL_ENABLE_ITT
        if (done)
            return e;
    }
    if (recv_count * world * ccl_dtype.size() <= ccl::global_data::env().sycl_reduce_scatter_medium_threshold &&
        !is_single_tile) {
        init_reduce_scatter_medium(dtype, q, comm, global_stream, rank, world);

#ifdef CCL_ENABLE_ITT
        __itt_event coll_create_itt_event = ccl::profile::itt::event_get("CCL_REDUCE_SCATTER_MEDIUM");
        ccl::profile::itt::event_start(coll_create_itt_event);
#endif // CCL_ENABLE_ITT
        LOG_DEBUG("|CCL_SYCL| reduce_scatter selects medium kernel: count:", recv_count, " datatype: ", dtype);
        e = run_reduce_scatter_medium(dtype, q, send_buf, recv_buf, recv_count, done);
#ifdef CCL_ENABLE_ITT
        ccl::profile::itt::event_end(coll_create_itt_event);
#endif // CCL_ENABLE_ITT
    }
    else if (!is_single_tile) {
        init_reduce_scatter_large(dtype, q, comm, global_stream, rank, world);

#ifdef CCL_ENABLE_ITT
        __itt_event coll_create_itt_event = ccl::profile::itt::event_get("CCL_REDUCE_SCATTER_LARGE");
        ccl::profile::itt::event_start(coll_create_itt_event);
#endif // CCL_ENABLE_ITT
        LOG_DEBUG("|CCL_SYCL| reduce_scatter selects large kernel: count:", recv_count, " datatype: ", dtype);
        e = run_reduce_scatter_large(dtype, q, send_buf, recv_buf, recv_count, done);
#ifdef CCL_ENABLE_ITT
        ccl::profile::itt::event_end(coll_create_itt_event);
#endif // CCL_ENABLE_ITT
    }
    else {
        done = false;
    }
    return e;
}

static void* staging_tmp_buf = NULL;
const size_t staging_alloc_size = 1024 * 1024 * 1024L;

sycl::event rearrange(sycl::queue& q,
                      const void* send_buf,
                      void* out_buf,
                      size_t recv_count,
                      datatype dtype,
                      int nodes,
                      int ppn) {
    sycl::event e; //= q.ext_oneapi_submit_barrier();

    // nothing to do
    if (nodes == 1 || ppn == 1) {
        return e;
    }

    auto ccl_dtype = ccl::global_data::get().dtypes->get(dtype);
    size_t chunk_size = recv_count * ccl_dtype.size();
    int n = 0;
    for (int i = 0; i < ppn; i++) {
        for (int j = 0; j < nodes; j++) {
            char* src = (char*)send_buf + (j * ppn + i) * chunk_size;
            char* dest = (char*)out_buf + n * chunk_size;
            n++;
            if (src == dest)
                continue;
#if 1
            e = q.submit([=](sycl::handler& h) {
                //h.depends_on(e);
                h.memcpy(dest, src, chunk_size);
            });
#else
            e = q.memcpy(dest, src, chunk_size);
#endif
            //printf("rearrange: %d %d %d %d\n", i, j, ppn, nnodes);
        }
    }
    return e;
}

static inline int pred_loc(int idx, int N, int M) {
    return idx == M * N - 1 ? idx : (M * idx) % (M * N - 1);
}

sycl::event rearrange_inplace(sycl::queue& q,
                              const void* buf,
                              size_t recv_count,
                              datatype dtype,
                              int nodes,
                              int ppn) {
    sycl::event e; //= q.ext_oneapi_submit_barrier();

    // nothing to do
    if (nodes == 1 || ppn == 1) {
        return e;
    }

    auto ccl_dtype = ccl::global_data::get().dtypes->get(dtype);
    size_t chunk_size = recv_count * ccl_dtype.size();

    void* tmp_buf;
    if (chunk_size <= staging_alloc_size) {
        if (staging_tmp_buf == NULL)
            staging_tmp_buf = sycl::malloc_device(staging_alloc_size, q);
        tmp_buf = staging_tmp_buf;
    }
    else
        tmp_buf = sycl::malloc_device(chunk_size, q);

    std::vector<int> done(nodes * ppn, 0);
    for (int i = 0; i < nodes * ppn; i++) {
        if (done[i]) {
            continue;
        }
        int pred = pred_loc(i, nodes, ppn);
        if (pred == i) {
            done[i] = 1;
            continue;
        }
        // found a circle
        int s = i;
        int x = pred;
        e = q.submit([=](sycl::handler& h) {
            //h.depends_on(e);
            h.memcpy(tmp_buf, (char*)buf + s * chunk_size, chunk_size);
        });
        int start = s;
        while (start != x) {
            e = q.submit([=](sycl::handler& h) {
                //h.depends_on(e);
                h.memcpy((char*)buf + s * chunk_size, (char*)buf + x * chunk_size, chunk_size);
            });
            done[s] = 1;
            s = x;
            x = pred_loc(x, nodes, ppn);
            //printf("rearrange: %d %d %d %d\n", i, j, ppn, nnodes);
        }
        e = q.submit([=](sycl::handler& h) {
            h.memcpy((char*)buf + s * chunk_size, tmp_buf, chunk_size);
        });
        done[s] = 1;
    }
    return e;
}

ccl::event reduce_scatter_sycl_multi_node(sycl::queue& q,
                                          const void* send_buf,
                                          void* recv_buf,
                                          size_t recv_count,
                                          datatype dtype,
                                          reduction reduction,
                                          ccl_comm* comm,
                                          ccl_stream* global_stream,
                                          const vector_class<event>& deps,
                                          bool& done) {
    event ev;
    sycl::event e;
    done = true;

    int rank = comm->rank();
    int world = comm->size();
    auto r2r_comm = comm->get_r2r_comm();
    auto node_comm = comm->get_node_comm();
    // global_stream->get_native().ext_oneapi_submit_barrier();

    if (r2r_comm->size() == 1) {
        LOG_DEBUG("reduce_scatter calls single node");
        return reduce_scatter_sycl_single_node(
            q, send_buf, recv_buf, recv_count, dtype, reduction, comm, global_stream, deps, done);
    }

    auto ccl_dtype = ccl::global_data::get().dtypes->get(dtype);
    size_t total_size = recv_count * ccl_dtype.size() * world;

    bool in_place = (send_buf == recv_buf);

    if (node_comm->size() == 1 || total_size <= 131072) {
        // only scale out
        // e = reduce_scatter_ring<float>(q, send_buf, recv_buf, recv_count, dtype, reduction, comm, global_stream, deps, done);
        //std::vector<sycl::event> dep_events = get_sycl_events(deps);
        ev = reduce_scatter_scaleout_sycl(
            q, send_buf, recv_buf, recv_count, dtype, reduction, comm, deps, done, true /*copy_to_host*/);
        return ev;
    }

    // launch sycl kernels to rearrange data

#define PRINT_TIMING

    //fprintf(stderr, "rearrange starts count: %ld %d %d\n", recv_count, node_comm->size(), r2r_comm->size());

#ifdef PRINT_TIMING
    cpu_timer<1> ctimer;
    ctimer.start(0);
#endif

    void* staging_buf;
    if (!in_place) {
        if (total_size <= staging_alloc_size) {
            if (staging_tmp_buf == NULL)
                staging_tmp_buf = sycl::malloc_device(staging_alloc_size, q);
            staging_buf = staging_tmp_buf;
        }
        else
            staging_buf = sycl::malloc_device(total_size, q);
        e = rearrange(q, send_buf, staging_buf, recv_count, dtype, r2r_comm->size(), node_comm->size());
    }
    else {
        e = rearrange_inplace(q, send_buf, recv_count, dtype, r2r_comm->size(), node_comm->size());
        staging_buf = recv_buf;
    }
    e.wait();
#ifdef PRINT_TIMING
    e.wait();
    ctimer.stop(0);
    fprintf(stderr, "[%d] rearrange takes %f us\n", rank, ctimer.get_us(0));
#endif

    // scale up
#ifdef PRINT_TIMING
    ctimer.start(0);
#endif
    std::vector<event> evs;
    ev = ccl::event::create_from_native(e);
    evs.push_back(std::move(ev));
    ev = reduce_scatter_sycl_single_node(q,
                                         staging_buf,
                                         staging_buf,
                                         recv_count * r2r_comm->size(),
                                         dtype,
                                         reduction,
                                         node_comm.get(),
                                         global_stream,
                                         evs,
                                         done);
    if (!done) {
        // fallback
        LOG_INFO("allreduce_sycl allgatherv was not done -- falling back");
        return ev;
    }
#ifdef PRINT_TIMING
    ev.wait();
    ctimer.stop(0);
    fprintf(stderr, "[%d] scale up takes %f us on %ld\n", rank, ctimer.get_us(0), recv_count * r2r_comm->size());
#endif

    // scale out
#ifdef PRINT_TIMING
    ctimer.start(0);
#endif
    //e = reduce_scatter_ring<float>(q, staging_buf, recv_buf, recv_count, dtype, reduction, r2r_comm.get(), global_stream, deps, done);
    evs.clear();
    evs.push_back(std::move(ev));
    ev = reduce_scatter_scaleout_sycl(
        q, staging_buf, recv_buf, recv_count, dtype, reduction, r2r_comm.get(), evs, done, true /*copy_to_host*/);
#ifdef PRINT_TIMING
    ev.wait();
    ctimer.stop(0);
    fprintf(stderr,
            "[%d] scale out takes %f us on %ld count node %d\n",
            rank,
            ctimer.get_us(0),
            recv_count,
            r2r_comm->size());
#endif

    if (!in_place && staging_buf != staging_tmp_buf) {
        e = q.submit([=](sycl::handler& h) {
            h.host_task([=]() {
                sycl::free(staging_buf, q);
            });
        });
        ev = ccl::event::create_from_native(e);
    }

    return ev;
}

ccl::event reduce_scatter_sycl(sycl::queue& q,
                               const void* send_buf,
                               void* recv_buf,
                               size_t recv_count,
                               datatype dtype,
                               reduction reduction,
                               const ccl::communicator& comm,
                               const stream& op_stream,
                               const reduce_scatter_attr& attr,
                               const vector_class<event>& deps,
                               bool& done) {
    ccl::impl_dispatch disp;
    std::shared_ptr<ccl::comm_interface> disp_comm = disp(comm);
    ccl_comm* comm_ = (ccl_comm*)(disp_comm.get());
    ccl_stream* global_stream = get_stream_ptr(disp(op_stream));

    bool is_single_node = false;
    if (ccl::global_data::env().backend == backend_mode::native) {
        const ccl::topo_manager& topo_manager = comm_->get_topo_manager();
        is_single_node = topo_manager.is_single_node;
    }

    if (is_single_node && ccl::global_data::env().sycl_single_node_algorithm) {
        LOG_DEBUG("reduce_scatter is_single_node");
        return reduce_scatter_sycl_single_node(
            q, send_buf, recv_buf, recv_count, dtype, reduction, comm_, global_stream, deps, done);
    }

    CCL_THROW_IF_NOT(q.is_in_order(), "SYCL queue must be in-order");

    return reduce_scatter_sycl_multi_node(
        q, send_buf, recv_buf, recv_count, dtype, reduction, comm_, global_stream, deps, done);
}

} // namespace v1
} // namespace ccl
