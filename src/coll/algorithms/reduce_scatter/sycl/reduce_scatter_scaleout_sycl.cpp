#include "coll/algorithms/utils/sycl_coll_base.hpp"

//#if defined(CCL_ENABLE_ZE) || defined(CCL_ENABLE_SYCL)
//#include "coll/algorithms/allreduce/sycl/allreduce_sycl.hpp"
//#endif // defined(CCL_ENABLE_ZE) || defined(CCL_ENABLE_SYCL)

// ====== TODO: DO NOT MERGE THE FOLLOWING TO MASTER ======

//  ATL_CALL_THROW_IF_ERROR function is in 'small_refactors' branch. No need to merge to master
#define ATL_CALL_THROW_IF_ERROR(func) \
    do { \
        atl_status_t status = func; \
        if (unlikely(status != ATL_STATUS_SUCCESS)) { \
            CCL_THROW(#func "\n fails with status: ", status); \
        } \
    } while (0)

// END ====== TODO: DO NOT MERGE THE FOLLOWING TO MASTER ======

//#define PRINT_TIMING

static void* tmp_host_buf = NULL;

ccl::event reduce_scatter_scaleout_sycl_simple(sycl::queue& q,
                                               const void* send_buf,
                                               void* recv_buf,
                                               size_t recv_count,
                                               ccl::datatype dtype,
                                               ccl::reduction reduction,
                                               ccl_comm* comm,
                                               const ccl::vector_class<ccl::event>& deps,
                                               bool& done,
                                               bool copy_to_host,
                                               bool is_cpu_buffers) {
    sycl::event op_end;
    auto ccl_dtype = ccl::global_data::get().dtypes->get(dtype);

    const void* scaleout_send_buf = send_buf;
    void* scaleout_recv_buf = recv_buf;

    int count = recv_count * comm->size();

#ifdef PRINT_TIMING
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    cpu_timer<1> ctimer;
    ctimer.start(0);
#endif

    //sycl::queue lce_q = get_mce_queue(q);
    sycl::queue lce_q = q;

    if (copy_to_host) {
        if (comm->get_scaleout_host_buf_size() < count * ccl_dtype.size()) {
            LOG_WARN("scaleout_host_buf_size is not big enough to handle ",
                     count * ccl_dtype.size(),
                     " bytes. Falling back. TODO: chunking/pipelining");
            done = false;
            ccl::event e;
            return e;
        }

        scaleout_send_buf = MPI_IN_PLACE;
#if 0
        scaleout_recv_buf = comm->get_scaleout_host_buf();
#else
        if (tmp_host_buf == NULL) {
            tmp_host_buf = malloc(comm->get_scaleout_host_buf_size());
            ccl::global_data::get().ze_data->import_external_pointer(tmp_host_buf,
                                                                     comm->get_scaleout_host_buf_size());
        }
        scaleout_recv_buf = tmp_host_buf;
#endif
#if 0
        op_end = lce_q.memcpy(scaleout_recv_buf,
                           send_buf == MPI_IN_PLACE ? recv_buf : send_buf,
                           count * ccl_dtype.size());
#else
        op_end = lce_q.submit([=](sycl::handler& h) {
            h.memcpy(scaleout_recv_buf, send_buf == MPI_IN_PLACE ? recv_buf : send_buf, count * ccl_dtype.size());
        });
#endif
    }
    else if (!is_cpu_buffers) {
        // TODO: check if I_MPI_OFFLOAD is set, then let the scaleout allreduce go through.
        LOG_WARN("copy_to_host=false with a GPU buffer. "
                 "TODO: make sure I_MPI_OFFLOAD is set or GPU RDMA is enabled");
        // TODO: determine whether we want to fallback or not. For now, no.
        // done = false;
        // ccl::event e;
        // return e;
    }

#ifdef PRINT_TIMING
    op_end.wait();
    ctimer.stop(0);
    fprintf(stderr,
            "[%d] copy GPU to CPU takes: %f us on %ld bytes\n",
            rank,
            ctimer.get_us(0),
            count * ccl_dtype.size());
    ctimer.start(0);
#endif

#if 1
    op_end = q.submit([=](sycl::handler& h) {
        h.host_task([=]() {
            // call ccl::wrapper for MPI/OFI.
            int ep_idx = 0; // TODO: instead of "0", use atl_ep->idx, or sched->bin->get_atl_ep()
            atl_req_t req;
            std::shared_ptr<atl_base_comm> atl_comm = comm->get_atl_comm();
            ATL_CALL_THROW_IF_ERROR(atl_comm->reduce_scatter(ep_idx,
                                                             scaleout_send_buf,
                                                             scaleout_recv_buf,
                                                             recv_count,
                                                             ccl_dtype.atl_datatype(),
                                                             static_cast<atl_reduction_t>(reduction),
                                                             req));

            ATL_CALL_THROW_IF_ERROR(atl_comm->check(ep_idx, req));
            if (!req.is_completed) {
                // We do not want to call check() in a loop (because we would call MPI_Test repeatedly). Call MPI_Wait() instead.
                ATL_CALL_THROW_IF_ERROR(atl_comm->wait(ep_idx, req));

                // TODO: if it is determined that running atl_comm->allreduce from inside allreduce_entry (i.e. the sched) is WAY faster than running it from out here, how about checking how the schedule does progress()?
                //       allreduce_entry::update() does a simple check():     atl_status_t atl_status = comm->get_atl_comm()->check(sched->bin->get_atl_ep(), req);
                //       Experimentally, it doesn't seem to make any difference.
            }
            else {
                // The operation was probably blocking, since it finished really quickly
            }
        });
    });
#else
    std::shared_ptr<atl_base_comm> atl_comm = comm->get_atl_comm();
    MPI_Comm mpi_comm = atl_comm->get_mpi_comm();
    op_end = q.submit([=](sycl::handler& h) {
        h.host_task([=]() {
            MPI_Reduce_scatter_block(scaleout_send_buf, scaleout_recv_buf, recv_count, MPI_INT, MPI_SUM, mpi_comm);
        });
    });
#endif

#ifdef PRINT_TIMING
    op_end.wait();
    ctimer.stop(0);
    fprintf(stderr, "[%d] MPI reduce_scatter takes: %f us\n", rank, ctimer.get_us(0));
#endif

    if (copy_to_host) {
#ifdef PRINT_TIMING
        ctimer.start(0);
#endif
#if 0
        op_end = lce_q.memcpy(recv_buf, scaleout_recv_buf, recv_count * ccl_dtype.size());
#else
        op_end = lce_q.submit([=](sycl::handler& h) {
            h.memcpy(recv_buf, scaleout_recv_buf, recv_count * ccl_dtype.size());
        });
#endif
#ifdef PRINT_TIMING
        op_end.wait();
        ctimer.stop(0);
        fprintf(stderr,
                "[%d] copy CPU to GPU takes: %f us with %ld bytes\n",
                rank,
                ctimer.get_us(0),
                recv_count * ccl_dtype.size());
#endif
    }

    done = true;
    return ccl::event::create_from_native(op_end);
}

ccl::event reduce_scatter_scaleout_sycl(sycl::queue& q,
                                        const void* send_buf,
                                        void* recv_buf,
                                        size_t recv_count,
                                        ccl::datatype dtype,
                                        ccl::reduction reduction,
                                        ccl_comm* comm,
                                        const ccl::vector_class<ccl::event>& deps,
                                        bool& done,
                                        bool copy_to_host,
                                        bool is_cpu_buffers) {
    return reduce_scatter_scaleout_sycl_simple(
        q, send_buf, recv_buf, recv_count, dtype, reduction, comm, deps, done, copy_to_host, is_cpu_buffers);
}
