#pragma once

// pairwise exchange for all ranks inside a numa comm
static sycl::event exchange_numa_self(sycl::queue q,
                                      ccl_comm* global_comm,
                                      int rank,
                                      int my_numa_id,
                                      const void* send_buf,
                                      void* recv_buf,
                                      size_t size) {
    ccl_comm* numa_comm = global_comm->get_numa_comm().get();
    int numa_size = numa_comm->size();
    int ep_idx = 0;
    std::shared_ptr<atl_base_comm> atl_comm = global_comm->get_atl_comm();
    ccl_sched_id_t sched_id = global_comm->get_sched_id(true, false);

    sycl::event out_e = q.submit([=](sycl::handler& h) {
        h.host_task([=]() {
            int64_t tag;
            int src, dst;
            std::vector<atl_req_t> reqs(numa_size * 2);
            int nreqs = 0;
            for (int i = 0; i < numa_size; i++) {
                src = rank ^ i;
                dst = src;

                tag = atl_comm->tag_creator->create(
                    rank, global_comm->get_comm_id(), sched_id, 1 + i);
                ATL_CALL_THROW_IF_ERROR(atl_comm->send(
                    ep_idx, (char*)send_buf + dst * size, size, dst, tag, reqs[nreqs++]));
                tag =
                    atl_comm->tag_creator->create(src, global_comm->get_comm_id(), sched_id, 1 + i);
                ATL_CALL_THROW_IF_ERROR(atl_comm->recv(
                    ep_idx, (char*)recv_buf + src * size, size, src, tag, reqs[nreqs++]));
            }
            for (int i = 0; i < nreqs; i++) {
                ATL_CALL_THROW_IF_ERROR(atl_comm->wait(ep_idx, reqs[i]));
            }
        });
    });
    return out_e;
}

// pairwise exchange between two numas
// suitable to be called from a host_task
static void exchange_numa_fn(sycl::queue q,
                             ccl_comm* global_comm,
                             int rank,
                             int my_numa_id,
                             int dst_numa_id,
                             const void* send_buf,
                             void* recv_buf,
                             size_t size,
                             std::vector<atl_req_t>& reqs,
                             int& nreqs) {
    ccl_comm* numa_comm = global_comm->get_numa_comm().get();
    int numa_size = numa_comm->size();
    int ep_idx = 0;
    std::shared_ptr<atl_base_comm> atl_comm = global_comm->get_atl_comm();
    ccl_sched_id_t sched_id = global_comm->get_sched_id(true, false);

    int64_t tag;
    int src, dst;
    int peer_first_rank = dst_numa_id * numa_size;
    int my_first_rank = my_numa_id * numa_size;
    int my_local_rank = rank - my_first_rank;
    int lrank = my_numa_id <= dst_numa_id ? my_local_rank : numa_size + my_local_rank;
    int peer_first_lrank = my_numa_id <= dst_numa_id ? numa_size : 0;
    for (int i = numa_size; i < numa_size * 2; i++) {
        int dst_lrank = lrank ^ i;
        src = peer_first_rank + dst_lrank - peer_first_lrank;
        dst = src;

        tag = atl_comm->tag_creator->create(src, global_comm->get_comm_id(), sched_id, 1 + i);
        ATL_CALL_THROW_IF_ERROR(
            atl_comm->recv(ep_idx, (char*)recv_buf + src * size, size, src, tag, reqs[nreqs++]));

        tag = atl_comm->tag_creator->create(rank, global_comm->get_comm_id(), sched_id, 1 + i);
        ATL_CALL_THROW_IF_ERROR(
            atl_comm->send(ep_idx, (char*)send_buf + dst * size, size, dst, tag, reqs[nreqs++]));
    }
}

// pairwise exchange between two numas
// block util done
static sycl::event exchange_numa(sycl::queue& q,
                                 ccl_comm* global_comm,
                                 int rank,
                                 int my_numa_id,
                                 int dst_numa_id,
                                 const void* send_buf,
                                 void* recv_buf,
                                 size_t size) {
    ccl_comm* numa_comm = global_comm->get_numa_comm().get();
    int numa_size = numa_comm->size();
    int ep_idx = 0;
    std::shared_ptr<atl_base_comm> atl_comm = global_comm->get_atl_comm();
    ccl_sched_id_t sched_id = global_comm->get_sched_id(true, false);

    sycl::event out_e = q.submit([=](sycl::handler& h) {
        h.host_task([=]() {
            int64_t tag;
            int src, dst;
            int peer_first_rank = dst_numa_id * numa_size;
            int my_first_rank = my_numa_id * numa_size;
            int my_local_rank = rank - my_first_rank;
            int lrank = my_numa_id <= dst_numa_id ? my_local_rank : numa_size + my_local_rank;
            int peer_first_lrank = my_numa_id <= dst_numa_id ? numa_size : 0;
            std::vector<atl_req_t> reqs(numa_size * 2);
            int nreqs = 0;
            for (int i = numa_size; i < numa_size * 2; i++) {
                int dst_lrank = lrank ^ i;
                src = peer_first_rank + dst_lrank - peer_first_lrank;
                dst = src;
                tag =
                    atl_comm->tag_creator->create(src, global_comm->get_comm_id(), sched_id, 1 + i);
                ATL_CALL_THROW_IF_ERROR(atl_comm->recv(
                    ep_idx, (char*)recv_buf + src * size, size, src, tag, reqs[nreqs++]));

                tag = atl_comm->tag_creator->create(
                    rank, global_comm->get_comm_id(), sched_id, 1 + i);
                ATL_CALL_THROW_IF_ERROR(atl_comm->send(
                    ep_idx, (char*)send_buf + dst * size, size, dst, tag, reqs[nreqs++]));
            }
            for (int i = 0; i < nreqs; i++) {
                ATL_CALL_THROW_IF_ERROR(atl_comm->wait(ep_idx, reqs[i]));
            }
        });
    });
    return out_e;
}

ccl::event alltoall_sycl_numa_pairwise_rdma(sycl::queue& q,
                                            const void* send_buf,
                                            void* recv_buf,
                                            size_t count,
                                            ccl::datatype dtype,
                                            ccl_comm* comm,
                                            ccl_stream* global_stream,
                                            const ccl::vector_class<ccl::event>& deps,
                                            bool batch_mode,
                                            bool& done) {
    ccl_comm* node_comm = comm->get_node_comm().get();
    uint32_t world = comm->size();
    uint32_t rank = comm->rank();
    auto ccl_dtype = ccl::global_data::get().dtypes->get(dtype);
    size_t size = count * ccl_dtype.size();
    int ep_idx = 0;
    int pof2 = is_pof2(world);
    sycl::event sycl_e;

    done = true;

    std::shared_ptr<atl_base_comm> atl_comm = comm->get_atl_comm();
    std::vector<sycl::event> dep_events = get_sycl_events(deps);

    int num_numas = 4;
    int numa_size = 4;
    int my_numa_id = rank / numa_size;
    for (int i = 0; i < num_numas; i++) {
        int dst_numa_id = my_numa_id ^ i;
        if (dst_numa_id == my_numa_id)
            sycl_e = exchange_numa_self(q, comm, rank, my_numa_id, send_buf, recv_buf, size);
        else
            sycl_e =
                exchange_numa(q, comm, rank, my_numa_id, dst_numa_id, send_buf, recv_buf, size);
        dep_events.clear();
        dep_events.push_back(std::move(sycl_e));
        sycl_e = q.submit([=](sycl::handler& h) {
            h.depends_on(dep_events);
            h.host_task([=]() {
                atl_req_t req;
                atl_comm->barrier(ep_idx, req);
                ATL_CALL_THROW_IF_ERROR(atl_comm->wait(ep_idx, req));
            });
        });
    }

    return ccl::event::create_from_native(sycl_e);
}

ccl::event alltoall_sycl_numa_pairwise_rdma_oneshot(sycl::queue& q,
                                                    const void* send_buf,
                                                    void* recv_buf,
                                                    size_t count,
                                                    ccl::datatype dtype,
                                                    ccl_comm* comm,
                                                    ccl_stream* global_stream,
                                                    const ccl::vector_class<ccl::event>& deps,
                                                    bool batch_mode,
                                                    bool& done) {
    ccl_comm* node_comm = comm->get_node_comm().get();
    uint32_t world = comm->size();
    uint32_t rank = comm->rank();
    auto ccl_dtype = ccl::global_data::get().dtypes->get(dtype);
    size_t size = count * ccl_dtype.size();
    int ep_idx = 0;
    int pof2 = is_pof2(world);
    sycl::event sycl_e;

    done = true;

    std::shared_ptr<atl_base_comm> atl_comm = comm->get_atl_comm();
    std::vector<sycl::event> dep_events = get_sycl_events(deps);

    int num_numas = 4;
    int numa_size = 4;
    int my_numa_id = rank / numa_size;

    /*
    sycl_e =  exchange_numa_self(q, comm, rank, my_numa_id, send_buf, recv_buf, size);
    dep_events.clear();
    dep_events.push_back(std::move(sycl_e));
    */

    sycl_e = q.submit([=](sycl::handler& h) {
        h.depends_on(dep_events);
        h.host_task([=]() {
            std::vector<atl_req_t> reqs(world * 2);
            int nreqs = 0;
            //            fprintf(stderr, "[%d] HERE\n", rank);
            for (int i = 1; i < num_numas; i++) {
                int dst_numa_id = my_numa_id ^ i;
                exchange_numa_fn(
                    q, comm, rank, my_numa_id, dst_numa_id, send_buf, recv_buf, size, reqs, nreqs);
            }
            //            fprintf(stderr, "[%d] nreqs: %d\n", rank, nreqs);
            for (int i = 0; i < nreqs; i++) {
                ATL_CALL_THROW_IF_ERROR(atl_comm->wait(ep_idx, reqs[i]));
            }
        });
    });

    return ccl::event::create_from_native(sycl_e);
}

// assume GPU RDMA is enabled
// does not work for in place
// no scaleup, all scaleout
// send/recv and wait
ccl::event alltoall_sycl_global_pairwise_rdma(sycl::queue& q,
                                              const void* send_buf,
                                              void* recv_buf,
                                              size_t count,
                                              ccl::datatype dtype,
                                              ccl_comm* comm,
                                              ccl_stream* global_stream,
                                              const ccl::vector_class<ccl::event>& deps,
                                              bool& done) {
    ccl_comm* node_comm = comm->get_node_comm().get();
    uint32_t world = comm->size();
    uint32_t rank = comm->rank();
    auto ccl_dtype = ccl::global_data::get().dtypes->get(dtype);
    size_t size = count * ccl_dtype.size();
    int ep_idx = 0;
    int pof2 = is_pof2(world);
    sycl::event sycl_e;

    done = true;

    std::vector<sycl::event> dep_events = get_sycl_events(deps);

    // copy to self
    sycl::event copy_e = q.submit([=](sycl::handler& h) {
        h.depends_on(dep_events);
        h.memcpy((char*)recv_buf + rank * size, (char*)send_buf + rank * size, size);
    });
    dep_events.clear();
    dep_events.push_back(std::move(copy_e));

    std::shared_ptr<atl_base_comm> atl_comm = comm->get_atl_comm();
    ccl_sched_id_t sched_id = comm->get_sched_id(true, false);

    /* Do the pairwise exchanges */
    size_t block = size;
    if (size > 512 * 1024 * 1024) {
        block /= 2;
    }
    size_t progress = 0;
    int c = 0;
    while (progress < size) {
        size_t tocopy = progress + block < size ? block : size - progress;
        sycl_e = q.submit([=](sycl::handler& h) {
            h.depends_on(dep_events);
            h.host_task([=]() {
                int src, dst;

                std::vector<atl_req_t> reqs(world * 2);
                int nreqs = 0;
                for (int i = 1; i < world; i++) {
                    if (pof2) {
                        src = dst = rank ^ i;
                    }
                    else {
                        src = (rank - i + world) % world;
                        dst = (rank + i) % world;
                    }

                    int64_t recv_tag =
                        atl_comm->tag_creator->create(src, comm->get_comm_id(), sched_id, c + 1);
                    ATL_CALL_THROW_IF_ERROR(atl_comm->recv(ep_idx,
                                                           (char*)recv_buf + src * size + progress,
                                                           tocopy,
                                                           src,
                                                           recv_tag,
                                                           reqs[nreqs++]));

                    int64_t send_tag =
                        atl_comm->tag_creator->create(rank, comm->get_comm_id(), sched_id, c + 1);
                    ATL_CALL_THROW_IF_ERROR(atl_comm->send(ep_idx,
                                                           (char*)send_buf + dst * size + progress,
                                                           tocopy,
                                                           dst,
                                                           send_tag,
                                                           reqs[nreqs++]));
                    ATL_CALL_THROW_IF_ERROR(atl_comm->wait(ep_idx, reqs[nreqs - 2]));
                    ATL_CALL_THROW_IF_ERROR(atl_comm->wait(ep_idx, reqs[nreqs - 1]));
                }
                // barrier
                if (progress + tocopy < size) {
                    atl_req_t req;
                    atl_comm->barrier(ep_idx, req);
                    ATL_CALL_THROW_IF_ERROR(atl_comm->wait(ep_idx, req));
                }
            });
        });
        progress += tocopy;
        c++;
    }

    return ccl::event::create_from_native(sycl_e);
}

// post all recv, post all sends and wait all
ccl::event alltoall_sycl_scatter_rdma(sycl::queue& q,
                                      const void* send_buf,
                                      void* recv_buf,
                                      size_t count,
                                      ccl::datatype dtype,
                                      ccl_comm* comm,
                                      ccl_stream* global_stream,
                                      const ccl::vector_class<ccl::event>& deps,
                                      bool& done) {
    ccl_comm* node_comm = comm->get_node_comm().get();
    uint32_t world = comm->size();
    uint32_t rank = comm->rank();
    auto ccl_dtype = ccl::global_data::get().dtypes->get(dtype);
    size_t size = count * ccl_dtype.size();
    int ep_idx = 0;
    int pof2 = is_pof2(world);
    sycl::event sycl_e;

    done = true;

    std::vector<sycl::event> dep_events = get_sycl_events(deps);

    /*
    bblock = MPIR_CVAR_ALLTOALL_THROTTLE;
    if (bblock == 0)
         bblock = comm_size;
         */

    // copy to self
    sycl::event copy_e = q.submit([=](sycl::handler& h) {
        h.depends_on(dep_events);
        h.memcpy((char*)recv_buf + rank * size, (char*)send_buf + rank * size, size);
    });
    dep_events.clear();
    dep_events.push_back(std::move(copy_e));

    std::shared_ptr<atl_base_comm> atl_comm = comm->get_atl_comm();
    //ccl_sched_id_t pt2pt_sched_id = atl_comm->tag_creator->get_pt2pt_sched_id();
    ccl_sched_id_t sched_id = comm->get_sched_id(true, false);

    /* Do the pairwise exchanges */
    size_t block = size;
    if (size > 512 * 1024 * 1024) {
        block /= 2;
    }
    size_t progress = 0;
    int c = 0;
    while (progress < size) {
        //fprintf(stderr, "[%d] progress: %ld\n", rank, progress);
        size_t tocopy = progress + block < size ? block : size - progress;
        sycl_e = q.submit([=](sycl::handler& h) {
            h.depends_on(dep_events);
            h.host_task([=]() {
                std::vector<atl_req_t> reqs(world * 2);
                int nreqs = 0;
                // posed all recvs
                for (int i = 1; i < world; i++) {
                    int src;
                    if (pof2) {
                        src = rank ^ i;
                    }
                    else {
                        src = (rank - i + world) % world;
                    }

                    int64_t recv_tag =
                        atl_comm->tag_creator->create(src, comm->get_comm_id(), sched_id, c + 1);
                    ATL_CALL_THROW_IF_ERROR(atl_comm->recv(ep_idx,
                                                           (char*)recv_buf + src * size + progress,
                                                           tocopy,
                                                           src,
                                                           recv_tag,
                                                           reqs[nreqs++]));
                }

                // posed all sends
                for (int i = 1; i < world; i++) {
                    int dst;
                    if (pof2) {
                        dst = rank ^ i;
                    }
                    else {
                        dst = (rank + i) % world;
                    }

                    int64_t send_tag =
                        atl_comm->tag_creator->create(rank, comm->get_comm_id(), sched_id, c + 1);
                    ATL_CALL_THROW_IF_ERROR(atl_comm->send(ep_idx,
                                                           (char*)send_buf + dst * size + progress,
                                                           tocopy,
                                                           dst,
                                                           send_tag,
                                                           reqs[nreqs++]));
                }

                // waitall
                for (int i = 0; i < nreqs; i++) {
                    atl_comm->poll(ep_idx);
                    while (!reqs[i].is_completed) {
                        atl_comm->check(ep_idx, reqs[i]);
                    }
                    //ATL_CALL_THROW_IF_ERROR(atl_comm->wait(ep_idx, reqs[i]));
                }
                // barrier
                if (progress + tocopy < size || 1) {
                    atl_req_t req;
                    atl_comm->barrier(ep_idx, req);
                    ATL_CALL_THROW_IF_ERROR(atl_comm->wait(ep_idx, req));
                }
            });
        });
        progress += tocopy;
        c++;
    }

    return ccl::event::create_from_native(sycl_e);
}

// assume GPU RDMA is enabled
// does not work for in place
ccl::event alltoall_sycl_pairwise_rdma(sycl::queue& q,
                                       const void* send_buf,
                                       void* recv_buf,
                                       size_t count,
                                       ccl::datatype dtype,
                                       ccl_comm* comm,
                                       ccl_stream* global_stream,
                                       const ccl::vector_class<ccl::event>& deps,
                                       bool& done) {
    ccl_comm* node_comm = comm->get_node_comm().get();
    uint32_t world = comm->size();
    uint32_t rank = comm->rank();
    auto ccl_dtype = ccl::global_data::get().dtypes->get(dtype);
    size_t size = count * ccl_dtype.size();
    int ep_idx = 0;
    int pof2 = is_pof2(world);

    done = true;

#if 1
    sycl::queue scaleout_q =
        sycl::queue(q.get_context(), q.get_device(), sycl::property::queue::in_order{});
#else
    sycl::queue scaleout_q = q;
#endif

    std::vector<sycl::event> dep_events = get_sycl_events(deps);

    const ccl::topo_manager& topo_manager = comm->get_topo_manager();
    std::vector<int> local_ar(world);
    int first_node_rank = world;
    auto rank_info = topo_manager.get_filtered_rank_info_vec(topo_manager.get_host_idx());
    for (int rank_idx = 0; rank_idx < world; rank_idx++) {
        local_ar[rank_idx] = 0;
        for (auto& local_info : rank_info) {
            if (rank_idx == local_info.rank) {
                local_ar[rank_idx] = 1;
                if (rank_idx < first_node_rank)
                    first_node_rank = rank_idx;
            }
        }
    }

    /* scale up */
    if (node_comm->size() > 1) {
        sycl::queue scaleup_q = q;
        ccl::event up_e = alltoall_sycl_single_node(scaleup_q,
                                                    (char*)send_buf + first_node_rank * size,
                                                    (char*)recv_buf + first_node_rank * size,
                                                    count,
                                                    dtype,
                                                    node_comm,
                                                    global_stream,
                                                    deps,
                                                    done);
    }
    else {
        // copy self
        sycl::event copy_e = q.submit([=](sycl::handler& h) {
            h.depends_on(dep_events);
            h.memcpy((char*)recv_buf + rank * size, (char*)send_buf + rank * size, size);
        });
    }

    std::shared_ptr<atl_base_comm> atl_comm = comm->get_atl_comm();
    ccl_sched_id_t sched_id = comm->get_sched_id(true, false);
    int64_t tag = atl_comm->tag_creator->create(0 /* rank */, comm->get_comm_id(), sched_id, 0);

    /* Do the pairwise exchanges */
    sycl::event out_e = scaleout_q.submit([=](sycl::handler& h) {
        h.depends_on(dep_events);
        h.host_task([=]() {
            int src, dst;
            for (int i = 1; i < world; i++) {
                if (pof2) {
                    src = dst = rank ^ i;
                }
                else {
                    src = (rank - i + world) % world;
                    dst = (rank + i) % world;
                }

                atl_req_t send_req, recv_req;
                if (local_ar[dst] == 0) {
                    ATL_CALL_THROW_IF_ERROR(atl_comm->send(
                        ep_idx, (char*)send_buf + dst * size, size, dst, tag, send_req));
                }
                if (local_ar[src] == 0) {
                    ATL_CALL_THROW_IF_ERROR(atl_comm->recv(
                        ep_idx, (char*)recv_buf + src * size, size, src, tag, recv_req));
                }
                if (local_ar[dst] == 0) {
                    ATL_CALL_THROW_IF_ERROR(atl_comm->wait(ep_idx, send_req));
                }
                if (local_ar[src] == 0) {
                    ATL_CALL_THROW_IF_ERROR(atl_comm->wait(ep_idx, recv_req));
                }
            }
        });
    });

    dep_events.clear();
    dep_events.push_back(std::move(out_e));
    sycl::event sycl_e = submit_wait_on_events(q, dep_events);

    return ccl::event::create_from_native(sycl_e);
}
