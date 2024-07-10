#include "coll/algorithms/utils/sycl_coll_base.hpp"
#include "oneapi/ccl/types.hpp"
#include "coll/algorithms/allgatherv/sycl/allgatherv_sycl.hpp"

namespace ccl {
namespace v1 {

ccl::event allgather_sycl_single_node(sycl::queue& q,
                                      const void* send_buf,
                                      size_t send_count,
                                      void* recv_buf,
                                      const ccl::vector_class<size_t>& recv_counts,
                                      ccl::datatype dtype,
                                      ccl_comm* comm,
                                      ccl_stream* global_stream,
                                      const ccl::vector_class<ccl::event>& deps,
                                      bool& done) {
    ccl::event e;
    done = true;

    auto ccl_dtype = ccl::global_data::get().dtypes->get(dtype);

    const bool is_single_tile = comm->get_pair_comm()->size() == 1;
    const bool has_all_vertices_connected = comm->get_topo_manager().has_all_vertices_connected();
    LOG_DEBUG("|CCL_SYCL| has_all_vertices_connected", has_all_vertices_connected);

    uint32_t world = comm->get_node_comm()->size();
    int rank = comm->get_node_comm()->rank();

    for (uint32_t i = 0; i < recv_counts.size(); i++) {
        if (send_count != recv_counts[i]) {
            LOG_ERROR("Allgatherv only supports the case when all recv_counts are the same");
            done = false;
            return e;
        }
        assert(send_count == recv_counts[i]);
    }

    if (world == 1) {
        sycl::event sycl_e;
        std::vector<sycl::event> dep_events = get_sycl_events(deps);
        if (send_buf != recv_buf) {
            sycl_e = q.submit([=](sycl::handler& h) {
                h.depends_on(dep_events);
                h.memcpy(recv_buf, send_buf, send_count * ccl_dtype.size());
            });
        }
        else {
            sycl_e = submit_wait_on_events(q, dep_events);
        }
        return ccl::event::create_from_native(sycl_e);
    }

    if (!ccl::global_data::env().sycl_esimd) {
        if (send_count * ccl_dtype.size() <= ccl::global_data::env().sycl_allgatherv_small_threshold) {
#ifdef CCL_ENABLE_ITT
            __itt_event coll_create_itt_event = ccl::profile::itt::event_get("CCL_ALLGATHERV_SMALL");
            ccl::profile::itt::event_start(coll_create_itt_event);
#endif // CCL_ENABLE_ITT
            LOG_DEBUG(
                "|CCL_SYCL| allgatherv selects small kernel, count: ", send_count, " datatype: ", ccl_dtype.idx());
            e = allgatherv_small(send_buf, send_count, recv_buf, recv_counts, dtype, comm, global_stream, deps);
            LOG_DEBUG("|CCL_SYCL| allgatherv selects small kernel, count: ",
                      send_count,
                      " datatype: ",
                      ccl_dtype.idx(),
                      " done");
#ifdef CCL_ENABLE_ITT
            ccl::profile::itt::event_end(coll_create_itt_event);
#endif // CCL_ENABLE_ITT
        }
        else {
#ifdef CCL_ENABLE_ITT
            __itt_event coll_create_itt_event = ccl::profile::itt::event_get("CCL_ALLGATHERV_LARGE");
            ccl::profile::itt::event_start(coll_create_itt_event);
#endif // CCL_ENABLE_ITT
            LOG_DEBUG("|CCL_SYCL| invoking large allgatherv: count: ", send_count, " datatype: ", ccl_dtype.idx());
            e = allgatherv_large(send_buf, send_count, recv_buf, recv_counts, dtype, comm, global_stream, deps);
            LOG_DEBUG("|CCL_SYCL| allgatherv selects large kernel: count: ",
                      send_count,
                      " datatype: ",
                      ccl_dtype.idx(),
                      " done");
#ifdef CCL_ENABLE_ITT
            ccl::profile::itt::event_end(coll_create_itt_event);
#endif // CCL_ENABLE_ITT
        }

        return e;
    }

    // ESIMD
    if (send_count * ccl_dtype.size() <= ccl::global_data::env().sycl_allgatherv_small_threshold &&
        has_all_vertices_connected) {
        init_allgatherv_small(dtype, q, comm, global_stream, rank, world);

#ifdef CCL_ENABLE_ITT
        __itt_event coll_create_itt_event = ccl::profile::itt::event_get("CCL_ALLGATHERV_SMALL");
        ccl::profile::itt::event_start(coll_create_itt_event);
#endif // CCL_ENABLE_ITT
        LOG_DEBUG(
            "|CCL_SYCL| allgatherv selects small kernel, count: ", send_count, " datatype: ", ccl_dtype.idx());
        e = run_allgatherv_small(dtype, q, send_buf, send_count, recv_buf, recv_counts, done);
        LOG_DEBUG("|CCL_SYCL| allgatherv selects small kernel, count: ",
                  send_count,
                  " datatype: ",
                  ccl_dtype.idx(),
                  " done");
#ifdef CCL_ENABLE_ITT
        ccl::profile::itt::event_end(coll_create_itt_event);
#endif // CCL_ENABLE_ITT
        if (done)
            return e;
    }
    if (send_count * ccl_dtype.size() <= ccl::global_data::env().sycl_allgatherv_medium_threshold &&
        !is_single_tile) {
        init_allgatherv_medium(dtype, q, comm, global_stream, rank, world);

#ifdef CCL_ENABLE_ITT
        __itt_event coll_create_itt_event = ccl::profile::itt::event_get("CCL_ALLGATHERV_MEDIUM");
        ccl::profile::itt::event_start(coll_create_itt_event);
#endif // CCL_ENABLE_ITT
        LOG_DEBUG(
            "|CCL_SYCL| allgatherv selects medium kernel: count: ", send_count, " datatype: ", ccl_dtype.idx());
        e = run_allgatherv_medium(dtype, q, send_buf, send_count, recv_buf, recv_counts, done);
        LOG_DEBUG("|CCL_SYCL| allgatherv selects medium kernel: count: ",
                  send_count,
                  " datatype: ",
                  ccl_dtype.idx(),
                  " done");
#ifdef CCL_ENABLE_ITT
        ccl::profile::itt::event_end(coll_create_itt_event);
#endif // CCL_ENABLE_ITT
    }
    else {
#ifdef CCL_ENABLE_ITT
        __itt_event coll_create_itt_event = ccl::profile::itt::event_get("CCL_ALLGATHERV_LARGE");
        ccl::profile::itt::event_start(coll_create_itt_event);
#endif // CCL_ENABLE_ITT

        LOG_DEBUG("|CCL_SYCL| invoking large allgatherv: count: ", send_count, " datatype: ", ccl_dtype.idx());
#if defined(CCL_SYCL_VEC_SUPPORT_FP16) && defined(CCL_SYCL_VEC_SUPPORT_BF16)
        e = allgatherv_large(send_buf, send_count, recv_buf, recv_counts, dtype, comm, global_stream, deps);
#else
        // allgatherv_large is sycl::vec based algorithm
        // when 16-bit datatypes are not supported, gather by int16 instead
        ccl::datatype new_dtype = ccl::datatype::int16;
        size_t new_send_count = send_count * ccl_dtype.size() / 2;
        ccl::vector_class<size_t> new_recv_counts;
        for (size_t i = 0; i < recv_counts.size(); i++) {
            new_recv_counts.push_back(recv_counts[i] * ccl_dtype.size() / 2);
        }
        e = allgatherv_large(
            send_buf, new_send_count, recv_buf, new_recv_counts, new_dtype, comm, global_stream, deps);
#endif // defined(CCL_SYCL_VEC_SUPPORT_FP16) && defined(CCL_SYCL_VEC_SUPPORT_BF16)
        LOG_DEBUG(
            "|CCL_SYCL| allgatherv selects large kernel: count: ", send_count, " datatype: ", dtype, " done");
#ifdef CCL_ENABLE_ITT
        ccl::profile::itt::event_end(coll_create_itt_event);
#endif // CCL_ENABLE_ITT
    }

    return e;
}

ccl::event allgather_sycl(sycl::queue& q,
                          const void* send_buf,
                          size_t send_count,
                          void* recv_buf,
                          const ccl::vector_class<size_t>& recv_counts,
                          ccl::datatype dtype,
                          ccl_comm* comm,
                          ccl_stream* op_stream,
                          const allgatherv_attr& attr,
                          const vector_class<event>& deps,
                          bool& done) {
    for (const size_t rc : recv_counts) {
        if (rc != send_count) {
            CCL_THROW(
                "|CCL_SYCL| Allgatherv Sycl kernel is called with non-equal receive counts, fallback to schedule-based implementation");
        }
    }

    if (send_count == 0) {
        done = true;
        auto sycl_events = get_sycl_events(deps);
        auto e = submit_wait_on_events(q, sycl_events);
        return ccl::event::create_from_native(e);
    }

    return allgather_sycl_single_node(
        q, send_buf, send_count, recv_buf, recv_counts, dtype, comm, op_stream, deps, done);
}

} // namespace v1
} // namespace ccl
