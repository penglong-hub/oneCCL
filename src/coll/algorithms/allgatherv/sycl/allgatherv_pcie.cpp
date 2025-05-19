#include "common/global/global.hpp"

#if defined(CCL_ENABLE_ZE) || defined(CCL_ENABLE_SYCL)
#include "coll/algorithms/utils/sycl_coll_base.hpp"
#include "coll/algorithms/allgatherv/sycl/allgatherv_pcie.hpp"
#endif // CCL_ENABLE_SYCL

ccl::event allgatherv_ll_ring(const void *send_buf,
                              size_t send_count,
                              void *recv_buf,
                              const ccl::vector_class<size_t> &recv_counts,
                              const ccl::vector_class<size_t> &offsets,
                              ccl::datatype dtype,
                              ccl_comm *comm,
                              ccl_stream *global_stream,
                              const ccl::vector_class<ccl::event> &deps,
                              bool &done) {
    sycl::event sycl_e;
    sycl::queue q = global_stream->get_native_stream();
    std::shared_ptr<ccl_comm> node_comm = comm->get_node_comm();
    const int comm_size = node_comm->size();
    const int comm_rank = node_comm->rank();

    coll_init(comm, global_stream);

    auto ccl_dtype = ccl::global_data::get().dtypes->get(dtype);
    size_t dt_sz = ccl_dtype.size();
    size_t send_size = send_count * ccl_dtype.size();

    //printf("allgatherv called \n");
    /*
    bool in_place = ccl::is_allgatherv_inplace(
        send_buf, send_count, recv_buf, recv_counts.data(), ccl_dtype.size(), comm_rank, comm_size);
    std::vector<sycl::event> dep_events = get_sycl_events(deps);
    if (!in_place) {
        sycl_e = q.submit([=](sycl::handler& h) {
            h.depends_on(dep_events);
            h.memcpy((char*)recv_buf + offsets[comm_rank], send_buf, send_size);
        });
    }
    else {
        sycl_e = submit_wait_on_events(q, dep_events);
    }
    */

    uint32_t pattern = pattern_counter;

    auto lambda = [&]<typename T, int NRanks, template <typename, int> class Proto>() {
        T *peerbuf0[NRanks];
        T *peerbuf1[NRanks];
        for (int i = 0; i < NRanks; i++) {
            peerbuf0[i] = (T *)get_remote_node_tmp_buf(0, comm)[i];
            peerbuf1[i] = (T *)get_remote_node_tmp_buf(1, comm)[i];
        }
        T *ipcbuf0 = (T *)get_tmp_buf(0, comm);
        T *ipcbuf1 = (T *)get_tmp_buf(1, comm);
        sycl::event e = AllGather<T, NRanks, Proto, RingTransmit>::launch((T *)send_buf,
                                                                          (T *)recv_buf,
                                                                          ipcbuf0,
                                                                          ipcbuf1,
                                                                          peerbuf0,
                                                                          peerbuf1,
                                                                          send_count,
                                                                          comm_rank,
                                                                          pattern,
                                                                          q,
                                                                          done);
        pattern_counter = pattern;
        return e;
    };

    if (send_size <= ccl::global_data::env().sycl_allgatherv_ll_threshold) {
        // small ring
        sycl_e = invoke_pcie<Rt64_PCIE>(lambda, comm, dtype);
    }
    else {
        // simple ring
        sycl_e = invoke_pcie<Rt64_128_PCIE>(lambda, comm, dtype);
    }

    return ccl::event::create_from_native(sycl_e);
}
