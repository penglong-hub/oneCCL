#include "coll/algorithms/broadcast/sycl/broadcast_small_sycl_impl.hpp"

ccl::event broadcast_small(const void* send_buf,
                           void* recv_buf,
                           size_t count,
                           ccl::datatype dtype,
                           int root,
                           ccl_comm* comm,
                           ccl_stream* global_stream,
                           const ccl::vector_class<ccl::event>& deps) {
    if (comm->is_multi_thread_instance() == true) {
        LOG_DEBUG("|MT|: invoking broadcast_small");
        coll_initExt(comm, ccl::global_data::get().shared_data->hash_table, global_stream);
    }
    else {
        LOG_DEBUG("invoking broadcast_small");
        //        coll_init(comm, global_stream);
    }

    auto lambda = [&]<typename T, int NE, int NP>() {
        return broadcast_small_impl<T, NE, NP>(
            send_buf, recv_buf, count, dtype, root, comm, global_stream, deps);
    };

    return invoke_collective(lambda, comm, dtype);
}
