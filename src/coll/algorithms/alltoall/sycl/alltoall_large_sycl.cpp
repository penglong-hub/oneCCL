#include "coll/algorithms/alltoall/sycl/alltoall_large_sycl_impl.hpp"
#include "coll/algorithms/utils/sycl_coll_base.hpp"

ccl::event alltoall_large(const void* send_buf,
                          void* recv_buf,
                          size_t count,
                          std::vector<size_t>& offsets,
                          ccl::datatype dtype,
                          ccl_comm* comm,
                          ccl_stream* global_stream,
                          const ccl::vector_class<ccl::event>& deps) {
    LOG_DEBUG("invoking alltoall_large");

    std::shared_ptr<ccl_comm> pair_comm = comm->get_pair_comm();
    std::shared_ptr<ccl_comm> even_comm = comm->get_even_comm();

    const size_t dsize = ccl::global_data::get().dtypes->get(dtype).size();

    CCL_THROW_IF_NOT(!ccl::global_data::env().sycl_copy_engine,
                     "alltoall using copy engines not supported");

    // no constraints on rank reordering - performance should not be affected
    // end-to-end transfers are performed
    if (comm->is_multi_thread_instance() == true) {
        LOG_DEBUG("|MT|: invoking alltoall_large");
    }
    else {
        LOG_DEBUG("invoking alltoall_large");
    }

    auto lambda = [&]<typename T>() {
        return alltoall_large_impl<T>(
            send_buf, recv_buf, count, offsets, dtype, comm, global_stream, deps);
    };
    return invoke_collective(lambda, dtype);
}
