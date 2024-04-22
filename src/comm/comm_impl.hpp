#pragma once

#include "comm/comm.hpp"

#include "common/request/request.hpp"
#include "common/event/impls/host_event.hpp"

#include "coll/coll.hpp"
#include "coll/attr/ccl_common_op_attrs.hpp"

/* allgather */
template <class buffer_type>
ccl::event ccl_comm::allgather_impl(const buffer_type* send_buf,
                                    buffer_type* recv_buf,
                                    size_t count,
                                    const ccl::stream::impl_value_t& stream,
                                    const ccl::allgather_attr& attr,
                                    const ccl::vector_class<ccl::event>& deps) {
    ccl_request* req = ccl_allgather_impl(reinterpret_cast<const void*>(send_buf),
                                          reinterpret_cast<void*>(recv_buf),
                                          count,
                                          ccl::native_type_info<buffer_type>::dtype,
                                          attr,
                                          this,
                                          get_stream_ptr(stream),
                                          deps);

    return std::unique_ptr<ccl::event_impl>(new ccl::host_event_impl(req));
}

template <class buffer_type>
ccl::event ccl_comm::allgather_impl(const buffer_type* send_buf,
                                    ccl::vector_class<buffer_type*>& recv_buf,
                                    size_t count,
                                    const ccl::stream::impl_value_t& stream,
                                    const ccl::allgather_attr& attr,
                                    const ccl::vector_class<ccl::event>& deps) {
    ccl_coll_attr internal_attr(attr);
    internal_attr.is_vector_buf = 1;

    ccl_request* req = ccl_allgather_impl(reinterpret_cast<const void*>(send_buf),
                                          (void*)(recv_buf.data()),
                                          count,
                                          ccl::native_type_info<buffer_type>::dtype,
                                          internal_attr,
                                          this,
                                          get_stream_ptr(stream),
                                          deps);

    return std::unique_ptr<ccl::event_impl>(new ccl::host_event_impl(req));
}

template <class buffer_type>
ccl::event ccl_comm::allgather_impl(const buffer_type& send_buf,
                                    buffer_type& recv_buf,
                                    size_t count,
                                    const ccl::stream::impl_value_t& stream,
                                    const ccl::allgather_attr& attr,
                                    const ccl::vector_class<ccl::event>& deps) {
    ccl_coll_attr internal_attr(attr);
#ifdef CCL_ENABLE_SYCL
    internal_attr.is_sycl_buf = 1;
#endif // CCL_ENABLE_SYCL
    ccl_request* req = ccl_allgather_impl(reinterpret_cast<const void*>(&send_buf),
                                          reinterpret_cast<void*>(&recv_buf),
                                          count,
                                          ccl::native_type_info<buffer_type>::dtype,
                                          internal_attr,
                                          this,
                                          get_stream_ptr(stream),
                                          deps);
    return std::unique_ptr<ccl::event_impl>(new ccl::host_event_impl(req));
}

template <class buffer_type>
ccl::event ccl_comm::allgather_impl(
    const buffer_type& send_buf,
    ccl::vector_class<ccl::reference_wrapper_class<buffer_type>>& recv_buf,
    size_t count,
    const ccl::stream::impl_value_t& stream,
    const ccl::allgather_attr& attr,
    const ccl::vector_class<ccl::event>& deps) {
    ccl_coll_attr internal_attr(attr);
    internal_attr.is_vector_buf = 1;
#ifdef CCL_ENABLE_SYCL
    internal_attr.is_sycl_buf = 1;
#endif // CCL_ENABLE_SYCL
    ccl_request* req = ccl_allgather_impl(reinterpret_cast<const void*>(&send_buf),
                                          (void*)(recv_buf.data()),
                                          count,
                                          ccl::native_type_info<buffer_type>::dtype,
                                          internal_attr,
                                          this,
                                          get_stream_ptr(stream),
                                          deps);

    return std::unique_ptr<ccl::event_impl>(new ccl::host_event_impl(req));
}

/* allgatherv */
template <class buffer_type>
ccl::event ccl_comm::allgatherv_impl(const buffer_type* send_buf,
                                     size_t send_count,
                                     buffer_type* recv_buf,
                                     const ccl::vector_class<size_t>& recv_counts,
                                     const ccl::stream::impl_value_t& stream,
                                     const ccl::allgatherv_attr& attr,
                                     const ccl::vector_class<ccl::event>& deps) {
    ccl_request* req = ccl_allgatherv_impl(reinterpret_cast<const void*>(send_buf),
                                           send_count,
                                           reinterpret_cast<void*>(recv_buf),
                                           recv_counts.data(),
                                           ccl::native_type_info<buffer_type>::dtype,
                                           attr,
                                           this,
                                           get_stream_ptr(stream),
                                           deps);

    return std::unique_ptr<ccl::event_impl>(new ccl::host_event_impl(req));
}

template <class buffer_type>
ccl::event ccl_comm::allgatherv_impl(const buffer_type* send_buf,
                                     size_t send_count,
                                     ccl::vector_class<buffer_type*>& recv_bufs,
                                     const ccl::vector_class<size_t>& recv_counts,
                                     const ccl::stream::impl_value_t& stream,
                                     const ccl::allgatherv_attr& attr,
                                     const ccl::vector_class<ccl::event>& deps) {
    ccl_coll_attr internal_attr(attr);
    internal_attr.is_vector_buf = 1;

    ccl_request* req = ccl_allgatherv_impl(reinterpret_cast<const void*>(send_buf),
                                           send_count,
                                           (void*)(recv_bufs.data()),
                                           recv_counts.data(),
                                           ccl::native_type_info<buffer_type>::dtype,
                                           internal_attr,
                                           this,
                                           get_stream_ptr(stream),
                                           deps);

    return std::unique_ptr<ccl::event_impl>(new ccl::host_event_impl(req));
}

template <class buffer_type>
ccl::event ccl_comm::allgatherv_impl(const buffer_type& send_buf,
                                     size_t send_count,
                                     buffer_type& recv_buf,
                                     const ccl::vector_class<size_t>& recv_counts,
                                     const ccl::stream::impl_value_t& stream,
                                     const ccl::allgatherv_attr& attr,
                                     const ccl::vector_class<ccl::event>& deps) {
    ccl_coll_attr internal_attr(attr);
#ifdef CCL_ENABLE_SYCL
    internal_attr.is_sycl_buf = 1;
#endif // CCL_ENABLE_SYCL
    ccl_request* req = ccl_allgatherv_impl(reinterpret_cast<const void*>(&send_buf),
                                           send_count,
                                           reinterpret_cast<void*>(&recv_buf),
                                           recv_counts.data(),
                                           ccl::native_type_info<buffer_type>::dtype,
                                           internal_attr,
                                           this,
                                           get_stream_ptr(stream),
                                           deps);
    return std::unique_ptr<ccl::event_impl>(new ccl::host_event_impl(req));
}

template <class buffer_type>
ccl::event ccl_comm::allgatherv_impl(
    const buffer_type& send_buf,
    size_t send_count,
    ccl::vector_class<ccl::reference_wrapper_class<buffer_type>>& recv_bufs,
    const ccl::vector_class<size_t>& recv_counts,
    const ccl::stream::impl_value_t& stream,
    const ccl::allgatherv_attr& attr,
    const ccl::vector_class<ccl::event>& deps) {
    ccl_coll_attr internal_attr(attr);
    internal_attr.is_vector_buf = 1;
#ifdef CCL_ENABLE_SYCL
    internal_attr.is_sycl_buf = 1;
#endif // CCL_ENABLE_SYCL
    ccl_request* req = ccl_allgatherv_impl(reinterpret_cast<const void*>(&send_buf),
                                           send_count,
                                           (void*)(recv_bufs.data()),
                                           recv_counts.data(),
                                           ccl::native_type_info<buffer_type>::dtype,
                                           internal_attr,
                                           this,
                                           get_stream_ptr(stream),
                                           deps);

    return std::unique_ptr<ccl::event_impl>(new ccl::host_event_impl(req));
}

/* allreduce */
template <class buffer_type>
ccl::event ccl_comm::allreduce_impl(const buffer_type* send_buf,
                                    buffer_type* recv_buf,
                                    size_t count,
                                    ccl::reduction reduction,
                                    const ccl::stream::impl_value_t& stream,
                                    const ccl::allreduce_attr& attr,
                                    const ccl::vector_class<ccl::event>& deps) {
    ccl_request* req = ccl_allreduce_impl(reinterpret_cast<const void*>(send_buf),
                                          reinterpret_cast<void*>(recv_buf),
                                          count,
                                          ccl::native_type_info<buffer_type>::dtype,
                                          reduction,
                                          attr,
                                          this,
                                          get_stream_ptr(stream),
                                          deps);

    return std::unique_ptr<ccl::event_impl>(new ccl::host_event_impl(req));
}

template <class buffer_type>
ccl::event ccl_comm::allreduce_impl(const buffer_type& send_buf,
                                    buffer_type& recv_buf,
                                    size_t count,
                                    ccl::reduction reduction,
                                    const ccl::stream::impl_value_t& stream,
                                    const ccl::allreduce_attr& attr,
                                    const ccl::vector_class<ccl::event>& deps) {
    ccl_coll_attr internal_attr(attr);
#ifdef CCL_ENABLE_SYCL
    internal_attr.is_sycl_buf = 1;
#endif // CCL_ENABLE_SYCL
    ccl_request* req = ccl_allreduce_impl(reinterpret_cast<const void*>(&send_buf),
                                          reinterpret_cast<void*>(&recv_buf),
                                          count,
                                          ccl::native_type_info<buffer_type>::dtype,
                                          reduction,
                                          internal_attr,
                                          this,
                                          get_stream_ptr(stream),
                                          deps);

    return std::unique_ptr<ccl::event_impl>(new ccl::host_event_impl(req));
}

/* alltoall */
template <class buffer_type>
ccl::event ccl_comm::alltoall_impl(const buffer_type* send_buf,
                                   buffer_type* recv_buf,
                                   size_t count,
                                   const ccl::stream::impl_value_t& stream,
                                   const ccl::alltoall_attr& attr,
                                   const ccl::vector_class<ccl::event>& deps) {
    ccl_request* req = ccl_alltoall_impl(reinterpret_cast<const void*>(send_buf),
                                         reinterpret_cast<void*>(recv_buf),
                                         count,
                                         ccl::native_type_info<buffer_type>::dtype,
                                         attr,
                                         this,
                                         get_stream_ptr(stream),
                                         deps);

    return std::unique_ptr<ccl::event_impl>(new ccl::host_event_impl(req));
}

template <class buffer_type>
ccl::event ccl_comm::alltoall_impl(const ccl::vector_class<buffer_type*>& send_buf,
                                   const ccl::vector_class<buffer_type*>& recv_buf,
                                   size_t count,
                                   const ccl::stream::impl_value_t& stream,
                                   const ccl::alltoall_attr& attr,
                                   const ccl::vector_class<ccl::event>& deps) {
    throw ccl::exception(std::string(__PRETTY_FUNCTION__) + " - is not implemented");
    return {};
}

template <class buffer_type>
ccl::event ccl_comm::alltoall_impl(const buffer_type& send_buf,
                                   buffer_type& recv_buf,
                                   size_t count,
                                   const ccl::stream::impl_value_t& stream,
                                   const ccl::alltoall_attr& attr,
                                   const ccl::vector_class<ccl::event>& deps) {
    ccl_coll_attr internal_attr(attr);
#ifdef CCL_ENABLE_SYCL
    internal_attr.is_sycl_buf = 1;
#endif // CCL_ENABLE_SYCL
    ccl_request* req = ccl_alltoall_impl(reinterpret_cast<const void*>(&send_buf),
                                         reinterpret_cast<void*>(&recv_buf),
                                         count,
                                         ccl::native_type_info<buffer_type>::dtype,
                                         internal_attr,
                                         this,
                                         get_stream_ptr(stream),
                                         deps);

    return std::unique_ptr<ccl::event_impl>(new ccl::host_event_impl(req));
}

template <class buffer_type>
ccl::event ccl_comm::alltoall_impl(
    const ccl::vector_class<ccl::reference_wrapper_class<buffer_type>>& send_buf,
    const ccl::vector_class<ccl::reference_wrapper_class<buffer_type>>& recv_buf,
    size_t count,
    const ccl::stream::impl_value_t& stream,
    const ccl::alltoall_attr& attr,
    const ccl::vector_class<ccl::event>& dep) {
    throw ccl::exception(std::string(__PRETTY_FUNCTION__) + " - is not implemented");
    return {};
}

/* alltoallv */
template <class buffer_type>
ccl::event ccl_comm::alltoallv_impl(const buffer_type* send_buf,
                                    const ccl::vector_class<size_t>& send_counts,
                                    buffer_type* recv_buf,
                                    const ccl::vector_class<size_t>& recv_counts,
                                    const ccl::stream::impl_value_t& stream,
                                    const ccl::alltoallv_attr& attr,
                                    const ccl::vector_class<ccl::event>& deps) {
    ccl_request* req = ccl_alltoallv_impl(reinterpret_cast<const void*>(send_buf),
                                          send_counts.data(),
                                          reinterpret_cast<void*>(recv_buf),
                                          recv_counts.data(),
                                          ccl::native_type_info<buffer_type>::dtype,
                                          attr,
                                          this,
                                          get_stream_ptr(stream),
                                          deps);

    return std::unique_ptr<ccl::event_impl>(new ccl::host_event_impl(req));
}

template <class buffer_type>
ccl::event ccl_comm::alltoallv_impl(const ccl::vector_class<buffer_type*>& send_buf,
                                    const ccl::vector_class<size_t>& send_counts,
                                    const ccl::vector_class<buffer_type*>& recv_buf,
                                    const ccl::vector_class<size_t>& recv_counts,
                                    const ccl::stream::impl_value_t& stream,
                                    const ccl::alltoallv_attr& attr,
                                    const ccl::vector_class<ccl::event>& dep) {
    ccl_coll_attr internal_attr(attr);
    internal_attr.is_vector_buf = 1;

    ccl_request* req = ccl_alltoallv_impl((void*)(send_buf.data()),
                                          send_counts.data(),
                                          (void*)(recv_buf.data()),
                                          recv_counts.data(),
                                          ccl::native_type_info<buffer_type>::dtype,
                                          internal_attr,
                                          this,
                                          get_stream_ptr(stream),
                                          dep);

    return std::unique_ptr<ccl::event_impl>(new ccl::host_event_impl(req));
}

template <class buffer_type>
ccl::event ccl_comm::alltoallv_impl(const buffer_type& send_buf,
                                    const ccl::vector_class<size_t>& send_counts,
                                    buffer_type& recv_buf,
                                    const ccl::vector_class<size_t>& recv_counts,
                                    const ccl::stream::impl_value_t& stream,
                                    const ccl::alltoallv_attr& attr,
                                    const ccl::vector_class<ccl::event>& deps) {
    ccl_coll_attr internal_attr(attr);
#ifdef CCL_ENABLE_SYCL
    internal_attr.is_sycl_buf = 1;
#endif // CCL_ENABLE_SYCL

    ccl_request* req = ccl_alltoallv_impl(reinterpret_cast<const void*>(&send_buf),
                                          send_counts.data(),
                                          reinterpret_cast<void*>(&recv_buf),
                                          recv_counts.data(),
                                          ccl::native_type_info<buffer_type>::dtype,
                                          internal_attr,
                                          this,
                                          get_stream_ptr(stream),
                                          deps);

    return std::unique_ptr<ccl::event_impl>(new ccl::host_event_impl(req));
}

template <class buffer_type>
ccl::event ccl_comm::alltoallv_impl(
    const ccl::vector_class<ccl::reference_wrapper_class<buffer_type>>& send_buf,
    const ccl::vector_class<size_t>& send_counts,
    const ccl::vector_class<ccl::reference_wrapper_class<buffer_type>>& recv_buf,
    const ccl::vector_class<size_t>& recv_counts,
    const ccl::stream::impl_value_t& stream,
    const ccl::alltoallv_attr& attr,
    const ccl::vector_class<ccl::event>& dep) {
    ccl_coll_attr internal_attr(attr);
    internal_attr.is_vector_buf = 1;
#ifdef CCL_ENABLE_SYCL
    internal_attr.is_sycl_buf = 1;
#endif // CCL_ENABLE_SYCL
    ccl_request* req = ccl_alltoallv_impl((void*)(send_buf.data()),
                                          send_counts.data(),
                                          (void*)(recv_buf.data()),
                                          recv_counts.data(),
                                          ccl::native_type_info<buffer_type>::dtype,
                                          internal_attr,
                                          this,
                                          get_stream_ptr(stream),
                                          dep);

    return std::unique_ptr<ccl::event_impl>(new ccl::host_event_impl(req));
}

/* bcast */
template <class buffer_type>
ccl::event ccl_comm::broadcast_impl(buffer_type* buf,
                                    size_t count,
                                    int root,
                                    const ccl::stream::impl_value_t& stream,
                                    const ccl::broadcast_attr& attr,
                                    const ccl::vector_class<ccl::event>& deps) {
    ccl_request* req = ccl_broadcast_impl(reinterpret_cast<void*>(buf),
                                          count,
                                          ccl::native_type_info<buffer_type>::dtype,
                                          root,
                                          attr,
                                          this,
                                          get_stream_ptr(stream),
                                          deps);

    return std::unique_ptr<ccl::event_impl>(new ccl::host_event_impl(req));
}

template <class buffer_type>
ccl::event ccl_comm::broadcast_impl(buffer_type& buf,
                                    size_t count,
                                    int root,
                                    const ccl::stream::impl_value_t& stream,
                                    const ccl::broadcast_attr& attr,
                                    const ccl::vector_class<ccl::event>& deps) {
    ccl_coll_attr internal_attr(attr);
#ifdef CCL_ENABLE_SYCL
    internal_attr.is_sycl_buf = 1;
#endif // CCL_ENABLE_SYCL
    ccl_request* req = ccl_broadcast_impl(reinterpret_cast<void*>(&buf),
                                          count,
                                          ccl::native_type_info<buffer_type>::dtype,
                                          root,
                                          internal_attr,
                                          this,
                                          get_stream_ptr(stream),
                                          deps);

    return std::unique_ptr<ccl::event_impl>(new ccl::host_event_impl(req));
}

/* bcastExt */
template <class buffer_type>
ccl::event ccl_comm::broadcastExt_impl(buffer_type* send_buf,
                                       buffer_type* recv_buf,
                                       size_t count,
                                       int root,
                                       const ccl::stream::impl_value_t& stream,
                                       const ccl::broadcastExt_attr& attr,
                                       const ccl::vector_class<ccl::event>& deps) {
    ccl_request* req = ccl_broadcastExt_impl(reinterpret_cast<void*>(send_buf),
                                             reinterpret_cast<void*>(recv_buf),
                                             count,
                                             ccl::native_type_info<buffer_type>::dtype,
                                             root,
                                             attr,
                                             this,
                                             get_stream_ptr(stream),
                                             deps);

    return std::unique_ptr<ccl::event_impl>(new ccl::host_event_impl(req));
}

template <class buffer_type>
ccl::event ccl_comm::broadcastExt_impl(buffer_type& send_buf,
                                       buffer_type& recv_buf,
                                       size_t count,
                                       int root,
                                       const ccl::stream::impl_value_t& stream,
                                       const ccl::broadcastExt_attr& attr,
                                       const ccl::vector_class<ccl::event>& deps) {
    ccl_coll_attr internal_attr(attr);
#ifdef CCL_ENABLE_SYCL
    internal_attr.is_sycl_buf = 1;
#endif // CCL_ENABLE_SYCL
    ccl_request* req = ccl_broadcastExt_impl(reinterpret_cast<void*>(&send_buf),
                                             reinterpret_cast<void*>(&recv_buf),
                                             count,
                                             ccl::native_type_info<buffer_type>::dtype,
                                             root,
                                             internal_attr,
                                             this,
                                             get_stream_ptr(stream),
                                             deps);

    return std::unique_ptr<ccl::event_impl>(new ccl::host_event_impl(req));
}

/* reduce */
template <class buffer_type>
ccl::event ccl_comm::reduce_impl(const buffer_type* send_buf,
                                 buffer_type* recv_buf,
                                 size_t count,
                                 ccl::reduction reduction,
                                 int root,
                                 const ccl::stream::impl_value_t& stream,
                                 const ccl::reduce_attr& attr,
                                 const ccl::vector_class<ccl::event>& deps) {
    ccl_request* req = ccl_reduce_impl(reinterpret_cast<const void*>(send_buf),
                                       reinterpret_cast<void*>(recv_buf),
                                       count,
                                       ccl::native_type_info<buffer_type>::dtype,
                                       reduction,
                                       root,
                                       attr,
                                       this,
                                       get_stream_ptr(stream),
                                       deps);

    return std::unique_ptr<ccl::event_impl>(new ccl::host_event_impl(req));
}

template <class buffer_type>
ccl::event ccl_comm::reduce_impl(const buffer_type& send_buf,
                                 buffer_type& recv_buf,
                                 size_t count,
                                 ccl::reduction reduction,
                                 int root,
                                 const ccl::stream::impl_value_t& stream,
                                 const ccl::reduce_attr& attr,
                                 const ccl::vector_class<ccl::event>& deps) {
    ccl_coll_attr internal_attr(attr);
#ifdef CCL_ENABLE_SYCL
    internal_attr.is_sycl_buf = 1;
#endif // CCL_ENABLE_SYCL
    ccl_request* req = ccl_reduce_impl(reinterpret_cast<const void*>(&send_buf),
                                       reinterpret_cast<void*>(&recv_buf),
                                       count,
                                       ccl::native_type_info<buffer_type>::dtype,
                                       reduction,
                                       root,
                                       internal_attr,
                                       this,
                                       get_stream_ptr(stream),
                                       deps);

    return std::unique_ptr<ccl::event_impl>(new ccl::host_event_impl(req));
}

/* reduce_scatter */
template <class buffer_type>
ccl::event ccl_comm::reduce_scatter_impl(const buffer_type* send_buf,
                                         buffer_type* recv_buf,
                                         size_t recv_count,
                                         ccl::reduction reduction,
                                         const ccl::stream::impl_value_t& stream,
                                         const ccl::reduce_scatter_attr& attr,
                                         const ccl::vector_class<ccl::event>& deps) {
    ccl_request* req = ccl_reduce_scatter_impl(reinterpret_cast<const void*>(send_buf),
                                               reinterpret_cast<void*>(recv_buf),
                                               recv_count,
                                               ccl::native_type_info<buffer_type>::dtype,
                                               reduction,
                                               attr,
                                               this,
                                               get_stream_ptr(stream),
                                               deps);

    return std::unique_ptr<ccl::event_impl>(new ccl::host_event_impl(req));
}

template <class buffer_type>
ccl::event ccl_comm::reduce_scatter_impl(const buffer_type& send_buf,
                                         buffer_type& recv_buf,
                                         size_t recv_count,
                                         ccl::reduction reduction,
                                         const ccl::stream::impl_value_t& stream,
                                         const ccl::reduce_scatter_attr& attr,
                                         const ccl::vector_class<ccl::event>& deps) {
    ccl_coll_attr internal_attr(attr);
#ifdef CCL_ENABLE_SYCL
    internal_attr.is_sycl_buf = 1;
#endif // CCL_ENABLE_SYCL
    ccl_request* req = ccl_reduce_scatter_impl(reinterpret_cast<const void*>(&send_buf),
                                               reinterpret_cast<void*>(&recv_buf),
                                               recv_count,
                                               ccl::native_type_info<buffer_type>::dtype,
                                               reduction,
                                               internal_attr,
                                               this,
                                               get_stream_ptr(stream),
                                               deps);

    return std::unique_ptr<ccl::event_impl>(new ccl::host_event_impl(req));
}

/* recv */
template <class buffer_type>
ccl::event ccl_comm::recv_impl(buffer_type* recv_buf,
                               size_t recv_count,
                               int peer,
                               const ccl::stream::impl_value_t& stream,
                               const ccl::pt2pt_attr& attr,
                               const ccl::vector_class<ccl::event>& deps) {
    ccl_request* req = ccl_recv_impl(reinterpret_cast<void*>(recv_buf),
                                     recv_count,
                                     ccl::native_type_info<buffer_type>::dtype,
                                     peer,
                                     attr,
                                     this,
                                     get_stream_ptr(stream),
                                     deps);

    return std::unique_ptr<ccl::event_impl>(new ccl::host_event_impl(req));
}

template <class buffer_type>
ccl::event ccl_comm::recv_impl(buffer_type& recv_buf,
                               size_t recv_count,
                               int peer,
                               const ccl::stream::impl_value_t& stream,
                               const ccl::pt2pt_attr& attr,
                               const ccl::vector_class<ccl::event>& deps) {
    ccl_coll_attr internal_attr(attr);
#ifdef CCL_ENABLE_SYCL
    internal_attr.is_sycl_buf = 1;
#endif // CCL_ENABLE_SYCL
    ccl_request* req = ccl_recv_impl(reinterpret_cast<void*>(&recv_buf),
                                     recv_count,
                                     ccl::native_type_info<buffer_type>::dtype,
                                     peer,
                                     internal_attr,
                                     this,
                                     get_stream_ptr(stream),
                                     deps);

    return std::unique_ptr<ccl::event_impl>(new ccl::host_event_impl(req));
}

/* send */
template <class buffer_type>
ccl::event ccl_comm::send_impl(buffer_type* send_buf,
                               size_t send_count,
                               int peer,
                               const ccl::stream::impl_value_t& stream,
                               const ccl::pt2pt_attr& attr,
                               const ccl::vector_class<ccl::event>& deps) {
    ccl_request* req = ccl_send_impl(reinterpret_cast<void*>(send_buf),
                                     send_count,
                                     ccl::native_type_info<buffer_type>::dtype,
                                     peer,
                                     attr,
                                     this,
                                     get_stream_ptr(stream),
                                     deps);

    return std::unique_ptr<ccl::event_impl>(new ccl::host_event_impl(req));
}

template <class buffer_type>
ccl::event ccl_comm::send_impl(buffer_type& send_buf,
                               size_t send_count,
                               int peer,
                               const ccl::stream::impl_value_t& stream,
                               const ccl::pt2pt_attr& attr,
                               const ccl::vector_class<ccl::event>& deps) {
    ccl_coll_attr internal_attr(attr);
#ifdef CCL_ENABLE_SYCL
    internal_attr.is_sycl_buf = 1;
#endif // CCL_ENABLE_SYCL
    ccl_request* req = ccl_send_impl(reinterpret_cast<void*>(&send_buf),
                                     send_count,
                                     ccl::native_type_info<buffer_type>::dtype,
                                     peer,
                                     internal_attr,
                                     this,
                                     get_stream_ptr(stream),
                                     deps);

    return std::unique_ptr<ccl::event_impl>(new ccl::host_event_impl(req));
}
