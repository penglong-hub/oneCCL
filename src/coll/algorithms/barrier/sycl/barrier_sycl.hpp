#pragma once

namespace ccl {
namespace v1 {

ccl::event barrier_sycl_single_node(sycl::queue& q,
                                    ccl_comm* comm,
                                    ccl_stream* global_stream,
                                    const vector_class<ccl::event>& deps,
                                    bool& done);

ccl::event barrier_sycl(sycl::queue& q,
                        ccl_comm* global_comm,
                        ccl_stream* global_stream,
                        const barrier_attr& attr,
                        const vector_class<ccl::event>& deps,
                        bool& done);

} // namespace v1
} // namespace ccl
