#pragma once
#include "oneapi/ccl.hpp"

ccl::event allgatherv_large(const void* send_buf,
                            size_t send_count,
                            void* recv_buf,
                            const ccl::vector_class<size_t>& recv_counts,
                            ccl::datatype dtype,
                            const ccl::communicator& comm,
                            const ccl::stream& op_stream,
                            const ccl::allgatherv_attr& attr,
                            const ccl::vector_class<ccl::event>& deps);
