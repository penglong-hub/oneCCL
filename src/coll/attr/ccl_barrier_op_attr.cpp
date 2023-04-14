#include "coll/attr/ccl_barrier_op_attr.hpp"

namespace ccl {
/**
 * Definition
 */
ccl_barrier_attr_impl_t::ccl_barrier_attr_impl_t(
    const typename ccl_operation_attr_impl_t::version_traits_t::type& version)
        : base_t(version) {}
} // namespace ccl
