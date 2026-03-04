#include "oneapi/ccl/types.hpp"
#include "oneapi/ccl/types_policy.hpp"
#include "oneapi/ccl/environment.hpp"
#include "common/window/window_impl.hpp"
#include "common/log/log.hpp"

namespace ccl {

namespace v1 {

CCL_API window::window(impl_value_t&& impl) : base_t(std::move(impl)) {}

CCL_API window::window(window&& src) : base_t(std::move(src)) {}

CCL_API window& window::operator=(window&& src) {
    if (src.get_impl() != this->get_impl()) {
        src.get_impl().swap(this->get_impl());
        src.get_impl().reset();
    }
    return *this;
}

CCL_API window::~window() {}

} // namespace v1

} // namespace ccl
