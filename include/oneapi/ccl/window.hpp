#pragma once

#ifndef CCL_PRODUCT_FULL
#error "Do not include this file directly. Please include 'ccl.hpp'"
#endif

class ccl_window;
namespace ccl {
namespace detail {
class environment;
}

namespace v1 {
class communicator;

class window {
public:
    window(ccl_window *win): win(win) {}

    ccl_window *win;
};

} // namespace v1

} // namespace ccl
