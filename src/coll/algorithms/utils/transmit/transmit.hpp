#pragma once

#include <sycl/sycl.hpp>

#include "coll/algorithms/utils/tvisa/include/gen_visa_templates.hpp"

#include "coll/algorithms/utils/protocol/proto_base.hpp"
#include "coll/algorithms/utils/protocol/proto_rt64.hpp"
#include "coll/algorithms/utils/protocol/proto_rt64_128.hpp"

#include "ring_transmit.hpp"
#include "twoshots_transmit.hpp"
extern uint32_t pattern_counter; // TODO type mismatch
