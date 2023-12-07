#include "coll/algorithms/utils/sycl_coll_base.hpp"

#include "coll/algorithms/barrier/barrier_sycl.hpp"
#include "coll/algorithms/barrier/barrier_sycl_impl.hpp"

sycl_barrier sbarrier;

void init_barrier(sycl::queue& queue, ccl_comm* comm, uint32_t rank_in, uint32_t world_in) {
    sbarrier.init(queue, comm, rank_in, world_in);
}

ccl::event run_barrier(sycl::queue q) {
    return sbarrier.barrier(q);
}
