void init_barrier(sycl::queue& queue, ccl_comm* comm, uint32_t rank_in, uint32_t world_in);

ccl::event run_barrier(sycl::queue q);
