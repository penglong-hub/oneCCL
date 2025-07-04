#include "graph_integration.hpp"

#include <cstdint>
#include <iostream>
#include <thread>
#include <mpi.h>
#include <sycl/sycl.hpp>
#include "oneapi/ccl.hpp"

static void mpi_finalize() {
    int is_finalized = 0;
    MPI_Finalized(&is_finalized);

    if (!is_finalized) {
        MPI_Finalize();
    }
}

// no need to "finalize" - done automagically at exit
static void initialize_global(int& size, int& rank) {
    ccl::init();

    MPI_Init(nullptr, nullptr);

    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    atexit(mpi_finalize);
}

static std::shared_ptr<ccl::kvs> create_mpi_kvs(size_t size, size_t rank) {
    ccl::shared_ptr_class<ccl::kvs> kvs;
    ccl::kvs::address_type main_addr;
    if (rank == 0) {
        kvs = ccl::create_main_kvs();
        main_addr = kvs->get_address();
        MPI_Bcast((void*)main_addr.data(), main_addr.size(), MPI_BYTE, 0, MPI_COMM_WORLD);
    }
    else {
        MPI_Bcast((void*)main_addr.data(), main_addr.size(), MPI_BYTE, 0, MPI_COMM_WORLD);
        kvs = ccl::create_kvs(main_addr);
    }
    return kvs;
}

void run_regular_tests() {
    size_t size = 0, rank = 0;
    int t_size = 0, t_rank = 0;
    initialize_global(t_size, t_rank);

    if (t_size <= 0 || t_rank < 0) {
        std::cout << "incorrect mpi size/rank initialization" << std::endl
                  << " size:" << t_size << ", rank: " << t_rank << std::endl
                  << "FAILED" << std::endl;
        throw "Failed to initialize MPI variables";
    }

    size = static_cast<size_t>(t_size);
    rank = static_cast<size_t>(t_rank);

    size_t msg_size = 1;

    TestInstanceAllreduce test_allreduce(
        msg_size, size, rank, create_mpi_kvs, ccl::create_communicator);
    TestInstanceReduceScatter test_reduce_scatter(
        msg_size, size, rank, create_mpi_kvs, ccl::create_communicator);
    TestInstanceAllgather test_allgather(
        msg_size, size, rank, create_mpi_kvs, ccl::create_communicator);
    TestInstanceAlltoall test_alltoall(
        msg_size, size, rank, create_mpi_kvs, ccl::create_communicator);
    TestInstanceBroadcast test_broadcast(
        msg_size, size, rank, create_mpi_kvs, ccl::create_communicator);

    for (size_t i = 0; i < 13; ++i) {
        test_allreduce.reinit(msg_size);
        run_test_scenario(test_allreduce, 10, 1);
        run_test_scenario(test_allreduce, 2, 10);

        test_reduce_scatter.reinit(msg_size);
        run_test_scenario(test_reduce_scatter, 10, 1);
        run_test_scenario(test_reduce_scatter, 2, 10);

        test_allgather.reinit(msg_size);
        run_test_scenario(test_allgather, 10, 1);
        run_test_scenario(test_allgather, 2, 10);

        test_alltoall.reinit(msg_size);
        run_test_scenario(test_alltoall, 10, 1);
        run_test_scenario(test_alltoall, 2, 10);

        test_broadcast.reinit(msg_size);
        run_test_scenario(test_broadcast, 10, 1);
        run_test_scenario(test_broadcast, 2, 10);

        // check if internal state is properly managed
        // internal state: offset buf indices
        run_test_scenario(test_allreduce, 1, 1);
        run_test_scenario(test_reduce_scatter, 1, 1);
        run_test_scenario(test_allgather, 1, 1);
        run_test_scenario(test_alltoall, 1, 1);
        run_test_scenario(test_broadcast, 1, 1);
        run_test_scenario(test_allreduce, 2, 2);
        run_test_scenario(test_reduce_scatter, 2, 2);
        run_test_scenario(test_allgather, 2, 2);
        run_test_scenario(test_alltoall, 2, 2);
        run_test_scenario(test_broadcast, 2, 2);
        run_test_scenario(test_allreduce, 1, 1);
        run_test_scenario(test_reduce_scatter, 1, 1);
        run_test_scenario(test_allgather, 1, 1);
        run_test_scenario(test_alltoall, 1, 1);
        run_test_scenario(test_broadcast, 1, 1);

        msg_size *= 4;
    }
}

int main(int argc, char* argv[]) {
    try {
        run_regular_tests();
    }
    catch (const std::exception& e) {
        std::cout << "Exception occurred, aborting" << std::endl << e.what() << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
        throw;
    }
    catch (...) {
        std::cout << "Exception occurred, aborting" << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
        throw;
    }

    return 0;
}
