#include "oneapi/ccl.hpp"

#include <mpi.h>

#include <sycl/sycl.hpp>

#include <cstdint>
#include <cassert>
#include <vector>

using namespace std;
using namespace sycl;

// TODO integrate this file
// command to build:
// icpx ../examples/sycl/sycl_allreduce_buffer_overflow_test.cpp -o test -fsycl -lccl -lmpi

static void mpi_finalize() {
    int is_finalized = 0;
    MPI_Finalized(&is_finalized);

    if (!is_finalized) {
        MPI_Finalize();
    }
}

static std::vector<sycl::device> select_devices() {
    // Find and initialize Level-Zero devices and queues
    std::vector<sycl::device> devices;
    std::vector<sycl::queue> queues;
    auto platform_list = sycl::platform::get_platforms();
    for (const auto &platform : platform_list) {
        auto platform_name = platform.get_info<sycl::info::platform::name>();
        bool is_level_zero = platform_name.find("Level-Zero") != std::string::npos;
        if (is_level_zero) {
            std::cout << "Platform_name is:  " << platform_name << std::endl;
            auto device_list = platform.get_devices();
            for (const auto &device : device_list) {
                if (device.is_gpu()) {
                    devices.push_back(device);
                }
            }
        }
    }

    return devices;
}

int sum_reduction(size_t base_size,
                  queue &q,
                  ccl::communicator &comm,
                  ccl::stream &stream,
                  int size,
                  int rank) {
    uint32_t send_canary[] = { 0xFFFFFFFF, 0xDDDDDDDD, 0xBBBBBBBB, 0x99999999,
                               0x77777777, 0x55555555, 0x44444444, 0x22222222,
                               0xFFFFFFFF, 0xDDDDDDDD, 0xBBBBBBBB, 0x99999999,
                               0x77777777, 0x55555555, 0x44444444, 0x22222222 };
    uint32_t recv_canary[] = { 0xEEEEEEEE, 0xCCCCCCCC, 0xAAAAAAAA, 0x88888888,
                               0x66666666, 0x44444444, 0x33333333, 0x11111111,
                               0xEEEEEEEE, 0xCCCCCCCC, 0xAAAAAAAA, 0x88888888,
                               0x66666666, 0x44444444, 0x33333333, 0x11111111 };

    size_t allocation_size = base_size + sizeof(send_canary) / sizeof(send_canary[0]);

    std::vector<uint32_t> send_buf_cpu(allocation_size);
    std::vector<uint32_t> recv_buf_cpu(allocation_size);
    std::vector<uint32_t> expected_sum_cpu(allocation_size);

    uint32_t *send_buf = sycl::aligned_alloc_device<uint32_t>(4 * 1024, allocation_size, q);
    uint32_t *recv_buf = sycl::aligned_alloc_device<uint32_t>(4 * 1024, allocation_size, q);

    // add data
    for (size_t i = 0; i < base_size; ++i) {
        send_buf_cpu[i] = 1 + size + rank + i;
        // the expected sum:
        // (size + size*size + sum(0:size) + i*size
        // size + size*size +size*(size-1)/2
        expected_sum_cpu[i] = size + size * size + size * (size - 1) / 2 + i * size;
    }

    // add canary
    for (size_t i = base_size, k = 0; i < allocation_size; ++i, ++k) {
        assert(k < sizeof(send_canary) / sizeof(send_canary[0]));
        assert(k < sizeof(recv_canary) / sizeof(recv_canary[0]));
        send_buf_cpu[i] = send_canary[k];
        expected_sum_cpu[i] = recv_canary[k];
    }

    q.memcpy(send_buf, send_buf_cpu.data(), send_buf_cpu.size() * sizeof(uint32_t)).wait();
    q.memset(recv_buf, static_cast<int>(0x00), allocation_size).wait();
    // copy recv canary
    q.memcpy(recv_buf + base_size, recv_canary, sizeof(recv_canary)).wait();

    /* invoke allreduce */
    auto attr = ccl::create_operation_attr<ccl::allreduce_attr>();
    ccl::allreduce(
        send_buf,
        recv_buf,
        base_size,
        ccl::datatype::uint32,
        ccl::reduction::sum, // TODO check other reductions, they are currently unsupported on BMG
        comm,
        stream,
        attr)
        .wait();

    /* open recv_buf and check its correctness on the device side */
    q.memcpy(recv_buf_cpu.data(), recv_buf, recv_buf_cpu.size() * sizeof(uint32_t)).wait();
    int ret = 0;
    /* print out the result of the test on the host side */
    {
        size_t i;
        for (i = 0; i < allocation_size; i++) {
            if (recv_buf_cpu[i] != expected_sum_cpu[i]) {
                std::cout << "size " << base_size << " failure at idx [" << i << "]; found ["
                          << std::hex << (int)recv_buf_cpu[i] << "] instead of ["
                          << (int)expected_sum_cpu[i] << "]" << std::endl;
                std::cout << "send_buf_cpu[i]: " << send_buf_cpu[i] << std::endl;
                std::cout << "FAILED\n";
                ret = 1;
                break;
            }
        }
        if (i == allocation_size) {
            std::cout << "size " << base_size << std::endl;
            std::cout << "PASSED\n";
        }
    }

    sycl::free(send_buf, q);
    sycl::free(recv_buf, q);

    return ret;
}

int main(int argc, char *argv[]) {
    int size = 0;
    int rank = 0;

    ccl::init();

    MPI_Init(NULL, NULL);

    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    atexit(mpi_finalize);

    auto devices = select_devices();
    assert(devices.size() >= size);

    sycl::property_list props{ sycl::property::queue::in_order{} };
    sycl::queue q(devices[rank], props);

    /* create kvs */
    ccl::shared_ptr_class<ccl::kvs> kvs;
    ccl::kvs::address_type main_addr;
    if (rank == 0) {
        kvs = ccl::create_main_kvs();
        main_addr = kvs->get_address();
        MPI_Bcast((void *)main_addr.data(), main_addr.size(), MPI_BYTE, 0, MPI_COMM_WORLD);
    }
    else {
        MPI_Bcast((void *)main_addr.data(), main_addr.size(), MPI_BYTE, 0, MPI_COMM_WORLD);
        kvs = ccl::create_kvs(main_addr);
    }

    /* create communicator */
    auto dev = ccl::create_device(q.get_device());
    auto ctx = ccl::create_context(q.get_context());
    auto comm = ccl::create_communicator(size, rank, dev, ctx, kvs);

    /* create stream */
    auto stream = ccl::create_stream(q);

    /* run examples */
    int ret = sum_reduction(
        16,
        q,
        comm,
        stream,
        size,
        rank); // smallest size that is fully and correctly divided without a remainder
    if (ret == 0)
        ret = sum_reduction(4, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(1, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(7, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(8, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(15, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(16, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(31, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(32, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(56, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(57, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(58, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(59, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(63, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(64, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(4096 - 7, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(4096 - 6, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(4096 - 5, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(4096 - 4, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(4096 - 2, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(4096 - 1, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(4096, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(4096 + 1, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(40960, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(40961, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(40962, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(40963, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(409600, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(409601, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(409602, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(409603, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(4096000, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(4096001, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(4096002, q, comm, stream, size, rank);
    if (ret == 0)
        ret = sum_reduction(4096003, q, comm, stream, size, rank);

    return ret;
}
