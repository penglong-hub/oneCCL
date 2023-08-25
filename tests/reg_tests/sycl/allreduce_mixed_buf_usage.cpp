// Compile command:
// icpx -fsycl -lmpi -lccl  mixed_allreduce.cpp -o mixed_allreduce
// Run command:
// mpirun -np num ./mixed_allreduce

#include <iostream>
#include <map>
#include <mpi.h>
#include <numeric>
#include <set>
#include <string>
#include <numeric>

#include <sycl/sycl.hpp>
#include "oneapi/ccl.hpp"

using namespace std;
using namespace sycl;

//using float16 = int;

static inline void mpi_finalize();
static inline std::vector<sycl::device> create_sycl_gpu_devices();
static inline queue create_queue(const std::string& type, int rank);

int main(int argc, char const* argv[]) {
    /* code */
    if (argc != 2) {
        cout << "usage ./mixed_allreduce [device]\n";
        cout << "device could be 'cpu' or 'gpu'\n";
        cout << "example: ./mixed_allreduce cpu\n";
        exit(1);
    }
    string device_name = argv[1];
    const size_t count = 4;

    int size = 0;
    int rank = 0;

    ccl::init();

    MPI_Init(NULL, NULL);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    atexit(mpi_finalize);

    auto gpu_devices = create_sycl_gpu_devices();
    auto q = create_queue(device_name, rank);
    auto sycl_ctx = q.get_context();
    auto sycl_dev = q.get_device();

    std::cout << "Current rank is " << rank << "\n";
    std::cout << "Selected device: " << q.get_device().get_info<info::device::name>() << "\n";

    /* create kvs */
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

    /* create communicator */
    auto dev = ccl::create_device(q.get_device());
    auto ctx = ccl::create_context(q.get_context());
    auto comm = ccl::create_communicator(size, rank, dev, ctx, kvs);

    /* create stream */
    auto stream = ccl::create_stream(q);

    vector<int> send_buf_host(count, 1);

    // only rank 0 has value of 0.
    if (rank == 0) {
        for (auto& num : send_buf_host)
            num = 0;
    }

    const int nBytes = count * sizeof(int);
    auto* send_buf_device = sycl::aligned_alloc_device(64, nBytes, q);

    std::string send_str = "[";
    for (size_t i = 0; i < count; i++) {
        send_str += std::to_string(send_buf_host[i]) + ",";
    }
    send_str.pop_back();
    send_str += "]";

    cout << "send_buf: " << send_str << "\n";

    q.memcpy(send_buf_device, send_buf_host.data(), nBytes);
    q.wait();

    // Rank 0 uses replaced buffer.
    auto* recv_buf_device = send_buf_device;
    // Others rank has receive buffer.
    if (rank != 0) {
        recv_buf_device = sycl::aligned_alloc_device(64, nBytes, q);
    }

    /* invoke allreduce */
    ccl::allreduce(send_buf_device,
                   recv_buf_device,
                   count,
                   ccl::datatype::int32,
                   ccl::reduction::sum,
                   comm,
                   stream)
        .wait();

    q.memcpy(const_cast<int*>(send_buf_host.data()), recv_buf_device, nBytes);
    q.wait();

    int expect_value = 1 * (size - 1);

    std::string actual_str = "[";
    std::string expect_str = "[";

    for (size_t i = 0; i < count; i++) {
        auto actual_value = send_buf_host[i];
        if (actual_value != expect_value) {
            cout << "FAILED\n";
            return -1;
        }
        actual_str += std::to_string(actual_value) + ",";
        expect_str += std::to_string(expect_value) + ",";
    }

    actual_str.pop_back();
    actual_str += "]";
    expect_str.pop_back();
    expect_str += "]";

    cout << "actual: " << actual_str << "\n";
    cout << "expect: " << expect_str << "\n";

    cout << "PASSED\n";
    return 0;
}

static inline void mpi_finalize() {
    int is_finalized = 0;
    MPI_Finalized(&is_finalized);

    if (!is_finalized)
        MPI_Finalize();
}

// Each device has 2 sub device(2 tiles)
static inline std::vector<sycl::device> create_sycl_gpu_devices() {
    std::vector<sycl::device> result;
    auto plaform_list = sycl::platform::get_platforms();
    auto preferred_platform_name = "Intel(R) Level-Zero";

    for (const auto& platform : plaform_list) {
        auto platform_name = platform.get_info<sycl::info::platform::name>();
        if (platform_name.compare(preferred_platform_name) != 0) {
            continue;
        }

        auto device_list = platform.get_devices();

        for (const auto& device : device_list) {
            auto device_name = device.get_info<sycl::info::device::name>();

            if (!device.is_gpu()) {
                continue;
            }

            auto sub_devices =
                device.create_sub_devices<info::partition_property::partition_by_affinity_domain>(
                    info::partition_affinity_domain::next_partitionable);

            result.insert(result.end(), sub_devices.begin(), sub_devices.end());
        }
    }

    if (result.empty()) {
        throw std::runtime_error("no GPU devices found");
    }

    return result;
}

static inline queue create_queue(const std::string& type, int rank) {
    if (type == "cpu") {
        return sycl::queue(device(sycl::cpu_selector_v));
    }

    auto devices = create_sycl_gpu_devices();
    return sycl::queue(devices[rank]);
}
