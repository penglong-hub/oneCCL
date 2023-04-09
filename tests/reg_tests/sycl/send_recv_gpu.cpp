#include "base.hpp"
#include "oneapi/ccl.hpp"
#include "sycl_base.hpp"

int main() {
    ccl::init();

    int size, rank;
    size_t count = 1024 * 1024;
    size_t iter = 5;
    float received = -1;

    MPI_Init(NULL, NULL);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    atexit(mpi_finalize);

    sycl::queue q;
    if (!create_sycl_queue("gpu", rank, q)) {
        return -1;
    }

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

    auto comm = ccl::create_communicator(size, rank, kvs);
    auto attr = ccl::create_operation_attr<ccl::pt2pt_attr>();
    string match_id = "_len_" + to_string(count);
    attr.set<ccl::operation_attr_id::match_id>(ccl::string_class(match_id));
    attr.set<ccl::operation_attr_id::to_cache>(true);

    /* create stream */
    auto stream = ccl::create_stream(q);

    float buf[count];
    void* buf_fp32_device = malloc_device(count * sizeof(float), q);

    if (size != 2) {
        cout << "This test requires excatly two ranks\n";
        exit(0);
    }

    for (size_t i = 0; i < count; i++) {
        buf[i] = rank + 1;
    }
    // copy out buffer to device memory
    q.memcpy(buf_fp32_device, buf, sizeof(float) * count).wait();

    for (size_t i = 0; i < iter; i++) {
        if (rank == 0) {
            ccl::send(buf_fp32_device, count, ccl::datatype::float32, 1, comm, stream, attr).wait();
        }
        else if (rank == 1) {
            ccl::recv(buf_fp32_device, count, ccl::datatype::float32, 0, comm, stream, attr).wait();
        }
    }

    {
        q.memcpy(buf, buf_fp32_device, sizeof(float) * count).wait();
        for (size_t idx = 0; idx < count; idx++) {
            received = buf[idx];
            if (received != 1) {
                fprintf(stderr,
                        "idx %zu, expected %4.4f, got %4.4f\n",
                        idx,
                        static_cast<float>(idx),
                        received);

                cout << "FAILED\n";
                terminate();
            }
        }
    }

    cout << "PASSED\n";

    return 0;
}
