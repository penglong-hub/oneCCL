#include "base.hpp"
#include "oneapi/ccl.hpp"
#include "sycl_base.hpp"

int main(int argc, char* argv[]) {
    constexpr size_t count = 10 * 1024 * 1024;

    int size = 0;
    int rank = 0;
    size_t iter = 5;

    ccl::init();

    MPI_Init(nullptr, nullptr);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    atexit(mpi_finalize);

    if (size != 2) {
        std::cout << "This test requires excatly two ranks" << std::endl;
        exit(0);
    }

    sycl::property_list props{ sycl::property::queue::in_order{} };
    sycl::queue q;
    if (!create_sycl_queue("gpu", rank, q, props)) {
        return -1;
    }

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

    /* create buffer */
    auto buf = sycl::malloc_device<int>(count, q);

    /* open buffers and modify them on the device side */
    if (rank == 0) {
        q.submit([&](auto& h) {
            h.parallel_for(count, [=](auto id) {
                buf[id] = id + 1;
            });
        });
    }
    else {
        q.submit([&](auto& h) {
            h.parallel_for(count, [=](auto id) {
                buf[id] = -1;
            });
        });
    }

    /* invoke send-recv */
    auto attr = ccl::create_operation_attr<ccl::pt2pt_attr>();
    string match_id = "_len_" + to_string(count);
    attr.set<ccl::operation_attr_id::match_id>(ccl::string_class(match_id));
    attr.set<ccl::operation_attr_id::to_cache>(true);
    for (size_t i = 0; i < iter; i++) {
        if (rank == 0) {
            ccl::send(buf, count, ccl::datatype::int32, 1, comm, stream, attr).wait();
        }
        else {
            ccl::recv(buf, count, ccl::datatype::int32, 0, comm, stream, attr).wait();
        }
    }

    /* open buf and check its correctness on the device side */
    sycl::buffer<int> check_buf(count);
    q.submit([&](auto& h) {
         sycl::accessor check_buf_acc(check_buf, h, sycl::write_only);
         h.parallel_for(count, [=](auto id) {
             if (buf[id] != static_cast<int>(id + 1)) {
                 check_buf_acc[id] = -1;
             }
         });
     }).wait_and_throw();

    /* print out the result of the test on the host side */
    {
        sycl::host_accessor check_buf_acc(check_buf, sycl::read_only);
        size_t i;
        for (i = 0; i < count; i++) {
            if (check_buf_acc[i] == -1) {
                std::cout << "FAILED\n";
                break;
            }
        }
        if (i == count) {
            std::cout << "PASSED\n";
        }
    }

    sycl::free(buf, q);
}
