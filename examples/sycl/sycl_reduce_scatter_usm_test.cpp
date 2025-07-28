#include "sycl_base.hpp"

using namespace std;
using namespace sycl;

/*
 * Example for user-defined reduction operation:
 * - Each rank's send buffer is of size count * N
 * - Buffer values: sendbuf[i] = scalar * (rank + 1 + i)
 * - Scalar per rank: scalar = rank + 1
 * - After reduce_scatter, each rank receives count values (its chunk)
 * - Each chunk value at index j (local): expected = sum_squares + (rank * count + j) * sum_linear
 *   sum_squares = N(N+1)(2N+1)/6, sum_linear = N(N+1)/2, N = num ranks
 */
int custom_sum_reduction(queue &q,
                         ccl::communicator &comm,
                         ccl::stream &stream,
                         buf_allocator<int> &allocator,
                         sycl::usm::alloc usm_alloc_type,
                         int size,
                         int rank,
                         size_t count) {
    /* create buffers */
    auto send_buf = allocator.allocate(count * size, usm_alloc_type);
    auto recv_buf = allocator.allocate(count, usm_alloc_type);

    /* create custom scalar multiplier */
    int scalar_value = rank + 1; // 2
    int *custom_scalar = &scalar_value;

    /* calculate expected checksum */
    int sum_squares = (size * (size + 1) * (2 * size + 1)) / 6;
    int sum_linear = (size * (size + 1)) / 2;

    sycl::buffer<int> expected_buf(count);
    sycl::buffer<int> check_buf(count);

    /* open buffers and modify them on the device side */
    auto e = q.submit([&](auto &h) {
        sycl::accessor expected_buf_acc(expected_buf, h, sycl::write_only);
        h.parallel_for(count, [=](auto id) {
            recv_buf[id] = -1;
            expected_buf_acc[id] = sum_squares + (rank * count + id) * sum_linear;
            for (int i = 0; i < size; i++) {
                send_buf[i * count + id] = rank + 1 + (i * count + id);
            }
        });
    });

    /* the scalar is on the host and dereferenced immediately */
    ccl::reduction custom_op;
    ccl::reduction_create_pre_mul_sum(&custom_op,
                                      custom_scalar,
                                      ccl::datatype::int32,
                                      ccl::scalar_residence_type::scalar_host_immediate,
                                      comm);

    /* do not wait completion of kernel and provide it as dependency for operation */
    vector<ccl::event> deps;
    deps.push_back(ccl::create_event(e));

    /* invoke reduce_scatter */
    auto attr = ccl::create_operation_attr<ccl::reduce_scatter_attr>();
    ccl::reduce_scatter(
        send_buf, recv_buf, count, ccl::datatype::int32, custom_op, comm, stream, attr, deps)
        .wait();

    /* open recv_buf and check its correctness on the device side */
    sycl::buffer<int> result_buf(count);
    q.submit([&](auto &h) {
        sycl::accessor expected_buf_acc(expected_buf, h, sycl::read_only);
        sycl::accessor check_buf_acc(check_buf, h, sycl::write_only);
        sycl::accessor result_buf_acc(result_buf, h, sycl::write_only);
        h.parallel_for(count, [=](auto id) {
            if (recv_buf[id] != expected_buf_acc[id]) {
                check_buf_acc[id] = -1;
            }
            else {
                check_buf_acc[id] = 0;
            }
            result_buf_acc[id] = recv_buf[id];
        });
    });

    if (!handle_exception(q))
        return -1;

    /* print out the result of the test on the host side */
    {
        sycl::host_accessor result_buf_acc(result_buf, sycl::read_only);
        sycl::host_accessor check_buf_acc(check_buf, sycl::read_only);
        sycl::host_accessor expected_buf_acc(expected_buf, sycl::read_only);
        size_t i;
        for (i = 0; i < count; i++) {
            if (check_buf_acc[i] == -1) {
                std::cout << "CUSTOM FAILED at index " << i << ", value: " << result_buf_acc[i]
                          << ", expected: " << expected_buf_acc[i] << "\n";
                break;
            }
        }
        if (i == count) {
            std::cout << "PASSED\n";
        }
    }

    /* destroy custom operation */
    ccl::reduction_destroy(custom_op, comm);

    return 0;
}

int sum_reduction(queue &q,
                  ccl::communicator &comm,
                  ccl::stream &stream,
                  buf_allocator<int> &allocator,
                  sycl::usm::alloc usm_alloc_type,
                  int size,
                  int rank,
                  size_t count) {
    /* create buffers */
    auto send_buf = allocator.allocate(count * size, usm_alloc_type);
    auto recv_buf = allocator.allocate(count, usm_alloc_type);

    sycl::buffer<int> expected_buf(count);
    sycl::buffer<int> check_buf(count);

    /* open buffers and modify them on the device side */
    auto e = q.submit([&](auto &h) {
        sycl::accessor expected_buf_acc(expected_buf, h, sycl::write_only);
        h.parallel_for(count, [=](auto id) {
            recv_buf[id] = -1;
            expected_buf_acc[id] = size * (size - 1) / 2;
            for (int i = 0; i < size; i++) {
                send_buf[i * count + id] = rank;
            }
        });
    });

    /* do not wait completion of kernel and provide it as dependency for operation */
    vector<ccl::event> deps;
    deps.push_back(ccl::create_event(e));

    /* invoke reduce_scatter */
    auto attr = ccl::create_operation_attr<ccl::reduce_scatter_attr>();
    ccl::reduce_scatter(send_buf,
                        recv_buf,
                        count,
                        ccl::datatype::int32,
                        ccl::reduction::sum,
                        comm,
                        stream,
                        attr,
                        deps)
        .wait();

    /* open recv_buf and check its correctness on the device side */
    q.submit([&](auto &h) {
        sycl::accessor expected_buf_acc(expected_buf, h, sycl::read_only);
        sycl::accessor check_buf_acc(check_buf, h, sycl::write_only);
        h.parallel_for(count, [=](auto id) {
            if (recv_buf[id] != expected_buf_acc[id]) {
                check_buf_acc[id] = -1;
            }
            else {
                check_buf_acc[id] = 0;
            }
        });
    });

    if (!handle_exception(q))
        return -1;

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

    return 0;
}

int average_reduction(queue &q,
                      ccl::communicator &comm,
                      ccl::stream &stream,
                      buf_allocator<int> &allocator,
                      sycl::usm::alloc usm_alloc_type,
                      int size,
                      int rank,
                      size_t count) {
    /* create buffers */
    auto send_buf = allocator.allocate(count * size, usm_alloc_type);
    auto recv_buf = allocator.allocate(count, usm_alloc_type);

    sycl::buffer<int> expected_buf(count);
    sycl::buffer<int> check_buf(count);

    /* open buffers and modify them on the device side */
    auto e = q.submit([&](auto &h) {
        sycl::accessor expected_buf_acc(expected_buf, h, sycl::write_only);
        h.parallel_for(count, [=](auto id) {
            recv_buf[id] = -1;
            expected_buf_acc[id] = (size - 1) / 2;
            for (int i = 0; i < size; i++) {
                send_buf[i * count + id] = rank;
            }
        });
    });

    /* do not wait completion of kernel and provide it as dependency for operation */
    vector<ccl::event> deps;
    deps.push_back(ccl::create_event(e));

    /* invoke reduce_scatter */
    auto attr = ccl::create_operation_attr<ccl::reduce_scatter_attr>();
    ccl::reduce_scatter(send_buf,
                        recv_buf,
                        count,
                        ccl::datatype::int32,
                        ccl::reduction::avg,
                        comm,
                        stream,
                        attr,
                        deps)
        .wait();

    /* open recv_buf and check its correctness on the device side */
    q.submit([&](auto &h) {
        sycl::accessor expected_buf_acc(expected_buf, h, sycl::read_only);
        sycl::accessor check_buf_acc(check_buf, h, sycl::write_only);
        h.parallel_for(count, [=](auto id) {
            if (recv_buf[id] != expected_buf_acc[id]) {
                check_buf_acc[id] = -1;
            }
            else {
                check_buf_acc[id] = 0;
            }
        });
    });

    if (!handle_exception(q))
        return -1;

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

    return 0;
}

int main(int argc, char *argv[]) {
    if (!check_example_args(argc, argv))
        exit(1);

    size_t count = 10 * 1024 * 1024;

    int size = 0;
    int rank = 0;

    ccl::init();

    MPI_Init(NULL, NULL);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    atexit(mpi_finalize);

    test_args args(argc, argv, rank);

    if (args.count != args.DEFAULT_COUNT) {
        count = args.count;
    }

    string device_type = argv[1];
    string alloc_type = argv[2];

    sycl::queue q;
    if (!create_test_sycl_queue(device_type, rank, q, args))
        return -1;

    buf_allocator<int> allocator(q);

    auto usm_alloc_type = usm_alloc_type_from_string(alloc_type);

    if (!check_sycl_usm(q, usm_alloc_type)) {
        return -1;
    }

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

    /* check skip conditions */
    bool skip_case = false;
    const char *esimd_env = std::getenv("CCL_SYCL_ESIMD");
    if (esimd_env && std::string(esimd_env) == "1") {
        skip_case = true;
    }

    /* run examples */
    int ret = 0;

    ret = sum_reduction(q, comm, stream, allocator, usm_alloc_type, size, rank, count);
    if (ret == -1)
        return -1;

    try {
        ret = average_reduction(q, comm, stream, allocator, usm_alloc_type, size, rank, count);
    }
    catch (ccl::exception &e) {
        std::string exception_msg(e.what());
        std::string check_msg("average operation");
        if (exception_msg.find(check_msg) != std::string::npos) {
            std::cout << "SKIP: average operation is not supported for the scheduler path."
                      << std::endl;
            ret = 0;
        }
        else {
            std::cout << e.what() << std::endl;
            std::cout << "FAILED\n";
            return -1;
        }
    }
    catch (...) {
        std::cout << "FAILED\n";
        return -1;
    }
    if (ret == -1)
        return -1;

    if (!skip_case) {
        try {
            ret =
                custom_sum_reduction(q, comm, stream, allocator, usm_alloc_type, size, rank, count);
        }
        catch (ccl::exception &e) {
            std::string exception_msg(e.what());
            std::string check_msg("user-defined reduction operation");
            if (exception_msg.find(check_msg) != std::string::npos) {
                std::cout
                    << "SKIP: user-defined reduction operation is not supported for the scheduler or scale-out path."
                    << std::endl;
                ret = 0;
            }
            else {
                std::cout << e.what() << std::endl;
                std::cout << "FAILED\n";
                return -1;
            }
        }
        catch (...) {
            std::cout << "FAILED\n";
            return -1;
        }
        if (ret == -1)
            return -1;
    }

    return 0;
}
