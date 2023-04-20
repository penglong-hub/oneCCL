#include "base.hpp"
#include "oneapi/ccl.hpp"
#include "sycl_base.hpp"

inline void parse_args(int argc,
                       char* argv[],
                       uint32_t& serialize_type,
                       size_t& count,
                       uint32_t& queue_type,
                       uint32_t& wait_type,
                       uint32_t& cache_type) {
    std::unordered_map<std::string, std::string> args;
    // parse command line arguments
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg.substr(0, 2) == "--") {
            arg = arg.substr(2);
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                args[arg] = argv[i + 1];
                ++i;
            }
            else {
                args[arg] = "";
            }
        }
    }

    if (args.find("serialize") != args.end()) {
        std::string serialize_str = args["serialize"];
        serialize_type = std::stoi(serialize_str);
    }

    if (args.find("count") != args.end()) {
        std::string count_str = args["count"];
        count = std::stoi(count_str);
    }

    if (args.find("queue") != args.end()) {
        std::string type_str = args["queue"];
        queue_type = std::stoi(type_str);
    }
    if (args.find("wait") != args.end()) {
        std::string wait_str = args["wait"];
        wait_type = std::stoi(wait_str);
    }
    if (args.find("cache") != args.end()) {
        std::string cache_str = args["cache"];
        cache_type = std::stoi(cache_str);
    }
}

int main(int argc, char* argv[]) {
    size_t count = 10 * 1024 * 1024;

    int size = 0;
    int rank = 0;
    size_t iter = 5;

    uint32_t serialize_type = 0;
    uint32_t queue_type = 0;
    uint32_t wait_type = 0;
    uint32_t cache_type = 0;

    parse_args(argc, argv, serialize_type, count, queue_type, wait_type, cache_type);

    ccl::init();

    MPI_Init(nullptr, nullptr);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    atexit(mpi_finalize);

    if (size != 2) {
        std::cout << "This test requires excatly two ranks" << std::endl;
        exit(0);
    }

    sycl::property_list props{};
    if (queue_type) {
        props = { sycl::property::queue::in_order{} };
    }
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
    auto buf_send = sycl::malloc_device<int>(count, q);
    auto buf_recv = sycl::malloc_device<int>(count, q);

    sycl::buffer<int> check_buf(count);
    sycl::buffer<int> check_buf1(count);

    auto attr = ccl::create_operation_attr<ccl::pt2pt_attr>();
    std::string match_id{};
    if (cache_type) {
        match_id = "_len_" + to_string(count) + to_string(0);
        attr.set<ccl::operation_attr_id::match_id>(ccl::string_class(match_id));
        attr.set<ccl::operation_attr_id::to_cache>(true);
    }

    auto attr1 = ccl::create_operation_attr<ccl::pt2pt_attr>();
    if (serialize_type) {
        std::string match_id1{};
        if (cache_type) {
            match_id1 = "_len_" + to_string(count) + to_string(1);
            attr1.set<ccl::operation_attr_id::match_id>(ccl::string_class(match_id1));
            attr1.set<ccl::operation_attr_id::to_cache>(true);
        }
    }

    bool failed = false, failed1 = false;

    for (size_t i = 0; i < iter; i++) {
        if (rank == 0) {
            /* init the buffer */
            q.submit([&](auto& h) {
                h.parallel_for(count, [=](auto id) {
                    buf_send[id] = id + i;
                    if (serialize_type) {
                        buf_recv[id] = -1;
                    }
                });
            });

            auto send_event =
                ccl::send(buf_send, count, ccl::datatype::int32, 1, comm, stream, attr);
            if (wait_type) {
                send_event.wait();
            }

            if (serialize_type) {
                auto recv_event =
                    ccl::recv(buf_recv, count, ccl::datatype::int32, 1, comm, stream, attr1);
                if (wait_type) {
                    recv_event.wait();
                }
            }
        }
        else {
            /* init the buffer */
            q.submit([&](auto& h) {
                h.parallel_for(count, [=](auto id) {
                    if (serialize_type) {
                        buf_send[id] = id + i;
                        buf_recv[id] = -1;
                    }
                    else {
                        buf_recv[id] = -1;
                        buf_send[id] = buf_recv[i];
                    }
                });
            });

            auto buf = buf_recv;
            if (!serialize_type) {
                buf = buf_send;
            }

            auto recv_event = ccl::recv(buf, count, ccl::datatype::int32, 0, comm, stream, attr);
            if (wait_type) {
                recv_event.wait();
            }

            if (serialize_type) {
                auto send_event =
                    ccl::send(buf_send, count, ccl::datatype::int32, 0, comm, stream, attr1);
                if (wait_type) {
                    send_event.wait();
                }
            }
        }

        auto e = q.submit([&](auto& h) {
            sycl::accessor check_buf_acc(check_buf, h, sycl::write_only);
            sycl::accessor check_buf_acc1(check_buf1, h, sycl::write_only);
            h.parallel_for(count, [=](auto id) {
                if (buf_send[id] != static_cast<int>(id + i)) {
                    check_buf_acc[id] = -1;
                }
                if (serialize_type && (buf_recv[id] != static_cast<int>(id + i))) {
                    check_buf_acc1[id] = -1;
                }
            });
        });

        if (wait_type) {
            e.wait_and_throw();
        }

        {
            sycl::host_accessor check_buf_acc(check_buf, sycl::read_only);
            sycl::host_accessor check_buf_acc1(check_buf1, sycl::read_only);
            for (size_t j = 0; j < count; j++) {
                if (check_buf_acc[j] == -1) {
                    failed = true;
                    break;
                }
                if (serialize_type && (check_buf_acc1[j] == -1)) {
                    failed1 = true;
                    break;
                }
            }
        }

        if (failed || (failed1 && serialize_type)) {
            break;
        }
    }

    if (failed || (failed1 && serialize_type)) {
        std::cout << "FAILED\n";
    }
    else {
        std::cout << "PASSED\n";
    }

    sycl::free(buf_send, q);
    sycl::free(buf_recv, q);

    return 0;
}
