#pragma once

#include "coll/algorithms/utils/ze_ipc.hpp"

#define SIMD_ATOMIC    16
#define MAX_RANK       16
#define TRIPLE_BUFFER  3
#define SYNC_BYTE      (SIMD_ATOMIC * sizeof(int) * 2)
#define ALIGNMENT_BYTE 256

struct exchange_barrier_contents {
    // first 4-byte is file descriptor for drmbuf or gem object
    union {
        ze_ipc_mem_handle_t ipc_handle;
        int fd = -1;
    };
    size_t offset = 0;
    int pid = -1;
};

#define sysCheck(x) \
    if (x == -1) { \
        throw std::system_error(std::make_error_code(std::errc(errno))); \
    }

template <uint32_t max_rank = MAX_RANK, uint32_t max_buffer = 1024 /*KB*/>
class sycl_barrier {
public:
    sycl_barrier() {
        initialized = false;
        buffer_index = 0;
        size_per_buffer = 0;
    }

    int inited() {
        return initialized;
    }

    void init(sycl::queue& queue, ccl_comm* comm, uint32_t rank_in, uint32_t world_in) {
        rank = rank_in;
        world = world_in;
        // temporal buffer used for allreduce temporal use only.
        size_per_buffer = ALIGNMENT_BYTE;
        //int size_per_buffer_kernel = size_per_buffer;
        void* local_triple_buffer = sycl::malloc_device(size_per_buffer * TRIPLE_BUFFER, queue);

        // XXX: gain access to remote pointers
        auto e = queue.memset(local_triple_buffer, 0, size_per_buffer * TRIPLE_BUFFER);
        e.wait();
        exchange_peer_ipc_mem(queue, comm, local_triple_buffer);
        initialized = true;

        //dummy kernel to avoid hang. The hang happens when there is no dummy kernel and allreduce() is called right after init().
        e = queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(sycl::nd_range<1>({ 1 }, 1), [=](sycl::item<1> idx) {

            });
        });
        e.wait();
    }
    ccl::event barrier(sycl::queue& queue) {
        uint32_t temp_rank = rank;
        uint32_t temp_world = world;
        assert(this->initialized == true);
        void* temp_sync_buffer[max_rank];
        for (int i = 0; i < world; i++) {
            temp_sync_buffer[i] = sync_buffer[i];
        }
        int size_per_buffer_kernel = size_per_buffer;

        int buffer_index_kernel = buffer_index;
        buffer_index++;
        buffer_index %= TRIPLE_BUFFER;

        auto e = queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for<
                class BarrierKernel>(sycl::nd_range<1>({ 1 }, 1), [=](sycl::nd_item<1> idx2) {
                int* local_sync_ptr;
                local_sync_ptr = (int*)temp_sync_buffer
                    [temp_rank]; //the buffer might be located in remote GPU. But during the atomics, local L2 should be utilized.
                local_sync_ptr += (buffer_index_kernel * size_per_buffer_kernel / sizeof(int));

                uint32_t status0 = 1;
                for (uint32_t i = 0; i < temp_world; i++) {
                    int* sync_ptr;

                    sync_ptr = (int*)temp_sync_buffer
                        [i]; //the buffer might be located in remote GPU. But during the atomics, local L2 should be utilized.
                    sync_ptr += (buffer_index_kernel * size_per_buffer_kernel / sizeof(int));
                    sycl::atomic_ref<int,
                                     sycl::memory_order::relaxed,
                                     sycl::memory_scope::device,
                                     sycl::access::address_space::global_space>
                        atomic_p(sync_ptr[0]);
                    atomic_p += status0;
                    /////////////////////////////////////////////////////////////////////////////
                }

                //wait for completion of the atomic sync
                sycl::atomic_ref<int,
                                 sycl::memory_order::relaxed,
                                 sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>
                    atomic_p(local_sync_ptr[0]);
                uint32_t val = atomic_p.load();
                while (val != temp_world) {
                    val = atomic_p.load();
                }

                //reset the sync counter for the next allreduce session. Each rank reset's its own buffer
                int buffer_index_to_reset =
                    (buffer_index_kernel + TRIPLE_BUFFER - 1) % TRIPLE_BUFFER;
                local_sync_ptr = (int*)temp_sync_buffer
                    [temp_rank]; //the buffer might be located in remote GPU. But during the atomics, local L2 should be utilized.
                local_sync_ptr += (buffer_index_to_reset * size_per_buffer_kernel / sizeof(int));
                local_sync_ptr[0] = local_sync_ptr[1] = 0;
            });
        });

        return ccl::event::create_from_native(e);
    }
    void release(sycl::queue& queue) {
        // Clean up, close/put ipc handles, free memory, etc.
        auto l0_ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(queue.get_context());
        for (uint32_t i = 0; i < world; i++) {
            if (i != rank) {
                ZE_CALL(zeMemCloseIpcHandle, (l0_ctx, (char*)sync_buffer[i] - offsets[i]));
            }
        }

        sycl::free(sync_buffer[rank], queue);
        initialized = false;
    }

private:
    void exchange_peer_ipc_mem(sycl::queue& queue, ccl_comm* comm, void* ptr) {
        int use_drmfd =
            (ccl::global_data::env().sycl_ipc_exchange == ccl::ze::ipc_exchange_mode::drmfd);

        if (use_drmfd) {
            fd_init(comm, rank, world);
        }

        // Step 1: Get base address of the pointer
        sycl::context ctx = queue.get_context();
        auto l0_ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctx);

        void* base_addr;
        size_t base_size;
        ZE_CALL(zeMemGetAddressRange, (l0_ctx, ptr, &base_addr, &base_size));

        // Step 2: Get IPC mem handle from base address
        alignas(64) exchange_barrier_contents send_buf;
        alignas(64) exchange_barrier_contents recv_buf[world];

        // fill in the exchange info
        ZE_CALL(zeMemGetIpcHandle, (l0_ctx, base_addr, &send_buf.ipc_handle));
        send_buf.offset = (char*)ptr - (char*)base_addr;
        send_buf.pid = getpid();

        if (use_drmfd) {
            int handle;
            fd_to_handle(0, send_buf.fd, &handle);
            send_buf.fd = handle;
        }

        // Step 3: Exchange the handles and offsets
        memset(recv_buf, 0, sizeof(recv_buf));
        // Overkill if we don't really needs all peer's handles
#if 0
        MPI_Allgather(
            &send_buf, sizeof(send_buf), MPI_BYTE, recv_buf, sizeof(send_buf), MPI_BYTE, MPI_COMM_WORLD);
#else
        if (!(ccl::utils::allgather(comm->get_atl_comm(), &send_buf, recv_buf, sizeof(send_buf)))) {
            CCL_THROW("allreduce in exchange_peer_ipc_mem is failed");
        }
#endif

        for (int i = 0; i < world; i++) {
            // Step 4: Prepare pid file descriptor of next process
            auto* peer = recv_buf + i;
            if (use_drmfd) {
                int fd;
                handle_to_fd(0, peer->fd, &fd);
                peer->fd = fd;
            }
            else {
                auto pid_fd = syscall(__NR_pidfd_open, peer->pid, 0);
                sysCheck(pid_fd);
                //
                // Step 5: Duplicate GEM object handle to local process
                // and overwrite original file descriptor number
                //
                peer->fd = syscall(__NR_pidfd_getfd, pid_fd, peer->fd, 0);
                sysCheck(peer->fd);
            }

            // Step 6: Open IPC handle of remote peer
            auto l0_device =
                sycl::get_native<sycl::backend::ext_oneapi_level_zero>(queue.get_device());
            void* peer_base;

            ZE_CALL(
                zeMemOpenIpcHandle,
                (l0_ctx, l0_device, peer->ipc_handle, ZE_IPC_MEMORY_FLAG_BIAS_CACHED, &peer_base));
            sync_buffer[i] = (char*)peer_base + peer->offset;
            offsets[i] = peer->offset;
            ipc_handle[i] = send_buf.ipc_handle;
        }
    }

    bool initialized;
    void* sync_buffer[max_rank];
    size_t offsets[max_rank];
    ze_ipc_mem_handle_t ipc_handle[max_rank];
    int rank, world;
    int buffer_index;
    int size_per_buffer;
};
