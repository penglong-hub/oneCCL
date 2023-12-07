#pragma once

#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <system_error>

#include <sycl/sycl.hpp>
#include <ext/intel/esimd.hpp>

#if defined(CCL_ENABLE_ZE) || defined(CCL_ENABLE_SYCL)
#include "comm/comm_interface.hpp"
#endif //#if defined(CCL_ENABLE_ZE) || defined(CCL_ENABLE_SYCL)

#include "comm/comm.hpp"
#include "coll/algorithms/utils/ze_ipc.hpp"
#include "coll/coll_util.hpp"
#include "sched/entry/factory/entry_factory.hpp"
#include "ccl_api_functions_generators.hpp"
#include "common/global/global.hpp"
#include "common/api_wrapper/mpi_api_wrapper.hpp"

struct exchange_contents {
    // first 4-byte is file descriptor for drmbuf or gem object
    union {
        ze_ipc_mem_handle_t ipc_handle;
        int fd = -1;
    };
    size_t offset = 0;
    size_t size = 0;
    int pid = -1;
};

#define sysCheck(x) \
    if (x == -1) { \
        throw std::system_error(std::make_error_code(std::errc(errno))); \
    }

class timer {
public:
    virtual double get_us(uint32_t i) const = 0;
    virtual int size() const = 0;
};

template <uint32_t steps_per_instance = 1>
class gpu_timer : timer {
    std::array<sycl::event, steps_per_instance> v_events;

public:
    inline void record(uint32_t i, sycl::event e) {
        v_events[i] = e;
    }
    double get_us(uint32_t i) const {
        auto start =
            v_events[i].template get_profiling_info<sycl::info::event_profiling::command_start>();
        auto end =
            v_events[i].template get_profiling_info<sycl::info::event_profiling::command_end>();
        return (end - start) / 1000.0;
    }
    double get_start_us(uint32_t i) const {
        auto start =
            v_events[i].template get_profiling_info<sycl::info::event_profiling::command_start>();
        return start / 1000.0;
    }
    double get_end_us(uint32_t i) const {
        auto end =
            v_events[i].template get_profiling_info<sycl::info::event_profiling::command_end>();
        return end / 1000.0;
    }
    int size() const {
        return steps_per_instance;
    }
};

template <uint32_t steps_per_instance = 1>
class cpu_timer : timer {
    std::array<std::chrono::time_point<std::chrono::steady_clock>, steps_per_instance> v_start,
        v_end;

public:
    inline void start(uint32_t i) {
        v_start[i] = std::chrono::steady_clock::now();
    }
    inline void stop(uint32_t i) {
        v_end[i] = std::chrono::steady_clock::now();
    }
    double get_us(uint32_t i) const {
        using namespace std::chrono;
        return duration_cast<microseconds>(v_end[i] - v_start[i]).count();
    }
    int size() const {
        return steps_per_instance;
    }
};

/* implicit scaling */
static inline void split_size(size_t size, size_t sizes[2]) {
    /* calculate sizes */
    const size_t alignment = 64 * 1024;
    ;
    size_t mask = alignment - 1;
    size = (size + mask) & ~mask;
    size_t n = size >> 16;
    if (size < alignment) {
        sizes[0] = size;
        sizes[1] = 0;
    }
    else if (n % 2) {
        sizes[0] = (n + 1) / 2 * alignment;
        sizes[1] = size - sizes[0];
    }
    else {
        sizes[0] = n / 2 * alignment;
        sizes[1] = size - sizes[0];
    }
    assert(sizes[0]);
}

/* map two allocations into one contigous buffer */
static inline int mmapFunction(int nfds, int *fds, size_t size, void **ptr) {
    int mpl_err = 0;
    size_t split_sizes[2];

    if (nfds == 1) {
        *ptr = mmap(0, size, PROT_READ | PROT_WRITE, MAP_SHARED, fds[0], 0);
        if (*ptr == (void *)-1) {
            mpl_err = -1;
            perror("mmap device to host");
            printf("mmap failed fd: %d size: %ld\n", fds[0], size);
            goto fn_fail;
        }
    }
    else {
        split_size(size, split_sizes);
        void *buf = mmap(0, size, PROT_NONE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        if (buf == (void *)-1) {
            mpl_err = -1;
            perror("mmap");
            printf("mmapFunction failed when reserving whole size\n");
            goto fn_fail;
        }
        void *p =
            mmap(buf, split_sizes[0], PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fds[0], 0);
        if (p != buf) {
            mpl_err = -1;
            perror("mmap 1st tile");
            printf("mmapFunction failed when mapping first tile \n");
            goto fn_fail;
        }
        if (split_sizes[1]) {
            char *p2 = (char *)buf + split_sizes[0];
            p = mmap(p2, split_sizes[1], PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fds[1], 0);
            if (p != (void *)p2) {
                mpl_err = -1;
                perror("mmap 2nd tile");
                printf("mmapFunction failed when mapping second tile \n");
                goto fn_fail;
            }
        }
        *ptr = buf;
    }

fn_exit:
    return mpl_err;
fn_fail:
    *ptr = NULL;
    mpl_err = -1;
    goto fn_exit;
}

#define MPL_HAVE_X86INTRIN_H
#define MPL_HAVE_MM512_STOREU_SI512

#ifdef MPL_HAVE_X86INTRIN_H
/* must come before mpl_trmem.h */
#include <x86intrin.h>
#endif

static inline int gpu_fast_memcpy(char *d, const char *s, size_t size) {
    int mpl_err = 0;
    size_t n = size;

#if defined(MPL_HAVE_MM512_STOREU_SI512)
    while (n >= 64) {
        _mm512_storeu_si512((__m512i *)d, _mm512_loadu_si512((__m512i const *)s));
        d += 64;
        s += 64;
        n -= 64;
    }
    if (n & 32) {
        _mm256_storeu_si256((__m256i *)d, _mm256_loadu_si256((__m256i const *)s));
        d += 32;
        s += 32;
        n -= 32;
    }
#elif defined(MPL_HAVE_MM256_STOREU_SI256)
    while (n >= 32) {
        _mm256_storeu_si256((__m256i *)d, _mm256_loadu_si256((__m256i const *)s));
        d += 32;
        s += 32;
        n -= 32;
    }
#else
    goto fallback;
#endif
    if (n & 16) {
        _mm_storeu_si128((__m128i *)d, _mm_loadu_si128((__m128i const *)s));
        d += 16;
        s += 16;
        n -= 16;
    }
    if (n & 8) {
        *(int64_t *)d = *(int64_t *)s;
        d += 8;
        s += 8;
        n -= 8;
    }
    if (n & 4) {
        *(int *)d = *(int *)s;
        d += 4;
        s += 4;
        n -= 4;
    }
    if (n & 2) {
        *(int16_t *)d = *(int16_t *)s;
        d += 2;
        s += 2;
        n -= 2;
    }
    if (n == 1) {
        *(char *)d = *(char *)s;
    }
#if defined(MPL_HAVE_MM256_STOREU_SI256)
    _mm_sfence();
#endif
    goto fn_exit;

#if !defined(MPL_HAVE_MM512_STOREU_SI512)
fallback:
    memcpy(d, s, n);
#endif

fn_exit:
    return mpl_err;
}

template <typename data_type>
struct sycl_coll_base {
public:
    sycl_coll_base() {
        initialized = false;
        sched = NULL;
    }

    inline int inited() {
        return initialized;
    }

protected:
    void exchange_peer_ipc_mem(sycl::queue &queue,
                               ccl_comm *comm,
                               ccl_stream *stream,
                               void *send_ptr,
                               void *recv_ptr,
                               int rank,
                               int world,
                               int data_size_per_buffer,
                               void **send_buffers,
                               void **sync_buffer,
                               size_t *offsets,
                               ze_ipc_mem_handle_t *ipc_handle,
                               void **recv_buffers,
                               void **mmap_buffers = NULL,
                               bool use_standalone = false) {
        if (use_standalone) {
            int use_drmfd =
                (ccl::global_data::env().sycl_ipc_exchange == ccl::ze::ipc_exchange_mode::drmfd);

            if (use_drmfd) {
                fd_init(comm, rank, world);
            }

            // Step 1: Get base address of the pointer
            sycl::context ctx = queue.get_context();
            auto l0_ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctx);

            void *base_addr;
            size_t base_size;
            ZE_CALL(zeMemGetAddressRange, (l0_ctx, send_ptr, &base_addr, &base_size));

            // Step 2: Get IPC mem handle from base address
            alignas(64) exchange_contents send_buf;
            alignas(64) exchange_contents recv_buf[world];

            // fill in the exchange info
            ZE_CALL(zeMemGetIpcHandle, (l0_ctx, base_addr, &send_buf.ipc_handle));
            send_buf.offset = (char *)send_ptr - (char *)base_addr;
            send_buf.pid = getpid();
            send_buf.size = base_size;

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
            if (!(ccl::utils::allgather(
                    comm->get_atl_comm(), &send_buf, recv_buf, sizeof(send_buf)))) {
                CCL_THROW("allgather in exchange_peer_ipc_mem is failed");
            }
#endif

            for (int i = 0; i < world; i++) {
                // Step 4: Prepare pid file descriptor of next process
                auto *peer = recv_buf + i;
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
                void *peer_base;

                ZE_CALL(zeMemOpenIpcHandle,
                        (l0_ctx,
                         l0_device,
                         peer->ipc_handle,
                         ZE_IPC_MEMORY_FLAG_BIAS_CACHED,
                         &peer_base));
                send_buffers[i] = (char *)peer_base + peer->offset;
                if (mmap_buffers) {
                    void *mptr;
                    mmapFunction(1, &peer->fd, peer->size, &mptr);
                    mmap_buffers[i] = (char *)mptr + peer->offset;
                }
                if (sync_buffer)
                    sync_buffer[i] = (char *)peer_base + peer->offset + data_size_per_buffer;
                if (offsets)
                    offsets[i] = peer->offset;
                if (ipc_handle)
                    ipc_handle[i] = send_buf.ipc_handle;
            }

            if (recv_ptr) {
                if (send_ptr != recv_ptr) {
                    void *buf_ptr;
                    size_t buf_size;
                    ZE_CALL(zeMemGetAddressRange, (l0_ctx, recv_ptr, &buf_ptr, &buf_size));

                    // Step 2: Get IPC mem handle from base address
                    alignas(64) exchange_contents send_buffer;
                    alignas(64) exchange_contents recv_buffer[world];

                    // fill in the exchange info
                    ZE_CALL(zeMemGetIpcHandle, (l0_ctx, buf_ptr, &send_buffer.ipc_handle));
                    send_buffer.offset = (char *)recv_ptr - (char *)buf_ptr;
                    send_buffer.pid = getpid();

                    if (use_drmfd) {
                        int handle;
                        fd_to_handle(0, send_buffer.fd, &handle);
                        send_buffer.fd = handle;
                    }

                    // Step 3: Exchange the handles and offsets
                    memset(recv_buffer, 0, sizeof(recv_buffer));
                    // Overkill if we don't really needs all peer's handles
#if 0
                MPI_Allgather(
                    &send_buffer, sizeof(send_buffer), MPI_BYTE, recv_buffer, sizeof(send_buffer), MPI_BYTE, MPI_COMM_WORLD);
#else
                    if (!(ccl::utils::allgather(comm->get_atl_comm(),
                                                &send_buffer,
                                                recv_buffer,
                                                sizeof(send_buffer)))) {
                        CCL_THROW("allgather in exchange_peer_ipc_mem is failed");
                    }
#endif

                    for (int i = 0; i < world; i++) {
                        // Step 4: Prepare pid file descriptor of next process
                        auto *peer = recv_buffer + i;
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
                        auto l0_device = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(
                            queue.get_device());
                        void *peer_base;

                        ZE_CALL(zeMemOpenIpcHandle,
                                (l0_ctx,
                                 l0_device,
                                 peer->ipc_handle,
                                 ZE_IPC_MEMORY_FLAG_BIAS_CACHED,
                                 &peer_base));
                        recv_buffers[i] = (char *)peer_base + peer->offset;
                    }
                }
                else {
                    for (int i = 0; i < world; i++) {
                        recv_buffers[i] = send_buffers[i];
                    }
                }
            }
        }
        else { // use infrastructure
            /* 10us to create a sched
        * 6-14us to create exchange_entry
        * 80-128us  to call update
        * 10us to fill buffers
        * 20-30us to free */
            //cpu_timer<1> ctimer;

            //ctimer.start(0);
            ccl_comm *node_comm = comm->get_node_comm().get();
            std::vector<ze_handle_exchange_entry::mem_desc_t> in_buffers;

            in_buffers = {
                { send_ptr, ccl::ze::ipc_mem_type::memory },
            };
            if (recv_ptr && send_ptr != recv_ptr) {
                in_buffers.push_back({ recv_ptr, ccl::ze::ipc_mem_type::memory });
            }

            if (!sched) {
                ccl_coll_param param{};
                param.comm = comm;
                param.stream = stream;
                ccl_coll_attr attr{};
                sched = ccl_sched::create(param, attr);
            }

            ccl::utils::pt2pt_handle_exchange_info info = {};
            int skip_rank = ccl_comm::invalid_rank;
            //ctimer.stop(0);
            //printf("HERE 1 %f\n", ctimer.get_us(0));
            //ctimer.start(0);
            ze_handle_exchange_entry *exchange_entry =
                new ze_handle_exchange_entry(sched, node_comm, in_buffers, skip_rank, info);
            //ctimer.stop(0);
            //printf("HERE 2 %f\n", ctimer.get_us(0));
            //ctimer.start(0);
            exchange_entry->update(); //    128us
            //ctimer.stop(0);
            //printf("HERE 3 %f\n", ctimer.get_us(0));

            //ctimer.start(0);
            size_t send_buf_idx = 0;
            std::vector<ccl_buffer> peer_send_bufs(world - 1);
            for (int i = 0; i < world - 1; i++) {
                int peer_rank = (rank + i + 1) % world;
                sched->get_memory().handle_manager.get(
                    peer_rank, send_buf_idx, peer_send_bufs[i], node_comm);
                send_buffers[peer_rank] = peer_send_bufs[i].get_ptr();
                CCL_THROW_IF_NOT(send_buffers[peer_rank], "null IPC buffer is received");
            }
            send_buffers[rank] = send_ptr;
            if (sync_buffer) {
                for (int i = 0; i < world; i++) {
                    sync_buffer[i] = (char *)send_buffers[i] + data_size_per_buffer;
                }
            }
            if (recv_ptr) {
                if (send_ptr != recv_ptr) {
                    size_t recv_buf_idx = 1;
                    std::vector<ccl_buffer> peer_recv_bufs(world - 1);
                    for (int i = 0; i < world - 1; i++) {
                        int peer_rank = (rank + i + 1) % world;
                        sched->get_memory().handle_manager.get(
                            peer_rank, recv_buf_idx, peer_recv_bufs[i], node_comm);
                        recv_buffers[peer_rank] = peer_recv_bufs[i].get_ptr();
                        CCL_THROW_IF_NOT(recv_buffers[peer_rank], "null IPC buffer is received");
                    }
                    recv_buffers[rank] = recv_ptr;
                }
                else {
                    for (int i = 0; i < world; i++) {
                        recv_buffers[i] = send_buffers[i];
                    }
                }
            }
            //ctimer.stop(0);
            //printf("HERE 4 %f\n", ctimer.get_us(0));

            //ctimer.start(0);
            delete exchange_entry;
            // free sched
            //delete sched;
            sched->clear_memory();
            //ctimer.stop(0);
            //printf("HERE 5 %f\n", ctimer.get_us(0));
        }
    }

    bool initialized;
    ccl_sched *sched;
};
