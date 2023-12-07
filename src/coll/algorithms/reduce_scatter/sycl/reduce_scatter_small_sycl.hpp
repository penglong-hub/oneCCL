#pragma once

#include "coll/algorithms/utils/sycl_coll_base.hpp"

#define SIMD_MAX                       256
#define SIMD                           (SIMD_MAX / sizeof(data_type))
#define SIMD_ATOMIC                    16
#define MAX_RANK                       16
#define UNROLL_SIZE                    1
#define TRIPLE_BUFFER                  3
#define SYNC_BYTE                      (SIMD_ATOMIC * sizeof(int) * 2)
#define ALIGNMENT_BYTE                 256
#define EU_COUNT                       512
#define THREADS_PER_EU                 8
#define MAX_THREAD                     (EU_COUNT * THREADS_PER_EU)
#define MAX_COUNT                      (SIMD * UNROLL_SIZE * kernel_inner_loop * MAX_THREAD)
#define LOOP_COUNT_LIMIT               (1000000)
#define DEBUG_DATA_SIZE                16
#define DEBUG_THREAD_COUNT             2
#define DEBUG_DUMP_TO_DEDICATED_OFFSET 1
#define DEBUG                          0
#define TEST_REP                       50
#define INIT_SIZE                      64
#define INIT_COUNT                     1
#define SIMD_INIT                      (INIT_SIZE * INIT_COUNT)
#define SMALLEST_NORM_FP16             0.00006103515625

const int kernel_inner_loop = 4;

template <typename dtype>
class Reduce_scatter_small_kernel;
template <typename dtype>
class Reduce_scatter_small_kernel_scalar;

template <typename data_type, uint32_t max_rank = MAX_RANK, uint32_t max_buffer = 1024 /*KB*/>
class sycl_reduce_scatter_small : public sycl_coll_base<data_type> {
public:
    sycl_reduce_scatter_small() : sycl_coll_base<data_type>() {
        buffer_index = 0;
        size_per_buffer = 0;
    }

    void init(sycl::queue &queue,
              ccl_comm *comm,
              ccl_stream *stream,
              uint32_t rank_in,
              uint32_t world_in) {
        using namespace __ESIMD_NS;
        using namespace __ESIMD_ENS;

        rank = rank_in;
        world = world_in;
        // temporal buffer used for allreduce temporal use only.
        data_size_per_buffer = ((MAX_COUNT + SIMD * UNROLL_SIZE * kernel_inner_loop - 1) /
                                (SIMD * UNROLL_SIZE * kernel_inner_loop)) *
                               SIMD * UNROLL_SIZE * kernel_inner_loop;
        data_size_per_buffer =
            ((data_size_per_buffer * sizeof(data_type) + ALIGNMENT_BYTE - 1) / ALIGNMENT_BYTE) *
            ALIGNMENT_BYTE / sizeof(data_type); //aligned size
        size_per_buffer = data_size_per_buffer * sizeof(data_type) + SYNC_BYTE;
        void *local_triple_buffer = sycl::malloc_device(size_per_buffer * TRIPLE_BUFFER, queue);

        auto e = queue.memset(local_triple_buffer, 0, size_per_buffer * TRIPLE_BUFFER);
        e.wait();
        this->exchange_peer_ipc_mem(queue,
                                    comm,
                                    stream,
                                    local_triple_buffer,
                                    NULL,
                                    rank,
                                    world,
                                    data_size_per_buffer * sizeof(data_type),
                                    (void **)buffers,
                                    (void **)sync_buffer,
                                    offsets,
                                    ipc_handle,
                                    NULL);
        this->initialized = true;
    }
    ccl::event reduce_scatter(sycl::queue &queue,
                              const void *send_buf,
                              void *out_buffer,
                              uint32_t recv_size,
                              bool &done) {
        using namespace __ESIMD_NS;
        using namespace __ESIMD_ENS;

        sycl::event e;
        uint32_t temp_rank = rank;
        uint32_t temp_world = world;

        assert(this->initialized == true);

        uint32_t total_count = recv_size * world;
        if (total_count > MAX_COUNT) {
            done = false;
            return ccl::event::create_from_native(e);
        }

        if (ccl::global_data::env().enable_gdrcopy && recv_size * sizeof(data_type) <= 512 &&
            (std::is_integral_v<data_type> || std::is_floating_point_v<data_type>)) {
            e = reduce_scatter_mmap(queue, send_buf, out_buffer, recv_size, done);
            return ccl::event::create_from_native(e);
        }

        done = true;

        void *temp_buffer[max_rank];
        for (int i = 0; i < world; i++) {
            temp_buffer[i] = buffers[i];
        }
        void *temp_sync_buffer[max_rank];
        for (int i = 0; i < world; i++) {
            temp_sync_buffer[i] = sync_buffer[i];
        }

        int size_per_buffer_kernel = size_per_buffer;

        int scalar = 0;
        if (total_count <= 1024) {
            scalar = 1;
        }

        int buffer_index_kernel = buffer_index;
        buffer_index++;
        buffer_index %= 3;

        if (scalar) {
            int wg_size = 16;
            uint32_t total_threads_needed = total_count;
            uint32_t total_threads_dispatched =
                (total_threads_needed + wg_size - 1) / wg_size * wg_size;
            uint32_t total_wg_count = total_threads_dispatched / wg_size;
            uint32_t total_threads_needed_for_reduce = recv_size;

            e = queue.submit([&](sycl::handler &cgh) {
                cgh.parallel_for<Reduce_scatter_small_kernel_scalar<data_type>>(
                    sycl::nd_range<1>({ total_threads_dispatched }, wg_size),
                    [=](sycl::nd_item<1> idx2) {
                        //slm_init(1024);
                        uint32_t idx = idx2.get_global_id();

                        //ESIMD kernel
                        int *local_sync_ptr;

                        //use the temp buffer for the current rank to copy the data to.
                        int *local_temp_ptr = (int *)temp_buffer[temp_rank];
                        local_temp_ptr +=
                            (buffer_index_kernel * size_per_buffer_kernel /
                             sizeof(int)); //point to the correct buffer inside the triple buffer

                        //process the input only if the thread is useful
                        if (idx < total_threads_needed) {
                            *((data_type *)local_temp_ptr + idx) = *((data_type *)send_buf + idx);
                        }

                        //since each threads are copying small chunks of data to temp buffer, all the threads needs to sync globally using atomics within this rank

                        //sync locally within local GPU first.
                        local_sync_ptr = (int *)temp_sync_buffer
                            [temp_rank]; //the buffer might be located in remote GPU. But during the atomics, local L2 should be utilized.
                        local_sync_ptr +=
                            (buffer_index_kernel * size_per_buffer_kernel / sizeof(int));

                        //if there are more than 1 threads required per rank, then do the local sync within the rank first.
                        if (total_threads_needed > 1) {
                            //do local sync in two steps. First using TG barrier. Then global L3 atomics.
                            uint32_t local_tid = idx2.get_local_linear_id();

                            if (local_tid == 0) {
                                sycl::atomic_ref<int,
                                                 sycl::memory_order::relaxed,
                                                 sycl::memory_scope::device,
                                                 sycl::access::address_space::global_space>
                                    atomic_p(local_sync_ptr[0]);
                                atomic_p += 1;

                                //wait for all the local TG to sync. Then sync the other remote GPUs
                                uint32_t val = atomic_p.load();
                                while (val != total_wg_count) {
                                    val = atomic_p.load();
                                }
                            }
                            idx2.barrier();
                        }

                        //once the local level sync is done, atomically write its counter to other remote gpus' atomic counter
                        if (total_threads_dispatched >= temp_world) {
                            if (idx < temp_world) {
                                uint32_t status0 = total_threads_needed;
                                int *sync_ptr = (int *)temp_sync_buffer[idx];
                                sync_ptr +=
                                    (buffer_index_kernel * size_per_buffer_kernel / sizeof(int));
                                sycl::atomic_ref<int,
                                                 sycl::memory_order::relaxed,
                                                 sycl::memory_scope::device,
                                                 sycl::access::address_space::global_space>
                                    atomic_p(sync_ptr[1]);
                                atomic_p += status0;
                            }
                        }
                        else if (
                            idx ==
                            0) //one thread in the local gpu notifies the remote gpu of its status.
                        {
                            uint32_t status0 = total_threads_needed;
                            for (uint32_t i = 0; i < temp_world; i++) {
                                int *sync_ptr;
                                sync_ptr = (int *)temp_sync_buffer
                                    [i]; //the buffer might be located in remote GPU. But during the atomics, local L2 should be utilized.
                                sync_ptr +=
                                    (buffer_index_kernel * size_per_buffer_kernel / sizeof(int));
                                sycl::atomic_ref<int,
                                                 sycl::memory_order::relaxed,
                                                 sycl::memory_scope::device,
                                                 sycl::access::address_space::global_space>
                                    atomic_p(sync_ptr[1]);
                                atomic_p += status0;
                            }
                        }

                        //once the local sync is done, retire useless threads
                        if (idx >= total_threads_needed)
                            return;

                        //once all the local TGs are sync, do fence so that other GPU can see.
                        //lsc_fence<lsc_memory_kind::untyped_global, lsc_fence_op::none, lsc_scope::gpus>();

                        //wait for completion of the atomic sync
                        sycl::atomic_ref<int,
                                         sycl::memory_order::relaxed,
                                         sycl::memory_scope::device,
                                         sycl::access::address_space::global_space>
                            atomic_p(local_sync_ptr[1]);
                        uint32_t val = atomic_p.load();
                        while (val != total_threads_needed * temp_world) {
                            val = atomic_p.load();
                        }

                        //reset the sync counter for the next allreduce session. Each rank reset's its own buffer
                        if (idx ==
                            0) //one thread in the local gpu notifies the remote gpu of its status.
                        {
                            int buffer_index_to_reset = (buffer_index_kernel + 2) % 3;
                            local_sync_ptr = (int *)temp_sync_buffer
                                [temp_rank]; //the buffer might be located in remote GPU. But during the atomics, local L2 should be utilized.
                            local_sync_ptr +=
                                (buffer_index_to_reset * size_per_buffer_kernel / sizeof(int));
                            local_sync_ptr[0] = local_sync_ptr[1] = 0;
                        }

                        //at this point, all the threads are done copying data from input buffer to temp buffer.
                        if (idx >= total_threads_needed_for_reduce) {
                            return;
                        }

                        data_type result;
                        uint32_t send_offset = temp_rank * recv_size + idx;

                        if (temp_world == 4) {
                            data_type *peer_ptr0 =
                                (data_type *)(((int *)temp_buffer[0]) +
                                              (buffer_index_kernel * size_per_buffer_kernel /
                                               sizeof(int))) +
                                send_offset;
                            data_type *peer_ptr1 =
                                (data_type *)(((int *)temp_buffer[1]) +
                                              (buffer_index_kernel * size_per_buffer_kernel /
                                               sizeof(int))) +
                                send_offset;
                            data_type *peer_ptr2 =
                                (data_type *)(((int *)temp_buffer[2]) +
                                              (buffer_index_kernel * size_per_buffer_kernel /
                                               sizeof(int))) +
                                send_offset;
                            data_type *peer_ptr3 =
                                (data_type *)(((int *)temp_buffer[3]) +
                                              (buffer_index_kernel * size_per_buffer_kernel /
                                               sizeof(int))) +
                                send_offset;
                            //do the actual reduction
                            result = *peer_ptr0;
                            result += *peer_ptr1;
                            result += *peer_ptr2;
                            result += *peer_ptr3;
                        }
                        else if (temp_world == 8) {
                            data_type *peer_ptr0 =
                                (data_type *)(((int *)temp_buffer[0]) +
                                              (buffer_index_kernel * size_per_buffer_kernel /
                                               sizeof(int))) +
                                send_offset;
                            data_type *peer_ptr1 =
                                (data_type *)(((int *)temp_buffer[1]) +
                                              (buffer_index_kernel * size_per_buffer_kernel /
                                               sizeof(int))) +
                                send_offset;
                            data_type *peer_ptr2 =
                                (data_type *)(((int *)temp_buffer[2]) +
                                              (buffer_index_kernel * size_per_buffer_kernel /
                                               sizeof(int))) +
                                send_offset;
                            data_type *peer_ptr3 =
                                (data_type *)(((int *)temp_buffer[3]) +
                                              (buffer_index_kernel * size_per_buffer_kernel /
                                               sizeof(int))) +
                                send_offset;
                            data_type *peer_ptr4 =
                                (data_type *)(((int *)temp_buffer[4]) +
                                              (buffer_index_kernel * size_per_buffer_kernel /
                                               sizeof(int))) +
                                send_offset;
                            data_type *peer_ptr5 =
                                (data_type *)(((int *)temp_buffer[5]) +
                                              (buffer_index_kernel * size_per_buffer_kernel /
                                               sizeof(int))) +
                                send_offset;
                            data_type *peer_ptr6 =
                                (data_type *)(((int *)temp_buffer[6]) +
                                              (buffer_index_kernel * size_per_buffer_kernel /
                                               sizeof(int))) +
                                send_offset;
                            data_type *peer_ptr7 =
                                (data_type *)(((int *)temp_buffer[7]) +
                                              (buffer_index_kernel * size_per_buffer_kernel /
                                               sizeof(int))) +
                                send_offset;
                            //do the actual reduction
                            result = *peer_ptr0;
                            result += *peer_ptr1;
                            result += *peer_ptr2;
                            result += *peer_ptr3;
                            result += *peer_ptr4;
                            result += *peer_ptr5;
                            result += *peer_ptr6;
                            result += *peer_ptr7;
                        }
                        else if (temp_world == 16) {
                            data_type *peer_ptr0 =
                                (data_type *)(((int *)temp_buffer[0]) +
                                              (buffer_index_kernel * size_per_buffer_kernel /
                                               sizeof(int))) +
                                send_offset;
                            data_type *peer_ptr1 =
                                (data_type *)(((int *)temp_buffer[1]) +
                                              (buffer_index_kernel * size_per_buffer_kernel /
                                               sizeof(int))) +
                                send_offset;
                            data_type *peer_ptr2 =
                                (data_type *)(((int *)temp_buffer[2]) +
                                              (buffer_index_kernel * size_per_buffer_kernel /
                                               sizeof(int))) +
                                send_offset;
                            data_type *peer_ptr3 =
                                (data_type *)(((int *)temp_buffer[3]) +
                                              (buffer_index_kernel * size_per_buffer_kernel /
                                               sizeof(int))) +
                                send_offset;
                            data_type *peer_ptr4 =
                                (data_type *)(((int *)temp_buffer[4]) +
                                              (buffer_index_kernel * size_per_buffer_kernel /
                                               sizeof(int))) +
                                send_offset;
                            data_type *peer_ptr5 =
                                (data_type *)(((int *)temp_buffer[5]) +
                                              (buffer_index_kernel * size_per_buffer_kernel /
                                               sizeof(int))) +
                                send_offset;
                            data_type *peer_ptr6 =
                                (data_type *)(((int *)temp_buffer[6]) +
                                              (buffer_index_kernel * size_per_buffer_kernel /
                                               sizeof(int))) +
                                send_offset;
                            data_type *peer_ptr7 =
                                (data_type *)(((int *)temp_buffer[7]) +
                                              (buffer_index_kernel * size_per_buffer_kernel /
                                               sizeof(int))) +
                                send_offset;
                            data_type *peer_ptr8 =
                                (data_type *)(((int *)temp_buffer[8]) +
                                              (buffer_index_kernel * size_per_buffer_kernel /
                                               sizeof(int))) +
                                send_offset;
                            data_type *peer_ptr9 =
                                (data_type *)(((int *)temp_buffer[9]) +
                                              (buffer_index_kernel * size_per_buffer_kernel /
                                               sizeof(int))) +
                                send_offset;
                            data_type *peer_ptr10 =
                                (data_type *)(((int *)temp_buffer[10]) +
                                              (buffer_index_kernel * size_per_buffer_kernel /
                                               sizeof(int))) +
                                send_offset;
                            data_type *peer_ptr11 =
                                (data_type *)(((int *)temp_buffer[11]) +
                                              (buffer_index_kernel * size_per_buffer_kernel /
                                               sizeof(int))) +
                                send_offset;
                            data_type *peer_ptr12 =
                                (data_type *)(((int *)temp_buffer[12]) +
                                              (buffer_index_kernel * size_per_buffer_kernel /
                                               sizeof(int))) +
                                send_offset;
                            data_type *peer_ptr13 =
                                (data_type *)(((int *)temp_buffer[13]) +
                                              (buffer_index_kernel * size_per_buffer_kernel /
                                               sizeof(int))) +
                                send_offset;
                            data_type *peer_ptr14 =
                                (data_type *)(((int *)temp_buffer[14]) +
                                              (buffer_index_kernel * size_per_buffer_kernel /
                                               sizeof(int))) +
                                send_offset;
                            data_type *peer_ptr15 =
                                (data_type *)(((int *)temp_buffer[15]) +
                                              (buffer_index_kernel * size_per_buffer_kernel /
                                               sizeof(int))) +
                                send_offset;
                            //do the actual reduction
                            result = *peer_ptr0;
                            result += *peer_ptr1;
                            result += *peer_ptr2;
                            result += *peer_ptr3;
                            result += *peer_ptr4;
                            result += *peer_ptr5;
                            result += *peer_ptr6;
                            result += *peer_ptr7;
                            result += *peer_ptr8;
                            result += *peer_ptr9;
                            result += *peer_ptr10;
                            result += *peer_ptr11;
                            result += *peer_ptr12;
                            result += *peer_ptr13;
                            result += *peer_ptr14;
                            result += *peer_ptr15;
                        }
                        else {
                            result = 0;
                            //#pragma unroll
                            for (uint32_t j = 0; j < temp_world; j++) {
                                data_type *peer_ptr =
                                    (data_type *)(((int *)temp_buffer[j]) +
                                                  (buffer_index_kernel * size_per_buffer_kernel /
                                                   sizeof(int))) +
                                    send_offset;
                                result += *peer_ptr;
                            }
                        }
                        //write out the results
                        *((data_type *)out_buffer + idx) = result;
                    });
            });
        }
        else {
            uint32_t total_threads_needed =
                (total_count + SIMD * UNROLL_SIZE * kernel_inner_loop - 1) /
                (SIMD * UNROLL_SIZE * kernel_inner_loop); //ceiling
            int wg_size = 16;
            uint32_t total_threads_dispatched =
                (total_threads_needed + wg_size - 1) / wg_size * wg_size;
            uint32_t total_wg_count = total_threads_dispatched / wg_size;

            uint32_t total_threads_needed_for_reduce =
                (recv_size + SIMD * UNROLL_SIZE * kernel_inner_loop - 1) /
                (SIMD * UNROLL_SIZE * kernel_inner_loop); //ceiling

            e = queue
                    .submit(
                        [&](sycl::handler &cgh) {
                            cgh
                                .parallel_for<Reduce_scatter_small_kernel<data_type>>(sycl::nd_range<
                                                                                          1>(
                                                                                          { total_threads_dispatched },
                                                                                          wg_size),
                                                                                      [=](sycl::nd_item<
                                                                                          1> idx2)
                                                                                          SYCL_ESIMD_KERNEL {
                                                                                              uint32_t idx =
                                                                                                  idx2.get_global_id();

                                                                                              //ESIMD kernel
                                                                                              uint32_t offset =
                                                                                                  idx *
                                                                                                  SIMD *
                                                                                                  UNROLL_SIZE *
                                                                                                  kernel_inner_loop;
                                                                                              simd<
                                                                                                  data_type,
                                                                                                  max_rank *
                                                                                                      SIMD *
                                                                                                      UNROLL_SIZE>
                                                                                                  buffer; //64 registers
                                                                                              simd<
                                                                                                  data_type,
                                                                                                  SIMD *
                                                                                                      UNROLL_SIZE>
                                                                                                  buffer_small;
                                                                                              simd<
                                                                                                  ushort,
                                                                                                  SIMD_ATOMIC>
                                                                                                  ramp;
                                                                                              simd_mask<
                                                                                                  SIMD_ATOMIC>
                                                                                                  pred;
                                                                                              simd<
                                                                                                  int,
                                                                                                  SIMD_ATOMIC>
                                                                                                  status0;
                                                                                              int *
                                                                                                  local_sync_ptr;

                    //to do:
                    //O3 compiler optimization: not much difference after the change.
                    //tune the fence: good perf improvements
                    //tune the cacheability for each IO message: no noticeable improvement
                    //tune the thread size: not much improvements
                    //tune the polling freq

#pragma unroll
                                                                                              for (
                                                                                                  uint32_t
                                                                                                      i = 0;
                                                                                                  i <
                                                                                                  SIMD_ATOMIC;
                                                                                                  i++) {
                                                                                                  ramp[i] =
                                                                                                      i *
                                                                                                      sizeof(
                                                                                                          int);
                                                                                              }

                                                                                              //process the input only if the thread is useful
                                                                                              if (idx <
                                                                                                  total_threads_needed) {
                                                                                                  //do copy from input buffer to temp buffer.
                                                                                                  for (
                                                                                                      int i =
                                                                                                          0;
                                                                                                      i <
                                                                                                      kernel_inner_loop;
                                                                                                      i++) {
                                                                                                      if (offset +
                                                                                                              i * SIMD *
                                                                                                                  UNROLL_SIZE >
                                                                                                          total_count)
                                                                                                          break;
#pragma unroll
                                                                                                      for (
                                                                                                          int unroll_i =
                                                                                                              0;
                                                                                                          unroll_i <
                                                                                                          UNROLL_SIZE;
                                                                                                          unroll_i++) {
                                                                                                          buffer_small
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                  SIMD) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      cached,
                                                                                                                  cache_hint::
                                                                                                                      cached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      send_buf +
                                                                                                                  offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                      }

                                                                                                      //use the temp buffer for the current rank to copy the data to.
                                                                                                      data_type *local_temp_ptr =
                                                                                                          (data_type
                                                                                                               *)temp_buffer
                                                                                                              [temp_rank];
                                                                                                      local_temp_ptr +=
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               data_type)); //point to the correct buffer inside the triple buffer

#pragma unroll
                                                                                                      for (
                                                                                                          int unroll_i =
                                                                                                              0;
                                                                                                          unroll_i <
                                                                                                          UNROLL_SIZE;
                                                                                                          unroll_i++) {
                                                                                                          lsc_block_store<
                                                                                                              data_type,
                                                                                                              SIMD,
                                                                                                              lsc_data_size::
                                                                                                                  default_size,
                                                                                                              cache_hint::
                                                                                                                  uncached,
                                                                                                              cache_hint::
                                                                                                                  uncached>(
                                                                                                              (data_type
                                                                                                                   *)local_temp_ptr +
                                                                                                                  offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE,
                                                                                                              buffer_small
                                                                                                                  .template select<
                                                                                                                      SIMD,
                                                                                                                      1>(
                                                                                                                      unroll_i *
                                                                                                                      SIMD));
                                                                                                      }
                                                                                                  }
                                                                                                  //lsc_fence<lsc_memory_kind::untyped_global, lsc_fence_op::none, lsc_scope::gpus>();

                                                                                                  //since each threads are copying small chunks of data to temp buffer, all the threads needs to sync globally using atomics within this rank
                                                                                              }

                                                                                              //sync locally within local GPU first.
                                                                                              local_sync_ptr =
                                                                                                  (int *)temp_sync_buffer
                                                                                                      [temp_rank]; //the buffer might be located in remote GPU. But during the atomics, local L2 should be utilized.
                                                                                              local_sync_ptr +=
                                                                                                  (buffer_index_kernel *
                                                                                                   size_per_buffer_kernel /
                                                                                                   sizeof(
                                                                                                       int));

#if 1
                                                                                              //if there are more than 1 threads required per rank, then do the local sync within the rank first.
                                                                                              if (total_threads_needed >
                                                                                                  1) {
                                                                                                  //do local sync in two steps. First using TG barrier. Then global L3 atomics.
                                                                                                  uint32_t local_tid =
                                                                                                      idx2.get_local_linear_id();

                                                                                                  pred =
                                                                                                      false;
                                                                                                  pred[0] =
                                                                                                      true;
                                                                                                  if (local_tid ==
                                                                                                      0) {
                                                                                                      status0 = lsc_atomic_update<
                                                                                                          atomic_op::
                                                                                                              inc,
                                                                                                          int,
                                                                                                          SIMD_ATOMIC,
                                                                                                          lsc_data_size::
                                                                                                              default_size,
                                                                                                          cache_hint::
                                                                                                              none,
                                                                                                          cache_hint::
                                                                                                              none>(
                                                                                                          local_sync_ptr,
                                                                                                          ramp,
                                                                                                          pred);
                                                                                                      //wait for all the local TG to sync. Then sync the other remote GPUs
                                                                                                      while (
                                                                                                          status0
                                                                                                              [0] !=
                                                                                                          total_wg_count) {
                                                                                                          status0 = lsc_atomic_update<
                                                                                                              atomic_op::
                                                                                                                  load,
                                                                                                              int,
                                                                                                              SIMD_ATOMIC,
                                                                                                              lsc_data_size::
                                                                                                                  default_size,
                                                                                                              cache_hint::
                                                                                                                  none,
                                                                                                              cache_hint::
                                                                                                                  none>(
                                                                                                              local_sync_ptr,
                                                                                                              ramp,
                                                                                                              pred);
                                                                                                      }
                                                                                                  }
                                                                                                  barrier();
                                                                                              }

                                                                                              //once the local level sync is done, atomically write its counter to other remote gpus' atomic counter
                                                                                              pred =
                                                                                                  false;
                                                                                              pred[1] =
                                                                                                  true; //use different lane for the remote gpu sync
                                                                                              if (total_threads_dispatched >=
                                                                                                  temp_world) {
                                                                                                  if (idx <
                                                                                                      temp_world) {
                                                                                                      status0 =
                                                                                                          total_threads_needed;
                                                                                                      int *sync_ptr =
                                                                                                          (int *)temp_sync_buffer
                                                                                                              [idx];
                                                                                                      sync_ptr +=
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));
                                                                                                      lsc_atomic_update<
                                                                                                          atomic_op::
                                                                                                              add,
                                                                                                          int,
                                                                                                          SIMD_ATOMIC,
                                                                                                          lsc_data_size::
                                                                                                              default_size,
                                                                                                          cache_hint::
                                                                                                              none,
                                                                                                          cache_hint::
                                                                                                              none>(
                                                                                                          sync_ptr,
                                                                                                          ramp,
                                                                                                          status0,
                                                                                                          pred);
                                                                                                  }
                                                                                              }
                                                                                              else if (
                                                                                                  idx ==
                                                                                                  0) //one thread in the local gpu notifies the remote gpu of its status.
                                                                                              {
                                                                                                  status0 =
                                                                                                      total_threads_needed;
                                                                                                  for (
                                                                                                      uint32_t
                                                                                                          i = 0;
                                                                                                      i <
                                                                                                      temp_world;
                                                                                                      i++) {
                                                                                                      int *
                                                                                                          sync_ptr;
                                                                                                      sync_ptr =
                                                                                                          (int *)temp_sync_buffer
                                                                                                              [i]; //the buffer might be located in remote GPU. But during the atomics, local L2 should be utilized.
                                                                                                      sync_ptr +=
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));
                                                                                                      lsc_atomic_update<
                                                                                                          atomic_op::
                                                                                                              add,
                                                                                                          int,
                                                                                                          SIMD_ATOMIC,
                                                                                                          lsc_data_size::
                                                                                                              default_size,
                                                                                                          cache_hint::
                                                                                                              none,
                                                                                                          cache_hint::
                                                                                                              none>(
                                                                                                          sync_ptr,
                                                                                                          ramp,
                                                                                                          status0,
                                                                                                          pred);
                                                                                                  }
                                                                                              }

                                                                                              //once the local sync is done, retire useless threads
                                                                                              if (idx >=
                                                                                                  total_threads_needed)
                                                                                                  return;

                                                                                              //once all the local TGs are sync, do fence so that other GPU can see.
                                                                                              //lsc_fence<lsc_memory_kind::untyped_global, lsc_fence_op::none, lsc_scope::gpus>();

                                                                                              //wait for completion of the atomic sync
                                                                                              status0 = lsc_atomic_update<
                                                                                                  atomic_op::
                                                                                                      load,
                                                                                                  int,
                                                                                                  SIMD_ATOMIC,
                                                                                                  lsc_data_size::
                                                                                                      default_size,
                                                                                                  cache_hint::
                                                                                                      none,
                                                                                                  cache_hint::
                                                                                                      none>(
                                                                                                  local_sync_ptr,
                                                                                                  ramp,
                                                                                                  pred);
                                                                                              while (
                                                                                                  status0
                                                                                                      [1] !=
                                                                                                  total_threads_needed *
                                                                                                      temp_world) {
                                                                                                  status0 = lsc_atomic_update<
                                                                                                      atomic_op::
                                                                                                          load,
                                                                                                      int,
                                                                                                      SIMD_ATOMIC,
                                                                                                      lsc_data_size::
                                                                                                          default_size,
                                                                                                      cache_hint::
                                                                                                          none,
                                                                                                      cache_hint::
                                                                                                          none>(
                                                                                                      local_sync_ptr,
                                                                                                      ramp,
                                                                                                      pred);
                                                                                              }

                                                                                              //reset the sync counter for the next allreduce session. Each rank reset's its own buffer
                                                                                              if (idx ==
                                                                                                  0) //one thread in the local gpu notifies the remote gpu of its status.
                                                                                              {
                                                                                                  int buffer_index_to_reset =
                                                                                                      (buffer_index_kernel +
                                                                                                       2) %
                                                                                                      3;
                                                                                                  status0 =
                                                                                                      0;
                                                                                                  pred =
                                                                                                      true;
                                                                                                  local_sync_ptr =
                                                                                                      (int *)temp_sync_buffer
                                                                                                          [temp_rank]; //the buffer might be located in remote GPU. But during the atomics, local L2 should be utilized.
                                                                                                  local_sync_ptr +=
                                                                                                      (buffer_index_to_reset *
                                                                                                       size_per_buffer_kernel /
                                                                                                       sizeof(
                                                                                                           int));
                                                                                                  lsc_atomic_update<
                                                                                                      atomic_op::
                                                                                                          store,
                                                                                                      int,
                                                                                                      SIMD_ATOMIC,
                                                                                                      lsc_data_size::
                                                                                                          default_size,
                                                                                                      cache_hint::
                                                                                                          none,
                                                                                                      cache_hint::
                                                                                                          none>(
                                                                                                      local_sync_ptr,
                                                                                                      ramp,
                                                                                                      status0,
                                                                                                      pred); //reset the first half of sync buffer
                                                                                              }
#endif

                                                                                              if (idx >
                                                                                                  total_threads_needed_for_reduce)
                                                                                                  return;

                                                                                              //at this point, all the threads are done copying data from input buffer to temp buffer.
                                                                                              //do partial reduce
                                                                                              uint send_offset =
                                                                                                  recv_size *
                                                                                                      temp_rank +
                                                                                                  idx *
                                                                                                      SIMD *
                                                                                                      UNROLL_SIZE *
                                                                                                      kernel_inner_loop;

                                                                                              simd<
                                                                                                  data_type,
                                                                                                  SIMD *
                                                                                                      UNROLL_SIZE>
                                                                                                  result;
                                                                                              for (
                                                                                                  int i =
                                                                                                      0;
                                                                                                  i <
                                                                                                  kernel_inner_loop;
                                                                                                  i++) {
                                                                                                  if (temp_world ==
                                                                                                      4) {
                                                                                                      int *peer_ptr0 =
                                                                                                          ((int *)temp_buffer
                                                                                                               [0]) +
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));
                                                                                                      int *peer_ptr1 =
                                                                                                          ((int *)temp_buffer
                                                                                                               [1]) +
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));
                                                                                                      int *peer_ptr2 =
                                                                                                          ((int *)temp_buffer
                                                                                                               [2]) +
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));
                                                                                                      int *peer_ptr3 =
                                                                                                          ((int *)temp_buffer
                                                                                                               [3]) +
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));

#pragma unroll
                                                                                                      for (
                                                                                                          int unroll_i =
                                                                                                              0;
                                                                                                          unroll_i <
                                                                                                          UNROLL_SIZE;
                                                                                                          unroll_i++) {
                                                                                                          buffer
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  0 * SIMD *
                                                                                                                      UNROLL_SIZE) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      uncached,
                                                                                                                  cache_hint::
                                                                                                                      uncached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      peer_ptr0 +
                                                                                                                  send_offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                          buffer
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  1 * SIMD *
                                                                                                                      UNROLL_SIZE) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      uncached,
                                                                                                                  cache_hint::
                                                                                                                      uncached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      peer_ptr1 +
                                                                                                                  send_offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                          buffer
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  2 * SIMD *
                                                                                                                      UNROLL_SIZE) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      uncached,
                                                                                                                  cache_hint::
                                                                                                                      uncached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      peer_ptr2 +
                                                                                                                  send_offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                          buffer
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  3 * SIMD *
                                                                                                                      UNROLL_SIZE) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      uncached,
                                                                                                                  cache_hint::
                                                                                                                      uncached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      peer_ptr3 +
                                                                                                                  send_offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                      }
                                                                                                      //do the actual reduction
                                                                                                      result =
                                                                                                          0;
#pragma unroll
                                                                                                      for (
                                                                                                          int r =
                                                                                                              0;
                                                                                                          r <
                                                                                                          4;
                                                                                                          r++) {
                                                                                                          //result += buffer.template select<SIMD * UNROLL_SIZE, 1>(r * SIMD * UNROLL_SIZE);
                                                                                                          result =
                                                                                                              result +
                                                                                                              buffer
                                                                                                                  .template select<
                                                                                                                      SIMD *
                                                                                                                          UNROLL_SIZE,
                                                                                                                      1>(
                                                                                                                      r *
                                                                                                                      SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                      }
                                                                                                  }
                                                                                                  else if (
                                                                                                      temp_world ==
                                                                                                      8) {
                                                                                                      int *peer_ptr0 =
                                                                                                          ((int *)temp_buffer
                                                                                                               [0]) +
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));
                                                                                                      int *peer_ptr1 =
                                                                                                          ((int *)temp_buffer
                                                                                                               [1]) +
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));
                                                                                                      int *peer_ptr2 =
                                                                                                          ((int *)temp_buffer
                                                                                                               [2]) +
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));
                                                                                                      int *peer_ptr3 =
                                                                                                          ((int *)temp_buffer
                                                                                                               [3]) +
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));
                                                                                                      int *peer_ptr4 =
                                                                                                          ((int *)temp_buffer
                                                                                                               [4]) +
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));
                                                                                                      int *peer_ptr5 =
                                                                                                          ((int *)temp_buffer
                                                                                                               [5]) +
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));
                                                                                                      int *peer_ptr6 =
                                                                                                          ((int *)temp_buffer
                                                                                                               [6]) +
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));
                                                                                                      int *peer_ptr7 =
                                                                                                          ((int *)temp_buffer
                                                                                                               [7]) +
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));

#pragma unroll
                                                                                                      for (
                                                                                                          int unroll_i =
                                                                                                              0;
                                                                                                          unroll_i <
                                                                                                          UNROLL_SIZE;
                                                                                                          unroll_i++) {
                                                                                                          buffer
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  0 * SIMD *
                                                                                                                      UNROLL_SIZE) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      uncached,
                                                                                                                  cache_hint::
                                                                                                                      uncached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      peer_ptr0 +
                                                                                                                  send_offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                          buffer
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  1 * SIMD *
                                                                                                                      UNROLL_SIZE) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      uncached,
                                                                                                                  cache_hint::
                                                                                                                      uncached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      peer_ptr1 +
                                                                                                                  send_offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                          buffer
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  2 * SIMD *
                                                                                                                      UNROLL_SIZE) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      uncached,
                                                                                                                  cache_hint::
                                                                                                                      uncached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      peer_ptr2 +
                                                                                                                  send_offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                          buffer
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  3 * SIMD *
                                                                                                                      UNROLL_SIZE) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      uncached,
                                                                                                                  cache_hint::
                                                                                                                      uncached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      peer_ptr3 +
                                                                                                                  send_offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                          buffer
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  4 * SIMD *
                                                                                                                      UNROLL_SIZE) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      uncached,
                                                                                                                  cache_hint::
                                                                                                                      uncached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      peer_ptr4 +
                                                                                                                  send_offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                          buffer
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  5 * SIMD *
                                                                                                                      UNROLL_SIZE) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      uncached,
                                                                                                                  cache_hint::
                                                                                                                      uncached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      peer_ptr5 +
                                                                                                                  send_offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                          buffer
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  6 * SIMD *
                                                                                                                      UNROLL_SIZE) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      uncached,
                                                                                                                  cache_hint::
                                                                                                                      uncached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      peer_ptr6 +
                                                                                                                  send_offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                          buffer
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  7 * SIMD *
                                                                                                                      UNROLL_SIZE) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      uncached,
                                                                                                                  cache_hint::
                                                                                                                      uncached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      peer_ptr7 +
                                                                                                                  send_offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                      }
                                                                                                      //do the actual reduction
                                                                                                      result =
                                                                                                          0;
#pragma unroll
                                                                                                      for (
                                                                                                          int r =
                                                                                                              0;
                                                                                                          r <
                                                                                                          8;
                                                                                                          r++) {
                                                                                                          //result += buffer.template select<SIMD * UNROLL_SIZE, 1>(r * SIMD * UNROLL_SIZE);
                                                                                                          result =
                                                                                                              result +
                                                                                                              buffer
                                                                                                                  .template select<
                                                                                                                      SIMD *
                                                                                                                          UNROLL_SIZE,
                                                                                                                      1>(
                                                                                                                      r *
                                                                                                                      SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                      }
                                                                                                  }
                                                                                                  else if (
                                                                                                      temp_world ==
                                                                                                      16) {
                                                                                                      //first 8 ranks processing
                                                                                                      int *peer_ptr0 =
                                                                                                          ((int *)temp_buffer
                                                                                                               [0]) +
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));
                                                                                                      int *peer_ptr1 =
                                                                                                          ((int *)temp_buffer
                                                                                                               [1]) +
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));
                                                                                                      int *peer_ptr2 =
                                                                                                          ((int *)temp_buffer
                                                                                                               [2]) +
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));
                                                                                                      int *peer_ptr3 =
                                                                                                          ((int *)temp_buffer
                                                                                                               [3]) +
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));
                                                                                                      int *peer_ptr4 =
                                                                                                          ((int *)temp_buffer
                                                                                                               [4]) +
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));
                                                                                                      int *peer_ptr5 =
                                                                                                          ((int *)temp_buffer
                                                                                                               [5]) +
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));
                                                                                                      int *peer_ptr6 =
                                                                                                          ((int *)temp_buffer
                                                                                                               [6]) +
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));
                                                                                                      int *peer_ptr7 =
                                                                                                          ((int *)temp_buffer
                                                                                                               [7]) +
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));
                                                                                                      //second 8 ranks processing
                                                                                                      int *peer_ptr8 =
                                                                                                          ((int *)temp_buffer
                                                                                                               [8]) +
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));
                                                                                                      int *peer_ptr9 =
                                                                                                          ((int *)temp_buffer
                                                                                                               [9]) +
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));
                                                                                                      int *peer_ptr10 =
                                                                                                          ((int *)temp_buffer
                                                                                                               [10]) +
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));
                                                                                                      int *peer_ptr11 =
                                                                                                          ((int *)temp_buffer
                                                                                                               [11]) +
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));
                                                                                                      int *peer_ptr12 =
                                                                                                          ((int *)temp_buffer
                                                                                                               [12]) +
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));
                                                                                                      int *peer_ptr13 =
                                                                                                          ((int *)temp_buffer
                                                                                                               [13]) +
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));
                                                                                                      int *peer_ptr14 =
                                                                                                          ((int *)temp_buffer
                                                                                                               [14]) +
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));
                                                                                                      int *peer_ptr15 =
                                                                                                          ((int *)temp_buffer
                                                                                                               [15]) +
                                                                                                          (buffer_index_kernel *
                                                                                                           size_per_buffer_kernel /
                                                                                                           sizeof(
                                                                                                               int));

#pragma unroll
                                                                                                      for (
                                                                                                          int unroll_i =
                                                                                                              0;
                                                                                                          unroll_i <
                                                                                                          UNROLL_SIZE;
                                                                                                          unroll_i++) {
                                                                                                          buffer
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  0 * SIMD *
                                                                                                                      UNROLL_SIZE) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      uncached,
                                                                                                                  cache_hint::
                                                                                                                      uncached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      peer_ptr0 +
                                                                                                                  send_offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                          buffer
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  1 * SIMD *
                                                                                                                      UNROLL_SIZE) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      uncached,
                                                                                                                  cache_hint::
                                                                                                                      uncached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      peer_ptr1 +
                                                                                                                  send_offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                          buffer
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  2 * SIMD *
                                                                                                                      UNROLL_SIZE) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      uncached,
                                                                                                                  cache_hint::
                                                                                                                      uncached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      peer_ptr2 +
                                                                                                                  send_offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                          buffer
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  3 * SIMD *
                                                                                                                      UNROLL_SIZE) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      uncached,
                                                                                                                  cache_hint::
                                                                                                                      uncached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      peer_ptr3 +
                                                                                                                  send_offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                          buffer
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  4 * SIMD *
                                                                                                                      UNROLL_SIZE) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      uncached,
                                                                                                                  cache_hint::
                                                                                                                      uncached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      peer_ptr4 +
                                                                                                                  send_offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                          buffer
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  5 * SIMD *
                                                                                                                      UNROLL_SIZE) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      uncached,
                                                                                                                  cache_hint::
                                                                                                                      uncached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      peer_ptr5 +
                                                                                                                  send_offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                          buffer
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  6 * SIMD *
                                                                                                                      UNROLL_SIZE) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      uncached,
                                                                                                                  cache_hint::
                                                                                                                      uncached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      peer_ptr6 +
                                                                                                                  send_offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                          buffer
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  7 * SIMD *
                                                                                                                      UNROLL_SIZE) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      uncached,
                                                                                                                  cache_hint::
                                                                                                                      uncached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      peer_ptr7 +
                                                                                                                  send_offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                          buffer
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  8 * SIMD *
                                                                                                                      UNROLL_SIZE) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      uncached,
                                                                                                                  cache_hint::
                                                                                                                      uncached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      peer_ptr8 +
                                                                                                                  send_offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                          buffer
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  9 * SIMD *
                                                                                                                      UNROLL_SIZE) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      uncached,
                                                                                                                  cache_hint::
                                                                                                                      uncached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      peer_ptr9 +
                                                                                                                  send_offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                          buffer
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  10 *
                                                                                                                      SIMD *
                                                                                                                      UNROLL_SIZE) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      uncached,
                                                                                                                  cache_hint::
                                                                                                                      uncached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      peer_ptr10 +
                                                                                                                  send_offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                          buffer
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  11 *
                                                                                                                      SIMD *
                                                                                                                      UNROLL_SIZE) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      uncached,
                                                                                                                  cache_hint::
                                                                                                                      uncached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      peer_ptr11 +
                                                                                                                  send_offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                          buffer
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  12 *
                                                                                                                      SIMD *
                                                                                                                      UNROLL_SIZE) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      uncached,
                                                                                                                  cache_hint::
                                                                                                                      uncached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      peer_ptr12 +
                                                                                                                  send_offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                          buffer
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  13 *
                                                                                                                      SIMD *
                                                                                                                      UNROLL_SIZE) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      uncached,
                                                                                                                  cache_hint::
                                                                                                                      uncached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      peer_ptr13 +
                                                                                                                  send_offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                          buffer
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  14 *
                                                                                                                      SIMD *
                                                                                                                      UNROLL_SIZE) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      uncached,
                                                                                                                  cache_hint::
                                                                                                                      uncached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      peer_ptr14 +
                                                                                                                  send_offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                          buffer
                                                                                                              .template select<
                                                                                                                  SIMD,
                                                                                                                  1>(
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  15 *
                                                                                                                      SIMD *
                                                                                                                      UNROLL_SIZE) =
                                                                                                              lsc_block_load<
                                                                                                                  data_type,
                                                                                                                  SIMD,
                                                                                                                  lsc_data_size::
                                                                                                                      default_size,
                                                                                                                  cache_hint::
                                                                                                                      uncached,
                                                                                                                  cache_hint::
                                                                                                                      uncached>(
                                                                                                                  (data_type
                                                                                                                       *)
                                                                                                                      peer_ptr15 +
                                                                                                                  send_offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                      }
                                                                                                      //do the actual reduction
                                                                                                      result =
                                                                                                          0;
#pragma unroll
                                                                                                      for (
                                                                                                          int r =
                                                                                                              0;
                                                                                                          r <
                                                                                                          16;
                                                                                                          r++) {
                                                                                                          //result += buffer.template select<SIMD * UNROLL_SIZE, 1>(r * SIMD * UNROLL_SIZE);
                                                                                                          result =
                                                                                                              result +
                                                                                                              buffer
                                                                                                                  .template select<
                                                                                                                      SIMD *
                                                                                                                          UNROLL_SIZE,
                                                                                                                      1>(
                                                                                                                      r *
                                                                                                                      SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                      }
                                                                                                  }
                                                                                                  else //this is for 2,4,6 ranks. So there is no problem of overflowing the buffer.
                                                                                                  {
                                                                                                      for (
                                                                                                          uint32_t
                                                                                                              r = 0;
                                                                                                          r <
                                                                                                          temp_world;
                                                                                                          r++) {
                                                                                                          int *peer_ptr =
                                                                                                              ((int *)temp_buffer
                                                                                                                   [r]) +
                                                                                                              (buffer_index_kernel *
                                                                                                               size_per_buffer_kernel /
                                                                                                               sizeof(
                                                                                                                   int));
#pragma unroll
                                                                                                          for (
                                                                                                              int unroll_i =
                                                                                                                  0;
                                                                                                              unroll_i <
                                                                                                              UNROLL_SIZE;
                                                                                                              unroll_i++) {
                                                                                                              buffer
                                                                                                                  .template select<
                                                                                                                      SIMD,
                                                                                                                      1>(
                                                                                                                      unroll_i *
                                                                                                                          SIMD +
                                                                                                                      r * SIMD *
                                                                                                                          UNROLL_SIZE) =
                                                                                                                  lsc_block_load<
                                                                                                                      data_type,
                                                                                                                      SIMD,
                                                                                                                      lsc_data_size::
                                                                                                                          default_size,
                                                                                                                      cache_hint::
                                                                                                                          uncached,
                                                                                                                      cache_hint::
                                                                                                                          uncached>(
                                                                                                                      (data_type
                                                                                                                           *)
                                                                                                                          peer_ptr +
                                                                                                                      send_offset +
                                                                                                                      unroll_i *
                                                                                                                          SIMD +
                                                                                                                      i * SIMD *
                                                                                                                          UNROLL_SIZE);
                                                                                                          }
                                                                                                      }
                                                                                                      //do the actual reduction
                                                                                                      result =
                                                                                                          0;
                                                                                                      for (
                                                                                                          uint32_t
                                                                                                              r = 0;
                                                                                                          r <
                                                                                                          temp_world;
                                                                                                          r++) {
                                                                                                          //result += buffer.template select<SIMD * UNROLL_SIZE, 1>(r * SIMD * UNROLL_SIZE);
                                                                                                          result =
                                                                                                              result +
                                                                                                              buffer
                                                                                                                  .template select<
                                                                                                                      SIMD *
                                                                                                                          UNROLL_SIZE,
                                                                                                                      1>(
                                                                                                                      r *
                                                                                                                      SIMD *
                                                                                                                      UNROLL_SIZE);
                                                                                                      }
                                                                                                  }

                                                                                                  //write out the results
                                                                                                  if (offset +
                                                                                                          i * SIMD *
                                                                                                              UNROLL_SIZE +
                                                                                                          UNROLL_SIZE *
                                                                                                              SIMD <=
                                                                                                      recv_size) {
#pragma unroll
                                                                                                      for (
                                                                                                          int unroll_i =
                                                                                                              0;
                                                                                                          unroll_i <
                                                                                                          UNROLL_SIZE;
                                                                                                          unroll_i++) {
                                                                                                          lsc_block_store<
                                                                                                              data_type,
                                                                                                              SIMD,
                                                                                                              lsc_data_size::
                                                                                                                  default_size,
                                                                                                              cache_hint::
                                                                                                                  write_back,
                                                                                                              cache_hint::
                                                                                                                  write_back>(
                                                                                                              (data_type
                                                                                                                   *)out_buffer +
                                                                                                                  offset +
                                                                                                                  unroll_i *
                                                                                                                      SIMD +
                                                                                                                  i * SIMD *
                                                                                                                      UNROLL_SIZE,
                                                                                                              result
                                                                                                                  .template select<
                                                                                                                      SIMD,
                                                                                                                      1>(
                                                                                                                      unroll_i *
                                                                                                                      SIMD));
                                                                                                      }
                                                                                                  }
                                                                                                  else if (
                                                                                                      offset +
                                                                                                          i * SIMD *
                                                                                                              UNROLL_SIZE <
                                                                                                      recv_size) {
                                                                                                      int count =
                                                                                                          recv_size -
                                                                                                          (offset +
                                                                                                           i * SIMD *
                                                                                                               UNROLL_SIZE);
                                                                                                      for (
                                                                                                          int c =
                                                                                                              0;
                                                                                                          c <
                                                                                                          count;
                                                                                                          c++) {
                                                                                                          ((data_type
                                                                                                                *)
                                                                                                               out_buffer)
                                                                                                              [offset +
                                                                                                               i * SIMD *
                                                                                                                   UNROLL_SIZE +
                                                                                                               c] = result
                                                                                                                  [c];
                                                                                                      }
                                                                                                  }
                                                                                                  else
                                                                                                      break;
                                                                                              }
                                                                                          });
                        });
        } // if scalar
        //e.wait();
        return ccl::event::create_from_native(e);
    }

    sycl::event reduce_scatter_mmap(sycl::queue &queue,
                                    const void *in_buffer,
                                    void *out_buffer,
                                    uint32_t recv_size,
                                    bool &done) {
        sycl::event e;

        void *in_buffer_mapped = NULL;
        void *out_buffer_mapped = NULL;

        sycl::context ctx = queue.get_context();
        auto l0_ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctx);
        void *send_base_addr, *recv_base_addr;
        void *mmap_ptr;
        size_t base_size;

        ZE_CALL(zeMemGetAddressRange, (l0_ctx, in_buffer, &send_base_addr, &base_size));
        ze_device_handle_t device;
        ze_memory_allocation_properties_t alloc_props = ccl::ze::default_alloc_props;
        ZE_CALL(zeMemGetAllocProperties, (l0_ctx, in_buffer, &alloc_props, &device));
        ipc_get_handle_desc ipc_desc = { (void *)in_buffer, alloc_props.id, base_size };
        ccl::global_data::get().ze_data->cache->get(l0_ctx, device, ipc_desc, &mmap_ptr);
        in_buffer_mapped = (char *)mmap_ptr + ((char *)in_buffer - (char *)send_base_addr);

        ZE_CALL(zeMemGetAddressRange, (l0_ctx, out_buffer, &recv_base_addr, &base_size));
        if (send_base_addr != recv_base_addr) {
            alloc_props = ccl::ze::default_alloc_props;
            ZE_CALL(zeMemGetAllocProperties, (l0_ctx, out_buffer, &alloc_props, &device));
            ipc_desc = { (void *)out_buffer, alloc_props.id, base_size };
            ccl::global_data::get().ze_data->cache->get(l0_ctx, device, ipc_desc, &mmap_ptr);
            out_buffer_mapped = (char *)mmap_ptr + ((char *)out_buffer - (char *)recv_base_addr);
        }
        else {
            out_buffer_mapped = in_buffer_mapped;
        }

        data_type in[recv_size * world];
        data_type res[recv_size];
        gpu_fast_memcpy(
            (char *)in, (const char *)in_buffer_mapped, recv_size * world * sizeof(data_type));
        MPI_Datatype mpi_type;
        if (std::is_integral_v<data_type>)
            mpi_type = MPI_INT;
        else
            mpi_type = MPI_FLOAT;
        int recvcounts[world];
        for (int i = 0; i < world; i++)
            recvcounts[i] = recv_size;
        MPI_Reduce_scatter(in, res, recvcounts, mpi_type, MPI_SUM, MPI_COMM_WORLD);
        gpu_fast_memcpy(
            (char *)out_buffer_mapped, (const char *)res, recv_size * sizeof(data_type));

        done = true;
        return e;
    }

    void release(sycl::queue &queue) {
        // Clean up, close/put ipc handles, free memory, etc.
        auto l0_ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(queue.get_context());
        for (int i = 0; i < world; i++) {
            if (i != rank) {
                ZE_CALL(zeMemCloseIpcHandle, (l0_ctx, (char *)buffers[i] - offsets[i]));
            }
        }

        sycl::free(buffers[rank], queue);
        this->initialized = false;
    }

private:
    void *buffers[max_rank];
    void *sync_buffer[max_rank];
    size_t offsets[max_rank];
    ze_ipc_mem_handle_t ipc_handle[max_rank];
    int rank, world;
    int buffer_index;
    int size_per_buffer;
    int data_size_per_buffer;
};
