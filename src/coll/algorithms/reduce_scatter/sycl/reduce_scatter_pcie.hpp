#pragma once

#include <cerrno>
#include <sycl/sycl.hpp>

#include "coll/algorithms/utils/tvisa/include/gen_visa_templates.hpp"
#include "coll/algorithms/utils/transmit/transmit.hpp"

template <typename T, template <typename, int> class Proto, int SubGroupSize>
class oneccl_reduce_scatter_pcie {};

template <typename T,
          template <typename, int>
          class Proto,
          template <typename, template <typename, int> class, int>
          class Transmit,
          int SubGroupSize = 16>
struct ReduceScatter {
    using TransmitT = Transmit<T, Proto, SubGroupSize>;
    using ProtoT = Proto<T, SubGroupSize>;
    using message_t = typename ProtoT::message_t;

    ReduceScatter(int nranks,
                  T* input,
                  T* output,
                  size_t nelems,
                  int rank,
                  uint32_t* seqNo,
                  T* scatterBuf,
                  T* gatherBuf,
                  T* const peerBuf0[],
                  T* const peerBuf1[],
                  bool p2p)
            : workSize(calcWorkSize(input, output, nelems * sizeof(T), nranks)),
              transmit(nranks,
                       input,
                       output,
                       NULL,
                       scatterBuf,
                       gatherBuf,
                       peerBuf0,
                       peerBuf1,
                       workSize,
                       rank,
                       seqNo,
                       p2p) {}

    static int scatterVerify(uint32_t* host, int rank, uint32_t flag, size_t nWorkElemsInInt);
    static int stage2Verify(T* host, int rank, uint32_t flag, size_t nWorkElemsInInt);

    std::pair<sycl::nd_range<1>, uint64_t> getLaunchParam(sycl::queue q,
                                                          const std::shared_ptr<ccl_comm> comm,
                                                          T* ipcbuf0,
                                                          T* ipcbuf1) const {
        constexpr uint32_t nThreads = 64; /* TODO: get EU/thread config */
// TODO: can be queried
#if defined(CCL_SYCL_ENABLE_PVC)
        constexpr size_t maxSS = 64;
#elif defined(CCL_SYCL_ENABLE_ARCB)
        constexpr size_t maxSS = 20;
#elif defined(CCL_SYCL_ENABLE_ARCA)
        constexpr size_t maxSS = 32;
#endif
        int w = transmit.parallel_sg;
        size_t wirePerSS = nThreads / w;
        size_t nWire = divUp(workSize, ProtoT::wireCapacity);
        size_t nSS = divUp(nWire, wirePerSS);
        auto actualSS = std::min(nSS, maxSS);
        auto nSteps = divUp(nWire, actualSS * wirePerSS);
        auto nSlot = Transmit<T, Proto, SubGroupSize>::nSlot;
        nSteps = (nSteps + nSlot - 1) / nSlot;
        // XXX: we over updated sequence number. Should be nSteps / nSlot
        // No harm, but not nice.
        //
        return std::make_pair(sycl::nd_range<1>(actualSS * wirePerSS * w * SubGroupSize, nThreads * SubGroupSize),
                              nSteps);
    }

    static sycl::event launch(LLPatternData ll_pattern_data,
                              int nranks,
                              T* input,
                              T* output,
                              T* ipcbuf0,
                              T* ipcbuf1,
                              size_t tmp_buf_size,
                              T* const peerbuf0[],
                              T* const peerbuf1[],
                              size_t nelems,
                              int rank,
                              int peer_rank,
                              int global_current_id,
                              sycl::queue queue,
                              pattern_type type,
                              const std::shared_ptr<ccl_comm> comm,
                              bool p2p,
                              bool& done) {
        sycl::event e1, e2;

        ReduceScatter offload(nranks,
                              input,
                              output,
                              nelems,
                              rank,
                              &ll_pattern_data.ll_pattern_data_internal->tmp_pattern_counter,
                              ipcbuf0,
                              ipcbuf1,
                              peerbuf0,
                              peerbuf1,
                              p2p);
        if (offload.workSize == 0) {
            done = false;
            return e1;
        }
        done = true;

        auto [ndrange, n_steps] = offload.getLaunchParam(queue, comm, ipcbuf0, ipcbuf1);

        // TODO the returned event - we are relying on in-order queues
        // there should be implicit dependency between the calls
        ccl_comm_barrier_data barrier_data = comm->barrier_data();
        e1 = queue.submit([&](auto& h) { // TODO add deps ?
            h.parallel_for(sycl::nd_range<1>({ 16 }, 16),
                           [ll_pattern_data,
                            barrier_data,
                            ipcbuf0,
                            ipcbuf1,
                            tmp_buf_size,
                            type,
                            global_current_id,
                            rank,
                            peer_rank,
                            n_steps](sycl::nd_item<1> it) {
                               ll_pattern_data.process_update(it,
                                                              barrier_data,
                                                              ipcbuf0,
                                                              ipcbuf1,
                                                              tmp_buf_size,
                                                              type,
                                                              global_current_id,
                                                              rank,
                                                              peer_rank,
                                                              n_steps);
                           });
        });

        if (!use_recording_path(queue)) { // TODO rename to "is_workaround_required"
            e1.wait();
        }

        size_t global_range_size = ndrange.get_global_range()[0];
        size_t nWires = global_range_size / SubGroupSize;
        auto loopSize = nWires * ProtoT::wireCapacity / offload.transmit.parallel_sg;
        CCL_THROW_IF_NOT(loopSize > 0, "loopSize must be greater than 0");
        e2 = queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for<class oneccl_reduce_scatter_pcie<T, Proto, SubGroupSize>>(ndrange, offload);
        });

        return e2;
    }
    //
    // Found this analogy fascinating:
    //
    // Let correspond sub-group to wire, sequential guaranteed.
    // Bundle sub-groups(wires) into group(cable).
    //
    // Total cables will deliver the full capacity of single loop.
    //
    void operator() [[sycl::reqd_sub_group_size(SubGroupSize)]] (sycl::nd_item<1> pos) const {
        auto nWires = pos.get_global_range(0) / SubGroupSize;
        auto wireId_x = pos.get_global_id(0) / SubGroupSize / transmit.parallel_sg;

        auto loopSize = nWires * ProtoT::wireCapacity / transmit.parallel_sg;

        for (size_t gOff = 0, tOff = 0; gOff < workSize; gOff += loopSize, ++tOff) {
            auto wireOff = wireId_x * ProtoT::wireCapacity + gOff;

            ssize_t workLeft = workSize - wireOff;
#if defined(__enable_device_verbose__)
            auto local_id = pos.get_sub_group().get_local_id()[0];
            if (local_id == 0)
                sycl::ext::oneapi::experimental::printf(
                    "wireOff %d, workLeft %ld, wireId %d\n", wireOff, workLeft, wireId_x);
#endif
            const_cast<TransmitT*>(&transmit)->runReduceScatter(wireOff, tOff, workLeft);
        }
    }

private:
    // TODO: buffer plan and start point calc
    static size_t calcWorkSize(T* input, T* output, size_t size, int NRanks) {
        // Input must be message size align
        if ((uintptr_t)input % sizeof(message_t) != 0 || (uintptr_t)output % sizeof(message_t) != 0) {
            //throw std::logic_error("We only support aligned pointer for now");
            return 0;
        }

        auto nChunks = NRanks;
        size_t total_size = size * nChunks;
        auto msgSize = divUp(total_size, sizeof(message_t));
        auto chunkSize = divUp(msgSize, nChunks);

        if (msgSize * sizeof(message_t) != total_size || chunkSize * sizeof(message_t) * nChunks > total_size) {
            //throw std::logic_error("We don't support non-even divide yet");
            return 0;
        }

        // TODO: Production logic needs every rank chunk
        return chunkSize * sizeof(message_t);
    }

    ssize_t workSize;
    TransmitT transmit;
};
