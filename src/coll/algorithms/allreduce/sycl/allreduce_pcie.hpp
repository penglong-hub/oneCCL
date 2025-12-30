#pragma once

#include <sycl/sycl.hpp>

#include "coll/algorithms/utils/tvisa/include/gen_visa_templates.hpp"
#include "coll/algorithms/utils/transmit/transmit.hpp"

#include "coll/algorithms/utils/transmit/work_size_data.hpp"

template <typename T,
          template <typename, int>
          class Proto,
          int SubGroupSize,
          template <typename, template <typename, int> class, int>
          class Transmit>
class oneccl_allreduce_pcie {};

template <typename T,
          template <typename, int>
          class Proto,
          template <typename, template <typename, int> class, int>
          class Transmit,
          int SubGroupSize = 16>
struct AllReduce {
    using TransmitT = Transmit<T, Proto, SubGroupSize>;
    using ProtoT = Proto<T, SubGroupSize>;
    using message_t = typename ProtoT::message_t;
    using WorkSizeDataT = WorkSizeData<message_t>;

    AllReduce(int nranks,
              T* input,
              T* output,
              size_t nelems,
              int rank,
              uint32_t seqNo,
              T* scatterBuf,
              T* gatherBuf,
              T* const peerBuf0[],
              T* const peerBuf1[],
              bool p2p)
            : rank(rank),
              nRanks(nranks),
              gr(calcAccessGranularity(input, output)),
              workSizeData(calcWorkSize(input, output, nelems * sizeof(T), nranks)),
              transmit(nranks,
                       input,
                       output,
                       NULL,
                       scatterBuf,
                       gatherBuf,
                       peerBuf0,
                       peerBuf1,
                       workSizeData.workSize,
                       rank,
                       seqNo,
                       p2p) {}

    static int scatterVerify(uint32_t* host, int rank, uint32_t flag, size_t nWorkElemsInInt);
    static int stage2Verify(T* host, int rank, uint32_t flag, size_t nWorkElemsInInt);

    sycl::nd_range<1> getLaunchParam(sycl::queue q,
                                     const std::shared_ptr<ccl_comm> comm,
                                     T* ipcbuf0,
                                     T* ipcbuf1,
                                     uint32_t& updateSeqNo) const {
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
        size_t nWire = divUp(workSizeData.workSize, ProtoT::wireCapacity);
        size_t nSS = divUp(nWire, wirePerSS);
        auto actualSS = std::min(nSS, maxSS);
        auto nSteps = divUp(nWire, actualSS * wirePerSS);
        auto nSlot = Transmit<T, Proto, SubGroupSize>::nSlot;
        nSteps = (nSteps + nSlot - 1) / nSlot;
        auto newSeqNo =
            comm->increase_rt_pattern(pattern_type::collective, -1, updateSeqNo, nSteps);
        // check for pattern wraparound
        rt_check_pattern<T>(q,
                            comm,
                            updateSeqNo,
                            newSeqNo,
                            ipcbuf0,
                            ipcbuf1,
                            RingTransmit<int, Rt64_128_PCIE>::ringSize / sizeof(T));
        updateSeqNo = newSeqNo;
        //
        // XXX: we over updated sequence number. Should be nSteps / nSlot
        // No harm, but not nice.
        //

        return sycl::nd_range<1>(actualSS * wirePerSS * w * SubGroupSize, nThreads * SubGroupSize);
    }

    static sycl::event launch(int nranks,
                              T* input,
                              T* output,
                              T* ipcbuf0,
                              T* ipcbuf1,
                              T* const peerbuf0[],
                              T* const peerbuf1[],
                              size_t nelems,
                              int rank,
                              uint32_t& step,
                              sycl::queue queue,
                              const std::shared_ptr<ccl_comm> comm,
                              bool p2p,
                              bool& done) {
        sycl::event e;
        AllReduce offload(
            nranks, input, output, nelems, rank, step, ipcbuf0, ipcbuf1, peerbuf0, peerbuf1, p2p);
        if (offload.workSizeData.workSize == 0) {
            done = false;
            return e;
        }
        done = true;

        const sycl::nd_range<1> ndrange =
            offload.getLaunchParam(queue, comm, ipcbuf0, ipcbuf1, step);
        size_t global_range_size = ndrange.get_global_range()[0];
        size_t nWires = global_range_size / SubGroupSize;
        auto loopSize = nWires * ProtoT::wireCapacity / offload.transmit.parallel_sg;
        CCL_THROW_IF_NOT(loopSize > 0, "loopSize must be greater than 0");
        e = queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for<class oneccl_allreduce_pcie<T, Proto, SubGroupSize, Transmit>>(
                ndrange, offload);
        });
        return e;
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
        size_t nWires = pos.get_global_range(0) / SubGroupSize;
        size_t wireId_x = pos.get_global_id(0) / SubGroupSize / transmit.parallel_sg;

        size_t loopSize = nWires * ProtoT::wireCapacity / transmit.parallel_sg;
        size_t local_id = pos.get_sub_group().get_local_id()[0];

        for (size_t gOff = 0, tOff = 0; gOff < workSizeData.workSize; gOff += loopSize, ++tOff) {
            size_t wireOff = wireId_x * ProtoT::wireCapacity + gOff;

            ssize_t workLeft = workSizeData.workSize - wireOff;

#if defined(__enable_device_verbose__)
            if (local_id == 0)
                sycl::ext::oneapi::experimental::printf(
                    "wireOff %d, workLeft %ld, wireId %d, rank %d, gOff %ld, loopSize: %ld\n",
                    wireOff,
                    workLeft,
                    wireId_x,
                    rank,
                    gOff,
                    loopSize);
#endif
            const_cast<TransmitT*>(&transmit)->runAllreduce(
                wireOff, tOff, workLeft, workSizeData, gr);
        }
    }

private:
    static AccessGranularity calcAccessGranularity(T* input, T* output) {
        if ((uintptr_t)input % sizeof(message_t) == 0 ||
            (uintptr_t)output % sizeof(message_t) == 0) {
            // aligned on message_t read by vector
            return AccessGranularity::Vector;
        }
        else if ((uintptr_t)input % sizeof(T) == 0 && (uintptr_t)output % sizeof(T) == 0) {
            // aligned on underlying type, read by item
            return AccessGranularity::Item;
            // TODO this should be the one but there are issues
            // return AccessGranularity::Byte;
        }
        // unaligned, read by byte
        return AccessGranularity::Byte;
    }

    static WorkSizeDataT calcWorkSize(T* input, T* output, size_t size, int NRanks) {
        return WorkSizeDataT(NRanks, size, sizeof(T));
    }

    // do not reorder items
    size_t rank;
    size_t nRanks;
    AccessGranularity gr;
    // remainder data
    WorkSizeDataT workSizeData;
    TransmitT transmit;
};
