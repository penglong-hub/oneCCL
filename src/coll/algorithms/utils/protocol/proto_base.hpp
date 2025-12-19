#pragma once

#include "coll/algorithms/utils/transmit/work_size_data.hpp"

template <typename T, int SubGroupSize, typename MessageT, typename Derived>
struct ProtoBase {
    // Use derived class's message_t
    using message_t = MessageT;

    template <int unroll>
    static inline void loadInput(message_t (&v)[unroll],
                                 T *src,
                                 ssize_t nElt,
                                 AccessGranularity gr = AccessGranularity::Vector) {
        Derived::loadInput<unroll>(v, src, nElt, gr);
    }
    static inline void loadInput(message_t &v,
                                 T *src,
                                 ssize_t nElt,
                                 AccessGranularity gr = AccessGranularity::Vector) {
        Derived::loadInput(v, src, nElt, gr);
    }
    template <int unroll>
    static inline void loadInput(message_t (&v)[unroll],
                                 T *src,
                                 AccessGranularity gr = AccessGranularity::Vector) {
        Derived::loadInput<unroll>(v, src, gr);
    }
    static inline void loadInput(message_t &v,
                                 T *src,
                                 AccessGranularity gr = AccessGranularity::Vector) {
        Derived::loadInput(v, src, gr);
    }

    template <int unroll>
    static inline void insertFlags(message_t (&messages)[unroll], uint32_t flag) {
        Derived::insertFlags<unroll>(messages, flag);
    }
    static inline void insertFlags(message_t &messages, uint32_t flag) {
        Derived::insertFlags(messages, flag);
    }

    template <int unroll>
    static inline void shuffleData(message_t (&messages)[unroll]) {
        Derived::shuffleData<unroll>(messages);
    }
    static inline void shuffleData(message_t &messages) {
        Derived::shuffleData(messages);
    }

    template <int unroll>
    static inline void restoreData(message_t (&messages)[unroll]) {
        Derived::restoreData<unroll>(messages);
    }
    static inline void restoreData(message_t &messages) {
        Derived::restoreData(messages);
    }

    template <int unroll>
    static inline void storeOutput(T *dst,
                                   message_t (&v)[unroll],
                                   AccessGranularity gr = AccessGranularity::Vector) {
        Derived::storeOutput<unroll>(dst, v, gr);
    }
    static inline void storeOutput(T *dst,
                                   message_t &v,
                                   AccessGranularity gr = AccessGranularity::Vector) {
        Derived::storeOutput(dst, v, gr);
    }
    template <int unroll>
    static inline void storeOutput(T *dst,
                                   message_t (&v)[unroll],
                                   ssize_t nElt,
                                   AccessGranularity gr = AccessGranularity::Vector) {
        Derived::storeOutput<unroll>(dst, v, nElt, gr);
    }
    static inline void storeOutput(T *dst,
                                   message_t &v,
                                   ssize_t nElt,
                                   AccessGranularity gr = AccessGranularity::Vector) {
        Derived::storeOutput(dst, v, nElt, gr);
    }

    template <int unroll>
    static inline void sendMessages(T *ptr, message_t (&messages)[unroll]) {
        Derived::sendMessages<unroll>(ptr, messages);
    }
    static inline void sendMessages(T *ptr, message_t &messages) {
        Derived::sendMessages(ptr, messages);
    }

    template <int unroll>
    static inline bool recvMessages(message_t (&messages)[unroll], T *ptr, uint32_t flag) {
        return Derived::recvMessages<unroll>(messages, ptr, flag);
    }
    static inline bool recvMessages(message_t &messages, T *ptr, uint32_t flag) {
        return Derived::recvMessages(messages, ptr, flag);
    }

    template <int unroll>
    static inline void accumMessages(message_t (&v)[unroll], message_t (&m)[unroll]) {
        Derived::accumMessages<unroll>(v, m);
    }
    static inline void accumMessages(message_t &v, message_t &m) {
        Derived::accumMessages(v, m);
    }

    // When split barrier is not supported, signal become null,
    // wait will be both signal and wait.
    static inline void sbarrier_signal_compat(bool p2p) {
#if defined(CCL_SYCL_ENABLE_ARCB) && defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
        if (!p2p)
            sbarrier_signal();
#endif
    }

    static inline void sbarrier_wait_compat(bool p2p) {
#if defined(CCL_SYCL_ENABLE_ARCB) && defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
        if (!p2p)
            sbarrier_wait();
#endif
    }

    static inline void send(T *inbuf,
                            T *remotebuf,
                            int wireId,
                            int peer,
                            ssize_t workElems,
                            size_t offset,
                            uint32_t flag,
                            uint32_t slot,
                            ssize_t nelems,
                            bool p2p,
                            AccessGranularity gr = AccessGranularity::Vector) {
        message_t v;
        auto *ptr = inbuf + peer * workElems + offset;
        loadInput(v, ptr, nelems, gr);
        // loadInput(v, ptr, nelems - peer * workElems);

        shuffleData(v);
        insertFlags(v, flag);

        sendMessages(remotebuf, v);
        sbarrier_signal_compat(p2p);
    }

    static inline void loadRecvReduceSend(T *inbuf,
                                          T *recvbuf,
                                          T *remotebuf,
                                          int wireId,
                                          int peer,
                                          ssize_t workElems,
                                          size_t offset,
                                          uint32_t flag,
                                          uint32_t slot,
                                          ssize_t nelems,
                                          bool p2p,
                                          AccessGranularity gr = AccessGranularity::Vector) {
        message_t v;
        message_t messages;

        auto *ptr = inbuf + peer * workElems + offset;
        loadInput(v, ptr, nelems, gr);
        // loadInput(v, ptr, nelems - peer * workElems);

        bool retry;
        sbarrier_wait_compat(p2p);
        do {
            retry = false;
            retry |= recvMessages(messages, recvbuf, flag);
        } while (sycl::any_of_group(sycl::ext::oneapi::this_work_item::get_sub_group(), retry));

        shuffleData(v);
        accumMessages(v, messages);
        insertFlags(v, flag);

        sendMessages(remotebuf, v);
        sbarrier_signal_compat(p2p);
    }

    static inline void loadRecvReduceSendWrtback(T *inbuf,
                                                 T *recvbuf,
                                                 T *remotebuf,
                                                 T *outbuf,
                                                 int wireId,
                                                 int peer,
                                                 ssize_t workElems,
                                                 size_t offset,
                                                 uint32_t flag,
                                                 uint32_t slot,
                                                 ssize_t nelems,
                                                 bool p2p,
                                                 AccessGranularity gr = AccessGranularity::Vector) {
        message_t v;
        message_t messages;

        auto *ptr = inbuf + peer * workElems + offset;
        // loadInput(v, ptr, nelems - peer * workElems);
        loadInput(v, ptr, nelems, gr);

        bool retry;
        sbarrier_wait_compat(p2p);
        do {
            retry = false;
            retry |= recvMessages(messages, recvbuf, flag);
        } while (sycl::any_of_group(sycl::ext::oneapi::this_work_item::get_sub_group(), retry));

        shuffleData(v);
        accumMessages(v, messages);

        insertFlags(v, flag);
        sendMessages(remotebuf, v);
        sbarrier_signal_compat(p2p);

        restoreData(v);

        ptr = outbuf + peer * workElems + offset;
        // storeOutput(ptr, v, nelems - peer * workElems);
        storeOutput(ptr, v, nelems, gr);
    }

    static inline void recvSendWrtback(T *recvbuf,
                                       T *remotebuf,
                                       T *outbuf,
                                       size_t *offsets,
                                       int wireId,
                                       int peer,
                                       ssize_t workElems,
                                       size_t offset,
                                       uint32_t flag,
                                       uint32_t slot,
                                       ssize_t nelems,
                                       bool p2p,
                                       AccessGranularity gr = AccessGranularity::Vector) {
        message_t v;

        bool retry;
        sbarrier_wait_compat(p2p);
        do {
            retry = false;
            retry |= recvMessages(v, recvbuf, flag);
        } while (sycl::any_of_group(sycl::ext::oneapi::this_work_item::get_sub_group(), retry));

        insertFlags(v, flag);
        sendMessages(remotebuf, v);
        sbarrier_signal_compat(p2p);

        restoreData(v);

        auto *ptr = outbuf + offset;
        if (offsets)
            ptr = (T *)((char *)ptr + offsets[peer]);
        else
            ptr = ptr + peer * workElems;
        // storeOutput(ptr, v, nelems - peer * workElems);
        storeOutput(ptr, v, nelems, gr);
    }

    static inline void recvWrtback(T *recvbuf,
                                   T *outbuf,
                                   size_t *offsets,
                                   int wireId,
                                   int peer,
                                   ssize_t workElems,
                                   size_t offset,
                                   uint32_t flag,
                                   uint32_t slot,
                                   ssize_t nelems,
                                   bool p2p,
                                   AccessGranularity gr = AccessGranularity::Vector) {
        message_t v;

        sbarrier_wait_compat(p2p);
        bool retry;
        do {
            retry = false;
            retry |= recvMessages(v, recvbuf, flag);
        } while (sycl::any_of_group(sycl::ext::oneapi::this_work_item::get_sub_group(), retry));

        restoreData(v);

        auto *ptr = outbuf + offset;
        if (offsets)
            ptr = (T *)((char *)ptr + offsets[peer]);
        else
            ptr = ptr + peer * workElems;
        // storeOutput(ptr, v, nelems - peer * workElems);
        storeOutput(ptr, v, nelems, gr);
    }

    static inline void loadRecvReduceWrtback(T *inbuf,
                                             T *recvbuf,
                                             T *outbuf,
                                             int wireId,
                                             int peer,
                                             ssize_t workElems,
                                             size_t offset,
                                             uint32_t flag,
                                             uint32_t slot,
                                             ssize_t nelems,
                                             bool p2p,
                                             AccessGranularity gr = AccessGranularity::Vector) {
        message_t v;
        message_t messages;

        auto *ptr = inbuf + peer * workElems + offset;
        // loadInput(v, ptr, nelems - peer * workElems);
        loadInput(v, ptr, nelems, gr);

        bool retry;
        sbarrier_wait_compat(p2p);
        do {
            retry = false;
            retry |= recvMessages(messages, recvbuf, flag);
        } while (sycl::any_of_group(sycl::ext::oneapi::this_work_item::get_sub_group(), retry));

        shuffleData(v);
        accumMessages(v, messages);

        insertFlags(v, flag);
        restoreData(v);

        ptr = outbuf + offset;
        // storeOutput(ptr, v, nelems - peer * workElems);
        storeOutput(ptr, v, nelems, gr);
    }
};
