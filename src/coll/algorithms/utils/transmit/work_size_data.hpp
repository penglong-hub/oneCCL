#pragma once

#include "common/utils/rounding.hpp"

enum class AccessGranularity {
    Byte,
    Item,
    Vector
};

template <typename message_t>
struct WorkSizeData {
    constexpr static size_t MAX_RANKS = 16; // TODO take this number from central source
    WorkSizeData(size_t nChunks, size_t size, size_t elemSize) {
        CCL_THROW_IF_NOT(nChunks <= MAX_RANKS, "too many offsets");

        size_t msgSize = divUp(size, sizeof(message_t));
        size_t chunkSize = divUp(msgSize, nChunks);

        // each rank in bytes
        size_t basicSize = ((size / sizeof(message_t)) / nChunks) * sizeof(message_t);
        // all ranks in bytes - size
        size_t remainder = size - basicSize * nChunks;

        this->workSize = chunkSize * sizeof(message_t);
        this->basicSize = basicSize;
        this->chunksFullSpillover = remainder / sizeof(message_t);
        this->lastChunkSpillover = remainder % sizeof(message_t);
        this->elemSize = elemSize;

        size_t tmp = 0;
        for (size_t i = 0; i < nChunks; ++i) {
            this->offsets[i] = tmp;
            this->nelems[i] = this->calcNelems(i);
            tmp += this->nelems[i];
        }
    }

    inline size_t GetNElems(size_t i) {
        return nelems[i];
    }
    inline size_t GetOffset(size_t i) {
        return offsets[i];
    }
    // all in bytes
    size_t workSize;

private:
    size_t basicSize;
    size_t chunksFullSpillover;
    size_t lastChunkSpillover;
    size_t elemSize;
    size_t nelems[MAX_RANKS];
    size_t offsets[MAX_RANKS];

    size_t calcNelems(size_t chunkIdx) {
        size_t ret = basicSize;
        if (chunkIdx < chunksFullSpillover) {
            ret += sizeof(message_t);
        }
        else if (chunkIdx == chunksFullSpillover) {
            ret += lastChunkSpillover;
        }
        return ret / elemSize;
    }
    size_t calcOffset(size_t chunkIdx) {
        size_t ret = 0;
        // TODO find better solution
        for (size_t i = 0; i < chunkIdx; ++i) {
            ret += this->calcNelems(i);
        }
        return ret;
    }
};
