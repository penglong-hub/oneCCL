#pragma once
#include <cstdint>
#include <netinet/in.h> // for sockaddr_in, sockaddr_in6
#include <cstring>
#include <vector>

using rank_t = int; // rank in OneCCL
using comm_t = int; // OneCCL communicator

constexpr rank_t OCCL_INVALID_RANK = (rank_t)-1;
constexpr rank_t OCCP_SERVER = OCCL_INVALID_RANK;
constexpr comm_t OCCL_INVALID_COMM = (comm_t)-1;

#define HOSTNAME_MAX_LENGTH 256

#define packed_struct struct __attribute__((packed))

packed_struct rank_info_t {
    char hostname[HOSTNAME_MAX_LENGTH] = "UNKNOWN";

    rank_info_t(const char* host) {
        std::strncpy(this->hostname, host, HOSTNAME_MAX_LENGTH - 1);
        this->hostname[HOSTNAME_MAX_LENGTH - 1] = '\0'; // Null-terminate the string
    }

    rank_info_t() = default;
};

packed_struct ofi_endpoint_t {
    uint8_t data[64] = {}; // Example EFI configuration data, size is fixed
};

using ranks_t = std::vector<rank_t>;
using ofi_endpoints_t = std::vector<ofi_endpoint_t>;
using ranks_infos_t = std::vector<rank_info_t>;
