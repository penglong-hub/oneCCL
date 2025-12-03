#include "occp_commands.h"
#include "occp.h"

const char* cmd2str(cmdid_t id) {
    switch (id) {
        case OCCP_RANK_DATA: return "OCCP_RANK_DATA";
        case OCCP_SYNC: return "OCCP_SYNC";
        case OCCP_OFI_CONFIG: return "OCCP_OFI_CONFIG";
        default: return "you forgot to add it to cmd2str";
    }
}
