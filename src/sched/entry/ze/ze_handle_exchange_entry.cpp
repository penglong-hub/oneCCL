#include "common/global/global.hpp"
#include "common/utils/fd_info.hpp"
#include "sched/entry/ze/ze_handle_exchange_entry.hpp"
#include "sched/entry/ze/ze_primitives.hpp"
#include "sched/ze/ze_handle_manager.hpp"

#include <errno.h>
#include <fcntl.h>
#include <sys/socket.h>

#ifdef CCL_ENABLE_PCIE_SWITCH
#include <dlfcn.h>
#endif // CCL_ENABLE_PCIE_SWITCH

static void cast_pool_to_mem_handle(ze_ipc_mem_handle_t* mem,
                                    const ze_ipc_event_pool_handle_t* pool) {
    static_assert(sizeof(ze_ipc_mem_handle_t) == sizeof(ze_ipc_event_pool_handle_t));
    memcpy(mem, pool, sizeof(*pool));
}

ze_handle_exchange_entry::ze_handle_exchange_entry(
    ccl_sched* sched,
    ccl_comm* comm,
    const std::vector<mem_desc_t>& in_buffers,
    int skip_rank,
    ccl::utils::pt2pt_handle_exchange_info pt2pt_info)
        : sched_entry(sched),
          comm(comm),
          in_buffers(in_buffers),
          rank(comm->rank()),
          comm_size(comm->size()),
          skip_rank(skip_rank),
          pt2pt_info(pt2pt_info) {
    LOG_DEBUG("init");

    CCL_THROW_IF_NOT(sched, "no sched");
    CCL_THROW_IF_NOT(!in_buffers.empty(), "in_buffers should be non empty");

    if (ccl::global_data::env().ze_ipc_exchange == ccl::ze::ipc_exchange_mode::sockets) {
        if (comm_size == 1) {
            this->skip_rank = rank;
        }
        poll_fds.reserve(max_pfds);
        std::string unique_tag =
            std::to_string(comm->get_comm_id()) + "-" + std::to_string(sched->sched_id) + "-" +
            std::to_string(sched->get_op_id()) + "-" + std::to_string(getuid()) + "-" +
            comm->get_topo_manager().get_uuid(0);
        right_peer_socket_name =
            "/tmp/ccl-handle-" + std::to_string((rank + 1) % comm_size) + "-" + unique_tag;
        left_peer_socket_name = "/tmp/ccl-handle-" + std::to_string(rank) + "-" + unique_tag;
    }
#ifdef CCL_ENABLE_PCIE_SWITCH
    if (ccl::global_data::env().ze_ipc_exchange == ccl::ze::ipc_exchange_mode::pcie_switch) {
        // dlopen libbmemlink.so at runtime
        const char* bml_path = getenv("CCL_BMEMLINK_LIB_PATH");
        if (!bml_path) bml_path = "libbmemlink.so";
        bml_lib_handle = dlopen(bml_path, RTLD_LAZY | RTLD_LOCAL);
        CCL_THROW_IF_NOT(bml_lib_handle, "dlopen(", bml_path, ") failed: ", dlerror());

        bml_open = reinterpret_cast<bmemlink_open_fn>(dlsym(bml_lib_handle, "bmemlink_open"));
        bml_close = reinterpret_cast<bmemlink_close_fn>(dlsym(bml_lib_handle, "bmemlink_close"));
        bml_set_local_device = reinterpret_cast<bmemlink_set_local_device_fn>(dlsym(bml_lib_handle, "bmemlink_set_local_device"));
        bml_register_peer = reinterpret_cast<bmemlink_register_peer_fn>(dlsym(bml_lib_handle, "bmemlink_register_peer"));
        bml_export_handle = reinterpret_cast<bmemlink_export_handle_fn>(dlsym(bml_lib_handle, "bmemlink_export_handle"));
        bml_import_handle = reinterpret_cast<bmemlink_import_handle_fn>(dlsym(bml_lib_handle, "bmemlink_import_handle"));
        CCL_THROW_IF_NOT(bml_open && bml_close && bml_set_local_device &&
                         bml_register_peer && bml_export_handle && bml_import_handle,
                         "dlsym failed for bmemlink symbols: ", dlerror());

        int ret = bml_open(&bml_ctx);
        CCL_THROW_IF_NOT(ret == 0, "bmemlink_open failed: ", ret);

        // Set local device BDF from the stream's L0 device
        ze_device_handle_t ze_dev = sched->coll_param.stream->get_ze_device();
        ze_pci_ext_properties_t pci_props{};
        pci_props.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
        ZE_CALL(zeDevicePciGetPropertiesExt, (ze_dev, &pci_props));

        bmemlink_pci_addr_t local_bdf{};
        local_bdf.domain = static_cast<uint16_t>(pci_props.address.domain);
        local_bdf.bus = static_cast<uint8_t>(pci_props.address.bus);
        local_bdf.dev = static_cast<uint8_t>(pci_props.address.device);
        local_bdf.fn = static_cast<uint8_t>(pci_props.address.function);
        bml_set_local_device(bml_ctx, &local_bdf);

        // Register all visible GPUs as peers (UUID → local BDF).
        // Same-node peers hit this registry in pin_remote (level 1 fallback).
        // Cross-node peers miss here and fall through to the vFE route table
        // (level 2 fallback: BMEMLINK_VFE_ROUTES env var or real Astera vFE).
        uint32_t driver_count = 0;
        ZE_CALL(zeDriverGet, (&driver_count, nullptr));
        std::vector<ze_driver_handle_t> drivers(driver_count);
        ZE_CALL(zeDriverGet, (&driver_count, drivers.data()));
        for (auto drv : drivers) {
            uint32_t dev_count = 0;
            ZE_CALL(zeDeviceGet, (drv, &dev_count, nullptr));
            std::vector<ze_device_handle_t> devs(dev_count);
            ZE_CALL(zeDeviceGet, (drv, &dev_count, devs.data()));
            for (auto d : devs) {
                ze_device_properties_t dp{};
                dp.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
                ZE_CALL(zeDeviceGetProperties, (d, &dp));
                ze_pci_ext_properties_t pp{};
                pp.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
                ZE_CALL(zeDevicePciGetPropertiesExt, (d, &pp));
                bmemlink_pci_addr_t peer{};
                peer.domain = static_cast<uint16_t>(pp.address.domain);
                peer.bus = static_cast<uint8_t>(pp.address.bus);
                peer.dev = static_cast<uint8_t>(pp.address.device);
                peer.fn = static_cast<uint8_t>(pp.address.function);
                bml_register_peer(bml_ctx, dp.uuid.id, &peer);
            }
        }

        LOG_DEBUG("pcie_switch: bmemlink opened, BDF=",
                  pci_props.address.domain, ":",
                  pci_props.address.bus, ":",
                  pci_props.address.device, ".",
                  pci_props.address.function);
    }
#endif // CCL_ENABLE_PCIE_SWITCH
    create_local_ipc_handles();
    LOG_DEBUG("init completed");
}

ze_handle_exchange_entry::~ze_handle_exchange_entry() {
    if (ccl::global_data::env().ze_ipc_exchange == ccl::ze::ipc_exchange_mode::sockets) {
        close_sockets();
        unlink_sockets();
        for (int fd : opened_sockets_fds) {
            ccl::utils::close_fd(fd);
        }
        opened_sockets_fds.clear();
    }
#ifdef CCL_ENABLE_PCIE_SWITCH
    for (int fd : pcie_switch_imported_fds) {
        ccl::utils::close_fd(fd);
    }
    pcie_switch_imported_fds.clear();
    if (bml_ctx) {
        bml_close(bml_ctx);
        bml_ctx = nullptr;
    }
    if (bml_lib_handle) {
        dlclose(bml_lib_handle);
        bml_lib_handle = nullptr;
    }
#endif // CCL_ENABLE_PCIE_SWITCH
}

void ze_handle_exchange_entry::start() {
    start_buf_idx = start_peer_idx = 0;
    skip_first_send = false;
    status = ccl_sched_entry_status_started;
    if (comm_size == 1) {
        status = ccl_sched_entry_status_complete;
    }
}

uint32_t ze_handle_exchange_entry::get_remote_device_id(ccl::ze::device_info& info) {
    int idx = info.physical_idx;
    if (!ccl::global_data::env().ze_drm_bdf_support ||
        idx == ccl::ze::fd_manager::invalid_physical_idx) {
        idx = info.parent_idx; // unsigned -> signed conversion
    }
    CCL_THROW_IF_NOT(idx >= 0, "invalid device index conversion");
    return static_cast<uint32_t>(idx);
}

void ze_handle_exchange_entry::create_local_ipc_handles() {
    if (comm_size == 1) {
        this->skip_rank = rank;
    }

    // current pid of current rank
    current_pid = getpid();

    int handles_size = comm_size;
    if (sched->coll_param.ctype == ccl_coll_send || sched->coll_param.ctype == ccl_coll_recv) {
        handles_size = ccl::ze::ipc_handle_manager::pt2pt_handles_size;
    }

    handles.resize(handles_size);
    for (auto& buffers : handles) {
        buffers.resize(in_buffers.size());
    }
    LOG_DEBUG("handles size: ", handles.size(), ", in_buffers size: ", in_buffers.size());

    for (size_t buf_idx = 0; buf_idx < in_buffers.size(); buf_idx++) {
        int mem_handle = ccl::utils::invalid_mem_handle;
        auto mem_ptr = in_buffers[buf_idx].first;
        if (mem_ptr == nullptr) {
            continue;
        }

        auto mem_type = in_buffers[buf_idx].second;
        mem_info_t mem_info{};

        ze_ipc_mem_handle_t ipc_handle{};
        size_t handle_id{};
        if (rank != this->skip_rank) {
            if (mem_type == ccl::ze::ipc_mem_type::memory) {
                // zeMemGetIpcHandle requires the provided pointer to be the base of an allocation.
                // We handle this the following way: for an input buffer retrieve its base pointer
                // and the offset from this base ptr. The base ptr is used for zeMemGetIpcHandle
                // and the offset is sent to the other rank. On that rank the base ptr is retrieved
                // and offsetted to get the actual input buffer ptr.
                mem_info = get_mem_info(mem_ptr);
                sched->get_memory().handle_manager.get_handle(
                    mem_info.first, &ipc_handle, &handle_id);

                if (ccl::global_data::env().ze_ipc_exchange == ccl::ze::ipc_exchange_mode::drmfd) {
                    physical_devices = comm->get_fd_manager()->get_physical_devices();
                    mem_handle = ipc_to_mem_handle(
                        ipc_handle,
                        ccl::ze::get_device_id(sched->coll_param.stream->get_ze_device()));
                }
                else if (ccl::global_data::env().ze_ipc_exchange ==
                         ccl::ze::ipc_exchange_mode::pidfd) {
                    mem_handle = ipc_to_mem_handle(ipc_handle);
                }
                else {
                    LOG_DEBUG("don't need ipc_to_mem_handle in sockets and none mode");
                }
            }
            else if (mem_type == ccl::ze::ipc_mem_type::pool) {
                ze_ipc_event_pool_handle_t pool_handle;
                sched->get_memory().handle_manager.get_handle(
                    static_cast<ze_event_pool_handle_t>(mem_ptr), &pool_handle);
                // since ze_ipc_event_pool_handle_t and ze_ipc_mem_handle_t are similar,
                // we cast ze_ipc_event_pool_handle_t to ze_ipc_mem_handle_t, but
                // maybe this is not the most correct way
                cast_pool_to_mem_handle(&ipc_handle, &pool_handle);
            }
            else {
                CCL_THROW("unknown memory type");
            }
        }
        int handle_idx = get_handle_idx(sched->coll_param.ctype, rank);
        auto& this_handle = handles[handle_idx][buf_idx];

        this_handle.ipc_handle = ipc_handle;
        this_handle.mem_offset = mem_info.second; // offset  of this buffer on the allocation
        this_handle.mem_ptr = nullptr;
        this_handle.remote_ptr = mem_info.first; // base_ptr of this buffer on the allocation
        this_handle.mem_type = mem_type;
        this_handle.handle_id = handle_id;
        this_handle.mem_handle = mem_handle;
        this_handle.remote_pid = ccl::utils::invalid_pid;
        this_handle.remote_context_id = ccl::utils::invalid_context_id;
        this_handle.remote_mem_alloc_id = 0;
        this_handle.remote_device_id = ccl::utils::invalid_device_id;
        this_handle.device_fd = ccl::utils::invalid_fd;

        LOG_DEBUG("set IPC handle: { rank: ",
                  rank,
                  ", buf_idx: ",
                  buf_idx,
                  ", mem_type: ",
                  to_string(mem_type),
                  ", mem_handle: ",
                  mem_handle,
                  " }");
    }

#ifdef CCL_ENABLE_PCIE_SWITCH
    // For pcie_switch mode: export each buffer via bmemlink_export_handle.
    // PFN data is cached in bmemlink's ctx and served via internal TCP.
    // We only store the opaque handles (32 bytes each) for allgather.
    if (ccl::global_data::env().ze_ipc_exchange == ccl::ze::ipc_exchange_mode::pcie_switch &&
        rank != this->skip_rank) {
        ze_device_handle_t ze_dev = sched->coll_param.stream->get_ze_device();
        ze_device_properties_t dev_props{};
        dev_props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
        ZE_CALL(zeDeviceGetProperties, (ze_dev, &dev_props));

        pcie_switch_handles.resize(in_buffers.size());

        for (size_t buf_idx = 0; buf_idx < in_buffers.size(); buf_idx++) {
            auto mem_ptr = in_buffers[buf_idx].first;
            if (mem_ptr == nullptr ||
                in_buffers[buf_idx].second != ccl::ze::ipc_mem_type::memory) {
                memset(&pcie_switch_handles[buf_idx], 0, sizeof(bmemlink_handle_t));
                continue;
            }

            int handle_idx = get_handle_idx(sched->coll_param.ctype, rank);
            int dma_buf_fd = ccl::ze::get_fd_from_handle(handles[handle_idx][buf_idx].ipc_handle);

            void* base_ptr{};
            size_t alloc_size{};
            sched->get_memory().handle_manager.get_address_range(mem_ptr, &base_ptr, &alloc_size);

            bmemlink_handle_t bml_handle{};
            int ret = bml_export_handle(bml_ctx, dma_buf_fd, alloc_size,
                                        dev_props.uuid.id, &bml_handle);
            CCL_THROW_IF_NOT(ret == 0, "bmemlink_export_handle failed: ", ret);
            pcie_switch_handles[buf_idx] = bml_handle;

            LOG_DEBUG("pcie_switch: exported buf_idx=", buf_idx,
                      ", dma_buf_fd=", dma_buf_fd,
                      ", alloc_size=", alloc_size);
        }
    }
#endif // CCL_ENABLE_PCIE_SWITCH
}

int ze_handle_exchange_entry::ipc_to_mem_handle(const ze_ipc_mem_handle_t& ipc_handle,
                                                const int dev_id) {
    int dmabuf_fd;
    int mem_handle = ccl::utils::invalid_mem_handle;
    if (ccl::global_data::env().ze_ipc_exchange == ccl::ze::ipc_exchange_mode::drmfd) {
        // convert dma_buf fd to GEM handle
        memcpy(&dmabuf_fd, &ipc_handle, sizeof(dmabuf_fd));
        mem_handle = ccl::ze::fd_manager::fd_to_mem_handle(physical_devices[dev_id].fd, dmabuf_fd);
        LOG_DEBUG("device_fd: ", physical_devices[dev_id].fd);
    }
    else if (ccl::global_data::env().ze_ipc_exchange == ccl::ze::ipc_exchange_mode::pidfd) {
        memcpy(&mem_handle, &ipc_handle, sizeof(int));
    }
    else if (ccl::global_data::env().ze_ipc_exchange != ccl::ze::ipc_exchange_mode::none) {
        CCL_THROW("unexpected ipc_exchange_mode");
    }

    CCL_THROW_IF_NOT(mem_handle != ccl::utils::invalid_mem_handle,
                     "convertation failed: invalid mem_handle: ",
                     mem_handle);
    LOG_DEBUG("mem_handle: ", mem_handle);
    return mem_handle;
}

void ze_handle_exchange_entry::fill_payload(payload_t& payload, size_t buf_idx) {
    int handle_idx = get_handle_idx(sched->coll_param.ctype, rank);
    auto& this_handle = handles[handle_idx][buf_idx];

    payload.ipc_handle = this_handle.ipc_handle;
    payload.mem_handle = this_handle.mem_handle;
    payload.mem_type = this_handle.mem_type;
    payload.mem_offset = this_handle.mem_offset;
    payload.handle_id = this_handle.handle_id;
    payload.remote_pid = getpid();
    payload.remote_ptr = this_handle.remote_ptr;

    auto mem_ptr = in_buffers[buf_idx].first;
    if (mem_ptr == nullptr) {
        return;
    }

    ze_context_handle_t remote_context{};
    ze_device_handle_t remote_device{};
    ze_memory_allocation_properties_t mem_alloc_props{};

    if (!ccl::ze::get_buffer_context_and_device(
            mem_ptr, &remote_context, &remote_device, &mem_alloc_props)) {
        CCL_THROW("unable to get context from ptr\n");
    }
    ssize_t remote_context_id{ ccl::utils::invalid_context_id };
    if (!ccl::ze::get_context_global_id(remote_context, &remote_context_id)) {
        CCL_THROW("unable to get global id for context\n");
    }
    ssize_t remote_device_id{ ccl::utils::invalid_device_id };
    if ((remote_device && !ccl::ze::get_device_global_id(remote_device, &remote_device_id)) ||
        (!remote_device && ccl::global_data::env().enable_ze_cache_get_ipc_handles != 0)) {
        CCL_THROW("unable to get global id for device\n");
    }

    payload.remote_mem_alloc_id = mem_alloc_props.id;
    payload.remote_context_id = remote_context_id;
    payload.remote_device_id = remote_device_id;
}

void ze_handle_exchange_entry::fill_remote_handle(const payload_t& payload,
                                                  ze_ipc_mem_handle_t ipc_handle,
                                                  const size_t idx,
                                                  const size_t buf_idx) {
    auto& this_handle = handles[idx][buf_idx];

    this_handle.ipc_handle =
        ccl::global_data::env().ze_ipc_exchange == ccl::ze::ipc_exchange_mode::none
            ? payload.ipc_handle
            : ipc_handle;
    this_handle.mem_offset = payload.mem_offset;
    this_handle.mem_ptr = nullptr;
    this_handle.remote_ptr = payload.remote_ptr;
    this_handle.mem_type = payload.mem_type;
    this_handle.handle_id = payload.handle_id;
    this_handle.mem_handle = payload.mem_handle;
    this_handle.remote_pid = payload.remote_pid;
    this_handle.remote_context_id = payload.remote_context_id;
    this_handle.remote_device_id = payload.remote_device_id;
    this_handle.device_fd = payload.device_fd;
    this_handle.remote_mem_alloc_id = payload.remote_mem_alloc_id;

    LOG_DEBUG("get IPC handle: { peer: ",
              idx,
              ", buf_idx: ",
              buf_idx,
              ", mem_type: ",
              to_string(payload.mem_type),
              " }");
}

int ze_handle_exchange_entry::get_remote_physical_device_fd(const ssize_t remote_device_id) {
    int ret = ccl::utils::invalid_device_id;
    // empty buffers should contain remote_device_id == -1 and empty physical_devices
    if (remote_device_id >= 0 && physical_devices.size() > 0) {
        // buffers are not empty, continue filling the payload
        auto& devices = ccl::global_data::get().ze_data->devices;
        CCL_THROW_IF_NOT(static_cast<size_t>(remote_device_id) < devices.size(),
                         "remote_device_id [",
                         remote_device_id,
                         "] out of range [0; ",
                         devices.size(),
                         ")");
        auto remote_device = devices[remote_device_id];
        uint32_t remote_physical_device_id = get_remote_device_id(remote_device);
        CCL_THROW_IF_NOT(remote_physical_device_id < physical_devices.size(),
                         "remote_physical_device_id [",
                         remote_physical_device_id,
                         "] is invalid, >= ",
                         physical_devices.size());
        ret = physical_devices[remote_physical_device_id].fd;
    } // else: buffer is empty, physical device is invalid
    return ret;
}

void ze_handle_exchange_entry::common_fd_mode_exchange() {
    std::vector<payload_t> all_payloads(comm_size * in_buffers.size());
    std::vector<payload_t> local_payloads(in_buffers.size());

    for (size_t buf_idx = 0; buf_idx < in_buffers.size(); buf_idx++) {
        payload_t payload{};
        fill_payload(payload, buf_idx);
        local_payloads[buf_idx] = payload;
    }

    if (!(ccl::utils::allgather(comm->get_atl_comm(),
                                local_payloads.data(),
                                all_payloads.data(),
                                sizeof(payload_t) * in_buffers.size()))) {
        CCL_THROW("allgather exchange is failed");
    }

    for (int rank_idx = 0; rank_idx < comm_size; rank_idx++) {
        if (comm->rank() == rank_idx) {
            continue;
        }
        for (size_t buf_idx = 0; buf_idx < in_buffers.size(); buf_idx++) {
            int payload_idx = rank_idx * in_buffers.size() + buf_idx;
            if (ccl::global_data::env().ze_ipc_exchange == ccl::ze::ipc_exchange_mode::drmfd) {
                all_payloads[payload_idx].device_fd =
                    get_remote_physical_device_fd(all_payloads[payload_idx].remote_device_id);
            }

            fill_remote_handle(
                all_payloads[payload_idx],
                {}, // ipc_handle is empty, it's initialized immediately before calling zeMemOpenIpcHandle
                rank_idx,
                buf_idx);
        }
    }

    LOG_DEBUG(ccl::ze::ipc_exchange_names[ccl::global_data::env().ze_ipc_exchange],
              " mode completed, handles size: ",
              handles.size(),
              ", in_buffers size: ",
              in_buffers.size());
    sched->get_memory().handle_manager.set(handles);
}

void ze_handle_exchange_entry::pt2pt_fd_mode_exchange() {
    int peer_rank = pt2pt_info.peer_rank;

    LOG_DEBUG("pt2pt_fd_mode_exchange is chosen: in_buffers size: ",
              in_buffers.size(),
              ", rank: ",
              rank,
              ", peer_rank: ",
              peer_rank);
    for (size_t buf_idx = 0; buf_idx < in_buffers.size(); buf_idx++) {
        std::vector<payload_t> payloads(1);
        payload_t payload{};
        fill_payload(payload, buf_idx);
        ccl_sched_id_t pt2pt_ack_tag = comm->get_atl_comm()->tag_creator->get_pt2pt_ack_tag();
        if (pt2pt_info.role == ccl::utils::pt2pt_handle_exchange_role::sender) {
            ccl::utils::send(
                comm->get_atl_comm(), &payload, sizeof(payload_t), peer_rank, pt2pt_ack_tag);
            LOG_DEBUG("send: from rank: ",
                      rank,
                      " to peer_rank: ",
                      peer_rank,
                      ", payload: ",
                      &payload,
                      ", size msg: ",
                      sizeof(payload_t));
        }
        else if (pt2pt_info.role == ccl::utils::pt2pt_handle_exchange_role::receiver) {
            ccl::utils::recv(
                comm->get_atl_comm(), payloads.data(), sizeof(payload_t), peer_rank, pt2pt_ack_tag);
            LOG_DEBUG("recv: from rank: ",
                      peer_rank,
                      " in rank: ",
                      rank,
                      ", payloads: ",
                      &payload,
                      ", size msg: ",
                      sizeof(payload_t));

            for (size_t idx = 0; idx < payloads.size(); idx++) {
                if (ccl::global_data::env().ze_ipc_exchange == ccl::ze::ipc_exchange_mode::drmfd) {
                    payloads[idx].device_fd =
                        get_remote_physical_device_fd(payloads[idx].remote_device_id);
                }

                fill_remote_handle(
                    payloads[idx],
                    {}, // ipc_handle is empty, it's initialized immeadiately before calling zeMemOpenIpcHandle
                    idx,
                    buf_idx);
            }
        }
        else {
            CCL_THROW_IF_NOT("unexpected pt2pt_handle_exchange_mode,"
                             " could not idetify the role of rank");
        }
    }

    LOG_DEBUG("pt2pt_fd_mode_exchange is finished");
    sched->get_memory().handle_manager.set(handles, true);
}

int ze_handle_exchange_entry::sockets_mode_exchange() {
    if (!is_created) {
        // server
        left_peer_connect_socket =
            create_server_socket(left_peer_socket_name, &left_peer_addr, &left_peer_addr_len);

        // client
        right_peer_socket =
            create_client_socket(right_peer_socket_name, &right_peer_addr, &right_peer_addr_len);

        is_created = true;
    }

    if (!is_connected) {
        if (connect_call(
                right_peer_socket, &right_peer_addr, right_peer_addr_len, right_peer_socket_name)) {
            return ccl::utils::invalid_err_code;
        }
        is_connected = true;
    }

    if (!is_accepted) {
        if (accept_call(left_peer_connect_socket,
                        &left_peer_addr,
                        &left_peer_addr_len,
                        left_peer_socket_name,
                        left_peer_socket)) {
            return ccl::utils::invalid_err_code;
        }

        struct pollfd poll_fd {};
        poll_fd.fd = left_peer_socket;
        poll_fd.events = POLLIN;
        poll_fd.revents = 0;
        poll_fds.push_back(poll_fd);

        is_accepted = true;
    }

    CCL_THROW_IF_NOT(poll_fds.size() == 1, "unexpected poll_fds size: ", poll_fds.size());

    for (size_t buf_idx = start_buf_idx; buf_idx < in_buffers.size(); buf_idx++) {
        for (int peer_idx = start_peer_idx; peer_idx < comm_size - 1; peer_idx++) {
            int peer = (comm_size + rank - 1 - peer_idx) % comm_size;

            if ((peer_idx == 0) && !skip_first_send && (rank != this->skip_rank)) {
                // send own handle to right peer
                int send_fd = ccl::ze::get_fd_from_handle(handles[rank][buf_idx].ipc_handle);
                payload_t payload{};
                fill_payload(payload, buf_idx);
                ccl::utils::sendmsg_call(
                    right_peer_socket, send_fd, &payload, sizeof(payload_t), rank);
                skip_first_send = true;
            }

            if (peer == this->skip_rank)
                continue;

            int poll_ret = poll(&poll_fds[0], poll_fds.size(), timeout_ms);

            if (poll_ret == poll_expire_err_code) {
                return ccl::utils::invalid_err_code;
            }
            else if (poll_ret == POLL_ERR) {
                CCL_THROW("poll: error: ", strerror(errno), ", ret: ", poll_ret);
            }

            CCL_THROW_IF_NOT(poll_ret > 0, "unexpected poll ret: ", poll_ret);

            if (poll_fds[0].revents & POLLIN) {
                int recv_fd = ccl::utils::invalid_fd;

                // recv data from left peer
                payload_t payload{};
                ccl::utils::recvmsg_call(
                    left_peer_socket, &recv_fd, &payload, sizeof(payload_t), rank);

                ze_ipc_mem_handle_t tmp_handle = ccl::ze::get_handle_from_fd(recv_fd);

                // we don't know anything about the memory type on the other side,
                // so we take it from our list. This assumes that the lists of types (exactly types)
                // on the sending and receiving side are the same in both value and quantity
                fill_remote_handle(payload, tmp_handle, peer, buf_idx);

                if (peer_idx < (comm_size - 2)) {
                    // proxy data to right peer
                    ccl::utils::sendmsg_call(
                        right_peer_socket, recv_fd, &payload, sizeof(payload), rank);
                }
                opened_sockets_fds.push_back(recv_fd);

                start_peer_idx++;
            }
            else if (poll_fds[0].revents & POLLERR) {
                CCL_THROW("poll: POLLERR, buf_idx: ", buf_idx, ", peer_idx ", peer_idx);
            }
            else if (poll_fds[0].revents & POLLHUP) {
                CCL_THROW("poll: POLLHUP, buf_idx: ", buf_idx, ", peer_idx ", peer_idx);
            }
            else {
                LOG_TRACE("poll: nothing to receive, buf_idx: ", buf_idx, ", peer_idx ", peer_idx);
                // nothing to receive
                // continue with the same buf_idx/peer_idx in the next update() call
                return ccl::utils::invalid_err_code;
            }
        }
        start_peer_idx = 0;
        skip_first_send = false;
        start_buf_idx++;
    }

    LOG_DEBUG("handles size: ", handles.size(), ", in_buffers size: ", in_buffers.size());

    sched->get_memory().handle_manager.set(handles);

    if (ccl::global_data::env().enable_close_fd_wa) {
        // in order to avoid possibility of reaching an opened fd limit in case of async execution
        // (when a user submits multiple operations and waits for them keeping the corresponding
        // ccl events and master scheds alive), we need to close sockets as soon as we can instead
        // of waiting till destruction of the entry.
        close_sockets();
    }
    LOG_DEBUG("sockets_mode_exchange completed");
    return 0;
}

#ifdef CCL_ENABLE_PCIE_SWITCH
void ze_handle_exchange_entry::pcie_switch_mode_exchange() {
    // Combined payload: metadata + bmemlink handle per buffer (single allgather)
    struct pcie_switch_combined_t {
        payload_t payload;
        bmemlink_handle_t bml_handle;
    };

    size_t buf_count = in_buffers.size();

    // Pack local data
    std::vector<pcie_switch_combined_t> local_combined(buf_count);
    for (size_t buf_idx = 0; buf_idx < buf_count; buf_idx++) {
        fill_payload(local_combined[buf_idx].payload, buf_idx);
        memset(&local_combined[buf_idx].bml_handle, 0, sizeof(bmemlink_handle_t));
        if (buf_idx < pcie_switch_handles.size()) {
            local_combined[buf_idx].bml_handle = pcie_switch_handles[buf_idx];
        }
    }

    // Single allgather: exchange both metadata and bmemlink handles at once
    std::vector<pcie_switch_combined_t> all_combined(comm_size * buf_count);
    if (!(ccl::utils::allgather(comm->get_atl_comm(),
                                local_combined.data(),
                                all_combined.data(),
                                sizeof(pcie_switch_combined_t) * buf_count))) {
        CCL_THROW("pcie_switch: allgather failed");
    }

    // For each remote rank, import each buffer via bmemlink_import_handle
    for (int rank_idx = 0; rank_idx < comm_size; rank_idx++) {
        if (rank_idx == rank) continue;

        for (size_t buf_idx = 0; buf_idx < buf_count; buf_idx++) {
            const auto& remote = all_combined[rank_idx * buf_count + buf_idx];

            // Check if handle is non-zero (has valid export)
            bmemlink_handle_t zero_handle{};
            bool non_empty = (memcmp(&remote.bml_handle, &zero_handle, sizeof(zero_handle)) != 0);

            ze_ipc_mem_handle_t imported_handle{};
            if (non_empty) {
                int imported_fd = -1;
                int ret = bml_import_handle(bml_ctx, &remote.bml_handle, &imported_fd);
                CCL_THROW_IF_NOT(ret == 0,
                                 "pcie_switch: bmemlink_import_handle failed: ", ret,
                                 ", rank_idx=", rank_idx, ", buf_idx=", buf_idx);

                imported_handle = ccl::ze::get_handle_from_fd(imported_fd);
                pcie_switch_imported_fds.push_back(imported_fd);

                LOG_DEBUG("pcie_switch: imported rank_idx=", rank_idx,
                          ", buf_idx=", buf_idx, ", fd=", imported_fd);
            }

            fill_remote_handle(remote.payload, imported_handle, rank_idx, buf_idx);
        }
    }

    LOG_DEBUG("pcie_switch mode completed, handles size: ",
              handles.size(), ", in_buffers size: ", in_buffers.size());
    sched->get_memory().handle_manager.set(handles);
}
#endif // CCL_ENABLE_PCIE_SWITCH

void ze_handle_exchange_entry::update() {
    if (ccl::global_data::env().ze_ipc_exchange == ccl::ze::ipc_exchange_mode::sockets) {
        if (sched->coll_param.ctype == ccl_coll_send || sched->coll_param.ctype == ccl_coll_recv) {
            CCL_THROW(
                "sockets ipc_exchange_mode is not supported for pt2pt operations, use drmfd or pidfd");
        }

        if (sockets_mode_exchange()) {
            return;
        }
    }
#ifdef CCL_ENABLE_PCIE_SWITCH
    else if (ccl::global_data::env().ze_ipc_exchange == ccl::ze::ipc_exchange_mode::pcie_switch) {
        if (sched->coll_param.ctype == ccl_coll_send || sched->coll_param.ctype == ccl_coll_recv) {
            CCL_THROW("pcie_switch does not support pt2pt operations yet");
        }
        pcie_switch_mode_exchange();
    }
#endif // CCL_ENABLE_PCIE_SWITCH
    else if (ccl::global_data::env().ze_ipc_exchange == ccl::ze::ipc_exchange_mode::drmfd ||
             ccl::global_data::env().ze_ipc_exchange == ccl::ze::ipc_exchange_mode::pidfd ||
             ccl::global_data::env().ze_ipc_exchange == ccl::ze::ipc_exchange_mode::none) {
        if (sched->coll_param.ctype == ccl_coll_send || sched->coll_param.ctype == ccl_coll_recv) {
            pt2pt_fd_mode_exchange();
        }
        else {
            common_fd_mode_exchange();
        }
    }
    else {
        CCL_THROW("unexpected ipc_exchange_mode");
    }
    status = ccl_sched_entry_status_complete;

    LOG_DEBUG("completed: ", name());
}

int ze_handle_exchange_entry::create_server_socket(const std::string& socket_name,
                                                   struct sockaddr_un* socket_addr,
                                                   int* addr_len) {
    int ret = 0;
    memset(&(*socket_addr), 0, sizeof((*socket_addr)));

    int sock = socket(AF_UNIX, SOCK_STREAM, 0);
    if (sock < 0) {
        unlink_sockets();

        CCL_THROW("cannot create a server socket: ",
                  sock,
                  ", errno: ",
                  strerror(errno),
                  ", socket_name: ",
                  socket_name,
                  ", ",
                  to_string(ccl::utils::get_fd_info()));
    }

    socket_addr->sun_family = AF_UNIX;
    strncpy(socket_addr->sun_path, socket_name.c_str(), sizeof(socket_addr->sun_path) - 1);
    socket_addr->sun_path[sizeof(socket_addr->sun_path) - 1] = '\0';
    *addr_len = sizeof((*socket_addr));

    ret = fcntl(sock, F_SETFL, O_NONBLOCK);
    CCL_THROW_IF_NOT(
        !ret, "fcntl error: ", ret, ", errno: ", strerror(errno), ", socket_name: ", socket_name);

    unlink(socket_name.c_str());

    ret = bind(sock, ((struct sockaddr*)&(*socket_addr)), *addr_len);
    CCL_THROW_IF_NOT(
        !ret, "bind error: ", ret, ", errno: ", strerror(errno), ", socket_name: ", socket_name);

    ret = listen(sock, comm_size);
    CCL_THROW_IF_NOT(
        !ret, "listen error: ", ret, ", errno: ", strerror(errno), ", socket_name: ", socket_name);

    return sock;
}

int ze_handle_exchange_entry::create_client_socket(const std::string& socket_name,
                                                   struct sockaddr_un* socket_addr,
                                                   int* addr_len) {
    memset(&(*socket_addr), 0, sizeof(*(socket_addr)));

    int sock = socket(AF_UNIX, SOCK_STREAM, 0);
    CCL_THROW_IF_NOT(sock >= 0,
                     "cannot create a client socket: ",
                     sock,
                     ", errno: ",
                     strerror(errno),
                     ", ",
                     to_string(ccl::utils::get_fd_info()));

    socket_addr->sun_family = AF_UNIX;
    strncpy(socket_addr->sun_path, socket_name.c_str(), sizeof(socket_addr->sun_path) - 1);
    socket_addr->sun_path[sizeof(socket_addr->sun_path) - 1] = '\0';
    *addr_len = sizeof((*socket_addr));

    return sock;
}

int ze_handle_exchange_entry::accept_call(int connect_socket,
                                          struct sockaddr_un* socket_addr,
                                          int* addr_len,
                                          const std::string& socket_name,
                                          int& sock) {
    sock = accept(connect_socket, ((struct sockaddr*)&(*socket_addr)), ((socklen_t*)&(*addr_len)));
    if (sock < 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            LOG_TRACE("accept eagain: ", strerror(errno), ", socket_name: ", socket_name);
            return errno;
        }

        CCL_THROW("accept error: ",
                  strerror(errno),
                  " sock: ",
                  sock,
                  ", socket_name: ",
                  socket_name,
                  ", ",
                  to_string(ccl::utils::get_fd_info()));
    }

    LOG_DEBUG("accept from [", comm->rank(), "] (wait) on: ", socket_name);
    return 0;
}

int ze_handle_exchange_entry::connect_call(int sock,
                                           struct sockaddr_un* socket_addr,
                                           int addr_len,
                                           const std::string& socket_name) {
    int ret = connect(sock, ((struct sockaddr*)&(*socket_addr)), addr_len);
    if (ret < 0) {
        if (errno == ECONNREFUSED || errno == ENOENT) {
            return errno;
        }
        CCL_THROW(
            "connect error: ", ret, ", errno: ", strerror(errno), ", socket_name: ", socket_name);
    }

    LOG_DEBUG("connect from: [",
              comm->rank(),
              "] to [",
              (comm->rank() - 1 + comm->size()) % comm->size(),
              "] with: ",
              socket_name);

    return 0;
}

ze_handle_exchange_entry::mem_info_t ze_handle_exchange_entry::get_mem_info(const void* ptr) {
    void* base_ptr{};
    size_t alloc_size{};
    sched->get_memory().handle_manager.get_address_range(ptr, &base_ptr, &alloc_size);
    return { base_ptr, static_cast<const char*>(ptr) - static_cast<char*>(base_ptr) };
}

void ze_handle_exchange_entry::unlink_sockets() {
    unlink(left_peer_socket_name.c_str());
}

void ze_handle_exchange_entry::close_sockets() {
    // use the flag to protect from double close: right now we close sockets
    // in update() but this close is under env variable, so we need to close
    // the socket during entry's destruction, to make sure we don't have any
    // open sockets left.
    if (!sockets_closed) {
        ccl::utils::close_fd(left_peer_connect_socket);
        ccl::utils::close_fd(left_peer_socket);
        ccl::utils::close_fd(right_peer_socket);
        sockets_closed = true;
    }
}

int ze_handle_exchange_entry::get_handle_idx(ccl_coll_type ctype, int rank_arg) {
    int idx = rank_arg;
    if (ctype == ccl_coll_send || ctype == ccl_coll_recv) {
        idx = 0;
    }
    return idx;
}

void ze_handle_exchange_entry::dump_detail(std::stringstream& str) const {
    ccl_logger::format(str,
                       "comm ",
                       comm->to_string(),
                       ", right_peer ",
                       right_peer_socket_name,
                       ", left_peer ",
                       left_peer_socket_name,
                       ", in_buffers size ",
                       in_buffers.size(),
                       ", handles size ",
                       handles.size(),
                       "\n");
}
