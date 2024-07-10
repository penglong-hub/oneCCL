#include "coll/algorithms/utils/sycl_selection.hpp"

std::vector<sycl::event> get_sycl_events(const ccl::vector_class<ccl::event>& deps) {
    std::vector<sycl::event> ret;
    for (auto& dep : deps) {
        ret.push_back(dep.get_native());
    }
    return ret;
}

ccl_selector_param create_ccl_selector_param(ccl_coll_type ctype,
                                             size_t count,
                                             ccl::datatype dtype,
                                             ccl_comm* comm,
                                             ccl_stream* stream,
                                             void* buf,
                                             ccl::reduction reduction,
                                             bool is_vector_buf,
                                             bool is_sycl_buf,
                                             int peer_rank,
                                             ccl_coll_algo hint_algo,
                                             bool is_scaleout) {
    ccl_selector_param param;
    param.ctype = ctype;
    param.count = count;
    param.dtype = ccl::global_data::get().dtypes->get(dtype);
    param.reduction = reduction;
    param.comm = comm;
    param.stream = stream;
    param.buf = buf;
    param.is_vector_buf = is_vector_buf;

    param.is_sycl_buf = is_sycl_buf;

    param.peer_rank = peer_rank;
    param.hint_algo = hint_algo;
    param.is_scaleout = is_scaleout;

    return param;
}

bool can_use_sycl_kernels(const ccl_selector_param& param) {
    auto supported_colls = { ccl_coll_allgatherv, ccl_coll_allreduce, ccl_coll_reduce_scatter };
    RETURN_FALSE_IF(!checkers::is_coll_supported(supported_colls, param.ctype),
                    "coll is not supported");
    // if user specified algo explicitly as e.g. direct, topo and etc.,
    // then it should fallback from sycl kernels to requested algo by user.
    // Otherwise, it should use sycl kernels. This is a temporary solution,
    // until we will have a proper algo selection for sycl kernels like
    // adding sycl_algo field to ccl_coll_algo and add that logic in selector part.
    RETURN_FALSE_IF(((ccl::global_data::env().allreduce_algo_raw.length() != 0) ||
                     (ccl::global_data::env().allgatherv_algo_raw.length() != 0) ||
                     (ccl::global_data::env().reduce_scatter_algo_raw.length() != 0)),
                    "algo of coll: ",
                    ccl_coll_type_to_str(param.ctype),
                    " is specified explicitly not be sycl algo");

    // these fields are not expected to be set for sycl kernels
    CCL_THROW_IF_NOT(!param.is_vector_buf, "unexpected is_vector_buf value");
    CCL_THROW_IF_NOT(!param.is_sycl_buf, "unexpected is_sycl_buf value");
    CCL_THROW_IF_NOT(param.peer_rank == CCL_INVALID_PEER_RANK_IDX, "unexpected peer_rank value");
    CCL_THROW_IF_NOT(!param.is_scaleout, "unexpected is_scaleout value");

    size_t local_proc_count = ccl::global_data::get().get_local_proc_count();
    int comm_size = param.comm->size();

    LOG_DEBUG("coll ",
              ccl_coll_type_to_str(param.ctype),
              ", local_proc_count ",
              local_proc_count,
              ", comm ",
              param.comm->to_string());

    RETURN_FALSE_IF(!checkers::is_gpu_stream(param), "non-gpu stream is not supported");
    RETURN_FALSE_IF(!checkers::is_device_buf(param), "non-device buffers is not supported");
    RETURN_FALSE_IF(!checkers::is_l0_backend(param), "non-l0 backend is not supported");

    // Removed duplicate check for backend_mode::native
    RETURN_FALSE_IF(ccl::global_data::env().backend != backend_mode::native,
                    "stub backend is not supported");

    RETURN_FALSE_IF(!param.comm->get_even_comm().get(), "sub-communicators are not available");
    RETURN_FALSE_IF(ccl::global_data::env().worker_count != 1, "unsupported count of workers");
    RETURN_FALSE_IF(param.count == 0, "zero count is not supported");
#ifdef CCL_ENABLE_SYCL
    // it hangs if we try to use sycl kernels without ze cache
    RETURN_FALSE_IF(ccl::global_data::env().enable_ze_cache == 0, "ze cache is not enabled");
    RETURN_FALSE_IF(!param.comm->get_topo_manager().has_p2p_access(),
                    "no p2p access between devices");
    RETURN_FALSE_IF(!param.comm->get_topo_manager().has_all_vertices_connected(),
                    "no connection between vertices");
    RETURN_FALSE_IF(!param.comm->get_topo_manager().has_same_ppn(),
                    "ppn is not the same among the nodes");
    RETURN_FALSE_IF(!param.comm->get_topo_manager().has_same_domains(),
                    "processes are not properly distributed among domains");

    const ccl::topo_manager& topo_manager = param.comm->get_topo_manager();
    bool is_single_node = topo_manager.is_single_node;
    bool is_oversubscription = topo_manager.has_oversubscription();
    bool is_dtype_supported =
        (param.dtype.idx() == ccl::datatype::float16 ||
         param.dtype.idx() == ccl::datatype::bfloat16 ||
         param.dtype.idx() == ccl::datatype::float32 || param.dtype.idx() == ccl::datatype::int32);

    // Common conditions for all collective operations
    RETURN_FALSE_IF(!ccl::global_data::env().enable_sycl_kernels, "SYCL kernels are not enabled");
    RETURN_FALSE_IF(!param.stream->get_native_stream().is_in_order(), "Stream is not in order");
    RETURN_FALSE_IF(!is_dtype_supported, "Data type is not supported");
    RETURN_FALSE_IF(is_oversubscription, "Oversubscription is not allowed");

    // Conditions specific to allreduce
    if (param.ctype == ccl_coll_allreduce) {
        RETURN_FALSE_IF(param.reduction != ccl::reduction::sum,
                        "Allreduce only supports sum reduction");
        RETURN_FALSE_IF(
            (is_single_node && comm_size != local_proc_count) ||
                (!is_single_node && param.comm->get_node_comm()->size() != local_proc_count),
            "Allreduce condition for single/multi-node not met");
    }

    // Conditions specific to allgatherv and reduce_scatter
    if (param.ctype == ccl_coll_allgatherv || param.ctype == ccl_coll_reduce_scatter) {
        RETURN_FALSE_IF(!is_single_node, "Allgatherv and Reduce_scatter require single node");
        RETURN_FALSE_IF(
            comm_size != local_proc_count,
            "Allgatherv and Reduce_scatter require comm size to match local proc count");
        if (param.ctype == ccl_coll_reduce_scatter) {
            RETURN_FALSE_IF(param.reduction != ccl::reduction::sum,
                            "Reduce_scatter only supports sum reduction");
        }
    }

    if (!ccl::global_data::env().disable_ze_port_check) {
        RETURN_FALSE_IF(!checkers::is_single_card(param) && topo_manager.has_failed_ports(),
                        "failed fabric ports");
    }

    if (!ccl::global_data::env().disable_ze_family_check) {
        RETURN_FALSE_IF(checkers::is_family1_card(param) && !checkers::is_single_card(param),
                        "multi-card ",
                        ccl_coll_type_to_str(param.ctype),
                        " is not supported for family1");
    }

    if (checkers::is_unknown_device_family(param)) {
        LOG_WARN("Applying sycl-kernels, but device family is not recognized");
    }

#endif // CCL_ENABLE_SYCL

    return true;
}
