#include "coll/selection/selection.hpp"

template <>
std::map<ccl_coll_reduce_scatter_algo, std::string>
    ccl_algorithm_selector_helper<ccl_coll_reduce_scatter_algo>::algo_names = {
        std::make_pair(ccl_coll_reduce_scatter_direct, "direct"),
        std::make_pair(ccl_coll_reduce_scatter_ring, "ring"),
#ifdef CCL_ENABLE_SYCL
        std::make_pair(ccl_coll_reduce_scatter_topo, "topo"),
#endif // CCL_ENABLE_SYCL
    };

ccl_algorithm_selector<ccl_coll_reduce_scatter>::ccl_algorithm_selector() {
    if (ccl::global_data::env().atl_transport == ccl_atl_ofi)
        insert(main_table, 0, CCL_SELECTION_MAX_COLL_SIZE, ccl_coll_reduce_scatter_ring);
    else if (ccl::global_data::env().atl_transport == ccl_atl_mpi)
        insert(main_table, 0, CCL_SELECTION_MAX_COLL_SIZE, ccl_coll_reduce_scatter_direct);

    insert(fallback_table, 0, CCL_SELECTION_MAX_COLL_SIZE, ccl_coll_reduce_scatter_ring);

    // scale-out table by default duplicates the main table
    // TODO: fill the table with algorithms which is suitable for the better scale-out performance.
    // Explanation: when implementing it was a simple scenario that does not contradict with the selection logic.
    // If there are no environemnt variable provided, scale-out path will go through the scaleout_table like it is a main_table
    // and use fallback path if nothing is suitable. Correct default behavior of each algorithm`s scale-out path is another task with discussion
    // and performance measurements.
    scaleout_table = main_table;
}

template <>
bool ccl_algorithm_selector_helper<ccl_coll_reduce_scatter_algo>::can_use(
    ccl_coll_reduce_scatter_algo algo,
    const ccl_selector_param& param,
    const ccl_selection_table_t<ccl_coll_reduce_scatter_algo>& table) {
    bool can_use = true;

    if (algo == ccl_coll_reduce_scatter_topo && !ccl_can_use_topo_algo(param)) {
        can_use = false;
    }
    else if (algo == ccl_coll_reduce_scatter_direct &&
             (ccl::global_data::env().atl_transport == ccl_atl_ofi))
        can_use = false;

    return can_use;
}

CCL_SELECTION_DEFINE_HELPER_METHODS(ccl_coll_reduce_scatter_algo,
                                    ccl_coll_reduce_scatter,
                                    ccl::global_data::env().reduce_scatter_algo_raw,
                                    param.count,
                                    ccl::global_data::env().reduce_scatter_scaleout_algo_raw);
