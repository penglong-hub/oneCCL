#!/bin/bash

SCRIPT_DIR=$(cd $(dirname "${BASH_SOURCE}") && pwd -P)
ROOT_DIR="$(dirname "${SCRIPT_DIR}")"
BASENAME="$(basename $0 .sh)"
TEST_LOG="${BASENAME}.log"

source ${ROOT_DIR}/utils.sh

make_common_actions ${SCRIPT_DIR} ${TEST_LOG} "sycl"

export CCL_ALLREDUCE=topo
export CCL_ALLGATHERV=topo
export CCL_ALLTOALLV=topo
export CCL_ALLTOALL=topo
export CCL_REDUCE=topo
export CCL_ALLREDUCE_SCALEOUT="recursive_doubling:0-8192;rabenseifner:8193-65536;ring:65537-max"
export CCL_ALLGATHERV_SCALEOUT=ring
export CCL_ALLTOALL_SCALEOUT=scatter
export CCL_ALLTOALLV_SCALEOUT=scatter
export CCL_REDUCE_SCALEOUT=tree

export SYCL_DEVICE_FILTER=level_zero

transports="mpi ofi"
worker_counts="1 2"
ppns="2 4"

multi_workers_modes="0 1"
cache_modes="0 1"

colls="allreduce reduce alltoallv alltoall allgatherv"

bench_options="-w 1 -i 2 -c all -j off -y 512,32768,2097152 -b sycl $(get_default_bench_dtype)"

function check_algo_count_not_zero() {
    algo_count=$1

    if [[ "${algo_count}" == "0" ]]
    then
        echo "Failed algo count: ${algo_count}"
        exit 1
    fi
}

function check_env_parsing() {
    log_path=$1
    env_to_parse=$2
    selection_str=$3

    parsed_str="${env_to_parse}: ${selection_str}"
    log_str=`grep -E -i "${parsed_str}" ${log_path}`
    if [[ "${log_str}" == "" ]]
    then
        echo "Failed ${env_to_parse} parsing!"
        exit 1
    fi
}

check_scaleout_allgatherv_selection () {
    log_path=$1

    check_env_parsing ${log_path} "CCL_ALLGATHERV" ${CCL_ALLGATHERV}
    check_env_parsing ${log_path} "CCL_ALLGATHERV_SCALEOUT" ${CCL_ALLGATHERV_SCALEOUT}

    # checking algorithms selection
    topo_count=`grep -E -i "get: selected algo: coll allgatherv, count [[:digit:]]+, algo topo" ${log_path} | wc -l`
    ring_count=`grep -E -i "get: selected scale-out algo: coll allgatherv, count [[:digit:]]+, algo ring" ${log_path} | wc -l`

    # TODO: MLSL-1684 uncomment when completed
    # check_algo_count_not_zero ${topo_count}
    # check_algo_count_not_zero ${ring_count}

    # checking algorithms building
    ring_build_count=`grep -E -i "ccl_coll_build_ring_allgatherv: build ring allgatherv" ${log_path} | wc -l`

    # TODO: MLSL-1684 uncomment when completed
    # check_algo_count_not_zero ${ring_build_count}
}

check_scaleout_alltoall_selection () {
    log_path=$1

    check_env_parsing ${log_path} "CCL_ALLTOALL" ${CCL_ALLTOALL}
    check_env_parsing ${log_path} "CCL_ALLTOALL_SCALEOUT" ${CCL_ALLTOALL_SCALEOUT}

    # checking algorithms selection
    topo_count=`grep -E -i "get: selected algo: coll alltoall, count [[:digit:]]+, algo topo" ${log_path} | wc -l`
    scatter_count=`grep -E -i "get: selected scale-out algo: coll alltoallv, count [[:digit:]]+, algo scatter" ${log_path} | wc -l`

    # TODO: MLSL-1684 uncomment when completed
    # check_algo_count_not_zero ${topo_count}
    # check_algo_count_not_zero ${scatter_count}

    # checking algorithms building
    scatter_build_count=`grep -E -i "ccl_coll_build_scatter_alltoallv: build scatter alltoallv" ${log_path} | wc -l`

    # TODO: MLSL-1684 uncomment when completed
    # check_algo_count_not_zero ${scatter_build_count}
}

check_scaleout_alltoallv_selection () {
    log_path=$1

    check_env_parsing ${log_path} "CCL_ALLTOALLV" ${CCL_ALLTOALLV}
    check_env_parsing ${log_path} "CCL_ALLTOALLV_SCALEOUT" ${CCL_ALLTOALLV_SCALEOUT}

    # checking algorithms selection
    topo_count=`grep -E -i "get: selected algo: coll alltoallv, count [[:digit:]]+, algo topo" ${log_path} | wc -l`
    scatter_count=`grep -E -i "get: selected scale-out algo: coll alltoallv, count [[:digit:]]+, algo scatter" ${log_path} | wc -l`

    # TODO: MLSL-1684 uncomment when completed
    # check_algo_count_not_zero ${topo_count}
    # check_algo_count_not_zero ${scatter_count}

    # checking algorithms building
    scatter_build_count=`grep -E -i "ccl_coll_build_scatter_alltoallv: build scatter alltoallv" ${log_path} | wc -l`

    # TODO: MLSL-1684 uncomment when completed
    # check_algo_count_not_zero ${scatter_build_count}
}

check_scaleout_reduce_selection () {
    log_path=$1

    check_env_parsing ${log_path} "CCL_REDUCE" ${CCL_REDUCE}
    check_env_parsing ${log_path} "CCL_REDUCE_SCALEOUT" ${CCL_REDUCE_SCALEOUT}

    # checking algorithms selection
    topo_count=`grep -E -i "get: selected algo: coll reduce, count [[:digit:]]+, algo topo" ${log_path} | wc -l`
    tree_count=`grep -E -i "get: selected scale-out algo: coll reduce, count [[:digit:]]+, algo tree" ${log_path} | wc -l`

    # TODO: MLSL-1684 uncomment when completed
    # check_algo_count_not_zero ${topo_count}
    # check_algo_count_not_zero ${tree_count}

    # checking algorithms building
    tree_build_count=`grep -E -i "ccl_coll_build_binomial_reduce: build binomial reduce" ${log_path} | wc -l`

    # TODO: MLSL-1684 uncomment when completed
    # check_algo_count_not_zero ${tree_build_count}
}

check_scaleout_allreduce_selection() {
    log_path=$1

    check_env_parsing ${log_path} "CCL_ALLREDUCE" ${CCL_ALLREDUCE}
    check_env_parsing ${log_path} "CCL_ALLREDUCE_SCALEOUT" ${CCL_ALLREDUCE_SCALEOUT}

    # checking algorithms selection
    topo_count=`grep -E -i "get: selected algo: coll allreduce, count [[:digit:]]+, algo topo" ${log_path} | wc -l`
    recursive_doubling_count=`grep -E -i "get: selected scale-out algo: coll allreduce, count [[:digit:]]+, algo recursive_doubling" ${log_path} | wc -l`
    rabenseifner_count=`grep -E -i "get: selected scale-out algo: coll allreduce, count [[:digit:]]+, algo rabenseifner" ${log_path} | wc -l`
    ring_count=`grep -E -i "get: selected scale-out algo: coll allreduce, count [[:digit:]]+, algo ring" ${log_path} | wc -l`

    # TODO: MLSL-1684 uncomment when completed
    # check_algo_count_not_zero ${topo_count}
    # check_algo_count_not_zero ${recursive_doubling_count}
    # check_algo_count_not_zero ${rabenseifner_count}
    # check_algo_count_not_zero ${ring_count}

    # checking algorithms building
    ring_build_count=`grep -E -i "ccl_coll_build_ring_allreduce: build ring allreduce" ${log_path} | wc -l`
    rabenseifner_build_count=`grep -E -i "ccl_coll_build_rabenseifner_allreduce: build Rabenseifner's allreduce" ${log_path} | wc -l`
    recursive_doubling_build_count=`grep -E -i "ccl_coll_build_recursive_doubling_allreduce: build recursive_doubling allreduce" ${log_path} | wc -l`

    # TODO: MLSL-1684 uncomment when completed
    # check_algo_count_not_zero ${ring_build_count}
    # check_algo_count_not_zero ${rabenseifner_build_count}
    # check_algo_count_not_zero ${recursive_doubling_build_count}
}

check_scaleout_selection() {
    log_path=$1
    coll=$2

    if [[ "${coll}" == "allreduce" ]]
    then
        check_scaleout_allreduce_selection ${log_path}
    elif [[ "${coll}" == "allgatherv" ]]
    then
        check_scaleout_allgatherv_selection ${log_path}
    elif [[ "${coll}" == "alltoall" ]]
    then
        check_scaleout_alltoall_selection ${log_path}
    elif [[ "${coll}" == "alltoallv" ]]
    then
        check_scaleout_alltoallv_selection ${log_path}
    elif [[ "${coll}" == "reduce" ]]
    then
        check_scaleout_reduce_selection ${log_path}
    else
        echo "Unknow collective!"
    fi
}

for coll in ${colls}
do
    for transport in ${transports}
    do
        for ppn in ${ppns}
        do
            for worker_count in ${worker_counts}
            do
                for multi_worker in ${multi_workers_modes}
                do
                    # unsupported number of workers for topo algorithm
                    # check ccl_can_use_topo_algo function for details
                    if [[ "${multi_worker}" == "0" ]] && [[ "${worker_count}" == "2" ]]
                    then
                        continue
                    fi
                    if [[ "${coll}" == "alltoallv" || "${coll}" == "alltoall" ]]
                    then
                        export CCL_ZE_BIDIR_ALGO=1
                    fi
                    for cache_mode in ${cache_modes}
                    do
                        cmd="CCL_ATL_TRANSPORT=${transport}"
                        cmd+=" CCL_WORKER_COUNT=${worker_count}"
                        cmd+=" CCL_ZE_MULTI_WORKERS=${multi_worker}"
                        cmd+=" CCL_LOG_LEVEL=debug"
                        cmd+=" mpiexec -l -n $((${ppn}*2)) -ppn ${ppn} ${SCRIPT_DIR}/benchmark"
                        cmd+=" ${bench_options} -p ${cache_mode} -l ${coll} > ${TEST_LOG} 2>&1"
                        run_cmd "${cmd}"
                        check_scaleout_selection ${TEST_LOG} ${coll}
                        check_log ${TEST_LOG}
                        rm ${TEST_LOG}
                    done
                done
            done
        done
    done
done

echo "Pass"
