#!/bin/bash

SCRIPT_DIR=$(cd $(dirname "${BASH_SOURCE}") && pwd -P)
ROOT_DIR="$(dirname "${SCRIPT_DIR}")"
BASENAME="$(basename $0 .sh)"
TEST_LOG="${BASENAME}.log"

source ${ROOT_DIR}/utils.sh

make_common_actions ${SCRIPT_DIR} ${TEST_LOG} "sycl"

export CCL_ALLREDUCE=topo
export CCL_ALLREDUCE_SCALEOUT="recursive_doubling:0-8192;rabenseifner:8193-1048576;ring:1048577-max"

export SYCL_DEVICE_FILTER=level_zero

transports="mpi ofi"
worker_counts="1 2"
ppns="2 4"

multi_workers_modes="0 1"
cache_modes="0 1"

bench_options="-w 1 -i 2 -c all -l allreduce -j off -y 512,16384,2097152 -b sycl $(get_default_bench_dtype)"

function check_algo_count() {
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

check_scaleout_selection () {
    log_path=$1

    check_env_parsing ${log_path} "CCL_ALLREDUCE" ${CCL_ALLREDUCE}
    check_env_parsing ${log_path} "CCL_ALLREDUCE_SCALEOUT" ${CCL_ALLREDUCE_SCALEOUT}

    # checking algorithms selection
    topo_count=`grep -E -i "get: selected algo: coll allreduce, count [[:digit:]]+, algo topo" ${log_path} | wc -l`
    recursive_doubling_count=`grep -E -i "get: selected scale-out algo: coll allreduce, count (128|256|512), algo recursive_doubling" ${log_path} | wc -l`
    rabenseifner_count=`grep -E -i "get: selected scale-out algo: coll allreduce, count (4096|8192|16384), algo rabenseifner" ${log_path} | wc -l`
    ring_count=`grep -E -i "get: selected scale-out algo: coll allreduce, count (524288|1048576|2097152), algo ring" ${log_path} | wc -l`

    # TODO: MLSL-1684 uncomment when completed
    # check_algo_count ${topo_count}
    # check_algo_count ${recursive_doubling_count}
    # check_algo_count ${rabenseifner_count}
    # check_algo_count ${ring_count}

    # checking algorithms builing
    ring_build_count=`grep -E -i "ccl_coll_build_ring_allreduce: build ring allreduce" ${log_path} | wc -l`
    rabenseifner_build_count=`grep -E -i "ccl_coll_build_rabenseifner_allreduce: build Rabenseifner's allreduce" ${log_path} | wc -l`
    recursive_doubling_build_count=`grep -E -i "ccl_coll_build_recursive_doubling_allreduce: build recursive_doubling allreduce" ${log_path} | wc -l`

    # TODO: MLSL-1684 uncomment when completed
    # check_algo_count ${ring_build_count}
    # check_algo_count ${rabenseifner_build_count}
    # check_algo_count ${recursive_doubling_build_count}
}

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
                for cache_mode in ${cache_modes}
                do
                    cmd="CCL_ATL_TRANSPORT=${transport}"
                    cmd+=" CCL_WORKER_COUNT=${worker_count}"
                    cmd+=" CCL_ZE_MULTI_WORKERS=${multi_worker}"
                    cmd+=" CCL_LOG_LEVEL=debug"
                    cmd+=" mpiexec -l -n $((${ppn}*2)) -ppn ${ppn} ${SCRIPT_DIR}/benchmark"
                    cmd+=" ${bench_options} -p ${cache_mode} > ${TEST_LOG} 2>&1"
                    run_cmd "${cmd}"
                    check_scaleout_selection ${TEST_LOG}
                    check_log ${TEST_LOG}
                done
            done
        done
    done
done

rm ${TEST_LOG}
echo "Pass"
