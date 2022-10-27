#!/bin/bash

SCRIPT_DIR=$(cd $(dirname "${BASH_SOURCE}") && pwd -P)
ROOT_DIR="$(dirname "${SCRIPT_DIR}")"
BASENAME="$(basename $0 .sh)"
TEST_LOG="${BASENAME}.log"

source ${ROOT_DIR}/utils.sh

make_common_actions ${SCRIPT_DIR} ${TEST_LOG} "sycl"

bidir_algo_modes="0 1"
inplace_modes="0 1"
ppns="2 4"
copy_ops_modes="0 1"

bench_options="-b sycl -w 1 -i 4 -y 1,7,8,16,17,64,133,1077,16384,65539,131072,133073"
bench_options+=" -c all -l allreduce -d int8,int32,float16,float32,bfloat16"

for inplace_mode in ${inplace_modes}
do
    for ppn in ${ppns}
    do
        for copy_ops_mode in ${copy_ops_modes}
        do
            for bidir_algo_mode in ${bidir_algo_modes}
            do
                cmd="CCL_ZE_BIDIR_ALGO=${bidir_algo_mode}"
                cmd+=" CCL_KERNEL_1S_USE_COPY_OPS=${copy_ops_mode}"
                cmd+=" mpiexec -l -n $((2*ppn)) -ppn ${ppn} ${SCRIPT_DIR}/benchmark"
                cmd+=" ${bench_options} -q ${inplace_mode}"
                cmd+=" > ${TEST_LOG} 2>&1"
                run_cmd "${cmd}"
                check_log ${TEST_LOG}
            done
        done
    done
done

rm ${TEST_LOG}
echo "Pass"
