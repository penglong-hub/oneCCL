#!/bin/bash

SCRIPT_DIR=$(cd $(dirname "${BASH_SOURCE}") && pwd -P)
ROOT_DIR="$(dirname "${SCRIPT_DIR}")/../../"
BASENAME="$(basename $0 .sh)"
TEST_LOG="${BASENAME}.log"

source ${ROOT_DIR}/utils.sh
cd ${SCRIPT_DIR}

exec_names=`ls sycl_*_inorder`
transports="mpi ofi"
ranks="2 4"

for exec_name in ${exec_names}
do
    for transport in ${transports}
    do
        for N in ${ranks}
        do
            TEST_LOG="${exec_name}_transport_${transport}_N_${N}.log"
            cmd="CCL_ATL_TRANSPORT=$transport mpiexec.hydra -n $N -ppn $N -l ./$exec_name gpu device in_order 106496 > ${TEST_LOG} 2>&1"
            run_cmd "${cmd}"
            check_log ${TEST_LOG}
        done
    done
done

rm -rf *.log
echo "Pass"
