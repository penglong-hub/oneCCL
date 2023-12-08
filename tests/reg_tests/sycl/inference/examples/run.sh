#!/bin/bash

SCRIPT_DIR=$(cd $(dirname "${BASH_SOURCE}") && pwd -P)
ROOT_DIR="$(dirname "${SCRIPT_DIR}")/../../"
BASENAME="$(basename $0 .sh)"
TEST_LOG="${BASENAME}.log"

source ${ROOT_DIR}/utils.sh

make_common_actions ${SCRIPT_DIR} ${TEST_LOG}

exec_names=`ls sycl_*_inorder`
transports="mpi ofi"
ranks="2 4"

for exec_name in ${exec_names}
do
    for transport in ${transports}
    do
        for N in ${ranks}
        do
            CCL_ATL_TRANSPORT=$transport mpiexec.hydra -n $N -ppn $N -l ./$exec_name gpu device in_order
        done
    done
done

