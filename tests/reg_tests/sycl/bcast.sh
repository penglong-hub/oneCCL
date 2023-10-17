#!/bin/bash

# This test is aimed to verify that multiple collective invocation (bcast as a reference)
# does not cause the hang up (originating from sync event lifecycle). Related issues:
# MLSL-2229, MLSL-2316

SCRIPT_DIR=$(cd $(dirname "${BASH_SOURCE}") && pwd -P)
ROOT_DIR="$(dirname "${SCRIPT_DIR}")"
BASENAME="$(basename $0 .sh)"
TEST_LOG="${BASENAME}.log"
BINFILE="${BASENAME}"

source ${ROOT_DIR}/utils.sh

make_common_actions ${SCRIPT_DIR} ${TEST_LOG} "sycl"

queue_modes="0 1"

for queue_mode in ${queue_modes}
do
    cmd+=" mpiexec -l -n 2 -ppn 2 ${SCRIPT_DIR}/${BINFILE}"
    cmd+=" --queue ${queue_mode} > ${TEST_LOG} 2>&1"
    run_cmd "${cmd}"
    check_log ${TEST_LOG}
done

rm ${TEST_LOG}
echo "Pass"
