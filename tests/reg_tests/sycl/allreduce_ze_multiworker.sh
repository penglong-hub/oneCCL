#!/bin/bash

SCRIPT_DIR=$(cd $(dirname "${BASH_SOURCE}") && pwd -P)
ROOT_DIR="$(dirname "${SCRIPT_DIR}")"
BASENAME="$(basename $0 .sh)"
TEST_LOG="${BASENAME}.log"
BINFILE="${BASENAME}"

source ${ROOT_DIR}/utils.sh

make_common_actions ${SCRIPT_DIR} ${TEST_LOG} "sycl"

ppn="4"
worker_counts="1 2"
mnics="local global none"

for mnic in ${mnics}
do
	for worker_count in ${worker_counts}
	do
		cmd="CCL_LOG_LEVEL=info"
        	cmd+=" CCL_ATL_TRANSPORT=mpi"
        	cmd+=" FI_PROVIDER=tcp"
        	cmd+=" CCL_WORKER_COUNT=${worker_count}"
        	cmd+=" CCL_ZE_MULTI_WORKERS=1"
		cmd+=" CCL_MNIC=${mnic}"
        	cmd+=" mpiexec -l -n $((2*ppn)) -ppn ${ppn}"
        	cmd+=" -bind-to user:1,2,3,4,5,6,52,53,54,55,56,57 ${SCRIPT_DIR}/${BINFILE}"
        	cmd+=" > ${TEST_LOG} 2>&1"
        	run_cmd "${cmd}"
        	check_log ${TEST_LOG}
	done
done

rm ${TEST_LOG}
echo "Pass"
