SCRIPT_DIR=$(cd $(dirname "${BASH_SOURCE}") && pwd -P)
ROOT_DIR="$(dirname "${SCRIPT_DIR}")"
BASENAME="$(basename $0 .sh)"
TEST_LOG="${BASENAME}.log"
BINFILE="${BASENAME}"

source ${ROOT_DIR}/utils.sh

make_common_actions ${SCRIPT_DIR} ${TEST_LOG}

serialize_modes="0 1"
queue_modes="0 1"
wait_modes="0 1"
cache_modes="0 1"
transports="mpi ofi"

for serialize_mode in ${serialize_modes}
do
    for wait_mode in ${wait_modes}
    do
        for cache_mode in ${cache_modes}
        do
            for queue_mode in ${queue_modes}
            do
                for transport in ${transports}
                do
                    cmd="CCL_ATL_TRANSPORT=${transport}"
                    cmd+=" mpiexec -l -n 2 -ppn 2"
                    cmd+=" ${SCRIPT_DIR}/${BINFILE} --test_case 1 --serialize ${serialize_mode} --queue ${queue_mode}"
                    cmd+=" --cache ${cache_mode} --wait ${wait_mode} > ${TEST_LOG} 2>&1"
                    run_cmd "${cmd}"
                    check_log ${TEST_LOG}
                done
            done
        done
    done
done

for transport in ${transports}
do
    cmd="CCL_ATL_TRANSPORT=${transport}"
    cmd+=" mpiexec -l -n 3 ${SCRIPT_DIR}/${BINFILE} --test_case 2"
    cmd+=" > ${TEST_LOG} 2>&1"
    run_cmd "${cmd}"
    check_log ${TEST_LOG}
done

rm ${TEST_LOG}
echo "Pass"
