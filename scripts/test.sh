#!/bin/bash
set -ex

SCRIPT_DIR=`cd $(dirname "$BASH_SOURCE") && pwd -P`
if [ -z ${SCRIPT_DIR} ]
then
    echo "ERROR: unable to define SCRIPT_DIR"
    exit 1
fi

BASENAME=`basename $0 .sh`
if [[ -z ${CURRENT_WORK_DIR} ]]
then
    CURRENT_WORK_DIR=`cd ${SCRIPT_DIR}/../ && pwd -P`
fi

CCL_ONEAPI_DIR="/p/pdsd/opt/EM64T-LIN/oneapi"
ONEAPI_DIR=${CCL_ONEAPI_DIR}

echo "SCRIPT_DIR = $SCRIPT_DIR"
echo "CURRENT_WORK_DIR = $CURRENT_WORK_DIR"

#==============================================================================
#                                Defaults
#==============================================================================
function set_default_values()
{
    ENABLE_DEBUG="no"
    ENABLE_VERBOSE="yes"

    # Testing knobs
    ENABLE_REGULAR_TESTS="no"
    ENABLE_HOROVOD_TESTS="no"
    ENABLE_PYTORCH_TESTS="no"
    ENABLE_TORCH_CCL_TESTS="no"
    ENABLE_MODULEFILE_TESTS="no"
    ENABLE_FUNCTIONAL_TESTS="no"
    ENABLE_VALGRIND_TESTS="no"
    ENABLE_REG_TESTS="no"
    ENABLE_INFERENCE_TESTS="no"
    ENABLE_MPICH_OFI_TESTS="no"

    PROC_MAPS="2:2/4:4"

    if [[ -z "${build_type}" ]]
    then
        export build_type="release"
        echo "INFO: Use default value: build_type=${build_type}"
    fi

    if [[ -z "${worker_count}" ]]
    then
        export worker_count="2"
        echo "INFO: Use default value: worker_count=${worker_count}"
    fi

    if [[ -z "${runtime}" ]]
    then
        export runtime="ofi"
        echo "INFO: Use default value: runtime=${runtime}"
    fi

    if [[ -z "${fw}" ]]
    then
        export fw="pt"
        echo "INFO: Use default value: fw=${fw}"
    fi

    if [[ -z "${enable_mpich}" ]]
    then
        export enable_mpich="0"
        echo "INFO: Use default value: enable_mpich=${enable_mpich}"
    fi

    if [[ -z "${hw}" ]]
    then
        export hw="cpu"
        echo "INFO: Use default value: hw=${hw}"
    fi
}
#==============================================================================
#                                Functions
#==============================================================================
function check_command_exit_code()
{
    local arg=$1
    local err_msg=$2

    if [[ $arg -ne 0 ]]
    then
        echo_log "ERROR: ${err_msg}" 1>&2
        exit $1
    fi
}

function parse_arguments() {
    if [ $# -eq 0 ]; then
        print_help
        exit 1
    fi

    while [ $# -ne 0 ]
    do
        case $1 in
        "-regular_tests" )
            ENABLE_REGULAR_TESTS="yes"
            ;;
        "-horovod_tests" )
            ENABLE_HOROVOD_TESTS="yes"
            ;;
        "-pytorch_tests" )
            ENABLE_PYTORCH_TESTS="yes"
            ;;
        "-torch_ccl_tests" )
            ENABLE_TORCH_CCL_TESTS="yes"
            ;;
        "-modulefile_tests" )
            ENABLE_MODULEFILE_TESTS="yes"
            ;;
        "-functional_tests" )
            ENABLE_FUNCTIONAL_TESTS="yes"
            ;;
        "-valgrind_check" )
            ENABLE_VALGRIND_TESTS="yes"
            ;;
        "-reg_tests" )
            ENABLE_REG_TESTS="yes"
            ;;
        "-inference" )
            ENABLE_INFERENCE_TESTS="yes"
            ;;
        "-mpich_ofi" )
            export ENABLE_MPICH_OFI_TESTS="yes"
            ;;
        "-proc_maps" )
            PROC_MAPS="${2}"
            shift
            ;;
        *)
            echo "$(basename ${0}): ERROR: unknown option (${1})"
            print_help
            exit 1
            ;;
        esac
        shift
    done
}

# Print usage and help information
function print_help()
{
    echo -e "Usage:\n" \
    "    ./${BASENAME}.sh <options> \n" \
    "<options>:\n" \
    "-regular_tests:       run examples\n" \
    "-horovod_tests:       run Horovod tests"\
    "-pytorch_tests:       run PyTorch tests"\
    "-torch_ccl_tests:     run Torch-ccl tests"\
    "-modulefile_tests:    run modulefile tests\n" \
    "-functional_tests:    run functional tests\n" \
    "-valgrind_check:      run valgrind check\n" \
    "-reg_tests:           run regression tests\n" \
    "-mpich_ofi:           run tests with mpich-ofi\n" \
    "-proc_maps:           set value for n and ppns\n" \
    "-help:                print this help information"\
    "   example: ./${BASENAME}.sh -proc_maps 2:1,2/4:1,2,4\n"
    exit 0
}

function set_environment()
{
    export CCL_PROCESS_CLEANUP="yes"
    export CCL_RUNTIME_LIST="level_zero:gpu"
    export CCL_WORKER_AFFINITY=auto
    export CCL_WORKER_COUNT=${worker_count}
    export CCL_ATL_TRANSPORT_LIST="ofi mpi"

    if [[ ${hw} == "pvc" ]]; then
        export DASHBOARD_GPU_DEVICE_PRESENT="yes"
        export DASHBOARD_PLATFORM_HW_DISCRETE_GPU="pvc"
        export CCL_TOPO_FABRIC_VERTEX_CONNECTION_CHECK=0
    fi

    source_ccl
    source_impi
}

function source_impi() {
    if [[ -z $MPI_PATH ]]; then
        echo "ERROR: MPI_PATH must be defined!"
        exit 10
    else
        if [[ -f "$MPI_PATH/env/vars.sh" ]]; then
            source "$MPI_PATH/env/vars.sh"
        else
            echo "ERROR: Can't source MPI!"
            exit 2
        fi
    fi
}

function source_ccl() {
    local ccl_config="cpu"

    if [[ -z $CCL_PATH ]]; then
        echo "ERROR: CCL_PATH must be defined!"
        exit 10
    else
        if [[ -f "$CCL_PATH/env/vars.sh" ]]; then
            if [[ ${COMPUTE_BACKEND} == "dpcpp" ]]; then
                ccl_config="cpu_gpu_dpcpp"
            fi

            source $CCL_PATH/env/vars.sh --ccl-configuration=${ccl_config}
        else
            echo "ERROR: Can't source CCL!"
            exit 2
        fi
    fi
}

function make_tests()
{
    cd ${CURRENT_WORK_DIR}/tests/functional
    mkdir -p build
    cd ./build
    if [[ ! -z ${COMPUTE_BACKEND} ]]
    then
        FT_COMPUTE_BACKEND="-DCOMPUTE_BACKEND=${COMPUTE_BACKEND}"
    fi
    cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER="${C_COMPILER}" \
        -DCMAKE_CXX_COMPILER="${CXX_COMPILER}" \
        -DPROC_MAPS="`echo ${PROC_MAPS} | tr '/' ';'`" \
        ${FT_COMPUTE_BACKEND}
    make -j all
    check_command_exit_code $? "Compilation of functional tests is FAILED"
}

#TODO: Functional tests suite implementation should be moved to separate run.sh script
function run_functional_tests()
{
    local exit_code=0
    local normal_ctest_code_for_failed_tests=8

    function run_test_cmd() {
        local temp_exit_code=0

        echo -e "\nTest command: ${1}\n"
        eval ${1} || temp_exit_code=$?
        if [[ $temp_exit_code -ne 0 && $temp_exit_code -ne $normal_ctest_code_for_failed_tests ]]; then
            exit_code=$temp_exit_code
        fi
    }

    function set_tests_option() {
        local options="${1}"
        local current_scope="${2}"

        for option in ${options}
        do
            local option_name=${option%=*}
            local pattern=$(echo ${current_scope} | grep -oE "${option_name}[^ ]*")
            if [[ -z ${pattern} ]]
            then
                current_scope="${current_scope} ${option}"
            else
                current_scope=${current_scope/${pattern}/${option}}
            fi
        done

        echo ${current_scope}
    }

    function set_functional_tests_env() {
        echo "Use default env"

        func_exec_env+=" CCL_LOG_LEVEL=info"
        # flush cache inside ccl::barrier to avoid OOM
        # in case of caching and large number of different match_ids
        func_exec_env+=" CCL_CACHE_FLUSH=1"
        func_exec_env+=" CCL_MNIC=global"
        func_exec_env+=" I_MPI_DEBUG=12"
        func_exec_env+=" I_MPI_JOB_TIMEOUT=360"
        func_exec_env+=" CCL_MNIC_NAME=br,eno,eth,hfi,mlx,autoselect,^unknown"
    }

    function set_functional_tests_scope() {
        echo "Set default func tests scope"
        func_exec_env+=" CCL_TEST_DATA_TYPE=1"
        func_exec_env+=" CCL_TEST_SIZE_TYPE=1"
        func_exec_env+=" CCL_TEST_BUF_COUNT_TYPE=1"
        func_exec_env+=" CCL_TEST_PLACE_TYPE=1"
        func_exec_env+=" CCL_TEST_START_ORDER_TYPE=0"
        func_exec_env+=" CCL_TEST_COMPLETE_ORDER_TYPE=0"
        func_exec_env+=" CCL_TEST_COMPLETE_TYPE=0"
        func_exec_env+=" CCL_TEST_CACHE_TYPE=1"
        func_exec_env+=" CCL_TEST_SYNC_TYPE=0"
        func_exec_env+=" CCL_TEST_REDUCTION_TYPE=0"

        if [[ ${hw} == "pvc" ]]
        then
            func_exec_env+=" CCL_TEST_DYNAMIC_POINTER=0"
        else
            func_exec_env+=" CCL_TEST_DYNAMIC_POINTER=1"
        fi
    }

    if [[ ${ENABLE_FUNCTIONAL_TESTS} = "no" ]]
    then
        return
    fi

    func_exec_env=""
    make_tests
    set_functional_tests_env
    set_functional_tests_scope

    case "$runtime" in
           ofi )
                func_exec_env+=" CCL_ATL_TRANSPORT=ofi"
                run_test_cmd "${func_exec_env} ctest -V -C default"
                run_test_cmd "${func_exec_env} ctest -V -C regression"
                ;;
           mpi )
                func_exec_env+=" CCL_ATL_TRANSPORT=mpi"
                run_test_cmd "${func_exec_env} ctest -V -C default"
                run_test_cmd "${func_exec_env} ctest -V -C regression"
                ;;
           ofi_adjust | mpi_adjust )

                allgatherv_algos="naive flat ring"
                allreduce_algos="rabenseifner nreduce ring double_tree recursive_doubling 2d"
                alltoall_algos="naive scatter"
                alltoallv_algos=${alltoall_algos}
                bcast_algos="ring double_tree naive"
                bcastExt_algos="ring double_tree naive"
                reduce_algos="rabenseifner ring tree"
                reduce_scatter_algos="ring"

                if [ ${runtime} == "mpi_adjust" ]
                then
                    allgatherv_algos="${allgatherv_algos} direct"
                    allreduce_algos="${allreduce_algos} direct"
                    alltoall_algos="${alltoall_algos} direct"
                    alltoallv_algos=${alltoall_algos}
                    bcast_algos="${bcast_algos} direct"
                    bcastExt_algos="${bcastExt_algos} direct"
                    reduce_algos="${reduce_algos} direct"
                    reduce_scatter_algos="${reduce_scatter_algos} direct"

                    func_exec_env+=" CCL_ATL_TRANSPORT=mpi"
                fi

                if [ ${runtime} == "ofi_adjust" ]
                then
                    allgatherv_algos="${allgatherv_algos} multi_bcast"

                    func_exec_env+=" CCL_ATL_TRANSPORT=ofi"
                fi

                if [[ ${hw} == "pvc" ]]
                then
                    allreduce_algos="${allreduce_algos} topo"
                    alltoall_algos="${alltoall_algos} topo"
                    alltoallv_algos="${alltoallv_algos} topo"
                    allgatherv_algos="${allgatherv_algos} topo"
                    bcast_algos="${bcast_algos} topo"
                    bcastExt_algos="${bcastExt_algos} topo"
                    reduce_algos="${reduce_algos} topo"
                fi

                for proc_map in `echo ${PROC_MAPS} | tr '/' ' '`
                do
                    n=`echo ${proc_map%:*}`
                    ppns=`echo ${proc_map#*:} | tr ',' ' '`

                    for ppn in $ppns
                    do
                        if [[ "$ppn" -gt "$n" ]]
                        then
                            continue
                        fi

                        for algo in ${allgatherv_algos}
                        do
                            allgatherv_exec_env=$(set_tests_option "CCL_ALLGATHERV=${algo}" "${func_exec_env}")
                            allgatherv_exec_env=$(set_tests_option "CCL_TEST_DYNAMIC_POINTER=0" "${allgatherv_exec_env}")
                            run_test_cmd "${allgatherv_exec_env} ctest -V -C allgatherv_${algo}_${n}_${ppn}"
                        done

                        for algo in ${allreduce_algos}
                        do
                            allreduce_exec_env=$(set_tests_option "CCL_ALLREDUCE=${algo}" "${func_exec_env}")
                            run_test_cmd "${allreduce_exec_env} ctest -V -C allreduce_${algo}_${n}_${ppn}"
                        done

                        for algo in ${alltoall_algos}
                        do
                            alltoall_exec_env=$(set_tests_option "CCL_ALLTOALL=${algo}" "${func_exec_env}")
                            run_test_cmd "${alltoall_exec_env} ctest -V -C alltoall_${algo}_${n}_${ppn}"
                        done

                        for algo in ${alltoallv_algos}
                        do
                            alltoallv_exec_env=$(set_tests_option "CCL_ALLTOALLV=${algo}" "${func_exec_env}")
                            run_test_cmd "${alltoallv_exec_env} ctest -V -C alltoallv_${algo}_${n}_${ppn}"
                        done

                        for algo in ${bcast_algos}
                        do
                            bcast_exec_env=$(set_tests_option "CCL_BCAST=${algo}" "${func_exec_env}")
                            run_test_cmd "${bcast_exec_env} ctest -V -C bcast_${algo}_${n}_${ppn}"
                        done

                        for algo in ${bcastExt_algos}
                        do
                            bcastExt_exec_env=$(set_tests_option "CCL_BCASTEXT=${algo}" "${func_exec_env}")
                            run_test_cmd "${bcastExt_exec_env} ctest -V -C bcastExt_${algo}_${n}_${ppn}"
                        done

                        for algo in ${reduce_algos}
                        do
                            reduce_exec_env=$(set_tests_option "CCL_REDUCE=${algo}" "${func_exec_env}")
                            run_test_cmd "${reduce_exec_env} ctest -V -C reduce_${algo}_${n}_${ppn}"
                        done

                        for algo in ${reduce_scatter_algos}
                        do
                            reduce_scatter_exec_env=$(set_tests_option "CCL_REDUCE_SCATTER=${algo}" "${func_exec_env}")
                            run_test_cmd "${reduce_scatter_exec_env} ctest -V -C reduce_scatter_${algo}_${n}_${ppn}"
                        done
                    done
                done
               ;;
            priority_mode )
                # TODO: At the moment priority_mode and unordered_coll_mode launches only
                # with CCL_ATS_TRANSPORT=ofi, so these confs are missed in mpich_ofi testing.
                # We would like to add them in the future.
                func_exec_env+=" CCL_ATL_TRANSPORT=ofi"
                func_exec_env+=" CCL_PRIORITY=lifo"
                run_test_cmd "${func_exec_env} ctest -V -C default"
                func_exec_env=$(set_tests_option "CCL_PRIORITY=direct" "${func_exec_env}")
                run_test_cmd "${func_exec_env} ctest -V -C default"
                ;;
            dynamic_pointer_mode )
                for transport in ${CCL_ATL_TRANSPORT_LIST}
                do
                    func_exec_env=$(set_tests_option "CCL_ATL_TRANSPORT=${transport}" "${func_exec_env}")
                    run_test_cmd "${func_exec_env} ctest -V -C default"
                done
                ;;
            fusion_mode )
                func_exec_env+=" CCL_FUSION=1"
                for transport in ${CCL_ATL_TRANSPORT_LIST}
                do
                    func_exec_env=$(set_tests_option "CCL_ATL_TRANSPORT=${transport}" "${func_exec_env}")
                    run_test_cmd "${func_exec_env} ctest -V -C allreduce_fusion"
                done
                ;;
           * )
                echo "Please specify runtime mode: runtime=ofi|mpi|ofi_adjust|mpi_adjust|priority_mode|dynamic_pointer_mode|fusion_mode|"
                exit 1
               ;;
    esac

    exit $exit_code
}

#==============================================================================
#                              MAIN
#==============================================================================

set_default_values
parse_arguments "$@"
set_environment

echo "Testing environment:"
env | sort
echo

global_exit_code=0

run_functional_tests || global_exit_code=$?

exit $global_exit_code
