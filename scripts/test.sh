#!/bin/bash
set -e -o pipefail

SCRIPT_DIR=`cd $(dirname "$BASH_SOURCE") && pwd -P`
BASENAME=`basename $0 .sh`
CURRENT_WORK_DIR=`cd ${SCRIPT_DIR}/../ && pwd -P`

echo "SCRIPT_DIR = $SCRIPT_DIR"
echo "CURRENT_WORK_DIR = $CURRENT_WORK_DIR"

#==============================================================================
#                                Defaults
#==============================================================================
function set_default_values() {
    ARTIFACTORY_URL="https://af01p-fm.devtools.intel.com"
    ARTIFACTORY_PROJECT="pre-devops-public-fm-local"
    MPICH_VERSION=${MPICH_VERSION:-"v4.2.2"}

    ENABLE_DEBUG="no"
    ENABLE_VERBOSE="yes"

    # Testing knobs
    ENABLE_EXAMPLES_TESTS="no"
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
        build_type="release"
        echo "INFO: Use default value: build_type=${build_type}"
    fi

    if [[ -z "${worker_count}" ]]
    then
        worker_count="2"
        echo "INFO: Use default value: worker_count=${worker_count}"
    fi

    if [[ -z "${runtime}" ]]
    then
        runtime="ofi"
        echo "INFO: Use default value: runtime=${runtime}"
    fi

    if [[ -z "${framework}" ]]
    then
        framework="pytorch"
        echo "INFO: Use default value: framework=${framework}"
    fi

    if [[ -z "${enable_mpich}" ]]
    then
        enable_mpich="false"
        echo "INFO: Use default value: enable_mpich=${enable_mpich}"
    fi

    if [[ -z "${hw}" ]]
    then
        hw="cpu"
        echo "INFO: Use default value: hw=${hw}"
    fi

    if [[ -z "${regular_scope}" ]]
    then
        regular_scope="all"
        echo "INFO: Use default value: regular_scope=${regular_scope}"
    fi

    if [[ -z "${valgrind_scope}" ]]
    then
        valgrind_scope="short"
        echo "INFO: Use default value: valgrind_scope=${valgrind_scope}"
    fi

    if [[ -z "${fw_run_mode}" ]]
    then
	fw_run_mode="run"
	echo "INFO: Use default value: fw_run_mode=${fw_run_mode}"
    fi
}
#==============================================================================
#                                Functions
#==============================================================================
function parse_arguments() {
    if [ $# -eq 0 ]; then
        print_help
        exit 1
    fi

    while [ $# -ne 0 ]
    do
        case $1 in
        "-ccl-examples" )
            ENABLE_EXAMPLES_TESTS="yes"
            ;;
        "-horovod-tests" )
            ENABLE_HOROVOD_TESTS="yes"
            ;;
        "-pytorch-tests" )
            ENABLE_PYTORCH_TESTS="yes"
            ;;
        "-torch_ccl_tests" )
            ENABLE_TORCH_CCL_TESTS="yes"
            ;;
        "-modulefile_tests" )
            ENABLE_MODULEFILE_TESTS="yes"
            ;;
        "-functional-tests" )
            ENABLE_FUNCTIONAL_TESTS="yes"
            ;;
        "-ccl-valgrind-benchmark" )
            ENABLE_VALGRIND_TESTS="yes"
            ;;
        "-ccl-reg-tests" )
            ENABLE_REG_TESTS="yes"
            ;;
        "-inference" )
            ENABLE_INFERENCE_TESTS="yes"
            ;;
        "-mpich_ofi" )
            ENABLE_MPICH_OFI_TESTS="yes"
            ;;
        "-proc-maps" )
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
function print_help() {
    echo -e "Usage:\n" \
    "    ./${BASENAME}.sh <options> \n" \
    "<options>:\n" \
    "-ccl-examples:                run examples\n" \
    "-horovod-tests:               run Horovod tests"\
    "-pytorch-tests:               run PyTorch tests"\
    "-torch_ccl_tests:             run Torch-ccl tests"\
    "-modulefile_tests:            run modulefile tests\n" \
    "-functional-tests:            run functional tests\n" \
    "-ccl-valgrind-benchmark:      run valgrind check\n" \
    "-ccl-reg-tests:               run regression tests\n" \
    "-mpich_ofi:                   run tests with mpich-ofi\n" \
    "-proc-maps:                   set value for n and ppns\n" \
    "-help:                        print this help information"\
    "   example: ./${BASENAME}.sh -proc_maps 2:1,2/4:1,2,4\n"
    exit 0
}

function set_environment() {
    export CCL_PROCESS_CLEANUP="yes"
    export CCL_RUNTIME_LIST="level_zero:gpu"
    export CCL_WORKER_AFFINITY=auto
    export CCL_WORKER_COUNT=${worker_count}
    export CCL_ATL_TRANSPORT_LIST="ofi mpi"
    REG_TESTS_TRANSPORT="impi"

    if [[ ${hw} == "pvc" ]]; then
        export CCL_TOPO_FABRIC_VERTEX_CONNECTION_CHECK=0
        # enable module caching to prevent CI slowdown
        export CCL_KERNEL_MODULE_CACHE=1
        # MPI crashes with libfaric, remove this export once IMPI-4891 is fixed
        # for removing: MLSL-3199
        export FI_HMEM=system
        export COMPUTE_BACKEND="dpcpp"
    fi

    if [[ ${enable_mpich} == "true" ]]; then
        source_mpich
    else
        source_impi
    fi

    source_ccl
}

function get_from_cache() {
    local source_path=$1
    local dest_dir=$2

    curl -k -o "$dest_dir/$( basename $source_path )" "$ARTIFACTORY_URL/artifactory/$ARTIFACTORY_PROJECT/$source_path"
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

function source_mpich() {
    if [[ -z $MPICH_PATH ]]; then
        echo "ERROR: MPICH_PATH must be defined!"
        exit 10
    else
        export PATH=$MPICH_PATH/libfabric/bin:$MPICH_PATH/bin:$PATH
        export LD_LIBRARY_PATH=$MPICH_PATH/libfabric/lib:$MPICH_PATH/lib:$LD_LIBRARY_PATH
        export CFLAGS="-I$MPICH_PATH/include"
        export CPPFLAGS="-I$MPICH_PATH/include"

        echo "DEBUG: MPICH_PATH=$MPICH_PATH"

        if [[ ! -e "$MPICH_PATH/lib/libmpi.so.12" ]]; then
            mkdir -p "$MPICH_PATH"

            echo "INFO: Getting mpich from cache..."
            get_from_cache "/deps/mpich/mpich_${MPICH_VERSION}.tgz" "$MPICH_PATH"
            tar xfz "$MPICH_PATH/mpich_${MPICH_VERSION}.tgz" -C "$MPICH_PATH"

            echo "INFO: Replacing default installation prefix..."
            find "$MPICH_PATH" -type f -exec grep -Iq . {} \; -print0 | xargs -0 -I{} sed -i "s|/tmp/mpich|$MPICH_PATH|g" {}

            pushd "$MPICH_PATH/lib"
                ln -s libmpi.so.0.0.0 libmpi.so.12 # so.12 prefix hardcoded in tests???
            popd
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

function run_functional_tests() {
    if [[ ${ENABLE_FUNCTIONAL_TESTS} == "no" ]]
    then
        return
    fi

    local err=0

    ${CURRENT_WORK_DIR}/tests/functional/run.sh --hw ${hw} --runtime ${runtime} --proc-maps "${PROC_MAPS}" || err=$?

    return $err
}

function run_examples_tests() {
    if [[ ${ENABLE_EXAMPLES_TESTS} == "no" ]]
    then
        return
    fi

    local err=0

    if [[ ${hw} == "pvc" ]]
    then
        ${CURRENT_WORK_DIR}/examples/run_new.sh --mode gpu --scope ${regular_scope} --proc-maps ${PROC_MAPS} || err=$(( err + $? ))
    else
        ${CURRENT_WORK_DIR}/examples/run_new.sh --mode cpu --scope ${regular_scope} --proc-maps ${PROC_MAPS} || err=$(( err + $? ))
    fi

    return $err
}

function run_reg_tests() {
    if [[ ${ENABLE_REG_TESTS} == "no" ]]
    then
        return
    fi

    local err=0

    if [[ ${hw} == "pvc" ]]
    then
        if [[ ${ENABLE_INFERENCE_TESTS} == "yes" ]]
        then
            ${CURRENT_WORK_DIR}/tests/reg_tests/run_new.sh --mode gpu --platform ${hw} --transport ${REG_TESTS_TRANSPORT} --inference 1 || err=$(( err + $? )) 
        else
            ${CURRENT_WORK_DIR}/tests/reg_tests/run_new.sh --mode gpu --platform ${hw} --transport ${REG_TESTS_TRANSPORT} || err=$(( err + $? ))
        fi
    else
        ${CURRENT_WORK_DIR}/tests/reg_tests/run_new.sh --mode cpu || err=$(( err + $? ))
    fi

    return $err
}

function run_valgrind_check()
{
    if [[ ${ENABLE_VALGRIND_TESTS} == "no" ]]
    then
        return
    fi

    local err=0

    if [[ ${hw} == "pvc" ]]
    then
        ${CURRENT_WORK_DIR}/scripts/valgrind/run.sh gpu ${valgrind_scope} || err=$(( err + $? ))
    else
        ${CURRENT_WORK_DIR}/scripts/valgrind/run.sh cpu ${valgrind_scope} || err=$(( err + $? ))
    fi

    return $err
}

function run_horovod_tests() {
    if [[ ${ENABLE_HOROVOD_TESTS} == "no" ]]
    then
	return
    fi

    local err=0

    ${CURRENT_WORK_DIR}/scripts/framework/horovod/run.sh -mode ${fw_run_mode} -framework ${framework} -proc_maps ${PROC_MAPS} || err=$?

    return $err
}

function run_pytorch_tests() {
    if [[ ${ENABLE_PYTORCH_TESTS} == "no" ]]
    then
	return
    fi

    local err=0

    ${CURRENT_WORK_DIR}/scripts/framework/pytorch/run.sh -mode ${fw_run_mode} || err=$?

    return $err
}
#==============================================================================
#                              MAIN
#==============================================================================

set_default_values
parse_arguments "$@"
set_environment

run_functional_tests || (echo "ERROR: Functional tests FAILED with code $?"; exit 5)
run_examples_tests || (echo "ERROR: Examples tests FAILED with code $?"; exit 5)
run_reg_tests || (echo "ERROR: Regression tests FAILED with code $?"; exit 5)
run_valgrind_check || (echo "ERROR: Valgrind check FAILED with code $?"; exit 5)
run_horovod_tests || (echo "ERROR: Horovod tests FAILED with code $?"; exit 5)
run_pytorch_tests || (echo "ERROR: PyTorch tests FAILED with code $?"; exit 5)
