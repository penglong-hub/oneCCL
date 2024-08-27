#!/bin/bash

set -e -o pipefail

declare -A CONDA_ENV_SPEC
declare -A PIP_INSTALL
declare -A GIT_REPOS
                                                                                                                                                      
declare -i total_fails=0
declare -i total_skipped=0
declare -i total_passed=0
declare -i total_tests=0

BASENAME=`basename $0 .sh`
SCRIPT_DIR=`cd $(dirname "$BASH_SOURCE") && pwd -P`
SCRIPTS_ROOT_DIR=$(realpath ${SCRIPT_DIR}/../../)
CONDA_ONSHARE_DIR=${CONDA_ONSHARE_DIR:-"/home/artifactory_impi_ccl/pdsd/scratch/Software/miniforge"}
ONEAPI_FOR_PYTORCH=${ONEAPI_FOR_PYTORCH:-"/home/artifactory_impi_ccl/pdsd/opt/EM64T-LIN/oneapi_ccl_horovod"}

source ${SCRIPTS_ROOT_DIR}/framework/framework_utils.sh

TESTS_LOG_FILE="${SCRIPT_DIR}/tests_log.txt"
JUNIT_REPORT="summary.junit.xml"

function print_help() {
    echo ""
    echo "Usage: ${BASENAME}.sh <options>"
    echo ""
    echo "  -mode <string>"
    echo "      Run mode (prepare/run)"
    echo "  -script_work_dir <dir>"
    echo "      Use existing work directory"
    echo "  -env <name>"
    echo "      The name for conda environment"
    #echo "  -trace_path <path>"
    #echo "      Path to directory with comm trace files"
    echo ""
    echo "Usage examples:"
    echo "  ${BASENAME}.sh -mode run"
    echo ""
}

function parse_arguments() {
    while [ $# -ne 0 ]
    do
        case $1 in
            "-h" | "--help" | "-help")
                print_help
                exit 0
                ;;
            "-mode")
                MODE=${2}
                shift
                ;;
            "-script_work_dir")
                SCRIPT_WORK_DIR=${2}
                shift
                ;;
            "-env")
                CONDA_ENV_NAME=${2}
                shift
                ;;
            #"-trace_path")
            #    TRACE_PATH=${2}
            #    shift
            #    ;;
            *)
                echo "$(basename $0): ERROR: unknown option ($1)"
                print_help
                exit 1
            ;;
        esac
        shift
    done

    MODE=${MODE:-run}
    SCRIPT_WORK_DIR=${SCRIPT_WORK_DIR:-${SCRIPT_DIR}/tests}
    CONDA_ENV_NAME=${CONDA_ENV_NAME:-"test_pytorch_default"}
    TRACE_PATH=${TRACE_PATH:-"TBD"} # TODO: TRACE_PATH need to be clarified. Seems it should be taken from the Artifactory.
    # Last know location: https://intel.sharepoint.com/sites/Facebook-CSPcollaboration/Shared%20Documents/SPR%20HBM%20Program/param_traces/trace_replay_files_040721.tgz
}

function source_oneapi_deps() {
    source ${ONEAPI_FOR_PYTORCH}/mkl/latest/env/vars.sh
}

function prepare_environment() {
    mkdir -p ${SCRIPT_WORK_DIR}

    if [[ -d ${SCRIPT_WORK_DIR} ]]
    then
        rm -rf ${SCRIPT_WORK_DIR}
        mkdir -p ${SCRIPT_WORK_DIR}
    fi

    source_oneapi_deps
    create_conda_env "${CONDA_ONSHARE_DIR}" "${CONDA_ENV_NAME}" "${CONDA_ENV_SPEC}"
    clone_repos "${SCRIPT_WORK_DIR}/git_deps" "${GIT_REPOS}"

    pushd ${PARAM_SRC_DIR} # TODO: This block is here since we use commit as ref instead of either branch or tag.
        git fetch --depth 1 origin ${PARAMS_COMMIT}
        git checkout ${PARAMS_COMMIT}
    popd

    pip install --no-input --no-cache-dir ${PIP_INSTALL_GENERAL}
    pip install --no-input --no-cache-dir ${PIP_INSTALL_TORCH} --index-url https://download.pytorch.org/whl/cpu
}

function configure_environment() {
    # UCC
    export UCC_CL_BASIC_USE_CCL=1 # enables CCL transport layer
    export UCC_LOG_LEVEL=INFO
    export UCC_CL_BASIC_LOG_LEVEL=INFO
    export UCC_TL_UCP_LOG_LEVEL=INFO
    export UCC_TL_CCL_LOG_LEVEL=INFO

    # UCX
    export UCX_LOG_LEVEL=INFO

    # CCL
    export CCL_LOG_LEVEL=INFO
    #export CCL_SCHED_DUMP=1
    export CCL_ATL_TRANSPORT=ofi
    export CCL_WORKER_COUNT=4

    # IMPI
    export I_MPI_DEBUG=12

    # OFI
    #export FI_LOG_LEVEL=INFO

    # TODO: enable PSM3 back, see MLSL-1739
    export FI_PROVIDER=${FI_PROVIDER:-psm3}
    export PSM3_MULTI_EP=1 # to handle case when MPI initializes PSM3 before CCL
    export PSM3_RDMA=2 # enables user space RC QP RDMA
    export PSM3_MR_CACHE_MODE=2 # near term workaround until a MR cache solution completed
    #export FI_PROVIDER_PATH=${PSM3_INSTALL_DIR}/lib/libfabric

    export LD_LIBRARY_PATH=${UCX_SRC_DIR}/_install/lib:${LD_LIBRARY_PATH}
    export LD_LIBRARY_PATH=${UCC_SRC_DIR}/_install/lib:${LD_LIBRARY_PATH}

    source "${CONDA_ONSHARE_DIR}/bin/activate" "${CONDA_ENV_NAME}"

    source_oneapi_deps
}

function build_ucc() {
    pushd ${UCX_SRC_DIR}
        ./autogen.sh
	./configure --prefix="$( pwd )/_install" --libdir="$( pwd )/_install/lib" --enable-mt=yes --enable-gtest=no

        make -j install
    popd

    pushd ${UCC_SRC_DIR}
        ./autogen.sh
	./configure --prefix="$( pwd )/_install" --libdir="$( pwd )/_install/lib" \
            --with-ucx="${UCX_SRC_DIR}/_install"

        make -j install
    popd
}

function build_torch_ucc() {
    pushd ${TORCH_UCC_SRC_DIR}
        UCX_HOME="${UCX_SRC_DIR}/_install" UCC_HOME="${UCC_SRC_DIR}/_install" \
            python setup.py build_ext --include-dirs=${TORCH_SRC_DIR}/torch/csrc/distributed install
    popd

    python -c "import torch; import torch_ucc;"
}

function build_torch_ccl() {
    rm -rf ${TORCH_CCL_SRC_DIR}/third_party/oneCCL
    ln -s ${SCRIPTS_ROOT_DIR}/../ ${TORCH_CCL_SRC_DIR}/third_party/oneCCL

    pushd ${TORCH_CCL_SRC_DIR}
        pip install --no-input --no-cache-dir .
    popd

    python -c "import torch.nn.parallel; import torch.distributed as dist; import oneccl_bindings_for_pytorch;"
}

function build_param() {
    pushd ${PARAM_SRC_DIR}/train/comms/pt
        pip install --no-input --no-cache-dir .
    popd
}

function run_test() {
    local cmd="$1"
    local err=0
    local fail_pattern
    local ignore_fail_pattern
    local is_failed=""
    local delta_t
    local t1
    local t2

    echo "Running: $cmd"

    t1=$(date +%s.%N)
    eval "${cmd} 2>&1 | tee ${TESTS_LOG_FILE}" || err=1
    t2=$(date +%s.%N)
    delta_t=$( echo "$t2 $t1" | awk '{print $1-$2}' )

    fail_pattern="abort|^bad$|corrupt|^fault$|invalid|kill|runtime_error|terminate|timed|unexpected|SIGSEGV"
    ignore_fail_pattern="UCX  DEBUG|CCL_ABORT_ON_THROW|abstimed"

    is_failed=$( grep -E -i "${fail_pattern}" ${TESTS_LOG_FILE} | grep -E -i -v -c "${ignore_fail_pattern}" || true )

    if [[ $err -gt 0 || $is_failed -gt 0 ]]; then
        echo "TEST FAILED!"

        total_fails+=1

        cat <<EOT >> "${SCRIPT_DIR}/${JUNIT_REPORT}.tmp"
    <testcase name="${cmd}" time="${delta_t}">
        <failure type="TestFailed" message="${cmd} has been failed:">
$( escape_xml "$( cat -v ${TESTS_LOG_FILE} )" )
        </failure>
    </testcase>
EOT
    else
        echo "TEST PASSED"

        total_passed+=1

        cat <<EOT >> "${SCRIPT_DIR}/${JUNIT_REPORT}.tmp"
    <testcase name="${cmd}" time="${delta_t}"></testcase>
EOT
    fi

    total_tests+=1
}

function run_tests() {
    local time_stamp=$(date "+%Y-%m-%d-%H-%M-%S")
    local mpi_cmd="mpiexec -n 2 -ppn 1"

#    TODO: Enabling leads to compilation errors
#    echo "================ 1. UCC test ================"
#    pushd ${UCC_SRC_DIR}/test/mpi
    # TODO: try with "make -j"
#        make
#        run_test "${mpi_cmd} ./ucc_test_mpi --colls allgather,allgatherv,allreduce,alltoall,alltoallv,bcast \
#            --teams world --dtypes float32 --ops sum --inplace 2 --msgsize 64:1024"
#    popd
#    echo "================ ****************** ================"

    echo "================ 2. torch-ucc test ================"
    pushd ${TORCH_UCC_SRC_DIR}/test
        chmod +x start_test.sh
        run_test "./start_test.sh torch_alltoall_bench.py --backend ucc --max-size 1024 --iter 2"
    popd
    echo "================ ****************** ================"

#    TODO: Why is it here? Looks like examples testing unrelated to pytorch
#    echo "================ 3. CCL test ================"
#    pushd ${CCL_INSTALL_DIR}/examples/benchmark
#        run_test "${mpi_cmd} CCL_LOG_LEVEL=debug ./benchmark -l all"
#    popd
#    echo "================ ****************** ================"

    pushd ${PARAM_SRC_DIR}/train/comms/pt
        echo "================ 4. PARAM test ================"
        # param_coll_list="all_reduce all_to_all all_to_allv"
        param_coll_list="all_reduce"

        for coll in ${param_coll_list}
        do
            run_test "${mpi_cmd} python ./comms.py --b 8 --e 8M --n 64 --f 2 --z 1 --collective ${coll} --backend ucc --log INFO"
        done
        echo "================ ****************** ================"

#        TODO: turned off temporary due to issue MLSL-2414
#        echo "================ 5. PARAM trace ================"
#        TRACE_OUTPUT_PATH="${SCRIPT_WORK_DIR}/trace_output"
#        run_test "${mpi_cmd} python ./commsTraceReplay.py \
#            --trace-path ${TRACE_PATH} --output-path ${TRACE_OUTPUT_PATH} \
#            --no-warm-up --max-msg-cnt 1024 --auto-shrink --backend ucc --log INFO"
#        echo "================ ****************** ================"
    popd

    cat <<EOT > "${SCRIPTS_ROOT_DIR}/../${JUNIT_REPORT}"
<testsuites>
  <testsuite failures="${total_fails}"
             skipped="${total_skipped}"
             tests="${total_tests}"
             date="${time_stamp}"
             name="pytorch">
$(cat "${SCRIPT_DIR}/${JUNIT_REPORT}.tmp")
  </testsuite>
</testsuites>
EOT
    if [ ${total_fails} != 0 ]
    then
        echo "There are ${total_fails} failed tests"
    elif [ ${total_skipped} != 0 ]
    then
        echo "Tests passed, except ${total_skipped} skipped tests"
    else
        echo "All tests passed!"
    fi
}

parse_arguments $@

export CONDA_ENVS_PATH="${SCRIPT_WORK_DIR}/conda/envs"
export CONDA_PKGS_DIRS="${SCRIPT_WORK_DIR}/conda/pkgs"

UCX_SRC_DIR="${SCRIPT_WORK_DIR}/git_deps/ucx"
UCC_SRC_DIR="${SCRIPT_WORK_DIR}/git_deps/ucc"
TORCH_SRC_DIR="${SCRIPT_WORK_DIR}/git_deps/pytorch"
TORCH_UCC_SRC_DIR="${SCRIPT_WORK_DIR}/git_deps/torch_ucc"
TORCH_CCL_SRC_DIR="${SCRIPT_WORK_DIR}/git_deps/torch-ccl"
PARAM_SRC_DIR="${SCRIPT_WORK_DIR}/git_deps/param"

TORCH_VERSION="1.12.1"
PARAMS_COMMIT="425e08abebeac26e891ab553f42ab79053d57e5f" # TODO: Looks strange we refer to commit instead of tag or branch

if [[ "$MODE" == "prepare" ]]; then
    CONDA_ENV_SPEC="\
        python=3.10 \
        setuptools=58.5.3\
    "

    PIP_INSTALL_GENERAL="\
        numpy==1.26.4\
    "

    PIP_INSTALL_TORCH="\
        torch==${TORCH_VERSION} \
        torchvision \
        torchaudio\
    "

    # Three comma separated fields GIT_REPO_URL,GIT_REF,GIT_CLONE_OPTS
    GIT_REPOS="\
        https://github.com/openucx/ucx.git,v1.11.1-rc1, \
        https://github.com/openucx/ucc.git,v0.1.x, \
        https://github.com/pytorch/pytorch.git,v${TORCH_VERSION}, \
        https://github.com/lslusarczyk/torch_ucc.git,onecclpttest, \
        https://github.com/intel/torch-ccl.git,ccl_torch1.12.100, \
        https://github.com/facebookresearch/param.git,main,\
    "

    prepare_environment
    build_ucc
elif [[ "$MODE" == "run" ]]; then
    configure_environment
    build_torch_ucc
    build_torch_ccl
    build_param
    echo "INFO: Testing environment:"
    env | sort
    echo
    run_tests
fi
