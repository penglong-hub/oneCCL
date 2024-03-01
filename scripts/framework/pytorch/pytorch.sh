#!/bin/bash

BASENAME=`basename $0 .sh`
SCRIPT_DIR=`cd $(dirname "$BASH_SOURCE") && pwd -P`
if [ -z ${SCRIPT_DIR} ]
then
    echo "ERROR: unable to define SCRIPT_DIR"
    exit 1
else
    echo "SCRIPT_DIR: ${SCRIPT_DIR}"
fi

current_date=`date "+%Y%m%d%H%M%S"`
LOG_FILE="${SCRIPT_DIR}/log_${current_date}.txt"
TESTS_LOG_FILE="${SCRIPT_DIR}/tests_log_${current_date}.txt"
touch ${LOG_FILE}
touch ${TESTS_LOG_FILE}

set_base_env() {
    export LD_LIBRARY_PATH=${OFI_INSTALL_DIR}/lib:${LD_LIBRARY_PATH}
    export LD_LIBRARY_PATH=${UCX_INSTALL_DIR}/lib:${LD_LIBRARY_PATH}
    export LD_LIBRARY_PATH=${UCC_INSTALL_DIR}/lib:${LD_LIBRARY_PATH}
}

set_run_env() {
    # UCC
    export UCC_CL_BASIC_USE_CCL=1 # enables CCL transport layer
    export UCC_LOG_LEVEL=INFO
    export UCC_CL_BASIC_LOG_LEVEL=INFO
    export UCC_TL_UCP_LOG_LEVEL=INFO
    export UCC_TL_CCL_LOG_LEVEL=INFO

    # UCX
    export UCX_LOG_LEVEL=INFO
    if [[ ${CLUSTER} = "catalina" ]]
    then
        export UCX_TLS=tcp,shm,self
    fi

    # CCL
    export CCL_LOG_LEVEL=INFO
    #export CCL_SCHED_DUMP=1
    export CCL_ATL_TRANSPORT=ofi
    export CCL_WORKER_COUNT=4
    ccl_vars_file="${CCL_INSTALL_DIR}/env/setvars.sh"
    if [[ -f ${ccl_vars_file} ]]
    then
        source ${ccl_vars_file}
    fi

    # IMPI
    export I_MPI_DEBUG=12

    # OFI
    #export FI_LOG_LEVEL=INFO

    if [[ ${CLUSTER} = "fabric" ]]
    then
        export FI_PROVIDER=verbs
        #export CCL_KVS_IFACE=ib0
        #export FI_VERBS_DEVICE_NAME=hfi
        #export FI_VERBS_IFACE=ib0
    else
        # TODO: enable PSM3 back, see MLSL-1739
        #export FI_PROVIDER=psm3
        export PSM3_MULTI_EP=1 # to handle case when MPI initializes PSM3 before CCL
        export PSM3_RDMA=2 # enables user space RC QP RDMA
        export PSM3_MR_CACHE_MODE=2 # near term workaround until a MR cache solution completed
        #export FI_PROVIDER_PATH=${PSM3_INSTALL_DIR}/lib/libfabric
    fi
}

OFI_LINK="https://github.com/ofiwg/libfabric.git"
OFI_BRANCH="v1.13.2"

UCX_LINK="https://github.com/openucx/ucx.git"
UCX_BRANCH="v1.11.1-rc1"

UCC_BASE_LINK="github.com/openucx/ucc.git"
# newer branches of UCC do not compile with torch_ucc due to API changes in UCC
UCC_BRANCH="v0.1.x"

CONDA_LINK="https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh"

TORCH_LINK=https://github.com/pytorch/pytorch
TORCH_VERSION=1.12.1

# forked from some old commit of https://github.com/facebookresearch/torch_ucc.git
# and added one trival method to support torch 1.12
# torch 1.13 is released with native UCC support, whole torch_ucc may be removed,
# dependecy of this private repo will be removed too, see MLSL-1734 task
TORCH_UCC_LINK="https://github.com/lslusarczyk/torch_ucc.git"
TORCH_UCC_BRANCH="onecclpttest"

TORCH_CCL_LINK="https://github.com/intel/torch-ccl.git"
TORCH_CCL_BRANCH="ccl_torch1.12.100"

PARAM_LINK="https://github.com/facebookresearch/param.git"
PARAM_BRANCH="main"

TRACE_LINK="https://intel.sharepoint.com/sites/Facebook-CSPcollaboration/Shared%20Documents/SPR%20HBM%20Program/param_traces/trace_replay_files_040721.tgz"

DEFAULT_SCRIPT_WORK_DIR="${SCRIPT_DIR}/work_dir_${current_date}"
DEFAULT_FULL_SCOPE="0"

DEFAULT_PREPARE="0"

DEFAULT_DOWNLOAD_OFI="0"
DEFAULT_INSTALL_OFI="0"

DEFAULT_INSTALL_CCL="0"

DEFAULT_DOWNLOAD_UCC="0"
DEFAULT_INSTALL_UCC="0"

DEFAULT_DOWNLOAD_CONDA="0"
DEFAULT_CREATE_CONDA="0"
DEFAULT_REMOVE_CONDA="0"
DEFAULT_CONDA_ENV_NAME="test_ucc"

DEFAULT_INSTALL_PT="0"

DEFAULT_DOWNLOAD_TORCH_UCC="0"
DEFAULT_INSTALL_TORCH_UCC="0"

DEFAULT_TRACE_PATH="/home/sys_oneccl/Pytorch/pytorch-trace"
DEFAULT_RUN_TESTS="0"

DEFAULT_PATH_TO_TOKEN_FILE_1S=""
DEFAULT_USERNAME_1S=""
DEFAULT_PROXY="http://proxy-us.intel.com:912"

DEFAULT_CLUSTER="ccl"

check_exit_code() {
    if [ $1 -ne 0 ]
    then
        echo_log "ERROR: ${2}" 1>&2
        deactivate_conda
        remove_conda
        echo_log "TEST FAILED"
        exit $1
    fi
}

print_help() {
    echo_log ""
    echo_log "Requirements:"
    echo_log "- GCC 8.3+"
    echo_log ""
    echo_log "Usage: ${BASENAME}.sh <options>"
    echo_log "  -work_dir <dir>"
    echo_log "      Use existing work directory"
    echo_log "  -full <bool_flag>"
    echo_log "      Run full scope of steps"
    echo_log "  -download_ofi <bool_flag>"
    echo_log "      Download OFI"
    echo_log "  -install_ofi <bool_flag>"
    echo_log "      Install OFI"
    echo_log "  -install_ccl <bool_flag>"
    echo_log "      Install oneCCL"
    echo_log "  -download_ucc <bool_flag>"
    echo_log "      Download UCC"
    echo_log "  -install_ucc <bool_flag>"
    echo_log "      Install UCC"
    echo_log "  -download_conda <bool_flag>"
    echo_log "      Download miniconda"
    echo_log "  -create_conda <bool_flag>"
    echo_log "      Create conda environment"
    echo_log "  -remove_conda <bool_flag>"
    echo_log "      Remove conda environment after script completion"
    echo_log "  -env <name>"
    echo_log "      The name for conda environment"
    echo_log "  -install_pt <bool_flag>"
    echo_log "      Install PyTorch"
    echo_log "  -download_torch_ucc <bool_flag>"
    echo_log "      Download torch-ucc"
    echo_log "  -install_torch_ucc <bool_flag>"
    echo_log "      Install torch-ucc"
    echo_log "  -trace_path <path>"
    echo_log "      Path to directory with comm trace files"
    echo_log "  -run_tests <bool_flag>"
    echo_log "      Run UCC, torch-ucc and PARAM tests on 2 ranks"
    echo_log "  -token <path>"
    echo_log "      Path to file with github credentials"
    echo_log "  -username <name>"
    echo_log "      Github username with access to Horovod repo"
    echo_log "  -proxy <url>"
    echo_log "      https proxy"
    echo_log "  -cluster <name>"
    echo_log "      Name of cluster to adjust configuration, possible values: ccl, fabric"
    echo_log "  -prepare <bool_flag>"
    echo_log "      Prepare workspace for testing"
    echo_log ""
    echo_log "Usage examples:"
    echo_log "  ${BASENAME}.sh -full 1"
    echo_log ""
}

parse_arguments() {
    SCRIPT_WORK_DIR=${DEFAULT_SCRIPT_WORK_DIR}
    FULL_SCOPE=${DEFAULT_FULL_SCOPE}

    PREPARE=${DEFAULT_PREPARE}

    DOWNLOAD_OFI=${DEFAULT_DOWNLOAD_OFI}
    INSTALL_OFI=${DEFAULT_INSTALL_OFI}

    INSTALL_CCL=${DEFAULT_INSTALL_CCL}

    DOWNLOAD_UCC=${DEFAULT_DOWNLOAD_UCC}
    INSTALL_UCC=${DEFAULT_INSTALL_UCC}

    DOWNLOAD_CONDA=${DEFAULT_DOWNLOAD_CONDA}
    CREATE_CONDA=${DEFAULT_CREATE_CONDA}
    REMOVE_CONDA=${DEFAULT_REMOVE_CONDA}
    CONDA_ENV_NAME=${DEFAULT_CONDA_ENV_NAME}

    INSTALL_PT=${DEFAULT_INSTALL_PT}

    DOWNLOAD_TORCH_UCC=${DEFAULT_DOWNLOAD_TORCH_UCC}
    INSTALL_TORCH_UCC=${DEFAULT_INSTALL_TORCH_UCC}

    DOWNLOAD_TORCH_CCL=0
    INSTALL_TORCH_CCL=0

    TRACE_PATH=${DEFAULT_TRACE_PATH}
    RUN_TESTS=${DEFAULT_RUN_TESTS}

    PATH_TO_TOKEN_FILE_1S=${DEFAULT_PATH_TO_TOKEN_FILE_1S}
    USERNAME_1S=${DEFAULT_USERNAME_1S}
    PROXY=${DEFAULT_PROXY}
    CLUSTER=${DEFAULT_CLUSTER}

    while [ $# -ne 0 ]
    do
        case $1 in
            "-h" | "--help" | "-help")
                print_help
                exit 0
                ;;
            "-work_dir")
                SCRIPT_WORK_DIR=${2}
                shift
                ;;
            "-full")
                FULL_SCOPE=$2
                shift
                ;;
            "-download_ofi")
                DOWNLOAD_OFI=${2}
                shift
                ;;
            "-install_ofi")
                INSTALL_OFI=${2}
                shift
                ;;
            "-install_ccl")
                INSTALL_CCL=${2}
                shift
                ;;
            "-download_ucc")
                DOWNLOAD_UCC=${2}
                shift
                ;;
            "-install_ucc")
                INSTALL_UCC=${2}
                shift
                ;;
            "-download_conda")
                DOWNLOAD_CONDA=${2}
                shift
                ;;
            "-create_conda")
                CREATE_CONDA=${2}
                shift
                ;;
            "-remove_conda")
                REMOVE_CONDA=${2}
                shift
                ;;
            "-env")
                CONDA_ENV_NAME=${2}
                shift
                ;;
            "-install_pt")
                INSTALL_PT=${2}
                shift
                ;;
            "-download_torch_ucc")
                DOWNLOAD_TORCH_UCC=${2}
                shift
                ;;
            "-install_torch_ucc")
                INSTALL_TORCH_UCC=${2}
                shift
                ;;
            "-trace_path")
                TRACE_PATH=${2}
                shift
                ;;
            "-run_tests")
                RUN_TESTS=${2}
                shift
                ;;
            "-token")
                PATH_TO_TOKEN_FILE_1S=${2}
                shift
                ;;
            "-username")
                USERNAME_1S="${2}@"
                shift
                ;;
            "-proxy")
                PROXY="${2}"
                shift
                ;;
            "-cluster")
                CLUSTER="${2}"
                shift
                ;;
            "-prepare")
                PREPARE="${2}"
                shift
                ;;
            *)
                echo "$(basename $0): ERROR: unknown option ($1)"
                print_help
                exit 1
            ;;
        esac
        shift
    done

    mkdir -p ${SCRIPT_WORK_DIR}

    OFI_SRC_DIR=${SCRIPT_WORK_DIR}/ofi
    OFI_INSTALL_DIR=${OFI_SRC_DIR}/_install

    CCL_SRC_DIR=${SCRIPT_DIR}/../../..
    CCL_INSTALL_DIR=${SCRIPT_WORK_DIR}/ccl_install

    UCX_SRC_DIR=${SCRIPT_WORK_DIR}/ucx
    UCX_INSTALL_DIR=${UCX_SRC_DIR}/_install

    UCC_SRC_DIR=${SCRIPT_WORK_DIR}/ucc
    UCC_INSTALL_DIR=${UCC_SRC_DIR}/_install

    CONDA_INSTALL_DIR="${SCRIPT_WORK_DIR}/conda"

    TORCH_SRC_DIR=${SCRIPT_WORK_DIR}/pytorch
    TORCH_UCC_SRC_DIR=${SCRIPT_WORK_DIR}/torch_ucc
    TORCH_CCL_SRC_DIR=${SCRIPT_WORK_DIR}/torch_ccl

    PARAM_SRC_DIR=${SCRIPT_WORK_DIR}/param

    if [[ ${FULL_SCOPE} = "1" ]]
    then
        DOWNLOAD_OFI="1"
        INSTALL_OFI="1"

        INSTALL_CCL="1"

        DOWNLOAD_UCC="1"
        INSTALL_UCC="1"

        DOWNLOAD_CONDA="1"
        CREATE_CONDA="1"

        INSTALL_PT="1"

        DOWNLOAD_TORCH_UCC="1"
        INSTALL_TORCH_UCC="1"

        DOWNLOAD_TORCH_CCL="1"
        INSTALL_TORCH_CCL="1"

        RUN_TESTS="1"

        remove_conda
        if [[ -d ${SCRIPT_WORK_DIR} ]]
        then
            rm -rf ${SCRIPT_WORK_DIR}
            mkdir -p ${SCRIPT_WORK_DIR}
        fi
    fi

    if [[ ${PREPARE} == "1" ]]
    then
        DOWNLOAD_OFI="1"
        INSTALL_OFI="1"

        INSTALL_CCL="1"

        DOWNLOAD_UCC="1"
        INSTALL_UCC="1"

        DOWNLOAD_CONDA="1"
        CREATE_CONDA="1"

        INSTALL_PT="1"

        DOWNLOAD_TORCH_UCC="1"
        INSTALL_TORCH_UCC="1"

        DOWNLOAD_TORCH_CCL="1"
        INSTALL_TORCH_CCL="1"

        if [[ -d ${PARAM_SRC_DIR} ]]
        then
            rm -rf ${PARAM_SRC_DIR}
        fi
        cmd="git clone --depth 1 --branch ${PARAM_BRANCH} --single-branch ${PARAM_LINK} ${PARAM_SRC_DIR}"
        echo_log "exec cmd: $cmd"
        eval ${cmd}
        check_exit_code $? "Download PARAM failed"
    fi

    if [[ ${RUN_TESTS} = "1" ]] && [[ ! -d ${TRACE_PATH} ]]
    then
        echo_log "ERROR: TRACE_PATH (${TRACE_PATH}) is not directory"
        echo_log "download trace from ${TRACE_LINK}, unpack it and pass path using -trace_path <path>"
        check_exit_code 1 ""
    fi

    RDMA_CORE_DIR_OPTION=""
    if [[ ${CLUSTER} = "fabric" ]]
    then
        RDMA_CORE_DIR_OPTION="=/opt/rdma-core/build"
    fi

    echo_log "-----------------------------------------------------------"
    echo_log "PARAMETERS"
    echo_log "-----------------------------------------------------------"
    echo_log "SCRIPT_WORK_DIR    = ${SCRIPT_WORK_DIR}"
    echo_log "FULL_SCOPE         = ${FULL_SCOPE}"

    echo_log "DOWNLOAD_OFI       = ${DOWNLOAD_OFI}"
    echo_log "INSTALL_OFI        = ${INSTALL_OFI}"

    echo_log "INSTALL_CCL        = ${INSTALL_CCL}"

    echo_log "DOWNLOAD_UCC       = ${DOWNLOAD_UCC}"
    echo_log "INSTALL_UCC        = ${INSTALL_UCC}"

    echo_log "DOWNLOAD_CONDA     = ${DOWNLOAD_CONDA}"
    echo_log "CREATE_CONDA       = ${CREATE_CONDA}"
    echo_log "REMOVE_CONDA       = ${REMOVE_CONDA}"
    echo_log "CONDA_ENV_NAME     = ${CONDA_ENV_NAME}"

    echo_log "INSTALL_PT         = ${INSTALL_PT}"

    echo_log "DOWNLOAD_TORCH_UCC = ${DOWNLOAD_TORCH_UCC}"
    echo_log "INSTALL_TORCH_UCC  = ${INSTALL_TORCH_UCC}"

    echo_log "DOWNLOAD_TORCH_CCL = ${DOWNLOAD_TORCH_CCL}"
    echo_log "INSTALL_TORCH_CCL  = ${INSTALL_TORCH_CCL}"

    echo_log "TRACE_PATH         = ${TRACE_PATH}"
    echo_log "RUN_TESTS          = ${RUN_TESTS}"

    echo_log "PROXY              = ${PROXY}"
    echo_log "CLUSTER            = ${CLUSTER}"
}

echo_log() {
    echo -e "$*" 2>&1 | tee -a ${LOG_FILE}
}

check_base_env() {
    which gcc
    check_exit_code $? "GCC was not found"

    echo_log "GCC version:"
    echo_log `gcc -v`
}

download_ofi() {
    if [[ ${DOWNLOAD_OFI} != "1" ]]
    then
        return
    fi

    cd ${SCRIPT_WORK_DIR}

    if [[ -d ${OFI_SRC_DIR} ]]
    then
        rm -rf ${OFI_SRC_DIR}
    fi
    git clone --depth 1 --branch ${OFI_BRANCH} --single-branch ${OFI_LINK} ${OFI_SRC_DIR}
    check_exit_code $? "Download OFI failed"
}

install_ofi() {
    if [[ ${INSTALL_OFI} != "1" ]]
    then
        return
    fi

    if [[ ! -d ${OFI_SRC_DIR} ]]
    then
        echo_log "ERROR: OFI_SRC_DIR (${OFI_SRC_DIR}) is not directory, try to run script with \"-download_ofi 1\""
        check_exit_code 1 "Install OFI failed"
    fi

    cd ${OFI_SRC_DIR}

    ./autogen.sh
    check_exit_code $? "Autogen OFI failed"

    ./configure --prefix=${OFI_INSTALL_DIR} --libdir="${OFI_INSTALL_DIR}/lib" --enable-atomics=no \
        --enable-rxm --enable-shm --enable-tcp --enable-verbs${RDMA_CORE_DIR_OPTION} \
        --enable-ze-dlopen \
        --disable-bgq --disable-efa --disable-gni --disable-hook_debug --disable-mrail \
        --disable-perf --disable-psm --disable-psm2 --disable-psm3 --disable-rxd \
        --disable-rstream --disable-sockets --disable-udp --disable-usnic --disable-xpmem

    check_exit_code $? "Configure OFI failed"

    make -j all && make install
    check_exit_code $? "Install OFI failed"
}

install_ccl() {
    if [[ ${INSTALL_CCL} != "1" ]]
    then
        return
    fi

    if [[ ! -d ${CCL_SRC_DIR} ]]
    then
        echo_log "ERROR: CCL_SRC_DIR (${CCL_SRC_DIR}) is not directory"
        check_exit_code 1 "Install CCL failed"
    fi

    cd ${SCRIPT_WORK_DIR}

    BUILD_DIR_NAME=ccl_build
    rm -rf ${BUILD_DIR_NAME}
    mkdir ${BUILD_DIR_NAME}
    cd ${BUILD_DIR_NAME}

    # intentionally build with MPI support
    # to get MPI launcher in CCL install dir to be used for test launches below
    cmake ${CCL_SRC_DIR} -DBUILD_FT=0 -DBUILD_EXAMPLES=1 -DBUILD_CONFIG=0 -DCMAKE_INSTALL_PREFIX=${CCL_INSTALL_DIR} \
        -DENABLE_MPI=1 -DENABLE_MPI_TESTS=1 -DLIBFABRIC_DIR=${OFI_INSTALL_DIR} \
        -DENABLE_OFI_OOT_PROV=1 # -DCMAKE_BUILD_TYPE=Debug
    check_exit_code $? "Configure CCL failed"

    make -j install
    check_exit_code $? "Install CCL failed"
}

download_ucc() {
    if [[ ${DOWNLOAD_UCC} != "1" ]]
    then
        return
    fi

    cd ${SCRIPT_WORK_DIR}

    if [[ -d ${UCX_SRC_DIR} ]]
    then
        rm -rf ${UCX_SRC_DIR}
    fi
    git clone --depth 1 --branch ${UCX_BRANCH} --single-branch ${UCX_LINK} ${UCX_SRC_DIR}
    check_exit_code $? "Download UCX failed"

    if [[ -d ${UCC_SRC_DIR} ]]
    then
        rm -rf ${UCC_SRC_DIR}
    fi
    GIT_ASKPASS=${PATH_TO_TOKEN_FILE_1S} git clone --depth 1 --branch ${UCC_BRANCH} --single-branch \
        https://${USERNAME_1S}${UCC_BASE_LINK} ${UCC_SRC_DIR}
    check_exit_code $? "Download UCC failed"
}

install_ucc() {
    if [[ ${INSTALL_UCC} != "1" ]]
    then
        return
    fi

    if [[ ! -d ${UCX_SRC_DIR} ]] || [[ ! -d ${UCC_SRC_DIR} ]]
    then
        echo_log "ERROR: UCX_SRC_DIR (${UCX_SRC_DIR}) or UCC_SRC_DIR (${UCC_SRC_DIR}) is not directory, try to run script with \"-download_ucc 1\""
        check_exit_code 1 "Install UCC failed"
    fi

    cd ${UCX_SRC_DIR}

    ./autogen.sh
    check_exit_code $? "Autogen UCX failed"

    ./configure --prefix=${UCX_INSTALL_DIR} --libdir="${UCX_INSTALL_DIR}/lib" --enable-mt=yes --enable-gtest=no
    check_exit_code $? "Configure UCX failed"

    make -j install
    check_exit_code $? "Install UCX failed"

    cd ${UCC_SRC_DIR}

    ./autogen.sh
    check_exit_code $? "Autogen UCC failed"

    ccl_vars_file="${CCL_INSTALL_DIR}/env/setvars.sh"
    source ${ccl_vars_file}

    ./configure --prefix=${UCC_INSTALL_DIR} --libdir="${UCC_INSTALL_DIR}/lib" \
        --with-ucx=${UCX_INSTALL_DIR} --with-ccl=${CCL_INSTALL_DIR} \
        --with-mpi=${CCL_INSTALL_DIR}
    check_exit_code $? "Configure UCC failed"

    make -j install
    check_exit_code $? "Install UCC failed"
}

download_conda() {
    if [[ ${DOWNLOAD_CONDA} != "1" ]]
    then
        return
    fi

    cd ${SCRIPT_WORK_DIR}
    CONDA_FILENAME="conda.sh"
    wget -O ${CONDA_FILENAME} ${CONDA_LINK}
    chmod +x ${CONDA_FILENAME}
    ./${CONDA_FILENAME} -b -p ${CONDA_INSTALL_DIR}
    export CONDA_ENVS_PATH="${CONDA_INSTALL_DIR}/envs"
    export CONDA_PKGS_DIRS="${CONDA_INSTALL_DIR}/pkgs"
    export PIP_CACHE_DIR="${CONDA_INSTALL_DIR}/pip"
    mkdir -p ${PIP_CACHE_DIR}
}

create_conda() {
    if [[ ${CREATE_CONDA} != "1" ]]
    then
        return
    fi

    cd ${SCRIPT_WORK_DIR}

    if [[ -d "${CONDA_INSTALL_DIR}" ]]
    then
        if [[ -f "${CONDA_INSTALL_DIR}/etc/profile.d/conda.sh" ]]
        then
            source "${CONDA_INSTALL_DIR}/etc/profile.d/conda.sh"
        else
            export PATH="${CONDA_INSTALL_DIR}/bin:$PATH"
        fi
    fi

    echo_log `which conda`

    echo_log "\n=== create conda env ===\n"
    env_count=`conda env list | grep "${CONDA_ENV_NAME} " | wc -l`
    if [[ $env_count -ne 0 ]]
    then
        echo_log "found conda env ${CONDA_ENV_NAME}"
    else
        echo_log "didn't find conda env ${CONDA_ENV_NAME}, create new one"
        https_proxy=${PROXY} conda create -y -n ${CONDA_ENV_NAME} python=3.10
    fi

    activate_conda

    echo_log "\n=== install packages in conda env ${CONDA_ENV_NAME} ===\n"
    https_proxy=${PROXY} python -m pip install --upgrade pip

    echo_log "\n=== CONDA_PREFIX ${CONDA_PREFIX} ===\n"

    deactivate_conda
}

activate_conda() {
    echo_log "\n=== activate conda env ${CONDA_ENV_NAME} ===\n"

    if [[ -d "${CONDA_INSTALL_DIR}" ]]
    then
        CONDA_BIN_DIR="${CONDA_INSTALL_DIR}/bin"
    else
        CONDA_BIN_DIR=$(dirname $(which python))
    fi

    activate_script="${CONDA_BIN_DIR}/activate"

    echo_log "CONDA_BIN_DIR = ${CONDA_BIN_DIR}"

    if [[ ! -f ${activate_script} ]]
    then
        echo_log "ERROR: activate_script (${activate_script}) is not a file, try to run script with \"-download_conda 1 -create_conda 1\""
        check_exit_code 1 "Install CCL failed"
    fi

    source ${activate_script} ${CONDA_ENV_NAME}
    https_proxy=${PROXY} conda install -y pip
    conda config --set offline false
    check_exit_code $? "Install pip failed"

    echo_log "PYTHON = $(which python)"
    echo_log "PIP = $(which pip)"
}

deactivate_conda() {
    echo_log "\n=== deactivate conda env ${CONDA_ENV_NAME} ===\n"
    conda deactivate
}

remove_conda() {
    if [[ ${REMOVE_CONDA} != "1" ]]
    then
        return
    fi

    conda env remove -y --name ${CONDA_ENV_NAME}

    if [[ -d "${CONDA_INSTALL_DIR}" ]]
    then
        rm -rf ${CONDA_INSTALL_DIR}
    fi
}

install_pt() {
    if [[ ${INSTALL_PT} != "1" ]]
    then
        return
    fi

    https_proxy=${PROXY} conda install -y pytorch=$TORCH_VERSION torchvision torchaudio cpuonly -c pytorch
    check_exit_code $? "PT install failed"

    cd $SCRIPT_WORK_DIR
    if [[ -d pytorch ]]; then rm -rf pytorch; fi
    git clone -b v$TORCH_VERSION --single-branch --depth 1 $TORCH_LINK
    check_exit_code $? "PT sources install failed"
}

check_pt() {
    echo_log "================ Basic PT test ================"
    cmd="python -c \"import torch; print(torch.__version__)\""
    echo_log ${cmd}
    eval ${cmd}
    check_exit_code $? "Basic PT test failed"
    echo_log "================ ************* ================"
}

download_torch_ucc() {
    if [[ ${DOWNLOAD_TORCH_UCC} != "1" ]]
    then
        return
    fi

    cd ${SCRIPT_WORK_DIR}

    if [[ -d ${TORCH_UCC_SRC_DIR} ]]
    then
        rm -rf ${TORCH_UCC_SRC_DIR}
    fi

    git clone --depth 1 --branch ${TORCH_UCC_BRANCH} --single-branch ${TORCH_UCC_LINK} ${TORCH_UCC_SRC_DIR}
    check_exit_code $? "Download torch-ucc failed"
}

install_torch_ucc() {
    if [[ ${INSTALL_TORCH_UCC} != "1" ]]
    then
        return
    fi

    if [[ ! -d ${TORCH_UCC_SRC_DIR} ]]
    then
        echo_log "ERROR: TORCH_UCC_SRC_DIR (${TORCH_UCC_SRC_DIR}) is not directory, try to run script with \"-download_torch_ucc 1\""
        check_exit_code 1 "Install torch-ucc failed"
    fi

    cd ${TORCH_UCC_SRC_DIR}

    python setup.py clean --all
    UCX_HOME=${UCX_INSTALL_DIR} UCC_HOME=${UCC_INSTALL_DIR} \
        python setup.py build_ext --include-dirs=${TORCH_SRC_DIR}/torch/csrc/distributed install
    check_exit_code $? "Install torch-ucc failed"
}

check_torch_ucc() {
    echo_log "================ Basic torch-ucc test ================"
    cmd="python -c \"import torch; import torch_ucc;\""
    echo_log ${cmd}
    eval ${cmd}
    check_exit_code $? "Basic torch-ucc test failed"
    echo_log "================ ****************** ================"
}

download_torch_ccl() {

    if [[ ${DOWNLOAD_TORCH_CCL} != "1" ]]
    then
        return
    fi

    cd ${SCRIPT_WORK_DIR}

    if [[ -d ${TORCH_CCL_SRC_DIR} ]]
    then
        rm -rf ${TORCH_CCL_SRC_DIR}
    fi

    git clone --depth 1 --branch ${TORCH_CCL_BRANCH} --single-branch ${TORCH_CCL_LINK} ${TORCH_CCL_SRC_DIR}
    check_exit_code $? "Download torch-ccl failed"

    # do not clone recursively but use currently tested oneCCL as binding source for torch_ccl
    cp -r ${CCL_SRC_DIR}/ ${TORCH_CCL_SRC_DIR}/third_party/oneCCL
    check_exit_code $? "could not copy oneCCL to torch_ccl"
}

install_torch_ccl() {

    if [[ ${INSTALL_TORCH_CCL} != "1" ]]
    then
        return
    fi

    if [[ ! -d ${TORCH_CCL_SRC_DIR} ]]
    then
        echo_log "ERROR: TORCH_CCL_SRC_DIR (${TORCH_CCL_SRC_DIR}) is not directory"
        check_exit_code 1 "Install torch-ccl failed"
    fi

    cd ${TORCH_CCL_SRC_DIR}

    python setup.py clean --all
    python setup.py install
    check_exit_code $? "Install torch-ccl failed"
}

check_torch_ccl() {
    echo_log "================ Basic torch-ccl test ================"
    cd ${SCRIPT_WORK_DIR}  # anything different than TORCH_CCL_SRC_DIR, because imports work wrong from there
    cmd="python -c \"import torch.nn.parallel; import torch.distributed as dist; import oneccl_bindings_for_pytorch;\""
    echo_log ${cmd}
    eval ${cmd}
    check_exit_code $? "Basic torch-ccl test failed"
    echo_log "================ ****************** ================"
}

run_by_mpi_with_paramenv() {
    paramenv=$1
    shift
    cmd="${paramenv} mpiexec -n 2 -ppn 1 $@ 2>&1 | tee -a ${TESTS_LOG_FILE}"
    # if you want to see backtraces of threads uncomment line below
    # cmd="${paramenv} mpiexec -n 2 -ppn 1 -l gdb -ex r -ex \"thread apply all bt\" --batch --args $@ 2>&1 | tee -a ${TESTS_LOG_FILE}"
    echo_log "exec cmd: $cmd"

    eval ${cmd}
    check_exit_code $? "running cmd: $cmd failed"
}

run_by_mpi() {
    run_by_mpi_with_paramenv "" "$@"
}

run_tests() {
    if [[ ${RUN_TESTS} != "1" ]]
    then
        return
    fi

    cd ${SCRIPT_WORK_DIR}

    if [[ ${CLUSTER} = "unknown" ]]
    then
        echo "================ 1. UCC test ================" | tee -a ${TESTS_LOG_FILE}
        cd ${UCC_SRC_DIR}/test/mpi
        # TODO: try with "make -j"
        make
        check_exit_code $? "Build UCC test failed"
        run_by_mpi ./ucc_test_mpi --colls allgather,allgatherv,allreduce,alltoall,alltoallv,bcast \
            --teams world --dtypes float32 --ops sum --inplace 2 --msgsize 64:1024
        echo "================ ****************** ================" | tee -a ${TESTS_LOG_FILE}

        echo "================ 2. torch-ucc test ================" | tee -a ${TESTS_LOG_FILE}
        cd ${TORCH_UCC_SRC_DIR}/test
        chmod +x start_test.sh
        cmd="./start_test.sh torch_alltoall_bench.py --backend ucc --max-size 1024 --iter 2 2>&1 | tee -a ${TESTS_LOG_FILE}"
        echo_log "exec cmd: $cmd"
        eval ${cmd}
        check_exit_code $? "Run torch-ucc test failed"
        echo "================ ****************** ================" | tee -a ${TESTS_LOG_FILE}
    fi

#    temporary turned off due to issue MLSL-2414
#    echo "================ 3. CCL test ================" | tee -a ${TESTS_LOG_FILE}
#    cd ${CCL_INSTALL_DIR}/examples/benchmark
#    run_by_mpi_with_paramenv CCL_LOG_LEVEL=debug ./benchmark -l all
#    echo "================ ****************** ================" | tee -a ${TESTS_LOG_FILE}

    echo "================ 4. PARAM test ================" | tee -a ${TESTS_LOG_FILE}

    cd ${PARAM_SRC_DIR}/train/comms/pt
    echo "I_MPI_HYDRA_HOST_FILE ${I_MPI_HYDRA_HOST_FILE}"
    first_host="localhost"
    if [[ -f ${I_MPI_HYDRA_HOST_FILE} ]]
    then
        first_host=`cat ${I_MPI_HYDRA_HOST_FILE} | head -n 1`
    fi
    echo "first_host: ${first_host}"

    master_ip_value=`ssh ${first_host} ifconfig | grep "inet " | head -n 1 | awk '{print $2}'`
    echo_log "master_ip: ${master_ip_value}"

    # param_coll_list="all_reduce all_to_all all_to_allv"
    param_coll_list="all_reduce"

    for coll in ${param_coll_list}
    do
        run_by_mpi_with_paramenv "MASTER_ADDR=${master_ip_value}" \
            python ./comms.py --b 8 --e 8M --n 64 --f 2 --z 1 --collective ${coll} --backend ucc --log INFO
    done
    echo "================ ****************** ================" | tee -a ${TESTS_LOG_FILE}

#    turned off temporary due to issue MLSL-2414
#    echo "================ 5. PARAM trace ================" | tee -a ${TESTS_LOG_FILE}
#    TRACE_OUTPUT_PATH="${SCRIPT_WORK_DIR}/trace_output"
#    rm "${TRACE_OUTPUT_PATH}/*"
#    run_by_mpi_with_paramenv "MASTER_ADDR=${master_ip_value}" python ./commsTraceReplay.py \
#        --trace-path ${TRACE_PATH} --output-path ${TRACE_OUTPUT_PATH} \
#        --no-warm-up --max-msg-cnt 1024 --auto-shrink --backend ucc --log INFO
#    echo "================ ****************** ================" | tee -a ${TESTS_LOG_FILE}

    fail_pattern="abort|^bad$|corrupt|^fault$|invalid|kill|runtime_error|terminate|timed|unexpected|SIGSEGV"
    ignore_fail_pattern="UCX  DEBUG|CCL_ABORT_ON_THROW|abstimed"

    fail_strings=`grep -E -i "${fail_pattern}" ${TESTS_LOG_FILE}`
    if [[ ! -z ${ignore_fail_pattern} ]]
    then
        fail_strings=`echo "${fail_strings}" | grep -E -i -v "${ignore_fail_pattern}"`
    fi
    fail_count=`echo "${fail_strings}" | sed '/^$/d' | wc -l`

    echo_log ""
    echo_log "tests log: ${TESTS_LOG_FILE}"
    echo_log ""

    if [[ ${fail_count} -ne 0 ]]
    then
        echo_log ""
        echo_log "fail strings:"
        echo_log ""
        echo_log "${fail_strings}"
        echo_log ""
        check_exit_code ${fail_count} "TEST FAILED"
    else
        echo_log "TEST PASSED"
    fi
}

parse_arguments $@

set_base_env
check_base_env

download_ofi
install_ofi

install_ccl

download_ucc
install_ucc

download_conda
create_conda
activate_conda

install_pt
check_pt

download_torch_ccl
install_torch_ccl
check_torch_ccl

download_torch_ucc
install_torch_ucc
check_torch_ucc

set_run_env

run_tests

deactivate_conda
remove_conda
