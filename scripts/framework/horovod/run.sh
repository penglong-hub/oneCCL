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
ONEAPI_FOR_HOROVOD=${ONEAPI_FOR_HOROVOD:-"/home/artifactory_impi_ccl/pdsd/opt/EM64T-LIN/oneapi_ccl_horovod"}

source ${SCRIPTS_ROOT_DIR}/framework/framework_utils.sh

JUNIT_REPORT="summary.junit.xml"

function print_help() {
    echo "Requirements:"
    echo "- source DPCPP compiler before script launch"
    echo ""
    echo "Usage: ${BASENAME}.sh <options>"
    echo ""
    echo "  -mode <string>"
    echo "      Run mode (prepare/run)"
    echo "  -script_work_dir <path>"
    echo "      Change default work dir"
    echo "  -env <name>"
    echo "      The name for conda environment"
    echo "  -hvd_branch <branch_name>"
    echo "      Set Horovod branch name to download"
    echo "  -batch_size <size>"
    echo "      Batch size for RN50 training"
    echo "  -iter_count <count>"
    echo "      Iteration count for RN50 training"
    echo "  -proc_maps <n:ppns>/..."
    echo "      Map with n and ppns values"
    echo "  -transport <string>"
    echo "      Set CCL ATL transport (mpi/ofi)"
    echo "  -with_mpich <bool_flag>"
    echo "      Run with mpich mpiexec"
    echo "  -framework <string>"
    echo "      Set framework to run (tensorflow/pytorch)"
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
            "-hvd_branch")
                HVD_BRANCH=${2}
                shift
                ;;
            "-batch_size")
                BATCH_SIZE="${2}"
                shift
                ;;
            "-iter_count")
                ITER_COUNT="${2}"
                shift
                ;;
            "-proc_maps")
                PROC_MAPS="${2}"
                shift
                ;;
            "-transport")
                TRANSPORT="${2}"
                shift
                ;;
            "-with_mpich")
                WITH_MPICH="${2}"
                shift
                ;;
            "-framework")
		FRAMEWORK="${2}"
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

    if [[ -z ${FRAMEWORK} ]]
    then
	echo "$(basename $0): ERROR: -framework option is required"
	print_help
	exit 1
    fi

    MODE=${MODE:-run}
    SCRIPT_WORK_DIR=${SCRIPT_WORK_DIR:-${SCRIPT_DIR}/tests}
    TRANSPORT=${TRANSPORT:-"mpi"}
    WITH_MPICH=${WITH_MPICH:-"0"}
    HVD_BRANCH=${HVD_BRANCH:-"master"}
    CONDA_ENV_NAME=${CONDA_ENV_NAME:-"test_horovod_default"}
    BATCH_SIZE=${BATCH_SIZE:-"16"}
    ITER_COUNT=${ITER_COUNT:-"40"}
    PROC_MAPS=${PROC_MAPS:-"2:2"}
}

function source_oneapi_deps() {
    source ${ONEAPI_FOR_HOROVOD}/dnnl/latest/env/vars.sh
    source ${ONEAPI_FOR_HOROVOD}/tbb/latest/env/vars.sh
    source ${ONEAPI_FOR_HOROVOD}/mkl/latest/env/vars.sh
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
    pip install --no-input --no-cache-dir ${PIP_INSTALL["${FRAMEWORK}"]}
    pip download --no-input --no-cache-dir -d "${SCRIPT_WORK_DIR}/pip_deps" "${HOROVOD_SRC_DIR}"
    pip install --no-input --no-cache-dir ${SCRIPT_WORK_DIR}/pip_deps/*
}

function configure_environment() {
    # GPU SW
    export EnableDirectSubmission=1
    export DisableIndirectAccess=1

    # Tensorflow
    export TF_ENABLE_LAYOUT_OPT=0
    # export ITEX_ENABLE_TILE_AS_DEVICE=1
    # export ITEX_ENABLE_ONEDNN_LAYOUT_OPT=1
    # export ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE # This is here for reference. It is not needed for now

    # PyTorch
    export IPEX_TILE_AS_DEVICE=1
    # export IPEX_LAZY_REORDER=1 # this env var was deprecated, following one should be used
    export IPEX_ONEDNN_LAYOUT=1

    # HVD
    export HOROVOD_LOG_LEVEL=INFO
    export HOROVOD_THREAD_AFFINITY=0,1,2,3
    export HOROVOD_CCL_FIN_THREADS=1
    export HOROVOD_CCL_ADD_EXTRA_WAIT=1 # WA for crashes: issue TBD. CMPLRLLVM-32016 (hangs) related?
    #export HOROVOD_FUSION_THRESHOLD=150000000
    #export HOROVOD_DISABLE_GROUP_FUSION=1
    #export HOROVOD_CYCLE_TIME=0.1

    # CCL
    export CCL_LOG_LEVEL=INFO
    export CCL_ENABLE_SYCL_KERNELS=0
    export CCL_WORKER_COUNT=1
    export CCL_ATL_TRANSPORT="${TRANSPORT}"
    export CCL_SYCL_OUTPUT_EVENT=1
    export CCL_WORKER_AFFINITY=8,9,10,11 # allows proc_map_iterator to trim the CCL_WORKER_AFFINITY

    # IMPI
    export I_MPI_DEBUG=12
    export I_MPI_PIN_PROCESSOR_EXCLUDE_LIST=${HOROVOD_THREAD_AFFINITY}
    export I_MPI_PIN_PROCESSOR_LIST=4,5,6,7
    BOOTSTRAP_OPTIONS="-launcher ssh -launcher-exec /usr/bin/ssh"

    # SYCL
    export SYCL_PI_LEVEL_ZERO_BATCH_SIZE=1 # WA for NaN failure on A0/A1 stepping: CMPLRLLVM-35731
    export ONEAPI_DEVICE_SELECTOR=level_zero:gpu
    # export SYCL_PI_LEVEL_ZERO_TRACK_INDIRECT_ACCESS_MEMORY=1 # not needed since CCL commit 5141eaf70630b364c708cae9eb664511db51dc05

    source "${CONDA_ONSHARE_DIR}/bin/activate" "${CONDA_ENV_NAME}"

    source_oneapi_deps
}

function build_hvd() {
    local install_env

    install_env="\
        CC=${C_COMPILER:-icx} \
        CXX=${CXX_COMPILER:-icpx} \
        HOROVOD_GPU=DPCPP \
        HOROVOD_GPU_OPERATIONS=CCL \
        HOROVOD_CPU_OPERATIONS=CCL \
        HOROVOD_WITH_MPI=1 \
        HOROVOD_WITHOUT_MXNET=1 \
        HOROVOD_WITHOUT_GLOO=1 \
    "

    pushd ${HOROVOD_SRC_DIR}
        mkdir -p benchmark
        if [[ ${FRAMEWORK} == "pytorch" ]]; then
            install_env+=" HOROVOD_WITH_PYTORCH=1 HOROVOD_WITHOUT_TENSORFLOW=1"
            cp ${DLUTILS_SRC_DIR}/hvd_allreduce_pt.py ./benchmark/hvd_allreduce_pt.py
        elif [[ ${FRAMEWORK} == "tensorflow" ]]; then
            install_env+=" HOROVOD_WITH_TENSORFLOW=1 HOROVOD_WITHOUT_PYTORCH=1"
            cp ${DLUTILS_SRC_DIR}/hvd_allreduce_tf.py ./benchmark/hvd_allreduce_tf.py
        fi

        eval "${install_env} pip install --no-input --no-cache-dir --no-index --find-links=${SCRIPT_WORK_DIR}/pip_deps ."
    popd
}

function hvd_test() {
    if [[ ${FRAMEWORK} == "tensorflow" ]]; then
        # WA for HVD+TF 4-ranks hang: issue TBD
        PROC_MAPS="2:2"

        cmd="python -c \"import horovod.tensorflow as hvd; hvd.init(); print(hvd.local_rank())\""
        mpiexec_args="${BOOTSTRAP_OPTIONS}" app="${cmd}" test_name="Basic Horovod/TF test" proc_map_iterator

        # mpiexec_args="${BOOTSTRAP_OPTIONS}" app="python ${HOROVOD_SRC_DIR}/benchmark/hvd_allreduce_tf.py" \
        #     app_args="--iters 10" \
        #     test_name="Horovod/TF allreduce bench" \
        #     proc_map_iterator
        mpiexec_args="${BOOTSTRAP_OPTIONS}" app="python ${HOROVOD_SRC_DIR}/xpu_test/hvd_bench.py" \
            app_args="--xpu gpu --framework tf" \
            test_name="Horovod/TF bench" \
            proc_map_iterator
        mpiexec_args="${BOOTSTRAP_OPTIONS}" app="python ${HOROVOD_SRC_DIR}/xpu_test/parallel/test_tensorflow.py" \
            app_args="TensorFlowTests.test_horovod_allgather_gpu TensorFlowTests.test_horovod_allreduce_multi_gpu TensorFlowTests.test_horovod_alltoall_grad_gpu TensorFlowTests.test_horovod_grouped_reducescatter_gpu TensorFlowTests.test_horovod_broadcast_gpu" \
            test_name="Horovod/TF Unit Tests" \
            proc_map_iterator
    elif [[ ${FRAMEWORK} == "pytorch" ]]; then
        cmd="python -c \"import horovod.torch as hvd; hvd.init(); print(hvd.local_rank())\""
        mpiexec_args="${BOOTSTRAP_OPTIONS}" app="${cmd}" test_name="Basic Horovod/PT test" proc_map_iterator

        mpiexec_args="${BOOTSTRAP_OPTIONS}" app="python ${HOROVOD_SRC_DIR}/benchmark/hvd_allreduce_pt.py" \
            app_args="--iter 10 --no-cuda --broadcast" \
            test_name="Horovod/PT broadcast bench" \
            proc_map_iterator
        mpiexec_args="${BOOTSTRAP_OPTIONS}" app="python ${HOROVOD_SRC_DIR}/benchmark/hvd_allreduce_pt.py" \
            app_args="--iter 10 --no-cuda" \
            test_name="Horovod/PT allreduce bench" \
            proc_map_iterator
        mpiexec_args="${BOOTSTRAP_OPTIONS}" app="python ${HOROVOD_SRC_DIR}/xpu_test/hvd_bench.py" \
            app_args="--xpu gpu --framework pt" \
            test_name="Horovod/PT bench" \
            proc_map_iterator
    fi
}

function set_mpich_ofi_env() { # TODO: Left it as remoder for libfabric dependency
    if [[ ${WITH_MPICH} != "1" ]]
    then
        return
    fi

    set_pvc_mpich_ofi_env
}

function run_model_tf() {
    local RN50_MODEL_TF_DIR=${MODELS_SRC_DIR}/models/image_recognition/tensorflow/resnet50v1_5/training
    local RN50_OUTPUT_DIR=${SCRIPT_WORK_DIR}/resnet50_chk
    export PYTHONPATH=${RN50_MODEL_TF_DIR}:${PYTHONPATH}

    cd ${SCRIPT_WORK_DIR}

    current_date=`date "+%Y%m%d%H%M%S"`
    rn50_log_file="rn50_"$current_date".txt"

    # ForceLocalMemoryAccessMode=3 is a workaround for NaN failure MLSL-1189: see NEO-6700
    mpiexec_env="ForceLocalMemoryAccessMode=3 GPU=1" mpiexec_args="${BOOTSTRAP_OPTIONS}" app="python ${RN50_MODEL_TF_DIR}/mlperf_resnet/imagenet_main.py" \
        app_args="2 --max_train_steps=${ITER_COUNT} --train_epochs=10 --epochs_between_evals=10 \
          --inter_op_parallelism_threads 1 --intra_op_parallelism_threads 24 \
          --version 1 --resnet_size 50 --model_dir=${RN50_OUTPUT_DIR} \
          --use_synthetic_data --batch_size=${BATCH_SIZE} --use_bfloat16" \
        logging="2>&1 | tee ${rn50_log_file}" \
        proc_map_iterator

    # calculate avg performance
    python ${SCRIPT_WORK_DIR}/../get_perf.py ${rn50_log_file}
}

function run_model_pt() {
    cd ${SCRIPT_WORK_DIR}

    current_date=`date "+%Y%m%d%H%M%S"`
    rn50_log_file="rn50_"$current_date".txt"
    rn50_log_file_pt="pt_rn50_"$current_date".txt"

    mpiexec_args="${BOOTSTRAP_OPTIONS}" app="python ${DLUTILS_SRC_DIR}/bench_pt.py" \
        app_args="--iter=${ITER_COUNT} --warm=20 --bs ${BATCH_SIZE} --arch resnet50 --sycl --horovod" \
        logging="2>&1 | tee ${rn50_log_file_pt}" \
        proc_map_iterator
}

function run_tests() {
    local time_stamp=$(date "+%Y-%m-%d-%H-%M-%S")

    hvd_test

    if [[ ${FRAMEWORK} == "tensorflow" ]]; then
        true
        #run_model_tf
    elif [[ ${FRAMEWORK} == "pytorch" ]]; then
        run_model_pt
    fi

    cat <<EOT > "${SCRIPTS_ROOT_DIR}/../${JUNIT_REPORT}"
<testsuites>
  <testsuite failures="${total_fails}"
             skipped="${total_skipped}"
             tests="${total_tests}"
             date="${time_stamp}"
             name="horovod">
$(cat "${SCRIPT_DIR}/${JUNIT_REPORT}.tmp")
  </testsuite>
</testsuites>
EOT

}

parse_arguments $@

export CONDA_ENVS_PATH="${SCRIPT_WORK_DIR}/conda/envs"
export CONDA_PKGS_DIRS="${SCRIPT_WORK_DIR}/conda/pkgs"

HOROVOD_SRC_DIR="${SCRIPT_WORK_DIR}/git_deps/frameworks.ai.horovod"
DLUTILS_SRC_DIR="${SCRIPT_WORK_DIR}/git_deps/dlutils"
MODELS_SRC_DIR="${SCRIPT_WORK_DIR}/git_deps/frameworks.ai.models.intel-models"

if [[ "$MODE" == "prepare" ]]; then
    # Dependencies definition

    ITEX_LINK=${ITEX_LINK:-"http://mlpc.intel.com/downloads/gpu-new/validation/ITEX/weekly/multi_aot_atsm_pvc/2024_weekly/ww25/39/intel_extension_for_tensorflow-2.16.0.0-cp39-cp39-linux_x86_64.whl"}
    ITEX_LIB_LINK=${ITEX_LIB_LINK:-"http://mlpc.intel.com/downloads/gpu-new/validation/ITEX/weekly/multi_aot_atsm_pvc/2024_weekly/ww25/39/intel_extension_for_tensorflow_lib-2.16.0.0.2-cp39-cp39-linux_x86_64.whl"}
    PT_LINK=${PT_LINK:-"https://ubit-artifactory-sh.intel.com/artifactory/aipc_releases-sh-local/gpu-new/validation/IPEX/weekly/PVC/2024/ww13/py39/torch-2.1.0a0+gitc61d29a-cp39-cp39-linux_x86_64.whl"}
    IPEX_LINK=${IPEX_LINK:-"https://ubit-artifactory-sh.intel.com/artifactory/aipc_releases-sh-local/gpu-new/validation/IPEX/weekly/PVC/2024/ww13/py39/intel_extension_for_pytorch-2.1.30+gitcdec5e9-cp39-cp39-linux_x86_64.whl"}
    IPEX_DEEPSPEED_LINK=${IPEX_DEEPSPEED_LINK:-"https://ubit-artifactory-sh.intel.com/artifactory/aipc_releases-sh-local/gpu-new/validation/IPEX/weekly/PVC/2024/ww13/py39/intel_extension_for_pytorch_deepspeed-2.1.30+gitcdec5e9-cp39-cp39-linux_x86_64.whl"}
    TV_LINK=${TV_LINK:-"https://ubit-artifactory-sh.intel.com/artifactory/aipc_releases-sh-local/gpu-new/validation/IPEX/weekly/PVC/2024/ww13/py39/torchvision-0.16.2+c6f3977-cp39-cp39-linux_x86_64.whl"}

    CONDA_ENV_SPEC="\
        python=3.9 \
        setuptools=58.5.3\
    "

    PIP_INSTALL["tensorflow"]="\
        cmake \
        pytest \
        mock \
        ${ITEX_LINK} \
        ${ITEX_LIB_LINK}\
    "
    PIP_INSTALL["pytorch"]="\
        cmake \
        ${TV_LINK} \
        ${IPEX_LINK} \
        ${IPEX_DEEPSPEED_LINK} \
        pybind11 \
        pillow \
        numpy==1.26.4 \
        mpi4py \
        ${PT_LINK}\
    "

    # Three comma separated fields GIT_REPO_URL,GIT_REF,GIT_CLONE_OPTS
    GIT_REPOS="\
        https://github.com/intel-innersource/frameworks.ai.horovod,${HVD_BRANCH},--recursive \
        https://github.com/intel-innersource/frameworks.ai.models.intel-models,tf-gpu, \
        https://github.com/intel-sandbox/dlutils,master,\
    "

    prepare_environment
elif [[ "$MODE" == "run" ]]; then
    configure_environment
    build_hvd
    echo "INFO: Testing environment:"
    env | sort
    echo
    run_tests
fi
