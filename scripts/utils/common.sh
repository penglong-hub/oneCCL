function install_oneccl_package()
{
    DEST_DIR=${1}

    if [[ ! -d ${DEST_DIR} ]]
    then
        echo "ERROR: missing argument"
        exit 1
    fi

    lockfile -l 60 "${DEST_DIR}/install.lock"

    # Download package
    ls ${DEST_DIR} | grep l_ccl_${build_type}.*.tgz
    if [[ $? = 0 ]]
    then
        echo "INFO: Archive is already downloaded"
    else
        scp -i ~/.ssh/id_rsa ${USERNAME}@${REMOTE_HOST}:${ARTEFACT_DIR}/l_ccl_${build_type}*.tgz ${DEST_DIR}
    fi

    # Install package
    if [[ $(ls -d ${DEST_DIR}/*/ | grep l_ccl_${build_type}) ]]
    then
        echo "INFO: Package is already installed"
    else
        PACKAGE_NAME=$(ls ${DEST_DIR}/ | grep l_ccl_${build_type})
        PACKAGE_NAME=${PACKAGE_NAME%.*}
        mkdir ${DEST_DIR}/tmp
        tar xfz ${DEST_DIR}/${PACKAGE_NAME}.tgz --directory ${DEST_DIR}/tmp
        pushd ${DEST_DIR}/tmp/${PACKAGE_NAME}
        unzip -P accept *.zip
        ${DEST_DIR}/tmp/${PACKAGE_NAME}/install.sh -s -d ${DEST_DIR}/${PACKAGE_NAME}
        popd
        rm -rf ${DEST_DIR}/tmp
    fi
    rm -f "${DEST_DIR}/install.lock"
}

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

function echo_log()
{
    echo -e "$*" 2>&1 | tee -a ${LOG_FILE}
}

function run_cmd()
{
    echo_log "\n${1}\n"
    eval ${1} 2>&1 | tee -a ${LOG_FILE}
    check_command_exit_code $? "cmd failed"
}

function run_test_cmd()
{
    echo_log "\nTest command: ${1}\n"
    eval ${1}
}

function echo_log_separator()
{
    echo_log "#=============================================================================="
}

function is_gpu_node()
{
    is_gpu_node="no"
    if [[ ${node_label} == "ccl_test_gen9" ]] || [[ ${node_label} == "ccl_test_ats" ]] || [[ ${node_label} == "ccl_test_aurora" ]] || [[ ${node_label} == "ccl_test_pvc" ]] || [[ ${node_label} == "ccl_test_pvc_scale_out" ]]
    then
        is_gpu_node="yes"
    fi
    export IS_GPU_NODE="${is_gpu_node}"
}

function set_tests_option()
{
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

function set_gnu_compiler()
{
    if [[ -z "${GNU_BUNDLE_ROOT}" ]]
    then
        GNU_BUNDLE_ROOT="/usr/bin"
    fi
    C_COMPILER=${GNU_BUNDLE_ROOT}/gcc
    CXX_COMPILER=${GNU_BUNDLE_ROOT}/g++
}

function set_intel_compiler()
{
    if [[ -z "${INTEL_BUNDLE_ROOT}" ]]
    then
        INTEL_BUNDLE_ROOT="/p/pdsd/opt/EM64T-LIN/parallel_studio/parallel_studio_xe_2020.0.088/compilers_and_libraries_2020/"
    fi
    source ${INTEL_BUNDLE_ROOT}/linux/bin/compilervars.sh intel64
    C_COMPILER="${INTEL_BUNDLE_ROOT}/linux/bin/intel64/icc"
    CXX_COMPILER="${INTEL_BUNDLE_ROOT}/linux/bin/intel64/icpc"
}

function set_icx_compiler()
{
    if [[ -z "${ICX_BUNDLE_ROOT}" ]]
    then
        ICX_BUNDLE_ROOT="/p/pdsd/opt/EM64T-LIN/compilers/linux/ccl/latest/compiler/latest"
    fi
    source ${SYCL_BUNDLE_ROOT}/../../umf/latest/env/vars.sh
    source ${ICX_BUNDLE_ROOT}/env/vars.sh
    C_COMPILER="${ICX_BUNDLE_ROOT}/bin/icx"
    CXX_COMPILER="${ICX_BUNDLE_ROOT}/bin/icpx"
}

function set_dpcpp_compiler()
{
    if [[ -z "${SYCL_BUNDLE_ROOT}" ]]
    then
        SYCL_BUNDLE_ROOT="/p/pdsd/opt/EM64T-LIN/compilers/linux/ccl/latest/compiler/latest"
    fi
    if [[ ${node_label} = "ccl_test_aurora" ]]
    then
        if [[ ! -d ${SYCL_BUNDLE_ROOT}/modulefiles ]]
        then
            ${SYCL_BUNDLE_ROOT}/modulefiles-setup.sh
        fi
        module use ${SYCL_BUNDLE_ROOT}/modulefiles
        module load compiler/latest
    else
        source ${SYCL_BUNDLE_ROOT}/../../umf/latest/env/vars.sh
        source ${SYCL_BUNDLE_ROOT}/env/vars.sh
    fi
    C_COMPILER="${SYCL_BUNDLE_ROOT}/bin/icx"
    CXX_COMPILER="${SYCL_BUNDLE_ROOT}/bin/icpx"
    COMPUTE_BACKEND="dpcpp"
}

function set_impi_environment()
{
    if [[ ${ENABLE_MPICH_OFI_TESTS} = "yes" ]]
    then
        return
    fi

    if [[ -z "${IMPI_PATH}" ]]
    then
        echo "WARNING: IMPI_PATH isn't set"
        if [[ -d "${ARTEFACT_ROOT_DIR}/impi-ch4-weekly/last/oneapi_impi/" ]]
        then
            weekly_mpiexec_version=$(${ARTEFACT_ROOT_DIR}/impi-ch4-weekly/last/oneapi_impi/bin/mpiexec --version)
            weekly_build_date=$(echo ${weekly_mpiexec_version#*Build} | awk '{print $1;}')

            lkg_mpiexec_version=$(${CCL_ONEAPI_MPI_DIR}/mpi_oneapi/last/bin/mpiexec --version)
            lkg_build_date=$(echo ${lkg_mpiexec_version#*Build} | awk '{print $1;}')

            if [ "$weekly_build_date" = "$lkg_build_date" ]; then
                export IMPI_PATH="${CCL_ONEAPI_MPI_DIR}/mpi_oneapi/last/"
            elif expr "$weekly_build_date" "<" "$lkg_build_date" >/dev/null; then
                export IMPI_PATH="${CCL_ONEAPI_MPI_DIR}/mpi_oneapi/last/"
            else
                export IMPI_PATH="${ARTEFACT_ROOT_DIR}/impi-ch4-weekly/last/oneapi_impi"
            fi
        else
            export IMPI_PATH="${CCL_ONEAPI_MPI_DIR}/mpi_oneapi/last/"
        fi
    fi
    source ${IMPI_PATH}/env/vars.sh
}

function clone_repo()
{
    name=$1
    link=$2
    branch=$3
    output_dir=$4
    extra_env=$5

    echo_log "\nclone repo"
    echo_log "name: ${name}"
    echo_log "link: ${link}"
    echo_log "branch: ${branch}"
    echo_log "output_dir: ${output_dir}"
    echo_log "extra_env: ${extra_env}\n"

    cmd="${extra_env} git clone --single-branch --branch ${branch} ${link} ${output_dir}"
    echo_log ${cmd}
    eval ${cmd}
    CheckCommandExitCode $? "git clone for repo ${name} (${repo}) failed"

    echo_log "\nrepo: ${name} (${link})\n"
    pushd ${output_dir}
    echo_log "`git log -1`\n"
    popd
}

create_conda() {
    if [[ ${CREATE_CONDA} != "1" ]]
    then
        return
    fi

    declare -a env_files
    for arg in $@
    do
        if [[ $arg == *.yaml ||  $arg == *.yml ]]
        then
            if [[ $arg && ! -f $arg ]]
            then
                echo_log "yaml env '$arg' not found, check that the path exists"
                exit 1
            fi
            env_files+=($arg)
        fi
    done

    export CONDA_ENVS_PATH="${CONDA_INSTALL_DIR}/envs"
    export CONDA_PKGS_DIRS="${CONDA_INSTALL_DIR}/pkgs"

    echo_log "\n=== activate default env ===\n"
    run_cmd_without_debug source ${CONDA_ONSHARE_DIR}/bin/activate base

    echo_log "which conda: `which conda`"
    echo_log "\n=== create conda env ===\n"
    env_count=`run_cmd_without_debug conda env list | grep "${CONDA_ENV_NAME} " | wc -l`

    if [[ $env_count -ne 0 ]]
    then
        echo_log "found conda env ${CONDA_ENV_NAME}"
    elif [[ ! -z $env_files ]]
    then
        echo_log "didn't find conda env ${CONDA_ENV_NAME}, creating new one with these yamls ${env_files[@]}"
        run_cmd_without_debug https_proxy=${PROXY} conda env create -y -n ${CONDA_ENV_NAME} -f ${env_files[0]}

        if [[ ${#env_files[@]} > 1 ]]
        then
            for env_file in ${env_files[@]:1}
            do
                run_cmd_without_debug https_proxy=${PROXY} conda env update -n ${CONDA_ENV_NAME} -f ${env_file}
            done
        fi
    else
        echo_log "didn't find conda env ${CONDA_ENV_NAME}, creating new one"

        conda_packages="$@"
        echo_log "conda_packages: ${conda_packages}"
        run_cmd_without_debug https_proxy=${PROXY} conda create -y -n ${CONDA_ENV_NAME} ${conda_packages}
    fi

    echo_log "\n=== show packages ===\n"
    run_cmd_without_debug conda list -n ${CONDA_ENV_NAME}

    echo_log "\n=== deactivate default env ===\n"
    run_cmd_without_debug conda deactivate
}


activate_conda() {
    export CONDA_ENVS_PATH="${CONDA_INSTALL_DIR}/envs"
    export CONDA_PKGS_DIRS="${CONDA_INSTALL_DIR}/pkgs"

    echo_log "\n=== activate conda env ${CONDA_ENV_NAME} ===\n"
    echo_log "\n=== start printing env ===\n"
    env
    echo_log "\n=== end printing env ===\n"

    activate_script="${CONDA_ONSHARE_DIR}/bin/activate"

    if [[ ! -f ${activate_script} ]]
    then
        echo "ERROR: activate_script (${activate_script}) is not a file, try to run script with \"-download_conda 1 -create_conda 1\""
        CheckCommandExitCode 1 "Install CCL failed"
    fi

    run_cmd_without_debug source ${activate_script} ${CONDA_ENV_NAME}

    echo_log "python = $(which python)"
    echo_log "pip    = $(which pip)"
}

deactivate_conda() {
    echo_log "\n=== deactivate conda env ${CONDA_ENV_NAME} ===\n"
    run_cmd_without_debug conda deactivate
}

run_cmd_without_debug() {
    local cmd=$@
    initial_debug_status=${-//[^x]/}

    set +x
    eval $cmd
    check_command_exit_code $? "cmd '$cmd' failed"

    if [[ $initial_debug_status ]]
    then
        set -x
    fi
}

set_extra_proxy() {
    if [[ ${SET_EXTRA_PROXY} = "0" ]]
    then
        return
    fi

    export http_proxy=http://proxy-dmz.intel.com:911
    export https_proxy=http://proxy-dmz.intel.com:912
    export ftp_proxy=http://proxy-dmz.intel.com:911
    export socks_proxy=http://proxy-dmz.intel.com:1080
    export no_proxy=intel.com,.intel.com,localhost,127.0.0.1
}

proc_map_iterator() {
    local mpiexec_env_init="${mpiexec_env}"
    local mpiexec_env_final="${mpiexec_env_init}"
    local mpiexec_args="${mpiexec_args}"
    local app="${app}"
    local app_args="${app_args}"
    local ccl_worker_affinity_args=${CCL_WORKER_AFFINITY}
    local logging="${logging}"
    rc=0
    for proc_map in $(echo ${PROC_MAPS} | tr '/' ' ')
    do
        # proc_map is a string of the following regex form [0-9]*:[0-9]*
        # skip the part after `:`
        n=$(echo ${proc_map%:*})
        # skip the part before `:`
        ppns=$(echo ${proc_map#*:} | tr ',' ' ')
        # trim worker affinity list
        # currently, this function only handles lists without ranges
        if [[ ${ccl_worker_affinity_args} && ${ccl_worker_affinity_args} != "auto" ]]
        then
            if [[ ${CCL_WORKER_COUNT} ]]
            then

                local ccl_worker_count=$CCL_WORKER_COUNT
            else
                local ccl_worker_count=1
            fi
            local required_workers=$((${n}*${ccl_worker_count}))
            # take $required_workers first elements of a comma-delimited list
            # 1. Convert commas to newlines
            # 2. Take $required_workers first lines
            # 3. Convert newlines back to commas
            local ccl_worker_affinity=$(echo ${ccl_worker_affinity_args} | tr "," "\n" | head -n $required_workers | tr "\n" ","})
            # skip trailing comma
            local ccl_worker_affinity="${ccl_worker_affinity::-1}"
            echo "[DEBUG]: n: ${n}, ppn: ${ppn}, required_workers: ${required_workers}, CCL_WORKER_AFFINITY: ${ccl_worker_affinity}"
            mpiexec_env_final="CCL_WORKER_AFFINITY=${ccl_worker_affinity} ${mpiexec_env_init}"
        fi
        for ppn in ${ppns}
        do
            echo "[DEBUG]: command: ${mpiexec_env_final} mpiexec ${mpiexec_args} -n ${n} -ppn ${ppn} -l ${app} ${app_args} ${logging}"
            eval "${mpiexec_env_final} mpiexec ${mpiexec_args} -n ${n} -ppn ${ppn} -l ${app} ${app_args} ${logging}"
            rc=$((rc+$?))
        done
    done
    return ${rc}
}

function set_compute_runtime_env()
{
    COMPUTE_RUNTIME_DIR="/p/pdsd/scratch/Software/compute_runtime"
    COMPUTE_RUNTIME_VERSION="latest"
    source ${COMPUTE_RUNTIME_DIR}/vars.sh ${COMPUTE_RUNTIME_VERSION}
}

function wget_cached() {
    local url=$1
    local cache_dir=$2
    local filename=${url##*/}
    local tmp_suffix=$( echo $RANDOM | md5sum | head -c 8 )

    if [[ ! -e "$cache_dir/$filename" ]]; then
         mkdir -p $cache_dir
         wget -nv -e use_proxy=no -O "$cache_dir/$filename.$tmp_suffix" "$url" && mv "$cache_dir/$filename.$tmp_suffix" "$cache_dir/$filename"
    fi

    cp -v "$cache_dir/$filename" ./
}
