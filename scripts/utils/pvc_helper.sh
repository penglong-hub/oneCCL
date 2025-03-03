function check_cxi() {
    cxi_state=`fi_info -p cxi -v | grep -i state | grep -i up | wc -l`
    if [ "${cxi_state}" != 8 ]
    then
        check_command_exit_code 1 "\nCXI check failed\n"
    else
        echo_log "\nCXI check passed\n"
    fi
}

function check_anr() {
    test_path="/home/mshiryae/shared/zello_ipc_copy_dma_buf_p2p.out"
    total_fails=0

    for tile_idx in `seq 0 1`
    do
        for first_card_idx in `seq 0 5`
        do
            for second_card_idx in `seq $((first_card_idx+1)) 5`
            do
                check_log="anr_check_${first_card_idx}.${tile_idx},${second_card_idx}.${tile_idx}.log"
                cmd="ZE_AFFINITY_MASK=${first_card_idx}.${tile_idx},${second_card_idx}.${tile_idx} EnableCrossDeviceAccess=1"
                cmd="${cmd} ${test_path} > ${check_log} 2>&1"
                echo "${cmd}"
                timeout 10s bash -c "eval ${cmd}"

                test_exit_code=$?
                failed=$(cat ${check_log} | grep "FAILED" | wc -l)
                passed=$(cat ${check_log} | grep "PASSED" | wc -l)

                if [ "${failed}" == "1" ] || [ "${test_exit_code}" != "0" ]
                then
                    echo "config: ${first_card_idx}.${tile_idx}:${second_card_idx}.${tile_idx} failed"
                    total_fails=$((total_fails + 1))
                else
                    rm ${check_log}
                fi
            done
        done
    done

    if [ "${total_fails}" != "0" ]
    then
        check_command_exit_code 1 "\nANR check failed\n"
    else
        echo_log "\nANR check passed\n"
    fi
}

function set_pvc_mpich_ofi_env() {
    if [[ -z ${CURRENT_WORK_DIR} ]]
    then
        CURRENT_WORK_DIR=$( cd ${SCRIPT_DIR}/../../../ && pwd -P )
        echo "CURRENT_WORK_DIR: ${CURRENT_WORK_DIR}"
    fi
    if [[ ! -d "${CURRENT_WORK_DIR}/scripts/mpich_ofi/install" ]]
    then
        ${CURRENT_WORK_DIR}/scripts/mpich_ofi/mpich_ofi.sh
    fi
    export MPICH_LIBFABRIC_PATH="/home/sys_ctlab/Software/libfabric/psm3/lib"
    # temporary solution, will be changed after closing https://jira.devtools.intel.com/browse/PREINFRA-1286
    MPICH_OFI_INSTALL_PATH="/home/sys_oneccl/horovod/mpich_52"
    echo "MPICH_OFI_INSTALL_PATH: ${MPICH_OFI_INSTALL_PATH}"
    export PATH="${MPICH_OFI_INSTALL_PATH}/bin:${PATH}"
    export LD_LIBRARY_PATH="${MPICH_OFI_INSTALL_PATH}/lib:${MPICH_LIBFABRIC_PATH}:${LD_LIBRARY_PATH}"
    unset FI_PROVIDER_PATH
}

function set_aurora_mpich_ofi_env()
{
    module unload mpich/icc-cxi
    module use /home/tdoodi/drop44-release/install_12_6/modulefiles
    module load mpich/icc-cxi/44.2
    export MPICH_LIBFABRIC_PATH="/usr/lib64/"
    export LD_LIBRARY_PATH=${MPICH_LIBFABRIC_PATH}:${LD_LIBRARY_PATH}
}

function set_pvc_agama_env()
{
    module use -a /home/ftartagl/graphics-compute-runtime/modulefiles

    if [ -z ${1} ]
    then
        module load graphics-compute-runtime/agama-ci-prerelease-308
    else
        module load graphics-compute-runtime/agama-ci-prerelease-${1}
    fi
}

function set_build_env() {
    module unload oneapi
    module use /home/ftartagl/modulefiles
    module load oneapi-testing/2021.4.0.001.rc1.20211005
}
