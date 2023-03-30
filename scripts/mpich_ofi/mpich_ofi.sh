#!/bin/bash

set_default_values()
{
    BASENAME=$(basename $0 .sh)
    SCRIPT_DIR=$(cd $(dirname "$BASH_SOURCE") && pwd -P)
    USE_DEFAULT_MPICH_OFI="yes"
    MPICH_OFI_DEFAULT_LINK="https://af02p-or.devtools.intel.com/artifactory/list/mpich-aurora-or-local"
    PACKAGE_NAME=""
}

print_help()
{
    echo "Usage:"
    echo "    ./${BASENAME}.sh <options>"
    echo ""
    echo "<options>:"
    echo "   ------------------------------------------------------------"
    echo "    -l|--link <url>"
    echo "        Specific package URL"
    echo "    -p|--package <path>"
    echo "        Specific package path"
    echo "   ------------------------------------------------------------"
    echo "    -h|-H|-help|--help"
    echo "        Print help information"
    echo ""
}

parse_arguments()
{
    while [ $# -ne 0 ]
    do
        case $1 in
            "-help"|"--help"|"-h"|"-H")
                print_help
                exit 0
                ;;
            "-l"|"--link")
                PACKAGE_LINK=${2}
                USE_DEFAULT_MPICH_OFI="no"
                shift
                ;;
            "-p"|"--package")
                PACKAGE_PATH=${2}
                USE_DEFAULT_MPICH_OFI="no"
                shift
                ;;
            *)
                echo "ERROR: unknown option ($1)"
                echo "See ./update_runtimes.sh -help"
                exit 1
                ;;
        esac

        shift
    done

    echo "-----------------------------------------------------------"
    echo "PARAMETERS"
    echo "-----------------------------------------------------------"
    echo "USE_DEFAULT_MPICH_OFI = ${USE_DEFAULT_MPICH_OFI}"
    echo "PACKAGE_LINK          = ${PACKAGE_LINK}"
    echo "PACKAGE_PATH          = ${PACKAGE_PATH}"
    echo "-----------------------------------------------------------"
}

set_proxies() {
    INTEL_PROXY='http://proxy-dmz.intel.com:911'
    INTEL_HTTPS_PROXY='http://proxy-dmz.intel.com:912'
    export {http,ftp,socks,all,npm_config,npm_config_https}_proxy=$INTEL_PROXY
    export {HTTP,FTP,SOCKS,ALL}_proxy=$INTEL_PROXY
    export {HTTPS,https}_proxy=$INTEL_HTTPS_PROXY
    export no_proxy=intel.com,.intel.com,10.0.0.0/8,192.168.0.0/16,localhost,127.0.0.0/8,134.134.0.0/16
}

load_package() {
    pushd ${SCRIPT_DIR}
    if [[ ${USE_DEFAULT_MPICH_OFI} = "yes" ]]
    then
        for drop in $(curl -s "${MPICH_OFI_DEFAULT_LINK}/" | grep -Eo "drop[0-9, .]*" | tac | uniq)
        do
            if curl -o /dev/null -s -I -f "${MPICH_OFI_DEFAULT_LINK}/${drop}/gpu/"
            then
                PACKAGE_NAME="$(curl -s "${MPICH_OFI_DEFAULT_LINK}/${drop}/gpu/" | grep -o ">mpich-ofi-all-icc.*-default-gpu.*\.rpm" | cut -c 2-)"
                PACKAGE_LINK="${MPICH_OFI_DEFAULT_LINK}/${drop}/gpu/${PACKAGE_NAME}"

                echo "DEBUG: DROP         = ${drop}"
                echo "DEBUG: PACKAGE_NAME = ${PACKAGE_NAME}"
                echo "DEBUG: PACKAGE_LINK = ${PACKAGE_LINK}"
                break
            else
                echo "WARNING: ${MPICH_OFI_DEFAULT_LINK}/${drop} doesn't contain gpu package"
            fi
        done
    fi
    if [[ ! -z ${PACKAGE_LINK} ]]
    then
        wget -nv ${PACKAGE_LINK}
        rc=$?
        if [[ ${rc} != 0 ]]
        then
            echo "ERROR: package loading failed"
            exit 1
        fi
        PACKAGE_NAME="$(basename ${PACKAGE_LINK})"
    fi
    popd
}

install_package() {
    mkdir ${SCRIPT_DIR}/install
    pushd ${SCRIPT_DIR}/install
    if [[ -z ${PACKAGE_PATH} ]]
    then
        PACKAGE_PATH=${SCRIPT_DIR}/${PACKAGE_NAME}
    fi
    echo "DEBUG: SCRIPT_DIR = ${SCRIPT_DIR}"
    echo "DEBUG: PACKAGE_PATH = ${PACKAGE_PATH}"
    rpm2cpio ${PACKAGE_PATH} | cpio -idv
    popd
}

set_default_values
parse_arguments "$@"
set_proxies
load_package
install_package
