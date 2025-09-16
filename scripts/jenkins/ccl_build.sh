#!/bin/bash -xe

echo "DEBUG: WORKSPACE = ${WORKSPACE}"
echo "DEBUG: TESTING_ENVIRONMENT = ${TESTING_ENVIRONMENT}"

ARTEFACT_DIR=${ARTEFACT_ROOT_DIR}/${BUILDER_NAME}/${MLSL_BUILD_ID}/

groups
groups | wc -w

CheckCommandExitCode() {
    if [ $1 -ne 0 ]; then
        echo "ERROR: ${2}" 1>&2
        exit $1
    fi
}

which cmake 
which make && make --version

if [ $build_type == "debug" ]
then
    export BUILD_OPTIONS="-build-deb-conf"
fi    
which gcc && gcc -v

if [ -f "${WORKSPACE}/scripts/jenkins/fake_container.sh" ]; then
    source "${WORKSPACE}/scripts/jenkins/fake_container.sh"
elif [ -f "${WORKSPACE}/deps/libccl/scripts/jenkins/fake_container.sh" ]; then
    source "${WORKSPACE}/deps/libccl/scripts/jenkins/fake_container.sh"
else
    echo "ERROR: Could not find fake_container.sh script in either location."
    exit 1
fi

find_build_dir() {
    local dir_name="$1"
    if [ -d "${WORKSPACE}/${dir_name}" ]; then
        echo "${WORKSPACE}/${dir_name}"
    elif [ -d "${WORKSPACE}/deps/libccl/${dir_name}" ]; then
        echo "${WORKSPACE}/deps/libccl/${dir_name}"
    else
        echo ""
    fi
}

if [ $compiler == "ccl_build_gnu_4.8.5" ] 
then
(
    export compute_backend=
    export compiler="gnu"
    export LIBRARY_PATH=/usr/lib/x86_64-linux-gnu/:$LIBRARY_PATH
    export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu/:$LD_LIBRARY_PATH
    export GNU_BUNDLE_ROOT="/p/pdsd/opt/EM64T-LIN/compilers/gnu/gcc-8.3.0/bin"
    run_in_fake_container --conf --build-cpu $BUILD_OPTIONS
    CheckCommandExitCode $? "build with gnu_4.8.5 compiler failed"
    BUILD_DIR=$(find_build_dir "build")
    if [ -n "$BUILD_DIR" ]; then
        (cd ${WORKSPACE} && tar cfz ${ARTEFACT_DIR}/${BUILD_FOLDER}_$build_type.tgz -C "$(dirname "$BUILD_DIR")" "$(basename "$BUILD_DIR")")
    fi
)
elif [ $compiler == "ccl_build_gnu_10.2.0" ]
then
(
    export compute_backend= 
    export compiler="gnu"
    # w/a for Ubuntu 20.4 and GCC 10.2
    export LIBRARY_PATH=/usr/lib/x86_64-linux-gnu/:$LIBRARY_PATH
    export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu/:$LD_LIBRARY_PATH
    export GNU_BUNDLE_ROOT="/p/pdsd/opt/EM64T-LIN/compilers/gnu/gcc-10.2.0/bin"
    run_in_fake_container --conf --build-cpu $BUILD_OPTIONS
    CheckCommandExitCode $? "build with gnu compiler failed"
    BUILD_DIR=$(find_build_dir "build")
    if [ -n "$BUILD_DIR" ]; then
        (cd ${WORKSPACE} && tar cfz ${ARTEFACT_DIR}/${BUILD_FOLDER}_$build_type.tgz -C "$(dirname "$BUILD_DIR")" "$(basename "$BUILD_DIR")")
    fi
)
elif [ $compiler == "ccl_build_dpcpp_l0" ]
then
    export compute_backend="dpcpp"
    run_in_fake_container --conf --build-gpu $BUILD_OPTIONS
    CheckCommandExitCode $? "build with dpcpp compiler failed"
    BUILD_GPU_DIR=$(find_build_dir "build_gpu")
    if [ -n "$BUILD_GPU_DIR" ]; then
        (cd ${WORKSPACE} && tar cfz ${ARTEFACT_DIR}/build_gpu_$build_type.tgz -C "$(dirname "$BUILD_GPU_DIR")" "$(basename "$BUILD_GPU_DIR")")
    fi
elif [ $compiler == "ccl_build_dpcpp" ]
then
(
    export compute_backend="dpcpp"
    export compiler="dpcpp"
    run_in_fake_container --conf --build-gpu $BUILD_OPTIONS
    CheckCommandExitCode $? "build with dpcpp compiler failed"
    BUILD_DIR=$(find_build_dir "build")
    if [ -n "$BUILD_DIR" ]; then
        (cd ${WORKSPACE} && tar cfz ${ARTEFACT_DIR}/${BUILD_FOLDER}_$build_type.tgz -C "$(dirname "$BUILD_DIR")" "$(basename "$BUILD_DIR")")
    fi
)
elif [ $compiler == "ccl_build_intel" ]  
then
(
    export compiler="intel"
    run_in_fake_container --conf --build-cpu $BUILD_OPTIONS
    CheckCommandExitCode $? "build with intel compiler failed"
    BUILD_DIR=$(find_build_dir "build")
    if [ -n "$BUILD_DIR" ]; then
        (cd ${WORKSPACE} && tar cfz ${ARTEFACT_DIR}/build_cpu_$build_type.tgz -C "$(dirname "$BUILD_DIR")" "$(basename "$BUILD_DIR")")
    fi
)
elif [ $compiler == "ccl_build_icx" ]
then
(
    export compiler="icx"
    run_in_fake_container --conf --build-cpu $BUILD_OPTIONS
    CheckCommandExitCode $? "build with icx compiler failed"
    BUILD_DIR=$(find_build_dir "build")
    if [ -n "$BUILD_DIR" ]; then
        (cd ${WORKSPACE} && tar cfz ${ARTEFACT_DIR}/build_cpu_icx_$build_type.tgz -C "$(dirname "$BUILD_DIR")" "$(basename "$BUILD_DIR")")
    fi
)
fi
