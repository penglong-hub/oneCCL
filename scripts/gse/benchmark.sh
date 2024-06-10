#!/bin/bash

SCRIPT_DIR=`cd $(dirname "$BASH_SOURCE") && pwd -P`

set_env()
{
	export I_MPI_ROOT=${SCRIPT_DIR}/mpi_lib/
	export CCL_ROOT=${SCRIPT_DIR}/ccl/
	export PATH=$I_MPI_ROOT/bin:$PATH
	export LD_LIBRARY_PATH=$I_MPI_ROOT/libfabric/lib:$I_MPI_ROOT/lib:${SCRIPT_DIR}/compiler_lib:${CCL_ROOT}/lib:$LD_LIBRARY_PATH
	export FI_PROVIDER_PATH=$I_MPI_ROOT/libfabric/lib/prov

	# CCL
	export CCL_LOG_LEVEL=info
	export CCL_ATL_MPI_LIB_TYPE=impi

	# SYCL
	export SYCL_PI_TRACE=1
	
	env
	ldd "${SCRIPT_DIR}/benchmark"
}

set_env
mode=${1}
n=${2}
msg_size=${3}
sycl_root_dev=${4}

echo "[DEBUG]: MODE          = ${mode}"
echo "[DEBUG]: N             = ${n}"
echo "[DEBUG]: MSG_SIZE      = ${msg_size}"
echo "[DEBUG]: SYCL_ROOT_DEV = ${sycl_root_dev}"

case ${mode} in
"level_zero" )
	ONEAPI_DEVICE_SELECTOR=level_zero:gpu mpiexec -n ${n} ${SCRIPT_DIR}/benchmark -c all -g ${sycl_root_dev} -d int32 -b sycl -y ${msg_size} -a gpu -l all
	shift
	;;
"opencl" )
	ONEAPI_DEVICE_SELECTOR=opencl:gpu mpiexec -n ${n} ${SCRIPT_DIR}/benchmark -c all -g ${sycl_root_dev} -d int32 -b sycl -y ${msg_size} -a gpu -l allreduce
	shift
	;;
*)
	echo "WARNING: testing not started, please run ${SCRIPT_DIR}/benchmark.sh <level_zero|opencl> <n> <msg_size> <sycl_root_dev>"
	exit 0
	;;
esac
