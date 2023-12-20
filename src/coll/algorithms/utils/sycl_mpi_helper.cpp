#include "coll/algorithms/utils/sycl_coll_base.hpp"

MPI_Datatype mpi_type_bf16;
MPI_Op bf16_sum_op;
MPI_Datatype mpi_type_fp16;
MPI_Op fp16_sum_op;

static int mpi_op_inited = 0;

void bf16_sum_func(void *a, void *b, int *len, MPI_Datatype *datatype) {
    sycl::_V1::ext::oneapi::bfloat16 *in = (sycl::_V1::ext::oneapi::bfloat16 *)a;
    sycl::_V1::ext::oneapi::bfloat16 *out = (sycl::_V1::ext::oneapi::bfloat16 *)b;
    for (int i = 0; i < *len; i++) {
        out[i] = in[i] + out[i];
    }
}

void fp16_sum_func(void *a, void *b, int *len, MPI_Datatype *datatype) {
    sycl::half *in = (sycl::half *)a;
    sycl::half *out = (sycl::half *)b;
    for (int i = 0; i < *len; i++) {
        out[i] = in[i] + out[i];
    }
}

void init_mpi_ops() {
    if (mpi_op_inited)
        return;
    else
        mpi_op_inited = 1;

    MPI_Type_contiguous(2, MPI_BYTE, &mpi_type_bf16);
    MPI_Type_commit(&mpi_type_bf16);
    MPI_Op_create(bf16_sum_func, 1, &bf16_sum_op);

    MPI_Type_contiguous(2, MPI_BYTE, &mpi_type_fp16);
    MPI_Type_commit(&mpi_type_fp16);
    MPI_Op_create(fp16_sum_func, 1, &fp16_sum_op);
}
