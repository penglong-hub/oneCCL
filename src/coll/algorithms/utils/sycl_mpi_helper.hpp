#pragma once

extern MPI_Datatype mpi_type_bf16;
extern MPI_Op bf16_sum_op;
extern MPI_Datatype mpi_type_fp16;
extern MPI_Op fp16_sum_op;

extern void init_mpi_ops();
