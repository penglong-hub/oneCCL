#pragma once

// pidfd system calls
#ifndef __NR_pidfd_open
#define __NR_pidfd_open 434
#endif // __NR_pidfd_open
#ifndef __NR_pidfd_getfd
#define __NR_pidfd_getfd 438
#endif // __NR_pidfd_getfd

// for drmfd
int fd_init(ccl_comm *comm, int rank, int world);
int fd_to_handle(int rank, int fd, int *handle);
int handle_to_fd(int rank, int handle, int *fd);
