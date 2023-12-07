#include <unistd.h>
#include <stdio.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <dirent.h>
#include <sys/wait.h>
#include <sys/un.h>
#include <netdb.h>
#include <string.h>
#include <stdlib.h>
#include <errno.h>
#include <assert.h>
#include <fcntl.h>
//#include "drm/i915_drm.h"
#include <sys/ioctl.h>
#include <mpi.h>

#include <oneapi/ccl.hpp>
#include "oneapi/ccl/types.hpp"
#include "oneapi/ccl/environment.hpp"
#include "oneapi/ccl/api_functions.hpp"
#include "comm/comm.hpp"
#include "oneapi/ccl/exception.hpp"
#include "common/api_wrapper/mpi_api_wrapper.hpp"

#ifdef CCL_ENABLE_DRM
#include "i915_drm.h"
#endif // CCL_ENABLE_DRM

#define MAX_RANKS         16
#define SOCK_MAX_STR_LEN  108
#define STRERROR_BUF_SIZE (1024)

//static int server = 1;
//static int sock = -1;
//static int listen_sock = -1;
//static size_t size = 1024;

static int *dev_fds = NULL;
//static int num_fds = 0;

static int global_socks[MAX_RANKS] = { -1 };

static pid_t pids[MAX_RANKS];

static int sockets_init(ccl_comm *comm, int rank, int world) {
    struct sockaddr_un sockaddr, server_sockaddr;
    char sock_name[SOCK_MAX_STR_LEN];
    int sock_err;
    int ret = 0, len;
    int enable = 1;

    memset(&sockaddr, 0, sizeof(sockaddr));
    memset(&server_sockaddr, 0, sizeof(server_sockaddr));
    len = sizeof(sockaddr);

    pid_t pid = getpid();
    memset(pids, 0, sizeof(pid_t) * MAX_RANKS);
    // Overkill if we don't really needs all peer's handles
#if 0
    MPI_Allgather(
        &pid, sizeof(pid), MPI_BYTE, pids, sizeof(pid), MPI_BYTE, MPI_COMM_WORLD);
#else
    if (!(ccl::utils::allgather(comm->get_atl_comm(), &pid, pids, sizeof(pid)))) {
        CCL_THROW("sockets_init allgather failed");
    }
#endif

    if (rank) { // server
        int sock;
        snprintf(sock_name, SOCK_MAX_STR_LEN, "/tmp/oneccl-ipc-fd-sock-%d:%d-%d", pid, rank, 0);
        sock = socket(AF_UNIX, SOCK_STREAM, 0);
        if (sock == -1) {
            printf("socket failed \n");
            return -1;
        }
        ret = setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &enable, sizeof(int));
        if (ret == -1) {
            LOG_WARN("setsockopt failed in sockets_init");
        }
        memset(&sockaddr, 0, sizeof(sockaddr));
        sockaddr.sun_family = AF_UNIX;
        strcpy(sockaddr.sun_path, sock_name);
        sock_err = bind(sock, (struct sockaddr *)&sockaddr, len);
        global_socks[0] = sock;
        sock_err = listen(sock, 3);
        if (sock_err == -1) {
            printf("listen error\n");
            return -1;
        }

#if 1
        if (!(ccl::utils::barrier(comm->get_atl_comm()))) {
            CCL_THROW("sockets_init barrier failed");
        }
#else
        MPI_Barrier(MPI_COMM_WORLD);
#endif

        memset(&sockaddr, 0, sizeof(sockaddr));
        global_socks[0] = accept(global_socks[0], (struct sockaddr *)&sockaddr, (socklen_t *)&len);
        if (global_socks[0] < 0) {
            printf("accept error\n");
            return -1;
        }
        ret = setsockopt(global_socks[0], SOL_SOCKET, SO_REUSEADDR, &enable, sizeof(int));
        if (ret == -1) {
            LOG_WARN("setsockopt failed in sockets_init");
        }
        close(sock);
    }
    else {
#if 1
        if (!(ccl::utils::barrier(comm->get_atl_comm()))) {
            CCL_THROW("sockets_init barrier failed");
        }
#else
        MPI_Barrier(MPI_COMM_WORLD);
#endif

        for (int i = 1; i < world; i++) {
            char remote_sock_name[SOCK_MAX_STR_LEN];
            struct sockaddr_un remote_sockaddr;
            snprintf(remote_sock_name,
                     SOCK_MAX_STR_LEN,
                     "/tmp/oneccl-ipc-fd-sock-%d:%d-%d",
                     pids[i],
                     i,
                     0);
            global_socks[i] = socket(AF_UNIX, SOCK_STREAM, 0);
            if (global_socks[i] < 0) {
                printf("socket error\n");
                return ret;
            }
            ret = setsockopt(global_socks[i], SOL_SOCKET, SO_REUSEADDR, &enable, sizeof(int));
            if (ret == -1) {
                LOG_WARN("setsockopt failed in sockets_init");
            }
            memset(&sockaddr, 0, sizeof(sockaddr));
            sockaddr.sun_family = AF_UNIX;
            strcpy(sockaddr.sun_path, remote_sock_name);

            /* Connect to remote socket for local rank j */
            memset(&remote_sockaddr, 0, sizeof(sockaddr));
            remote_sockaddr.sun_family = AF_UNIX;
            strcpy(remote_sockaddr.sun_path, remote_sock_name);

            ret = connect(global_socks[i], (struct sockaddr *)&remote_sockaddr, len);
            if (ret == -1) {
                printf("connect error\n");
                return ret;
            }
        } // end of for loop
    }

    return ret;
}

int init_device_fds(int *num_fds, int *device_fds) {
    const char *device_directory = "/dev/dri/by-path";
    const char *device_suffix = "-render";
    struct dirent *ent = NULL;
    DIR *dir;
    int n = 0;

    dir = opendir(device_directory);
    if (dir == NULL) {
        goto fn_fail;
    }

    /* Search for all devices in the device directory */
    while ((ent = readdir(dir)) != NULL) {
        char dev_name[256];

        if (ent->d_name[0] == '.') {
            continue;
        }

        /* They must contain the device suffix */
        if (strstr(ent->d_name, device_suffix) == NULL) {
            continue;
        }

        strcpy(dev_name, device_directory);
        strcat(dev_name, "/");
        strcat(dev_name, ent->d_name);

        /* Open the device */
        if (device_fds) {
            device_fds[n] = open(dev_name, O_RDWR);
        }

        n++;
    }

    *num_fds = n;

    closedir(dir);
    return 0;
fn_fail:
    return -1;
}

static int fd_send(int rank, int fd, void *payload, size_t payload_len) {
    int mpi_errno = MPI_SUCCESS;
    int sock_err;
    struct msghdr msg;
    struct cmsghdr *cmsg;
    struct iovec iov;
    char ctrl_buf[CMSG_SPACE(sizeof(fd))];
    char strerrbuf[STRERROR_BUF_SIZE] __attribute__((unused));
    char empty_buf;

    /* Setup a payload if provided */
    if (payload == NULL) {
        iov.iov_base = &empty_buf;
        iov.iov_len = 1;
    }
    else {
        iov.iov_base = payload;
        iov.iov_len = payload_len;
    }

    /* Setup the message header */
    memset(&msg, 0, sizeof(msg));

    msg.msg_control = ctrl_buf;
    msg.msg_controllen = CMSG_LEN(sizeof(fd));
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;

    /* Setup the control message, which includes the fd */
    cmsg = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_len = CMSG_LEN(sizeof(fd));
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    *(int *)CMSG_DATA(cmsg) = fd;

    /* Send the message with the fd */
    sock_err = sendmsg(global_socks[rank], &msg, 0);
    if (sock_err == -1) {
        printf("sendmsg failed\n");
        goto fn_fail;
    }

fn_exit:
    return mpi_errno;
fn_fail:
    goto fn_exit;
}

static int fd_recv(int rank, int *fd, void *payload, size_t payload_len, int flags) {
    int mpi_errno = MPI_SUCCESS;
    int sock_err;
    struct msghdr msg;
    struct cmsghdr *cmsg;
    struct iovec iov;
    char ctrl_buf[CMSG_SPACE(sizeof(*fd))];
    char strerrbuf[STRERROR_BUF_SIZE] __attribute__((unused));
    char empty_buf;
    bool trunc_check;

    /* Setup a payload if provided */
    if (payload == NULL) {
        iov.iov_base = &empty_buf;
        iov.iov_len = 1;
    }
    else {
        iov.iov_base = payload;
        iov.iov_len = payload_len;
    }

    /* Setup the message header */
    memset(&msg, 0, sizeof(msg));

    msg.msg_control = ctrl_buf;
    msg.msg_controllen = CMSG_LEN(sizeof(*fd));
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;

    if (flags & MSG_PEEK) {
        /* Use regular recv for MSG_PEEK so that an FD isn't created if it's not the matching message */
        sock_err = recv(global_socks[rank], iov.iov_base, iov.iov_len, flags);
    }
    else {
        /* Receive the message with the fd */
        sock_err = recvmsg(global_socks[rank], &msg, flags);
        if (sock_err == -1) {
            printf("recvmsg failed \n");
            goto fn_fail;
        }
    }

    trunc_check =
        ((flags & MSG_PEEK) == 0) && ((msg.msg_flags & MSG_TRUNC) || (msg.msg_flags & MSG_CTRUNC));
    if (trunc_check) {
        printf("trunc_check failed\n");
        goto fn_exit;
    }

    if ((flags & MSG_PEEK) == 0) {
        for (cmsg = CMSG_FIRSTHDR(&msg); cmsg != NULL; cmsg = CMSG_NXTHDR(&msg, cmsg)) {
            if (cmsg->cmsg_len == CMSG_LEN(sizeof(*fd)) && cmsg->cmsg_level == SOL_SOCKET &&
                cmsg->cmsg_type == SCM_RIGHTS) {
                memcpy(fd, CMSG_DATA(cmsg), sizeof(int));
                break;
            }
        }
    }

fn_exit:
    return mpi_errno;
fn_fail:
    goto fn_exit;
}

static int ze_fd_setup(int rank, int world) {
    int num_fds, i, r, mpl_err = 0;

    int ret = init_device_fds(&num_fds, NULL);
    if (ret == -1) {
        printf("init_device_fds failed \n");
        goto fn_fail;
    }
    dev_fds = (int *)malloc(num_fds * sizeof(int));

    if (rank == 0) {
        /* Setup the device fds */
        mpl_err = init_device_fds(&num_fds, dev_fds);
        if (mpl_err == -1) {
            printf("init_device_fds failed \n");
            goto fn_fail;
        }

        /* Send the fds to all other local processes */
        for (r = 1; r < world; r++) {
            for (i = 0; i < num_fds; i++) {
                fd_send(r, dev_fds[i], NULL, 0);
            }
        }
    }
    else {
        /* Receive the fds from local process 0 */
        for (i = 0; i < num_fds; i++) {
            fd_recv(0, dev_fds + i, NULL, 0, 0);
        }
    }
    return 0;
fn_fail:
    return -1;
}

static int fd_cleanup(int rank, int world) {
    int mpi_errno = MPI_SUCCESS;
    int sock_err;
    char sock_name[SOCK_MAX_STR_LEN];
    char strerrbuf[STRERROR_BUF_SIZE] __attribute__((unused));
    int i;

    /* Close sockets */
    if (rank) {
        close(global_socks[0]);
        snprintf(
            sock_name, SOCK_MAX_STR_LEN, "/tmp/oneccl-ipc-fd-sock-%d:%d-%d", pids[rank], rank, 0);
        //printf("[%d] unlink: %s\n", rank, sock_name);
        sock_err = unlink(sock_name);
        if (sock_err == -1) {
            printf("unlink failed \n");
            goto fn_fail;
        }
    }
    else {
        for (i = 1; i < world; ++i) {
            if (global_socks[i] != -1) {
                sock_err = close(global_socks[i]);
                if (sock_err == -1) {
                    printf("close error \n");
                }
            }
        }
    }

fn_exit:
    return mpi_errno;
fn_fail:
    goto fn_exit;
}

int fd_init(ccl_comm *comm, int rank, int world) {
    static int initialized = 0;

    if (initialized)
        return 0;

    LOG_DEBUG("Rank ", rank, " is calling drmfd fd_init");

    int ret = 0;

    ret = sockets_init(comm, rank, world);
    if (ret == -1) {
        printf("sockets_init failed \n");
        goto fn_fail;
    }

    ret = ze_fd_setup(rank, world);

    /* Cleanup the sockets upon completion of init - they are no longer needed */
    /* close client first, and then server to avoid the TIME_WAIT */
    ret = fd_cleanup(rank, world);

    initialized = 1;
    return 0;
fn_fail:
    return ret;
}

/* Functions for managing shareable IPC handles */
int fd_to_handle(int dev, int fd, int *handle) {
    int dev_fd = dev_fds[dev];
    struct drm_prime_handle open_fd = { 0, 0, 0 };
    open_fd.fd = fd;

    int ret = ioctl(dev_fd, DRM_IOCTL_PRIME_FD_TO_HANDLE, &open_fd);
    assert(ret != -1);
    *handle = open_fd.handle;
    return ret;
}

int handle_to_fd(int dev, int handle, int *fd) {
    int dev_fd = dev_fds[dev];
    struct drm_prime_handle open_fd = { 0, 0, 0 };
    open_fd.flags = DRM_CLOEXEC | DRM_RDWR;
    open_fd.handle = handle;

    int ret = ioctl(dev_fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &open_fd);
    if (ret == -1)
        perror("handle_to_fd");
    assert(ret != -1);
    *fd = open_fd.fd;
    return ret;
}
