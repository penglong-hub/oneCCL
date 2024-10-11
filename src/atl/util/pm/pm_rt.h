#ifndef PM_RT_H
#define PM_RT_H

#include "atl_def.h"

typedef struct pm_rt_desc pm_rt_desc_t;

typedef struct pm_rt_ops {
    void (*finalize)(pm_rt_desc_t *pmrt_desc);
    void (*barrier)(pm_rt_desc_t *pmrt_desc);
    atl_status_t (*update)(int *proc_idx, int *proc_count);
    atl_status_t (*wait_notification)(void);
} pm_rt_ops_t;

typedef struct pm_rt_kvs_ops {
    atl_status_t (*put)(pm_rt_desc_t *pmrt_desc,
                        char *kvs_key,
                        int proc_idx,
                        const void *kvs_val,
                        size_t kvs_val_len);
    atl_status_t (*get)(pm_rt_desc_t *pmrt_desc,
                        char *kvs_key,
                        int proc_idx,
                        void *kvs_val,
                        size_t kvs_val_len);
} pm_rt_kvs_ops_t;

struct pm_rt_desc {
    pm_rt_ops_t *ops;
    pm_rt_kvs_ops_t *kvs_ops;
};

#ifdef __cplusplus
class ipmi {
public:
    virtual ~ipmi() noexcept(false){};

    virtual int is_pm_resize_enabled() = 0;

    virtual atl_status_t pmrt_main_addr_reserve(char *main_addr) = 0;

    virtual atl_status_t pmrt_set_resize_function(atl_resize_fn_t resize_fn) = 0;

    virtual atl_status_t pmrt_update() = 0;

    virtual atl_status_t pmrt_wait_notification() = 0;

    virtual atl_status_t pmrt_finalize() = 0;

    virtual atl_status_t pmrt_barrier() = 0;

    virtual atl_status_t pmrt_kvs_put(char *kvs_key,
                                      int proc_idx,
                                      const void *kvs_val,
                                      size_t kvs_val_len) = 0;

    virtual atl_status_t pmrt_kvs_get(char *kvs_key,
                                      int proc_idx,
                                      void *kvs_val,
                                      size_t kvs_val_len) = 0;

    virtual int get_rank() = 0;

    virtual int get_size() = 0;

    virtual size_t get_local_thread_idx() = 0;

    virtual atl_status_t get_local_kvs_id(size_t &res) = 0;

    virtual atl_status_t set_local_kvs_id(size_t local_kvs_id) = 0;

    virtual size_t get_threads_per_process() = 0;

    virtual size_t get_ranks_per_process() = 0;

    virtual atl_status_t pmrt_init() = 0;
};
#endif
#endif // PM_RT_H
