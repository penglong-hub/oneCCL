escape_xml() {
    local in=$1

    echo "$( sed 's/&/\&amp;/g; s/</\&lt;/g; s/>/\&gt;/g; s/"/\&quot;/g; s/'"'"'/\&#39;/g' <<< "$in" )"
}

cat > test.xml << EOM
[0] 2023:09:26-07:55:54:(79617) |CCL_INFO| hwloc initialized: 1
[0] {
[0]   membind_thread_supported: 1
[0]   numa: {os_idx: 0, memory: 257740 MB, cores: 56, cpus: 112, membind: 1}
[0]   numa: {os_idx: 1, memory: 257972 MB, cores: 56, cpus: 112, membind: 1}
[0] }
[0] 2023:09:26-07:55:54:(79617) |CCL_INFO| local process [0:2]: worker: 0, cpu: 167, numa: 0
[0] 2023:09:26-07:55:54:(79617) |CCL_INFO| CCL_WORKER_COUNT: 1
[0] 2023:09:26-07:55:54:(79617) |CCL_INFO| CCL_WORKER_OFFLOAD: 1
[0] 2023:09:26-07:55:54:(79617) |CCL_INFO| CCL_WORKER_WAIT: 1
[0] 2023:09:26-07:55:54:(79617) |CCL_INFO| CCL_LOG_LEVEL: info
[0] 2023:09:26-07:55:54:(79617) |CCL_INFO| CCL_ABORT_ON_THROW: 0
[0] 2023:09:26-07:55:54:(79617) |CCL_INFO| CCL_QUEUE_DUMP: 0
[0] 2023:09:26-07:55:54:(79617) |CCL_INFO| CCL_SCHED_DUMP: 0
[0] 2023:09:26-07:55:54:(79617) |CCL_INFO| CCL_SCHED_PROFILE: 0
[0] 2023:09:26-07:55:54:(79617) |CCL_INFO| CCL_ENTRY_MAX_UPDATE_TIME_SEC: <not specified>
[0] 2023:09:26-07:55:54:(79617) |CCL_INFO| CCL_FRAMEWORK: none
[0] 2023:09:26-07:55:54:(79617) |CCL_INFO| CCL_ATL_TRANSPORT: mpi
[0] 2023:09:26-07:55:54:(79617) |CCL_INFO| CCL_ATL_SHM: 0
[0] 2023:09:26-07:55:54:(79617) |CCL_INFO| CCL_ATL_RMA: 0
[0] 2023:09:26-07:55:54:(79617) |CCL_INFO| CCL_ATL_HMEM: 0
[0] 2023:09:26-07:55:54:(79617) |CCL_INFO| CCL_ATL_SEND_PROXY: none
[0] 2023:09:26-07:55:54:(79617) |CCL_INFO| CCL_ATL_CACHE: 1
[0] 2023:09:26-07:55:54:(79617) |CCL_INFO| CCL_MNIC: none
[0] 2023:09:26-07:55:54:(79617) |CCL_INFO| CCL_MNIC_NAME: <not specified>
[0] 2023:09:26-07:55:54:(79617) |CCL_INFO| CCL_MNIC_COUNT: 1
[0] 2023:09:26-07:55:54:(79617) |CCL_INFO| CCL_MNIC_OFFSET: none[0]
[0] 2023:09:26-07:55:54:(79617) |CCL_INFO| CCL_ALGO_FALLBACK: 1
[0] 2023:09:26-07:55:54:(79617) |CCL_INFO| CCL_ALLGATHERV: <not specified>
[0] 2023:09:26-07:55:54:(79617) |CCL_INFO| CCL_ALLREDUCE: <not specified>
[0] 2023:09:26-07:55:54:(79617) |CCL_INFO| CCL_ALLTOALL: <not specified>
[0] 2023:09:26-07:55:54:(79617) |CCL_INFO| CCL_ALLTOALLV: <not specified>[0]
[0] 2023:09:26-07:55:54:(79617) |CCL_INFO| CCL_BARRIER: <not specified>
sad  &poskfoksdf&oidfkgd
sdvs "pkfospdf"pofsodkf
sdfsdg' sda
EOM

echo "$( escape_xml "$( cat test.xml )" )"
