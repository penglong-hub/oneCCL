function proc_map_iterator() {
    local mpiexec_env_init="${mpiexec_env}"
    local mpiexec_env_final="${mpiexec_env_init}"
    local mpiexec_args="${mpiexec_args}"
    local app="${app}"
    local app_args="${app_args}"
    local ccl_worker_affinity_args=${CCL_WORKER_AFFINITY}
    local logging="${logging}"

    local delta_t
    local t1
    local t2

    if [[ -n "${test_name}" ]]; then
        echo -e "\n============================= ${test_name} =============================\n"
    fi

    for proc_map in $(echo ${PROC_MAPS} | tr '/' ' ')
    do
        # proc_map is a string of the following regex form [0-9]*:[0-9]*
        # skip the part after `:`
        n=$(echo ${proc_map%:*})
        # skip the part before `:`
        ppns=$(echo ${proc_map#*:} | tr ',' ' ')
        # trim worker affinity list
        # currently, this function only handles lists without ranges
        if [[ ${ccl_worker_affinity_args} && ${ccl_worker_affinity_args} != "auto" ]]
        then
            if [[ -n ${CCL_WORKER_COUNT} ]]
            then
                local ccl_worker_count=$CCL_WORKER_COUNT
            else
                local ccl_worker_count=1
            fi
            local required_workers=$((${n}*${ccl_worker_count}))
            # take $required_workers first elements of a comma-delimited list
            # 1. Convert commas to newlines
            # 2. Take $required_workers first lines
            # 3. Convert newlines back to commas
            local ccl_worker_affinity=$(echo ${ccl_worker_affinity_args} | tr "," "\n" | head -n $required_workers | tr "\n" ","})
            # skip trailing comma
            local ccl_worker_affinity="${ccl_worker_affinity::-1}"
            echo "[DEBUG]: n: ${n}, ppn: ${ppn}, required_workers: ${required_workers}, CCL_WORKER_AFFINITY: ${ccl_worker_affinity}"
            mpiexec_env_final="CCL_WORKER_AFFINITY=${ccl_worker_affinity} ${mpiexec_env_init}"
        fi
        for ppn in ${ppns}
        do
            local rc=0
            local cmd="${mpiexec_env_final} mpiexec ${mpiexec_args} -n ${n} -ppn ${ppn} -l ${app} ${app_args} ${logging}"

            echo "[DEBUG]: command: ${cmd}"
            t1=$(date +%s.%N)
            ( set -o pipefail; eval "${mpiexec_env_final} mpiexec ${mpiexec_args} -n ${n} -ppn ${ppn} -l ${app} ${app_args} ${logging}" 2>&1 | tee test.log; exit $? ) || rc=$?
            t2=$(date +%s.%N)
            delta_t=$( echo "$t2 $t1" | awk '{print $1-$2}' )

	    if [[ $rc -gt 0 ]]; then
                echo -e "\nTEST FAILED!\n"
                total_fails+=1

                cat <<EOT >> "${SCRIPT_DIR}/${JUNIT_REPORT}.tmp"
    <testcase name="$( escape_xml "${cmd}" )" time="${delta_t}">
        <failure type="TestFailed" message="$( escape_xml "${cmd}" ) has been failed:">
$( escape_xml "$( cat -v test.log )" )
        </failure>
    </testcase>
EOT
            else
                echo -e "\nTEST PASSED\n"
                total_passed+=1

                cat <<EOT >> "${SCRIPT_DIR}/${JUNIT_REPORT}.tmp"
    <testcase name="$( escape_xml "${cmd}" )" time="${delta_t}"></testcase>
EOT
            fi
        done
    done
}

function create_conda_env() {
    local conda_installation_path="$1"
    local conda_env_name="$2"
    local conda_env_spec="$3"

    echo "INFO: Create testing conda environment (${conda_env_name})"

    source ${conda_installation_path}/bin/activate ""
    conda create -y -n ${conda_env_name} ${conda_env_spec}

    echo "INFO: Activate testing conda environment (${conda_env_name})"
    conda activate ${conda_env_name}
    pip install --no-input --upgrade pip
}

function clone_repos() {
    local repos_dir="$1"
    local repos_list

    mkdir -p "${repos_dir}"
    read -a repos_list <<< "$2"

    pushd "${repos_dir}"
        for repo_conf in "${repos_list[@]}"; do
            local repo=$( echo ${repo_conf} | cut -d',' -f1 )
            local repo_ref=$( echo ${repo_conf} | cut -d',' -f2 )
	    local opts=$( echo ${repo_conf} | cut -d',' -f3 )

            echo "INFO: Clone repository ${repo}"
            echo "INFO: Branch: ${repo_ref}"
	    echo "INFO: Clone additional opts: ${opts}"

            eval "git clone --depth 1 --branch \${repo_ref} --single-branch ${opts} \${repo}"
            rm -rf $( basename ${repo} )/.git
        done
    popd
}

function escape_xml() {
    local in="$1"

    echo "$( sed 's/&/\&amp;/g; s/</\&lt;/g; s/>/\&gt;/g; s/"/\&quot;/g; s/'"'"'/\&#39;/g' <<< "$in" )"
}
