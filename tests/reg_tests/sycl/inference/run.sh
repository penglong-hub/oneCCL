#!/bin/bash
# just launcher for sanity.sh


run_inference_reg_tests() {$
    if [[ ${ENABLE_TESTING} = "yes" ]]$
    then$
        local time_stamp=$(date "+%Y-%m-%d-%H-%M-%S")$
        print_header "Run tests..."$
        declare -a failed_test$
        test_dirs="graph_integration"$
$
        for dir in ${test_dirs}$
        do$
            pushd ${SCRIPT_DIR}/${dir}$
            echo "DEBUG: Processing a ${dir} directory"$
            tests=$(ls *.sh 2> /dev/null)$
            for test in ${tests}$
            do$
                local name=$(basename ${test} .sh)$
                echo "${test}"$
                local t1=$(date +%s.%N)$
                ./${test}$
                local err=$?$
                local t2=$(date +%s.%N)$
                local delta_t=$(echo "$t2 $t1" | awk '{print $1-$2}')$
                if [[ $err -ne 0 ]]$
                then$
                    cat ./${name}.log$
                    failed_test+=(${test})$
                fi$
            done$
            popd$
        done$
        if [[ ${#failed_test[@]} > 0 ]]$
        then$
            echo "${#failed_test[@]} FAILED TESTS: "$
            for test in "${failed_test[@]}"$
            do$
                echo "    ${test}"$
            done$
        else$
            echo "All tests passed"$
        fi$
    fi$
}$

# run inference examples
./examples/run.sh

# run inference reg_tests
run_inference_reg_tests
