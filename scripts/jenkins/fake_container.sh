function run_in_fake_container() {
    # select appropriate fakechroot version

    if [[ $(lsb_release -d) == *"Ubuntu"* ]]; then
        ub_majver=$(lsb_release -sr | grep -Eo '^[0-9]+')
        fakechroot_clone=/p/pdsd/opt/lin/fake-utils/u$ub_majver/clone.sh
    elif [[ $(lsb_release -d) == *"Red Hat"* ]]; then 
        el_majver=$(rpm --eval "%{rhel}")
        fakechroot_clone=/p/pdsd/opt/lin/fake-utils/el$el_majver/clone.sh
    fi

    if [[ -z ${FAKE_WORKSPACE_PATH} ]]
    then
        FAKE_WORKSPACE_PATH="/build/ccl"
    fi
    
    # create light clone of current system in $PWD/fake_container
    "$fakechroot_clone" --create fake_container

    # prepare build workspace in $PWD/fake_container/$FAKE_WORKSPACE_PATH
    mkdir -p fake_container/${FAKE_WORKSPACE_PATH}
    find -mindepth 1 -maxdepth 1 -not -name fake_container -exec mv -t fake_container/${FAKE_WORKSPACE_PATH} '{}' '+'

    # Select build.sh inside the container
    BUILD_SCRIPT_PATH=""
    if [ -f "fake_container/build/ccl/scripts/build.sh" ]; then
        BUILD_SCRIPT_PATH="build/ccl/scripts/build.sh"
    elif [ -f "fake_container/build/ccl/deps/libccl/scripts/build.sh" ]; then
        BUILD_SCRIPT_PATH="build/ccl/deps/libccl/scripts/build.sh"
    else
        echo "ERROR: Could not find build.sh script in either location inside container."
        rm -rf fake_container
        return 1
    fi

    # do the job
    "$fakechroot_clone" --run fake_container "$BUILD_SCRIPT_PATH" "$@" && err=0 || err=$?

    # move everything back
    find fake_container/${FAKE_WORKSPACE_PATH} -mindepth 1 -maxdepth 1 -exec mv -t . '{}' '+'

    rm -rf fake_container

    return $err
}
