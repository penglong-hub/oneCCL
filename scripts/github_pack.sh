#!/bin/bash

# https://stackoverflow.com/questions/4774054/reliable-way-for-a-bash-script-to-get-the-full-path-to-itself
SCRIPT_PATH="$( cd -- "$(dirname "$0")" >/dev/null 2>&1 ; pwd -P )"

DEFAULT_PACKAGING="release"

print_usage()
{
    echo "Usage:"
    echo "./github_pack.sh (release|pre-release)"
    echo "if no argument is supplied, <release> packaging is done by default"
}

generate_copyright_templates()
{
    COPYRIGHT_INTEL_SH="${TMP_COPYRIGHT_DIR}/copyright.sh"
    echo "Generate ${COPYRIGHT_INTEL_SH} ..."
    echo "1a" > ${COPYRIGHT_INTEL_SH}
    echo "#" >> ${COPYRIGHT_INTEL_SH}
    sed -e "s|^|# |" ${COPYRIGHT_TEMPLATE_INTEL} >> ${COPYRIGHT_INTEL_SH}
    echo "#" >> ${COPYRIGHT_INTEL_SH}
    echo "." >> ${COPYRIGHT_INTEL_SH}
    echo "w" >> ${COPYRIGHT_INTEL_SH}
    echo "Generate ${COPYRIGHT_INTEL_SH}... DONE"

    COPYRIGHT_INTEL_C="${TMP_COPYRIGHT_DIR}/copyright.c"
    echo "Generate ${COPYRIGHT_INTEL_C} ..."
    echo "1i" > ${COPYRIGHT_INTEL_C}
    echo "/*" >> ${COPYRIGHT_INTEL_C}
    sed -e "s|^|    |" ${COPYRIGHT_TEMPLATE_INTEL} >> ${COPYRIGHT_INTEL_C}
    echo "*/" >> ${COPYRIGHT_INTEL_C}
    echo "." >> ${COPYRIGHT_INTEL_C}
    echo "w" >> ${COPYRIGHT_INTEL_C}
    echo "Generate ${COPYRIGHT_INTEL_C} ... DONE"

    COPYRIGHT_INTEL_M="${TMP_COPYRIGHT_DIR}/copyright.m"
    echo "Generate ${COPYRIGHT_INTEL_M}..."
    echo "1i" > ${COPYRIGHT_INTEL_M}
    echo "#" >> ${COPYRIGHT_INTEL_M}
    sed -e "s|^|# |" ${COPYRIGHT_TEMPLATE_INTEL} >> ${COPYRIGHT_INTEL_M}
    echo "#" >> ${COPYRIGHT_INTEL_M}
    echo "." >> ${COPYRIGHT_INTEL_M}
    echo "w" >> ${COPYRIGHT_INTEL_M}
    echo "Generate ${COPYRIGHT_INTEL_M} ... DONE"
}

generate_copyright()
{
    COPYRIGHT_DIR="${SCRIPT_PATH}/copyright"
    PACKAGING=$1
    if [[ ! ${PACKAGING} ]] ; then
        PACKAGING=${DEFAULT_PACKAGING}
    fi
    if [[ $PACKAGING == "release" ]] ; then
        TMP_COPYRIGHT_DIR="${SCRIPT_PATH}/copyright"
        LICENSE_FILE="${SCRIPT_PATH}/../LICENSE"
    elif [[ $PACKAGING == "pre-release" ]] ; then
        COPYRIGHT_TEMPLATE_INTEL="${COPYRIGHT_DIR}/copyright_template_intel_confidential.txt"
        TMP_COPYRIGHT_DIR="${dstdir}/tmp_copyright_pre-release"
        mkdir -p ${TMP_COPYRIGHT_DIR}
        generate_copyright_templates
        LICENSE_FILE="${SCRIPT_PATH}/../doc/cclEULA.txt"
    else
        echo "Invalid release/pre-release argument: [${PACKAGING}]"
        print_usage
        exit 1
    fi
}

clear_tmp_copyright_dir()
{
    if [[ ${TMP_COPYRIGHT_DIR} && "${TMP_COPYRIGHT_DIR}" != "${COPYRIGHT_DIR}" ]] ; then
        rm -rf "${TMP_COPYRIGHT_DIR}"
    fi
}


dstdir="${SCRIPT_PATH}/../_package"
rm -rf $dstdir
rm -rf $dstdir.tgz

generate_copyright $1

excluded=".git
.gitignore
.github
./oneccl_license.txt
./boms
./scripts
./doc/README.txt
./doc/cclEULA.txt
./doc/copyright
./examples/run.sh
./deps/hwloc/update_hwloc.sh
./deps/level_zero/update_level_zero.sh
./deps/ofi/update_ofi.sh
./deps/itt/lib64/tracing_functions.sh
./deps/itt/update_ittnotify.sh
./deps/itt/update_itt_calls.sh
./deps/itt/gen
./ccl_public
./ccl_oneapi
./tests/cfgs
./tests/reg_tests
./tests/installation
./tests/reproducer
.tools"

count=0
mkdir -p $dstdir

ls -al

pushd "${SCRIPT_PATH}/.."

for srcfile in `find .`
do
    for exfile in $excluded
    do
        if [ `echo "${srcfile}" | grep  "${exfile}"` ]
        then
            count=$((++count))
            echo $count
        fi
    done
    if [ $count -eq 0  ]
    then
        dstfile=$srcfile
        echo $dstfile
        echo "new" $dstfile
        cp -PL --parents $srcfile $dstdir
    fi
    count=0
done

popd
pushd $dstdir

for CUR_FILE in `find .  -type f | grep -e "\.hpp$" -e "\.cpp$" -e "\.h$" -e "\.c$" | grep -v "googletest" | grep -v "deps"`
do
	ed $CUR_FILE < ${TMP_COPYRIGHT_DIR}/copyright.c ; \
done

for CUR_FILE in `find .  -type f | grep  -e "\.sh$" -e "\.sh.in$" | grep -v "googletest"`
do
	ed $CUR_FILE < ${TMP_COPYRIGHT_DIR}/copyright.sh > /dev/null 2>&1; \
done

for CUR_FILE in `find .  -type f | grep -e "\.py$"| grep -v "doc" | grep -v "googletest"`
do
	ed $CUR_FILE < ${TMP_COPYRIGHT_DIR}/copyright.m > /dev/null 2>&1; \
done

for CUR_FILE in `find .  -type f | grep -e "Makefile$" -e "CMakeLists.txt"| grep -v "doc" | grep -v "googletest"`
do
	ed $CUR_FILE < ${TMP_COPYRIGHT_DIR}/copyright.m > /dev/null 2>&1; \
done

for CUR_FILE in `find .  -type f | grep -e "\.cmake.in$" | grep -v "googletest"`
do
	ed $CUR_FILE < ${TMP_COPYRIGHT_DIR}/copyright.m > /dev/null 2>&1; \
done

cp ${LICENSE_FILE} LICENSE
cp_result=$?

if [[ ${cp_result} != 0 ]]; then
    echo "copying LICENSE FILE: ${LICENSE_FILE} failed"
    popd
    exit 1
fi

popd

clear_tmp_copyright_dir

# tar -czf ../$dstdir.tgz .
