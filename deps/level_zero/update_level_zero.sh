#!/bin/bash

REPO=https://github.com/oneapi-src/level-zero.git

install_path_root=`pwd`

git clone $REPO

pushd $install_path_root/level-zero
update_tag='v1.28.2'
git checkout ${update_tag}
commit_name=${update_tag}
# If using the main branch, use this:
# commit_name=`git rev-parse --short HEAD`
popd

cp $install_path_root/level-zero/include/ze_api.h $install_path_root/include
cp $install_path_root/level-zero/include/zes_api.h $install_path_root/include
cp $install_path_root/level-zero/include/layers/zel_tracing_api.h $install_path_root/include/layers
cp $install_path_root/level-zero/include/layers/zel_tracing_register_cb.h $install_path_root/include/layers

rm -rf $install_path_root/level-zero

git apply < remove_cpp_incompatibilities.diff

apply_successful=$?

if [[ ((${apply_successful} == 0)) ]] ; then
  echo "compat patch applied successfully"
else
  echo "compat patch failed with the following error: [${apply_successful}]"
  echo "script FAILED, please fix remove_cpp_incompatibilities.diff and reapply"
  exit ${apply_successful}
fi

git add $install_path_root/include
msg="deps: updated level zero library to ${commit_name}"
git commit -m "${msg}"
echo "updated level_zero, added commit - ${msg}"
