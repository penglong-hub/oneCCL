#!/bin/bash

REPO=https://github.com/oneapi-src/unified-memory-framework.git

install_path_root=$(pwd)
repo_dir=unified-memory-framework

target_version="v1.1.0"

git clone $REPO
pushd $repo_dir
git checkout ${target_version}

# copy all umf headers to local include/umf directory
mkdir -p $install_path_root/include/umf
cp include/umf/*.h $install_path_root/include/umf/
cp include/umf/*.hpp $install_path_root/include/umf/ 2>/dev/null || true
cp include/umf/pools/*.h $install_path_root/include/umf/pools/ 2>/dev/null || true
cp include/umf/pools/*.hpp $install_path_root/include/umf/pools/ 2>/dev/null || true
cp include/umf/providers/*.h $install_path_root/include/umf/providers/ 2>/dev/null || true
cp include/umf/providers/*.hpp $install_path_root/include/umf/providers/ 2>/dev/null || true
cp include/umf.h $install_path_root/include/

popd

git add $install_path_root/include

git commit -m "deps: updated unified-memory-framework to ${target_version}"

rm -rf $install_path_root/$repo_dir
