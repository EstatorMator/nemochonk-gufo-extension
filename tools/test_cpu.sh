#!/usr/bin/env bash
# Independent test executables. The loadable module uses only Gufo's public API.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
if [[ $# != 1 && $# != 3 && $# != 4 ]]; then
  echo 'usage: tools/test_cpu.sh GUFO_CHECKOUT [PREVIEW_DIR ADAPTER [ORION_DIR]]' >&2
  exit 2
fi
core=$(realpath "$1")
libs=$core/build/cpu-test/src/platform
cxx=${CXX:-c++}
flags=(-std=c++20 -O1 -g -ffunction-sections -fdata-sections -I. -I"$core/include" -I"$core"
       '-DNEMOCHONK_TEXT_GOLDENS_DIR="tests/text/goldens"'
       -I"$core/src/platform/crypto/include" -I"$core/src/formats/gguf/include"
       -I"$core/src/formats/json/include" -I"$core/src/formats/safetensors/include")
if [[ ${SANITIZE:-1} == 1 ]]; then
  flags+=(-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
fi
mkdir -p .build
build=$(mktemp -d .build/cpu.XXXXXXXX)
trap 'rm -rf -- "$build"' EXIT
export XDG_CACHE_HOME=$PWD/.build/cache
common=()
for file in nemochonk_{config,lora_sites,lora_adapter,probe,weights}.cpp text/*.cpp \
            "$core"/src/formats/gguf/cpp/gguf_{reader,identity}.cpp \
            "$core"/src/ext/text.cpp "$core"/src/formats/json/cpp/json.cpp \
            "$core"/src/platform/crypto/sha256.cpp "$core"/src/runtime/lora/{adapter,text_adapter}.cpp \
            "$core"/src/runtime/quant/ggml_dequant.cpp; do
  obj=$build/$(basename "$file").o
  "$cxx" "${flags[@]}" -c "$file" -o "$obj"
  common+=("$obj")
done
check() {
  local file=$1
  shift
  "$cxx" "${flags[@]}" -Wall -Wextra -Wl,--gc-sections "$file" "${common[@]}" \
    "$libs/os/libgufo_platform.a" "$libs/ffi/rust_bundle/cargo/checked/libgufo_rust.a" \
    -ldl -lpthread -o "$build/test"
  "$build/test" "$@"
}
mkdir "$build/fixture"
check tests/nemochonk_lora_test.cpp
check tests/test_loader.cpp "$build/fixture"
check tests/nemochonk_probe_test.cpp
if [[ $# == 1 ]]; then
  check tests/text/nemochonk_text_test.cpp
  exit 0
fi
base=$2
check tests/text/nemochonk_text_test.cpp --model "$base"/UD-Q4_K_XL/*-00001-of-00002.gguf
check tests/reader_parity.cpp "$base"/UD-Q4_K_XL/*-00001-of-00002.gguf "$3"
if [[ $# == 4 ]]; then
  check tests/test_binding.cpp "$base"/UD-Q4_K_XL/*-00001-of-00002.gguf \
    "$4"/Nemo*.gguf "$3" "$base"/mtp-*.gguf "$4"/mtp-*.gguf \
    "$base"/mmproj-BF16.gguf "$4"/mmproj-*.gguf
fi
