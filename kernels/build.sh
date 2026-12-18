#!/bin/sh
# Rebuild kernels/engine.fatbin from kernels/engine.cu (Linux).
#
#   sh kernels/build.sh
#
# Needs the CUDA toolkit (nvcc: on PATH, or under CUDA_PATH or CUDA_HOME) and
# the C++ compiler it drives. Only someone who changed a kernel runs this;
# cargo never does. The executable that carries the result needs neither: it
# hands the fatbin to the NVIDIA driver.
#
# Writes engine.fatbin and engine.fatbin.txt (what it was built from), or
# nothing at all when a step fails. `cargo test` compares the hash in the
# .txt with the source, so a kernel edited without a rebuild is caught.
#
# The twin of build.ps1, which is the one the tracked fatbin was made with.

set -eu
cd "$(dirname "$0")"

nvcc=$(command -v nvcc || true)
for home in "${CUDA_PATH:-}" "${CUDA_HOME:-}" /usr/local/cuda; do
    [ -z "$nvcc" ] && [ -n "$home" ] && [ -x "$home/bin/nvcc" ] && nvcc="$home/bin/nvcc"
done
[ -n "$nvcc" ] || { echo "nvcc not found: install the CUDA toolkit, or set CUDA_PATH" >&2; exit 1; }

# Machine code for sm_80 (which every 8.x card runs) and PTX for compute_80,
# which the driver compiles on load for families newer than this toolkit.
flags="-O3 -std=c++17 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_80,code=compute_80"

trap 'rm -f engine.ptx.tmp engine.fatbin.tmp' EXIT
# The source is named by a relative path, so no folder of this machine can
# get into the result; it is looked through all the same.
"$nvcc" -ptx engine.cu -o engine.ptx.tmp -O3 -std=c++17 -arch=sm_80
# shellcheck disable=SC2086
"$nvcc" -fatbin engine.cu -o engine.fatbin.tmp $flags

here=$(cd .. && pwd)
for mark in "$(id -un)" "$(uname -n)" "$here" "${HOME:-}"; do
    [ "${#mark}" -ge 4 ] || continue
    if grep -qiF -e "$mark" engine.ptx.tmp || grep -qaiF -e "$mark" engine.fatbin.tmp; then
        echo "the compiled kernels contain \"$mark\": a path or name of this machine got in" >&2
        exit 1
    fi
done

# The source's hash with carriage returns left out, so a checkout that
# changed the line endings still agrees.
hash=$(tr -d '\r' < engine.cu | sha256sum | cut -d ' ' -f 1)
version=$("$nvcc" --version | grep release)

mv -f engine.fatbin.tmp engine.fatbin
printf 'source %s\ncompiler %s\nflags %s\n' "$hash" "$version" "$flags" > engine.fatbin.txt
echo "engine.fatbin: $(wc -c < engine.fatbin) bytes, from engine.cu $(printf %.12s "$hash")"
