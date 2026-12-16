#!/usr/bin/env bash
# Verify that every library name the native TensorFold binaries can dlopen is covered,
# resolves from PREFIX/lib, LD_LIBRARY_PATH, or ldconfig with its full NEEDED chain,
# and matches the pinned cuBLAS / cuBLASLt SHA-256 digests and mlx5 userspace provider.
#
# Usage: libproof.sh [PREFIX]
#   PREFIX defaults to ${NATIVE_PREFIX:-/opt/tensorfold}.
#   CUBLAS_VERSION defaults to 13.6.0.2 (must match a recorded SHA-256 pin).
set -u

prefix=${1:-${NATIVE_PREFIX:-/opt/tensorfold}}
if [ "$prefix" != "/" ]; then
    prefix=${prefix%/}
fi

cublas_version=${CUBLAS_VERSION:-13.6.0.2}
if ! [[ "$cublas_version" =~ ^[0-9]+(\.[0-9]+)*$ ]]; then
    echo "libproof: invalid CUBLAS_VERSION=$cublas_version" >&2
    exit 1
fi

need="libnccl.so.2 libibverbs.so.1 libcublas.so.13 libcublasLt.so.13 libtfgrammar.so libturbojpeg.so.0 libwebpdecoder.so.3"
arch=$(uname -m)
case "$cublas_version:$arch" in
    13.6.0.2:aarch64|13.6.0.2:arm64)
        pins="8062c27c479c249292b48c4bc73af1deb22edee4dfff191fb48a7491ac506410  libcublas.so.13.6.0.2
4198b8726952fbf25a4e78f07178d66509aca4919b7324e935fe3915bff3efc8  libcublasLt.so.13.6.0.2" ;;
    13.6.0.2:x86_64|13.6.0.2:amd64)
        pins="01dd70979e68625846e9a5edcba531d3798498b866aa1c925cc25d60f63fe680  libcublas.so.13.6.0.2
93c275af70b6d39fbd9b78cbc925ad9a9a0a81189aaec1521a951119ebe72da3  libcublasLt.so.13.6.0.2" ;;
    *:aarch64|*:arm64|*:x86_64|*:amd64)
        echo "libproof: no SHA-256 pin recorded for CUBLAS_VERSION=$cublas_version on $arch (expected 13.6.0.2)" >&2
        exit 1 ;;
    *)
        echo "libproof: unsupported architecture $arch" >&2
        exit 1 ;;
esac

# platform/optional_libraries.zig: features this CUDA image does not request. HIP (RCCL ranks, rocBLAS / hipBLASLt
# projections, MIOpen convolutions, AOTriton attention), FFmpeg video inputs, PDFium PDF inputs (--vision-pdf),
# MP3/Opus speech replies, and ZONOS3 text normalization.
optional=" librccl.so librccl.so.1 librocblas.so librocblas.so.5 libhipblaslt.so libhipblaslt.so.1 libMIOpen.so \
libMIOpen.so.1 libaotriton_v2.so.0.11.1 libtfvideo.so libpdfium.so libmp3lame.so.0 libopus.so.0 libzyphra_textnorm.so "
known=" libc.so.6 libm.so.6 libpthread.so.0 libdl.so.2 libcuda.so.1 libcublas.so libcublasLt.so $need "

fail=0
bins=()
for b in "$prefix/bin"/*; do
    [ -f "$b" ] && [ -x "$b" ] && bins+=("$b")
done
if [ "${#bins[@]}" -eq 0 ]; then
    echo "libproof: no executable binaries found under $prefix/bin" >&2
    exit 1
fi

# Token boundaries keep the debug symbol video_library.soname from reading as library.so.
names=$(grep -aohE '\blib[A-Za-z0-9_]+\.so(\.[0-9]+)*\b' "${bins[@]}" | sort -u | tr '\n' ' ')
echo "libproof: prefix=$prefix arch=$arch cublas=$cublas_version"
echo "libproof: engine dlopen names: $names"
for n in $names; do
    case "$known" in *" $n "*) continue ;; esac
    case "$optional" in *" $n "*) echo "libproof: NOT_REQUESTED $n (HIP / video / PDF)" ;;
        *) echo "libproof: UNCOVERED dlopen name $n"; fail=1 ;; esac
done

if [ ! -f "$prefix/lib/libturbojpeg.so.0" ] || ! grep -aq 'libjpeg-turbo version 3.1.4.1 (build ' "$prefix/lib/libturbojpeg.so.0"; then
    echo "libproof: libturbojpeg is not 3.1.4.1"
    fail=1
fi

ldconfig_bin=""
if command -v ldconfig >/dev/null 2>&1; then
    ldconfig_bin=$(command -v ldconfig)
elif [ -x /sbin/ldconfig ]; then
    ldconfig_bin=/sbin/ldconfig
elif [ -x /usr/sbin/ldconfig ]; then
    ldconfig_bin=/usr/sbin/ldconfig
fi

resolve_lib() {
    local soname=$1
    local candidate="$prefix/lib/$soname"
    if [ -f "$candidate" ]; then
        printf '%s' "$candidate"
        return 0
    fi
    if [ -n "${LD_LIBRARY_PATH:-}" ]; then
        local d
        local -a ld_dirs=()
        IFS=':' read -r -a ld_dirs <<< "$LD_LIBRARY_PATH"
        for d in "${ld_dirs[@]}"; do
            [ -n "$d" ] || continue
            d=${d%/}
            if [ -f "$d/$soname" ]; then
                printf '%s' "$d/$soname"
                return 0
            fi
        done
    fi
    if [ -n "$ldconfig_bin" ]; then
        "$ldconfig_bin" -p 2>/dev/null | awk -v s="$soname" '$1 == s {print $NF; exit}'
    fi
}

ldd_path="$prefix/lib"
if [ -n "${LD_LIBRARY_PATH:-}" ]; then
    ldd_path="$prefix/lib:$LD_LIBRARY_PATH"
fi

for s in $need; do
    f=$(resolve_lib "$s")
    if [ -z "$f" ]; then
        echo "libproof: $s MISSING"
        fail=1
        continue
    fi
    r=$(readlink -f "$f")
    h=$(sha256sum "$r" | cut -c1-64)
    u=$(LD_LIBRARY_PATH="$ldd_path" ldd "$r" 2>&1 | grep -c 'not found' || true)
    note=""
    if [ "$u" != "0" ]; then
        note=" NEEDED NOT RESOLVED"
        fail=1
    fi
    case "$s" in
        libcublas*)
            if printf '%s\n' "$pins" | grep -qx "$h  ${r##*/}"; then
                note="$note = pin"
            else
                note="$note != PIN"
                fail=1
            fi
            ;;
    esac
    echo "libproof: $s -> $r ${h:0:12}$note"
done

mlx5_found=0
for p in /usr/lib/*-linux-gnu/libibverbs/*mlx5* /usr/lib/libibverbs/*mlx5* /usr/lib64/libibverbs/*mlx5*; do
    if [ -e "$p" ]; then
        mlx5_found=1
        break
    fi
done
if [ "$mlx5_found" != "1" ]; then
    echo "libproof: mlx5 provider MISSING"
    fail=1
fi

if [ "$fail" = "0" ]; then
    echo "LIBPROOF PASS"
else
    echo "LIBPROOF FAIL"
fi
exit "$fail"
