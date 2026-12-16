# Build the commit in config/tensorfold.rev from the repository in config/tensorfold.repo with the recipe's patch series
# patches/0001..TENSORFOLD_PATCHES applied, which must give TENSORFOLD_TREE; all supplied by scripts/build-native.sh.
ARG CUDA_DEVEL=nvcr.io/nvidia/cuda:13.0.1-devel-ubuntu24.04
ARG CUDA_RUNTIME=nvcr.io/nvidia/cuda:13.0.1-base-ubuntu24.04
FROM ${CUDA_DEVEL} AS build
ARG TARGETARCH
ARG ARCH=
ARG CUDA_SM=121
ARG TENSORFOLD_REV
ARG TENSORFOLD_REPO=https://github.com/ashhart/TensorFold.git
ARG TENSORFOLD_PATCHES=
ARG TENSORFOLD_TREE=
ARG ZIG_VERSION=0.17.0
ARG ZIG_URL=
ARG ZIG_SHA256=
ARG ZIG_TARGET=
ARG ZIG_CPU=
ARG XGRAMMAR_TAG=v0.2.8
ARG XGRAMMAR_COMMIT=97787376faee5ed8466cfad57c99855e4ce2f6aa
ARG JPEG_TURBO_VERSION=3.1.4.1
ARG JPEG_TURBO_SHA256=ecae8008e2cc9ade2f2c1bb9d5e6d4fb73e7c433866a056bd82980741571a022
ARG WEBP_VERSION=1.6.0
ARG WEBP_SHA256=e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564
RUN set -eu; extra=""; case "$(uname -m)" in x86_64|amd64) extra="nasm" ;; esac; \
    apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates xz-utils python3 cmake make $extra \
    && rm -rf /var/lib/apt/lists/*
COPY docker/zig/fetch-source.sh /ctx/recipe/docker/zig/fetch-source.sh
COPY scripts/safe_exec.py scripts/safe_quote.py scripts/safe_output.py scripts/redact.py scripts/safe_shell.sh scripts/watchdog_io.py /ctx/recipe/scripts/
COPY docker/zig/source/ /engine-source/
COPY patches/ /ctx/recipe/patches/
RUN set -eu; if [ -n "$TENSORFOLD_TREE" ]; then set -- /ctx/recipe/patches "$TENSORFOLD_PATCHES" "$TENSORFOLD_TREE"; fi; \
    bash /ctx/recipe/docker/zig/fetch-source.sh "$TENSORFOLD_REV" /ctx/src /engine-source/engine.bundle "$TENSORFOLD_REPO" "$@"
RUN set -eu; \
    raw_arch="${ARCH:-${TARGETARCH:-$(uname -m)}}"; \
    case "$raw_arch" in \
        aarch64|arm64) zig_arch=aarch64; default_target=aarch64-linux-gnu; default_cpu=baseline+sha2+aes; \
            pin_sha=9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8 ;; \
        x86_64|amd64) zig_arch=x86_64; default_target=x86_64-linux-gnu; default_cpu=baseline; \
            pin_sha=1cbe9df9f27e6b78d14ccbca43b6703a404ef79ef1c463de901d7f088d4e2026 ;; \
        *) echo "unsupported ARCH=$raw_arch (expected aarch64/arm64 or x86_64/amd64)" >&2; exit 2 ;; \
    esac; \
    printf 'ZIG_TARGET=%s\nZIG_CPU=%s\nZIG_ARCH=%s\n' \
        "${ZIG_TARGET:-$default_target}" "${ZIG_CPU:-$default_cpu}" "$zig_arch" > /opt/zig-target.env; \
    url="${ZIG_URL:-https://ziglang.org/download/${ZIG_VERSION}/zig-${zig_arch}-linux-${ZIG_VERSION}.tar.xz}"; \
    sha="$ZIG_SHA256"; \
    if [ -z "$sha" ]; then \
        if [ "$ZIG_VERSION" = "0.17.0" ]; then sha="$pin_sha"; \
        else echo "set ZIG_SHA256 when overriding ZIG_VERSION ($ZIG_VERSION)" >&2; exit 2; fi; \
    fi; \
    mkdir -p /opt/zig; \
    curl -fsSL -o /tmp/zig.tar.xz "$url"; \
    echo "$sha  /tmp/zig.tar.xz" | sha256sum -c -; \
    tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1; \
    rm -f /tmp/zig.tar.xz; \
    test "$(/opt/zig/zig version)" = "$ZIG_VERSION"
ENV PATH=/opt/zig:/usr/local/cuda/bin:$PATH
WORKDIR /ctx/src
RUN set -eu; . /opt/zig-target.env; \
    case "$CUDA_SM" in \
        80|89|90|120|121) ;; \
        *) echo "unsupported CUDA_SM=$CUDA_SM (expected 80, 89, 90, 120, or 121)" >&2; exit 2 ;; \
    esac; \
    if [ "$CUDA_SM" -lt 90 ]; then \
        echo "note: CUDA_SM=$CUDA_SM builds, but DeepSeek-V4.1 native CUDA kernels require sm >= 90 at runtime (DeepSeekRequiresSm90)" >&2; \
    fi; \
    test "$(cat .zig-version)" = "$ZIG_VERSION"; \
    nvcc -fatbin -O3 -std=c++17 -gencode="arch=compute_${CUDA_SM},code=sm_${CUDA_SM}" \
        -o /tp_mailbox.fatbin zig/src/fabric/tp/mailbox.cu; \
    zig build dsv41-serve -Dtarget="$ZIG_TARGET" -Dcpu="$ZIG_CPU" \
        -Dnvcc=/usr/local/cuda/bin/nvcc -Ddsv41-nvcc=/usr/local/cuda/bin/nvcc \
        -Dtp-fatbin=/tp_mailbox.fatbin -Dsm="$CUDA_SM" -Doptimize=ReleaseSafe -j2 --prefix /out; \
    test -x /out/bin/tensorfold-dsv41 && test -x /out/bin/tf-dsv41
# The engine loads these from lib/ beside bin/ (packaging/RUNTIME.md): libtfgrammar for structured output and required
# tool calls (HTTP 400 without it), over the xgrammar release the engine pins; the pinned JPEG and WebP decoders for
# native image input.
RUN set -eu; . /opt/zig-target.env; mkdir -p /out/lib /out/licenses; \
    git clone -q --branch "$XGRAMMAR_TAG" --recurse-submodules https://github.com/mlc-ai/xgrammar /deps/xgrammar; \
    test "$(git -C /deps/xgrammar rev-parse HEAD)" = "$XGRAMMAR_COMMIT"; \
    zig build grammar -Dxgrammar=/deps/xgrammar -Dtarget="$ZIG_TARGET" -Dcpu="$ZIG_CPU" -j2 --prefix /grammar; \
    cp /grammar/native/lib/libtfgrammar.so /out/lib/; \
    cp /deps/xgrammar/LICENSE /out/licenses/xgrammar-LICENSE; cp /deps/xgrammar/NOTICE /out/licenses/xgrammar-NOTICE; \
    cp /deps/xgrammar/3rdparty/dlpack/LICENSE /out/licenses/dlpack-LICENSE; \
    sed -n '1,/\*\//p' /deps/xgrammar/3rdparty/picojson/picojson.h > /out/licenses/picojson-BSD-2-Clause.txt
RUN set -eu; mkdir -p /codecs && cd /codecs; \
    curl -fsSL -o jpeg.tar.gz "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/$JPEG_TURBO_VERSION/libjpeg-turbo-$JPEG_TURBO_VERSION.tar.gz"; \
    echo "$JPEG_TURBO_SHA256  jpeg.tar.gz" | sha256sum -c -; tar -xzf jpeg.tar.gz; \
    cmake -S "libjpeg-turbo-$JPEG_TURBO_VERSION" -B jpeg-build -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/codecs/jpeg-turbo -DCMAKE_INSTALL_LIBDIR=lib -DENABLE_STATIC=OFF; \
    cmake --build jpeg-build -j2 --target install; \
    curl -fsSL -o webp.tar.gz "https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-$WEBP_VERSION.tar.gz"; \
    echo "$WEBP_SHA256  webp.tar.gz" | sha256sum -c -; tar -xzf webp.tar.gz; \
    cmake -S "libwebp-$WEBP_VERSION" -B webp-build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
        -DCMAKE_INSTALL_PREFIX=/codecs/webp -DCMAKE_INSTALL_LIBDIR=lib -DWEBP_BUILD_ANIM_UTILS=OFF \
        -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF -DWEBP_BUILD_GIF2WEBP=OFF -DWEBP_BUILD_IMG2WEBP=OFF \
        -DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_WEBPMUX=OFF -DWEBP_BUILD_EXTRAS=OFF; \
    cmake --build webp-build -j2 --target install; \
    cp -P /codecs/jpeg-turbo/lib/libturbojpeg.so.0* /codecs/webp/lib/libwebpdecoder.so.3* /out/lib/; \
    cp "libjpeg-turbo-$JPEG_TURBO_VERSION/LICENSE.md" /out/licenses/libjpeg-turbo-LICENSE.md; \
    cp "libjpeg-turbo-$JPEG_TURBO_VERSION/README.ijg" /out/licenses/libjpeg-turbo-README.ijg; \
    for f in COPYING PATENTS AUTHORS; do cp "libwebp-$WEBP_VERSION/$f" "/out/licenses/libwebp-$f"; done
# The libraries carry the engine's ABI and the pinned versions: every tfg_ entry point tf_grammar.cc defines, the
# TurboJPEG 3 calls, and libwebp's decoder at 1.6.0.
RUN python3 -c 'import ctypes, re, sys; \
grammar = re.findall(r"^(?:void\*|void|int) (tfg_\w+)\(", open("/ctx/src/zig/src/grammar/tf_grammar.cc").read(), re.M); \
assert {"tfg_budget", "tfg_budget_ready"} <= set(grammar), grammar; \
need = {"libtfgrammar.so": grammar, \
        "libturbojpeg.so.0": ["tj3Init", "tj3Destroy", "tj3Set", "tj3Get", "tj3DecompressHeader", "tj3Decompress8", "tj3GetErrorCode"], \
        "libwebpdecoder.so.3": ["WebPGetDecoderVersion", "WebPGetInfo", "WebPDecodeRGBAInto"]}; \
libs = {n: ctypes.CDLL("/out/lib/" + n) for n in need}; \
[getattr(libs[n], s) for n, symbols in need.items() for s in symbols]; \
libs["libwebpdecoder.so.3"].WebPGetDecoderVersion.restype = ctypes.c_int; \
assert libs["libwebpdecoder.so.3"].WebPGetDecoderVersion() == 0x010600; \
assert b"libjpeg-turbo version 3.1.4.1 (build " in open("/out/lib/libturbojpeg.so.0", "rb").read(); \
print("runtime libraries:", {n: len(s) for n, s in need.items()})'

FROM ${CUDA_RUNTIME}
ARG CUDA_SM=121
ARG TENSORFOLD_REV
ARG TENSORFOLD_TREE=
# libnccl2 from the CUDA apt repo the nvidia images ship configured; libibverbs + the mlx5 provider for RoCE; cuBLAS /
# cuBLASLt pinned at 13.6.0.2 (libcublas-13-3, the same repo): the build the vision tower's bit-exact proof ran on, dlopened
# only with TF_DSV41_IMAGES=native. Its directory goes on the loader path (the base image's points at its own CUDA).
# python3 is the compute lane's interpreter (TF_DSV41_COMPUTE_LANE, off by default; it runs /usr/bin/python3).
RUN apt-get update && apt-get install -y --no-install-recommends libnccl2 libibverbs1 ibverbs-providers rdma-core \
        curl ca-certificates python3 libcublas-13-3=13.6.0.2-1 \
    && apt-mark hold libcublas-13-3 \
    && dirname "$(dpkg -L libcublas-13-3 | grep '/libcublas\.so\.13$')" > /etc/ld.so.conf.d/990_cublas-13-3.conf && ldconfig \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /ctx/src/LICENSE /ctx/src/NOTICE /ctx/src/THIRD_PARTY_NOTICES.md /opt/tensorfold/licenses/
COPY --from=build /ctx/src/LICENSES/ /opt/tensorfold/licenses/LICENSES/
COPY --from=build /out/bin/tensorfold-dsv41 /out/bin/tf-dsv41 /opt/tensorfold/bin/
COPY --from=build /out/lib/ /opt/tensorfold/lib/
COPY --from=build /out/licenses/ /opt/tensorfold/licenses/runtime-deps/
COPY --from=build /tp_mailbox.fatbin /opt/tensorfold/share/tp_mailbox.fatbin
# libproof: every library name the engine can dlopen is covered, each resolves here with its whole NEEDED chain, and
# cuBLAS / cuBLASLt are the pinned 13.6.0.2 files by sha256; any miss or other build fails the image build.
# The grammar and image decoders resolve from /opt/tensorfold/lib, where the engine looks first.
COPY <<'EOF' /opt/tensorfold/share/libproof.sh
#!/bin/bash
set -u
need="libnccl.so.2 libibverbs.so.1 libcublas.so.13 libcublasLt.so.13 libtfgrammar.so libturbojpeg.so.0 libwebpdecoder.so.3"
case "$(uname -m)" in
    aarch64|arm64)
        pins="8062c27c479c249292b48c4bc73af1deb22edee4dfff191fb48a7491ac506410  libcublas.so.13.6.0.2
4198b8726952fbf25a4e78f07178d66509aca4919b7324e935fe3915bff3efc8  libcublasLt.so.13.6.0.2" ;;
    x86_64|amd64)
        pins="01dd70979e68625846e9a5edcba531d3798498b866aa1c925cc25d60f63fe680  libcublas.so.13.6.0.2
93c275af70b6d39fbd9b78cbc925ad9a9a0a81189aaec1521a951119ebe72da3  libcublasLt.so.13.6.0.2" ;;
    *)
        echo "libproof: unsupported architecture $(uname -m)" >&2
        exit 1 ;;
esac
# platform/optional_libraries.zig: features this CUDA image does not request. HIP (RCCL ranks, rocBLAS / hipBLASLt
# projections, MIOpen convolutions, AOTriton attention), FFmpeg video inputs, PDFium PDF inputs (--vision-pdf),
# MP3/Opus speech replies, and ZONOS3 text normalization.
optional=" librccl.so librccl.so.1 librocblas.so librocblas.so.5 libhipblaslt.so libhipblaslt.so.1 libMIOpen.so \
libMIOpen.so.1 libaotriton_v2.so.0.11.1 libtfvideo.so libpdfium.so libmp3lame.so.0 libopus.so.0 libzyphra_textnorm.so "
known=" libc.so.6 libm.so.6 libpthread.so.0 libdl.so.2 libcuda.so.1 libcublas.so libcublasLt.so $need "
fail=0
# Token boundaries keep the debug symbol video_library.soname from reading as library.so.
names=$(grep -aohE '\blib[A-Za-z0-9_]+\.so(\.[0-9]+)*\b' /opt/tensorfold/bin/* | sort -u | tr '\n' ' ')
echo "libproof: engine dlopen names: $names"
for n in $names; do
    case "$known" in *" $n "*) continue ;; esac
    case "$optional" in *" $n "*) echo "libproof: NOT_REQUESTED $n (HIP / video / PDF)" ;;
        *) echo "libproof: UNCOVERED dlopen name $n"; fail=1 ;; esac
done
grep -aq 'libjpeg-turbo version 3.1.4.1 (build ' /opt/tensorfold/lib/libturbojpeg.so.0 \
    || { echo "libproof: libturbojpeg is not 3.1.4.1"; fail=1; }
for s in $need; do
    f=/opt/tensorfold/lib/$s
    [ -f "$f" ] || f=$(ldconfig -p | awk -v s="$s" '$1 == s {print $NF; exit}')
    [ -n "$f" ] || { echo "libproof: $s MISSING"; fail=1; continue; }
    r=$(readlink -f "$f"); h=$(sha256sum "$r" | cut -c1-64); u=$(ldd "$r" 2>&1 | grep -c 'not found'); note=""
    [ "$u" = 0 ] || { note=" NEEDED NOT RESOLVED"; fail=1; }
    case $s in libcublas*) if printf '%s\n' "$pins" | grep -qx "$h  ${r##*/}"; then note="$note = pin"; else note="$note != PIN"; fail=1; fi ;; esac
    echo "libproof: $s -> $r ${h:0:12}$note"
done
ls /usr/lib/*-linux-gnu/libibverbs/ 2>/dev/null | grep -q mlx5 || { echo "libproof: mlx5 provider MISSING"; fail=1; }
[ "$fail" = 0 ] && echo "LIBPROOF PASS" || echo "LIBPROOF FAIL"
exit "$fail"
EOF
RUN bash /opt/tensorfold/share/libproof.sh
ENV PATH=/opt/tensorfold/bin:$PATH \
    TF_TP_KERNEL_IMAGE=/opt/tensorfold/share/tp_mailbox.fatbin
LABEL org.tensorfold.revision="${TENSORFOLD_REV}"
LABEL org.tensorfold.tree="${TENSORFOLD_TREE}"
LABEL org.tensorfold.cuda_sm="${CUDA_SM}"
LABEL org.opencontainers.image.source="https://github.com/ashhart/TensorFold"
