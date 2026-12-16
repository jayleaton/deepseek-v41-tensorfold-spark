# RETIRED on TensorFold 1ce28b9630: upstream removed the in-model runner and the `tf-runner-frontend-check`
# build target, so this image layer is unsupported on the current pin. Retained only for reference with
# earlier pins that still ship the runner frontend; `tf-runner-frontend-check` is no longer invoked below.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends clang-18 lld-18 \
    && ln -sf clang-18 /usr/bin/clang && ln -sf ld.lld-18 /usr/bin/ld.lld \
    && rm -rf /var/lib/apt/lists/*
COPY runner/calc.tfpc /opt/tensorfold/share/runner/calc.tfpc
COPY runner/graph-v7-powmod/bank/ /opt/tensorfold/share/runner/graph-v7-powmod/bank/
COPY runner/graph-v7-powmod/bank/Qwenputer-MIT.txt /opt/tensorfold/licenses/runtime-deps/Qwenputer-MIT.txt
LABEL org.tensorfold.runner.circuit="calc.tfpc" org.tensorfold.runner.graph="graph-v7-powmod"
