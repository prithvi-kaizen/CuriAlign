#!/usr/bin/env bash
set -u
scope=${1:-login}
case "$scope" in
  login)
    hostname -s
    sinfo -p gpu_student,cpu_student -N -o '%N %P %G %t'
    scontrol show partition gpu_student -o
    chage -l "$USER" | awk -F ': ' '/Account expires/ {print $2}'
    ;;
  gpu)
    if [[ -z ${SLURM_JOB_ID:-} ]]; then
      echo 'Run GPU preflight within a Slurm GPU allocation.' >&2
      exit 2
    fi
    hostname -s
    printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES:-unset}"
    nvidia-smi -L
    nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version,mig.mode.current --format=csv
    command -v nvcc >/dev/null && nvcc --version
    df -h .
    quota -s
    du -sh "$PWD"
    python3 --version
    python3 - <<'PY'
import importlib.metadata as metadata
from ctypes import CDLL, byref, c_int, c_size_t, c_void_p, create_string_buffer

def properties():
    cuda = CDLL("libcuda.so.1")
    def check(code):
        if code:
            raise RuntimeError(f"CUDA driver status {code}")
    check(cuda.cuInit(0))
    version, count = c_int(), c_int()
    check(cuda.cuDriverGetVersion(byref(version)))
    check(cuda.cuDeviceGetCount(byref(count)))
    print("CUDA driver API", version.value, "visible devices", count.value)
    for i in range(count.value):
        device, context = c_int(), c_void_p()
        name = create_string_buffer(128)
        free, total = c_size_t(), c_size_t()
        check(cuda.cuDeviceGet(byref(device), i))
        check(cuda.cuDeviceGetName(name, len(name), device))
        check(cuda.cuDevicePrimaryCtxRetain(byref(context), device))
        check(cuda.cuCtxSetCurrent(context))
        check(cuda.cuMemGetInfo_v2(byref(free), byref(total)))
        print(i, name.value.decode(), "free_bytes", free.value, "total_bytes", total.value)
        check(cuda.cuDevicePrimaryCtxRelease_v2(device))

try:
    properties()
except (OSError, RuntimeError) as exc:
    print(exc)
for package in ("torch", "transformers", "accelerate", "peft", "trl", "bitsandbytes", "huggingface-hub"):
    try:
        print(package, metadata.version(package))
    except metadata.PackageNotFoundError:
        print(package, "absent")
PY
    ;;
  *)
    echo 'Usage: preflight.sh login|gpu' >&2
    exit 2
    ;;
esac
