#!/usr/bin/env bash
# Self-contained DGX Spark (aarch64 / sm_121) & Linux x86_64 verification script
# for bahira/TensorFold branch sync/upstream-blood-hardening.
set -euo pipefail

BUILD_SPARK_SERVER=0
RECEIPT_PATH="/tmp/tensorfold_spark_receipt.json"

while [ $# -gt 0 ]; do
    case "$1" in
        --build-spark-server) BUILD_SPARK_SERVER=1; shift ;;
        --receipt) RECEIPT_PATH="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,3p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$REPO_ROOT"

if ! command -v nvcc >/dev/null 2>&1; then
    for d in /usr/local/cuda/bin /usr/local/cuda-13/bin /usr/local/cuda-13.0/bin /usr/local/cuda-12/bin; do
        if [ -x "$d/nvcc" ]; then
            export PATH="$d:$PATH"
            break
        fi
    done
fi

HOST_ARCH="$(uname -m)"
GPU_NAME="none"
GPU_CC=""
if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 || echo none)"
    GPU_CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '. ' || echo "")"
fi

ZIG_BIN=""
if command -v zig >/dev/null 2>&1 && [ "$(zig version)" = "0.17.0" ]; then
    ZIG_BIN="$(command -v zig)"
elif [ -x /tmp/zig-0.17.0/zig ] && [ "$(/tmp/zig-0.17.0/zig version)" = "0.17.0" ]; then
    ZIG_BIN="/tmp/zig-0.17.0/zig"
else
    case "$HOST_ARCH" in
        x86_64)
            ZIG_URL="https://ziglang.org/download/0.17.0/zig-x86_64-linux-0.17.0.tar.xz"
            ZIG_SHA="1cbe9df9f27e6b78d14ccbca43b6703a404ef79ef1c463de901d7f088d4e2026"
            ;;
        aarch64|arm64)
            ZIG_URL="https://ziglang.org/download/0.17.0/zig-aarch64-linux-0.17.0.tar.xz"
            ZIG_SHA="9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8"
            ;;
        *)
            echo "Unsupported architecture for Zig 0.17.0 auto-install: $HOST_ARCH" >&2
            exit 1
            ;;
    esac
    echo "Installing Zig 0.17.0 ($HOST_ARCH) to /tmp/zig-0.17.0 (SHA-256 verified)..."
    curl -fsSL "$ZIG_URL" -o /tmp/zig-0.17.0.tar.xz
    echo "$ZIG_SHA  /tmp/zig-0.17.0.tar.xz" | sha256sum -c -
    rm -rf /tmp/zig-0.17.0 && mkdir -p /tmp/zig-0.17.0
    tar -xJf /tmp/zig-0.17.0.tar.xz -C /tmp/zig-0.17.0 --strip-components=1
    rm -f /tmp/zig-0.17.0.tar.xz
    ZIG_BIN="/tmp/zig-0.17.0/zig"
fi

echo "=== TensorFold Verify: $HOST_ARCH | GPU: $GPU_NAME (cc=${GPU_CC:-none}) | Zig: $($ZIG_BIN version) ==="
"$ZIG_BIN" fmt --check build.zig zig
"$ZIG_BIN" build test-model-check-host
"$ZIG_BIN" build test-prop-host

SPARK_BUILD="SKIPPED"
if [ "$BUILD_SPARK_SERVER" -eq 1 ]; then
    if [ "$GPU_CC" = "121" ] && command -v nvcc >/dev/null 2>&1; then
        "$ZIG_BIN" build -Dgpu=spark -Dnvcc="$(command -v nvcc)"
        SPARK_BUILD="PASS"
    else
        echo "Skipping -Dgpu=spark build (requires sm_121 DGX Spark + nvcc; got cc=${GPU_CC:-none})"
        SPARK_BUILD="SKIPPED_NOT_SM121"
    fi
fi

HEAD_SHA="$(git rev-parse --short HEAD)"
BRANCH="$(git rev-parse --abbrev-ref HEAD)"
mkdir -p "$(dirname "$RECEIPT_PATH")"
python3 - <<PY
import datetime, json
receipt = {
    "repo": "bahira/TensorFold",
    "branch": "$BRANCH",
    "commit": "$HEAD_SHA",
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "host_arch": "$HOST_ARCH",
    "gpu": "$GPU_NAME",
    "compute_cap": "$GPU_CC",
    "zig_version": "0.17.0",
    "zig_fmt_check": "PASS",
    "test_model_check_host": "PASS",
    "test_prop_host": "PASS",
    "spark_server_build": "$SPARK_BUILD",
}
with open("$RECEIPT_PATH", "w", encoding="utf-8") as fh:
    json.dump(receipt, fh, indent=2)
    fh.write("\n")
print(json.dumps(receipt, indent=2))
PY
