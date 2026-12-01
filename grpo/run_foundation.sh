#!/bin/bash
# Run all validation stages from the workspace root after setup and model download.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# != 1 ]]; then
    printf 'Usage: %s NEW_OUTPUT_DIRECTORY\n' "$0" >&2
    exit 2
fi
mkdir -p "$(dirname "$1")"
mkdir "$1"
result_dir="$(cd "$1" && pwd -P)"
python="$PWD/grpo/.venv/bin/python"
source_model="$PWD/.grpo-models/olmo2-sft"
safe_model="$result_dir/olmo2-safetensors"
q4_model="$result_dir/olmo2-q4"
q8_model="$result_dir/olmo2-q8"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false

"$python" -m unittest -v grpo.test_foundation 2>&1 | tee "$result_dir/unit-tests.log"

/usr/bin/time -lp "$python" -m grpo.model_setup hf "$source_model" "$safe_model" "$result_dir" \
    2>&1 | tee "$result_dir/hf.log"
/usr/bin/time -lp "$python" -m grpo.model_setup mlx "$safe_model" "$result_dir" \
    2>&1 | tee "$result_dir/mlx-parity.log"
/usr/bin/time -lp "$python" -m mlx_lm convert --hf-path "$safe_model" --mlx-path "$q4_model" \
    --quantize --q-bits 4 --q-group-size 64 2>&1 | tee "$result_dir/quantize.log"
if /usr/bin/time -lp "$python" -m grpo.model_setup mlx "$q4_model" "$result_dir" --quantization-bits 4 \
    2>&1 | tee "$result_dir/q4-parity.log"; then
    training_model="$q4_model"
else
    parity_status=$?
    if [[ "$parity_status" != 3 ]]; then
        exit "$parity_status"
    fi
    printf 'INT4 failed the KL gate. Checking INT8 on the same frozen SFT revision.\n'
    /usr/bin/time -lp "$python" -m mlx_lm convert --hf-path "$safe_model" --mlx-path "$q8_model" \
        --quantize --q-bits 8 --q-group-size 64 2>&1 | tee "$result_dir/quantize-q8.log"
    /usr/bin/time -lp "$python" -m grpo.model_setup mlx "$q8_model" "$result_dir" --quantization-bits 8 \
        2>&1 | tee "$result_dir/q8-parity.log"
    training_model="$q8_model"
fi
/usr/bin/time -lp "$python" -m grpo.smoke "$training_model" "$result_dir/smoke" \
    2>&1 | tee "$result_dir/smoke.log"
