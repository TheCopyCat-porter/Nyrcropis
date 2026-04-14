#!/usr/bin/env bash
# Merge the LoRA adapter into the base 7B model and convert it to MLX 4-bit
# for serving on an M-series Mac.
#
# Run this ON THE MAC (not the training box), after copying outputs/fake-essay-7b/
# from the training machine.
#
# Requires: pip install mlx-lm transformers peft torch
#
# Usage: ./export_mlx.sh

set -euo pipefail

BASE_MODEL="${BASE_MODEL:-unsloth/Qwen2.5-7B-Instruct}"
ADAPTER_DIR="${ADAPTER_DIR:-outputs/fake-essay-7b/lora_adapter}"
MERGED_DIR="${MERGED_DIR:-outputs/fake-essay-7b/merged}"
MLX_DIR="${MLX_DIR:-outputs/fake-essay-7b/mlx-q4}"

if [ ! -d "$ADAPTER_DIR" ]; then
  echo "ERROR: adapter not found at $ADAPTER_DIR" >&2
  exit 1
fi

echo "[1/3] merging LoRA adapter into base model -> $MERGED_DIR"
python - <<PY
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

base = AutoModelForCausalLM.from_pretrained(
    "$BASE_MODEL",
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
)
model = PeftModel.from_pretrained(base, "$ADAPTER_DIR")
merged = model.merge_and_unload()
merged.save_pretrained("$MERGED_DIR", safe_serialization=True)
AutoTokenizer.from_pretrained("$ADAPTER_DIR").save_pretrained("$MERGED_DIR")
print("merged ok")
PY

echo "[2/3] converting to MLX 4-bit -> $MLX_DIR"
python -m mlx_lm.convert --hf-path "$MERGED_DIR" --mlx-path "$MLX_DIR" -q

echo "[3/3] done. serve with:"
echo "    python -m mlx_lm.server --model $MLX_DIR --port 8080"
echo ""
echo "Then hit http://localhost:8080/v1/chat/completions with any OpenAI-compatible client."
