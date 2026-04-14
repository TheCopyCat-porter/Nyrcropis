#!/usr/bin/env bash
# Merge the LoRA adapter into the base 3B model and convert it to GGUF Q5_K_M
# for serving via Ollama (or anything else that eats GGUF).
#
# Requires llama.cpp checked out somewhere and built:
#   git clone https://github.com/ggerganov/llama.cpp
#   cd llama.cpp && make -j
# Point LLAMA_CPP at its directory via env var.
#
# Usage: LLAMA_CPP=~/src/llama.cpp ./export_gguf.sh

set -euo pipefail

BASE_MODEL="${BASE_MODEL:-unsloth/Qwen2.5-3B-Instruct}"
ADAPTER_DIR="${ADAPTER_DIR:-outputs/fake-essay-3b/lora_adapter}"
MERGED_DIR="${MERGED_DIR:-outputs/fake-essay-3b/merged}"
GGUF_F16="${GGUF_F16:-outputs/fake-essay-3b/fake-essay-3b-f16.gguf}"
GGUF_Q5="${GGUF_Q5:-outputs/fake-essay-3b/fake-essay-3b-q5_k_m.gguf}"
LLAMA_CPP="${LLAMA_CPP:-$HOME/src/llama.cpp}"

if [ ! -d "$ADAPTER_DIR" ]; then
  echo "ERROR: adapter not found at $ADAPTER_DIR" >&2
  exit 1
fi
if [ ! -d "$LLAMA_CPP" ]; then
  echo "ERROR: llama.cpp not found at $LLAMA_CPP (set LLAMA_CPP env var)" >&2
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

echo "[2/3] converting HF -> GGUF f16 -> $GGUF_F16"
python "$LLAMA_CPP/convert_hf_to_gguf.py" "$MERGED_DIR" --outfile "$GGUF_F16" --outtype f16

echo "[3/3] quantizing f16 -> Q5_K_M -> $GGUF_Q5"
"$LLAMA_CPP/build/bin/llama-quantize" "$GGUF_F16" "$GGUF_Q5" Q5_K_M

echo "done. Register with Ollama:"
echo "    ollama create fake-essay-3b -f Modelfile"
echo "    ollama run fake-essay-3b 'Write a persuasive essay about: school lunches'"
