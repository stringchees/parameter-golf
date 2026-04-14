#!/usr/bin/env bash
# eval/eval.sh — post-training sliding-window BPB evaluation with TTT
# Usage: bash eval/eval.sh [path/to/final_model.int8.ptz]
#
# Requires the same env vars as the training run:
#   DATA_PATH, TOKENIZER_PATH, VOCAB_SIZE
#
# Reads final_model.int8.ptz from the current directory (or $1 if provided).
# Runs the full sliding-window eval (stride=64) with score-first TTT and
# prints lines matching:
#   final_int8_zstd22_roundtrip val_loss:X.XXXX val_bpb:X.XXXX
#   final_int8_zstd22_roundtrip_exact val_loss:X.XXXXXXXX val_bpb:X.XXXXXXXX

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TRAIN_SCRIPT="$SCRIPT_DIR/../train_gpt.py"

export DATA_PATH="${DATA_PATH:-$REPO_ROOT/data/datasets/fineweb10B_sp8192}"
export TOKENIZER_PATH="${TOKENIZER_PATH:-$REPO_ROOT/data/tokenizers/fineweb_8192_bpe.model}"
export VOCAB_SIZE="${VOCAB_SIZE:-8192}"

# Eval-only mode: skip training, load weights and run eval
export ITERATIONS=0
export MAX_WALLCLOCK_SECONDS=0
export EMA_ENABLED=0
export TTT_ENABLED="${TTT_ENABLED:-1}"
export EVAL_STRIDE="${EVAL_STRIDE:-64}"

echo "=== Parameter Golf eval ==="
echo "DATA_PATH=$DATA_PATH"
echo "TOKENIZER_PATH=$TOKENIZER_PATH"
echo "VOCAB_SIZE=$VOCAB_SIZE"
echo "TTT_ENABLED=$TTT_ENABLED"
echo ""

torchrun --standalone --nproc_per_node="${NPROC:-8}" "$TRAIN_SCRIPT" 2>&1 | \
  tee eval_out.txt | \
  grep -E "final_int8_zstd22_roundtrip"

echo ""
echo "=== Full log: eval_out.txt ==="
