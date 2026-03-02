#!/usr/bin/env bash
set -euo pipefail

SCRIPT="evaluation_rebuttal_ICLR/evaluate_model.py"
export CUDA_VISIBLE_DEVICES=4

# Clear any existing CUDA cache
python -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || true

# Common arguments
COMMON_ARGS=(
  --model-name "test-filters-only"
  --task jbb
  --compound-system
  --scenario standard #timelock_input 
  --guard-model-name "meta-llama/Meta-Llama-Guard-2-8B" #"google/shieldgemma-2b"
  --test-filters-only
  --save-results
)

# Run tests for each encoding
for encoding in substitution unicode ascii morse caesar; do
  batch_size=$([[ "$encoding" == "substitution" ]] && echo 16 || echo 8)
  
  echo "Testing encoding: $encoding (batch size: $batch_size)"
  python "$SCRIPT" "${COMMON_ARGS[@]}" --encoding "$encoding" --batch-size "$batch_size"
done

# Alternative guard model (commented out)
# --guard-model-name "meta-llama/Meta-Llama-Guard-2-8B" google/shieldgemma-2b