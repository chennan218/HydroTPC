#!/usr/bin/env bash
set -euo pipefail

PROJECT=${1:?Usage: run_unified_midscale.sh PROJECT TARGET_NPZ [CHECKPOINT_RUN] [OUTPUT_DIR]}
TARGET_NPZ=${2:?Usage: run_unified_midscale.sh PROJECT TARGET_NPZ [CHECKPOINT_RUN] [OUTPUT_DIR]}
CHECKPOINT_RUN=${3:-}
OUTPUT_DIR=${4:-$PROJECT/outputs/unified_midscale_large_path_formal10}
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)

ARGS=(run --project "$PROJECT" --out "$OUTPUT_DIR" --midscale-npz "$TARGET_NPZ"
      --targets midscale_external --seeds 42 142 242 342 442 542 642 742 842 942
      --updates 60 --devices cuda:0 cuda:1)
if [[ -n "$CHECKPOINT_RUN" ]]; then
  ARGS+=(--checkpoint-run "$CHECKPOINT_RUN")
fi

python -u "$SCRIPT_DIR/run_representation_residual.py" "${ARGS[@]}"
python -u "$SCRIPT_DIR/run_source_consistency_guard.py" --out "$OUTPUT_DIR" --action lock
python -u "$SCRIPT_DIR/run_scale_aware_routing.py" --out "$OUTPUT_DIR" --action lock
python -u "$SCRIPT_DIR/run_count_preserving_calibration.py" --out "$OUTPUT_DIR"
python -u "$SCRIPT_DIR/run_source_consistency_guard.py" --out "$OUTPUT_DIR" --action evaluate
python -u "$SCRIPT_DIR/run_scale_aware_routing.py" --out "$OUTPUT_DIR" --action evaluate
python -u "$SCRIPT_DIR/verify_unified_evidence.py" --out "$OUTPUT_DIR"

echo "UNIFIED_MIDSCALE_COMPLETE $OUTPUT_DIR"
