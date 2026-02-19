#!/usr/bin/env bash
set -euo pipefail

# Usage examples:
#   ./scripts/run_day1_to_day10.sh
#   ./scripts/run_day1_to_day10.sh --max-epochs 20 --batch-size 512

MAX_EPOCHS=400
BATCH_SIZE=1024

while [[ $# -gt 0 ]]; do
  case "$1" in
    --max-epochs)
      MAX_EPOCHS="$2"
      shift 2
      ;;
    --batch-size)
      BATCH_SIZE="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1"
      exit 1
      ;;
  esac
done

python scripts/day01_environment_check.py
python scripts/day02_download_data.py
python scripts/day03_preprocess_data.py
python scripts/day04_inspect_design.py
python scripts/day05_train_mrvi.py --max-epochs "$MAX_EPOCHS" --batch-size "$BATCH_SIZE"
python scripts/day06_latent_and_embedding.py
python scripts/day07_sample_distances.py --cluster-name CD16
python scripts/day08_differential_expression.py
python scripts/day09_differential_abundance.py
python scripts/day10_make_final_report.py

echo "Day 1 to Day 10 run complete."
