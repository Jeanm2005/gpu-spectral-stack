#!/usr/bin/env bash
# Task 3.8: the baseline training run once per backend and precision, same data, seed, and
# hyperparameters, then a comparison table from MLflow (tools/fno_report.py).
#
#   tools/compare_backends.sh                  # 4 runs of 50 epochs: about 1.5-2 hours here
#   EPOCHS=20 tools/compare_backends.sh        # shorter
#   BACKENDS="spectral" PRECISIONS="bf16" tools/compare_backends.sh
#
# Extra arguments go to every run (e.g. --set train.batch_size=64). Run on the charger. The
# clock lock is not needed for accuracy, but samples/s are only comparable under the same
# conditions, so keep it on (or off) for all runs.
set -euo pipefail
cd "$(dirname "$0")/.."

EPOCHS=${EPOCHS:-50}
BACKENDS=${BACKENDS:-"torch spectral"}
PRECISIONS=${PRECISIONS:-"fp32 bf16"}

for backend in $BACKENDS; do
    for precision in $PRECISIONS; do
        name="fno-${backend}-${precision}"
        echo "==> ${name} (${EPOCHS} epochs)"
        python -m spectral.fno.train --config configs/fno/baseline.yaml \
            --set "model.backend=${backend}" \
            --set "train.precision=${precision}" \
            --set "train.epochs=${EPOCHS}" \
            --set "run_name=${name}" \
            "$@"
    done
done

python tools/fno_report.py --prefix fno- --min-epochs "$EPOCHS" --out docs/results/fno_runs.csv