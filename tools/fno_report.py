"""Compares finished FNO training runs from MLflow (Task 3.8): accuracy and speed per backend and
precision, as a CSV for docs/results/ and a Markdown table for the README.

    python tools/fno_report.py --out docs/results/fno_runs.csv
    python tools/fno_report.py --uri sqlite:///runs/mlflow.db --prefix fno-

For each finished run in the experiment (optionally only names starting with --prefix):

    best_test_rel_l2     the lowest test relative L2 error over the epochs
    final_test_rel_l2    the last epoch's
    epoch_s              the median training time per epoch (evaluation excluded)
    samples_per_s        the median training throughput
    peak_memory_mb       the largest peak GPU memory of any epoch (blank on the CPU)

Medians, so that a slow first epoch (allocator warm-up, data in the page cache) does not count.
When the same run name appears more than once, the most recent finished run is used.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

from spectral.fno.tracking import DEFAULT_MLFLOW_URI

COLUMNS = [
    "run_name",
    "backend",
    "precision",
    "epochs",
    "best_test_rel_l2",
    "final_test_rel_l2",
    "epoch_s",
    "samples_per_s",
    "peak_memory_mb",
]


def collect(uri: str, experiment: str, prefix: str = "", min_epochs: int = 0) -> list[dict]:
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(uri)
    client = MlflowClient(uri)
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        raise SystemExit(f"no experiment {experiment!r} at {uri}")
    runs = client.search_runs(
        [exp.experiment_id], "attributes.status = 'FINISHED'", order_by=["attributes.start_time"]
    )
    latest: dict[str, object] = {}
    for run in runs:  # oldest first, so a later run with the same name replaces an earlier one
        name = run.data.tags.get("mlflow.runName", run.info.run_id)
        if name.startswith(prefix):
            latest[name] = run

    rows = []
    for name, run in sorted(latest.items()):

        def history(key, run_id=run.info.run_id):
            return [m.value for m in client.get_metric_history(run_id, key)]

        test = history("test_rel_l2")
        if not test or len(test) < min_epochs:
            continue
        memory = history("peak_memory_mb")
        params = run.data.params
        rows.append(
            {
                "run_name": name,
                "backend": params.get("model.backend", "torch"),
                "precision": params.get("train.precision", "fp32"),
                "epochs": len(test),
                "best_test_rel_l2": min(test),
                "final_test_rel_l2": test[-1],
                "epoch_s": statistics.median(history("epoch_seconds") or [float("nan")]),
                "samples_per_s": statistics.median(
                    history("train_samples_per_s") or [float("nan")]
                ),
                "peak_memory_mb": max(memory) if memory else None,
            }
        )
    return rows


def _fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}" if value < 10 else f"{value:.1f}"
    return str(value)


def to_csv(rows: list[dict]) -> str:
    lines = [",".join(COLUMNS)]
    lines += [",".join(_fmt(r[c]) for c in COLUMNS) for r in rows]
    return "\n".join(lines) + "\n"


def to_markdown(rows: list[dict]) -> str:
    """A table against the first fp32 torch run, the baseline."""
    base = next(
        (r for r in rows if r["backend"] == "torch" and r["precision"] == "fp32"),
        rows[0] if rows else None,
    )
    lines = [
        "| Run | Backend | Precision | Best test rel. L2 | Samples/s | Speedup | Peak MB |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        speedup = r["samples_per_s"] / base["samples_per_s"] if base else float("nan")
        lines.append(
            f"| {r['run_name']} | {r['backend']} | {r['precision']} | "
            f"{r['best_test_rel_l2']:.4f} | {r['samples_per_s']:.0f} | {speedup:.2f}x | "
            f"{_fmt(r['peak_memory_mb'])} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--uri", default=DEFAULT_MLFLOW_URI, help="MLflow tracking URI")
    parser.add_argument("--experiment", default="fno")
    parser.add_argument("--prefix", default="", help="only runs whose name starts with this")
    parser.add_argument(
        "--min-epochs", type=int, default=0, help="skip runs with fewer epochs (smoke runs)"
    )
    parser.add_argument("--out", type=Path, help="CSV file (default: no CSV)")
    args = parser.parse_args(argv)

    rows = collect(args.uri, args.experiment, args.prefix, args.min_epochs)
    if not rows:
        print("no finished runs with test metrics", file=sys.stderr)
        return 1
    if args.out:
        args.out.write_text(to_csv(rows))
    sys.stdout.write(to_markdown(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
