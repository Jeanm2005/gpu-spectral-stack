"""Evaluating a trained FNO checkpoint, and registering it as a model (Task 3.8).

    python -m spectral.fno.evaluate runs/checkpoints/fno-baseline-torch/best.pt
    python -m spectral.fno.evaluate runs/checkpoints/fno-fused-fp32/best.pt --backend torch \\
        --out docs/results/fno_eval.json --register fno-ns2d --alias champion

On the trajectories the run held out for testing (the same seeded split as training):

    one_step_rel_l2     mean relative L2 error of one-step predictions over every test window,
                        the training loop's test metric
    rollout_rel_l2      autoregressive rollouts: from the first `inputs` frames of each test
                        trajectory, the model's predictions are fed back as inputs until the
                        trajectory ends. Entry h is the mean relative L2 error of the frame h + 1
                        steps past the given ones; errors grow with h as they compound
    rollout_final       the last entry: the error at the end of the trajectory

The weights are the same for every backend, so --backend evaluates a checkpoint trained on one
backend with another (torch on the CPU, for instance). --register logs the model to MLflow under
a new run "eval-<run name>" with these metrics, then adds it to the model registry as a new
version of the named model (and points --alias at it). The registered model is built on the
torch backend so that loading it needs no compiled extension, only the spectral package.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from ..flow.loader import WindowDataset, make_loader
from ..flow.store import open_dataset
from .config import Config
from .model import FNO2d, relative_l2
from .train import Normalizer, autocast, build_model, evaluate, split_samples


def load_checkpoint(path: str | Path, device: torch.device, backend: str | None = None):
    """(model, config, normalizer, state) from a checkpoint written by spectral.fno.train.
    backend overrides the one the run trained with."""
    state = torch.load(path, map_location=device, weights_only=False)
    config = Config.from_dict(state["config"])
    if backend is not None:
        config.model.backend = backend
    model = build_model(config).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, config, Normalizer(**state["normalizer"]), state


@torch.no_grad()
def rollout_errors(
    model: FNO2d,
    trajectories: np.ndarray,
    viscosity: np.ndarray,
    normalizer: Normalizer,
    inputs: int,
    device: torch.device,
    precision: str = "fp32",
    batch_size: int = 32,
) -> np.ndarray:
    """Mean relative L2 error per rollout step, over trajectories (S, frames, n, n). Each step
    predicts the model's out_frames frames and slides the input window over them; a step that
    would run past the trajectory's end is cut to the frames that remain."""
    frames = trajectories.shape[1]
    horizon = frames - inputs
    totals = np.zeros(horizon)
    for start in range(0, len(trajectories), batch_size):
        truth = torch.as_tensor(trajectories[start : start + batch_size], device=device)
        truth = normalizer.frames(truth.float())
        nu = normalizer.viscosity(
            torch.as_tensor(viscosity[start : start + batch_size], device=device).float()
        )
        window = truth[:, :inputs]
        done = 0
        while done < horizon:
            with autocast(precision, device):
                prediction = model(window, nu)
            prediction = prediction.float()[:, : horizon - done]
            steps = prediction.shape[1]
            target = truth[:, inputs + done : inputs + done + steps]
            for s in range(steps):
                errors = relative_l2(prediction[:, s : s + 1], target[:, s : s + 1])
                totals[done + s] += float(errors.sum())
            window = torch.cat([window, prediction], dim=1)[:, -inputs:]
            done += steps
    return totals / len(trajectories)


def evaluate_checkpoint(
    path: str | Path,
    *,
    device: str = "cuda",
    backend: str | None = None,
    batch_size: int | None = None,
    num_workers: int | None = None,
) -> dict:
    dev = torch.device(device)
    model, config, normalizer, state = load_checkpoint(path, dev, backend)
    d = config.data
    dataset = open_dataset(d.path)
    _, test_samples = split_samples(dataset.config.num_samples, d.test_samples, config.seed)
    bs = batch_size or config.train.batch_size
    precision = config.train.precision

    test_set = WindowDataset(
        d.path, inputs=d.inputs, outputs=d.outputs, shuffle=False, samples=test_samples
    )
    workers = d.num_workers if num_workers is None else num_workers
    loader = make_loader(test_set, bs, num_workers=workers, pin_memory=dev.type == "cuda")
    one_step = evaluate(model, loader, normalizer, dev, precision)

    trajectories = np.stack([np.asarray(dataset.vorticity[int(i)]) for i in test_samples])
    viscosity = np.asarray(dataset.viscosity[:])[test_samples]
    rollout = rollout_errors(
        model, trajectories, viscosity, normalizer, d.inputs, dev, precision, bs
    )
    return {
        "checkpoint": str(path),
        "run_name": config.run_name,
        "epoch": int(state["epoch"]),
        "backend": config.model.backend,
        "precision": precision,
        "device": device,
        "test_trajectories": int(len(test_samples)),
        "test_windows": len(test_set),
        "one_step_rel_l2": one_step,
        "rollout_rel_l2": [float(e) for e in rollout],
        "rollout_final": float(rollout[-1]),
    }


def register(
    checkpoint: str | Path,
    metrics: dict,
    name: str,
    *,
    uri: str | None = None,
    experiment: str = "fno",
    alias: str | None = None,
) -> str:
    """Logs the checkpoint's model with `metrics` under a new MLflow run and registers it as a
    new version of model `name`. Returns the version."""
    import mlflow
    from mlflow.tracking import MlflowClient

    from .tracking import MlflowTracker

    tracker = MlflowTracker(experiment, uri)  # sets the tracking URI and the experiment
    model, config, _, state = load_checkpoint(checkpoint, torch.device("cpu"), backend="torch")
    params = {
        "source.checkpoint": str(checkpoint),
        "source.run_name": config.run_name,
        "source.backend": metrics["backend"],
        "source.epoch": int(state["epoch"]),
        **config.flat(),
    }
    tracker.start(f"eval-{config.run_name}", params)
    try:
        mlflow.log_metrics(
            {k: metrics[k] for k in ("one_step_rel_l2", "rollout_final")}
            | {"rollout_steps": len(metrics["rollout_rel_l2"])}
        )
        for step, error in enumerate(metrics["rollout_rel_l2"]):
            mlflow.log_metric("rollout_rel_l2", error, step=step)
        # Pickled rather than MLflow 3's default traced pt2 format, which fixes the batch size
        # to the example input's; loading it needs the spectral package installed.
        info = mlflow.pytorch.log_model(
            model,
            name="model",
            registered_model_name=name,
            serialization_format="pickle",
            pip_requirements=["torch"],
        )
        tracker.finish("FINISHED")
    except BaseException:
        tracker.finish("FAILED")
        raise
    version = str(info.registered_model_version)
    if alias:
        MlflowClient().set_registered_model_alias(name, alias, version)
    return version


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("checkpoint", type=Path, help="a best.pt or latest.pt from training")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--backend", help="evaluate on this backend instead of the run's")
    parser.add_argument("--batch-size", type=int, help="default: the run's")
    parser.add_argument("--num-workers", type=int, help="default: the run's")
    parser.add_argument("--out", type=Path, help="write the metrics here as JSON")
    parser.add_argument("--register", metavar="NAME", help="add to the MLflow model registry")
    parser.add_argument("--alias", help="with --register: point this alias at the new version")
    parser.add_argument("--uri", help="MLflow tracking URI (default: as in training)")
    parser.add_argument("--experiment", default="fno")
    args = parser.parse_args(argv)
    if args.alias and not args.register:
        parser.error("--alias needs --register")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("no CUDA GPU: pass --device cpu (and --backend torch for a GPU-trained run)")

    metrics = evaluate_checkpoint(
        args.checkpoint,
        device=args.device,
        backend=args.backend,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    rollout = metrics["rollout_rel_l2"]
    print(
        f"{metrics['run_name']} (epoch {metrics['epoch']}, {metrics['backend']}, "
        f"{metrics['precision']}): one-step {metrics['one_step_rel_l2']:.4f}, "
        f"rollout step 1 {rollout[0]:.4f}, step {len(rollout)} {rollout[-1]:.4f}"
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(metrics, indent=2) + "\n")
    if args.register:
        version = register(
            args.checkpoint,
            metrics,
            args.register,
            uri=args.uri,
            experiment=args.experiment,
            alias=args.alias,
        )
        print(f"registered {args.register} version {version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
