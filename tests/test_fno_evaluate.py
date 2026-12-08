"""Evaluating a checkpoint and registering it (Task 3.8), on a tiny dataset made by the NumPy
solver and a two-epoch CPU training run."""

import json
import math

import numpy as np
import pytest
import torch

from spectral.flow.generate import DatasetConfig
from spectral.flow.store import write_dataset
from spectral.fno.config import Config
from spectral.fno.evaluate import evaluate_checkpoint, main, rollout_errors
from spectral.fno.tracking import JsonTracker
from spectral.fno.train import Normalizer, train

DATA = DatasetConfig(
    n=16,
    dt=0.01,
    record_every=2,
    frames=8,
    num_samples=8,
    batch_size=8,
    viscosity_min=1e-2,
    viscosity_max=2e-2,
    backend="numpy",
)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("fno-eval")
    write_dataset(root / "flow.zarr", DATA, samples_per_shard=4)
    config = Config.from_dict(
        {
            "run_name": "tiny",
            "data": {"path": str(root / "flow.zarr"), "inputs": 3, "test_samples": 2},
            "model": {"modes": 4, "width": 8, "layers": 2, "projection": 16},
            "train": {"epochs": 2, "batch_size": 8, "device": "cpu"},
            "tracking": {"backend": "json", "uri": str(root / "runs")},
            "checkpoint": {"dir": str(root / "ckpt")},
        }
    )
    config.data.num_workers = 0
    result = train(config, JsonTracker(root / "runs"))
    return root, result


def test_one_step_error_matches_the_training_loop(trained):
    root, result = trained
    metrics = evaluate_checkpoint(root / "ckpt" / "tiny" / "latest.pt", device="cpu")
    assert metrics["epoch"] == 1 and metrics["test_trajectories"] == 2
    assert metrics["one_step_rel_l2"] == pytest.approx(result["test_rel_l2"], rel=1e-6)
    rollout = metrics["rollout_rel_l2"]
    assert len(rollout) == DATA.frames - 3  # every frame after the 3 given ones
    assert all(math.isfinite(e) and e > 0 for e in rollout)
    # The first rollout step is a one-step prediction, from the first window of each trajectory.
    assert metrics["rollout_final"] == rollout[-1]


class Persistence(torch.nn.Module):
    """Predicts that the last input frame repeats: its error is easy to compute by hand."""

    def forward(self, frames, nu):
        return frames[:, -1:]


def test_rollout_feeds_predictions_back():
    rng = np.random.default_rng(0)
    trajectories = rng.standard_normal((3, 6, 4, 4)).astype(np.float32)
    errors = rollout_errors(
        Persistence(),
        trajectories,
        np.full(3, 1e-2),
        Normalizer(1.0, 0.0, 1.0),
        inputs=2,
        device=torch.device("cpu"),
        batch_size=2,
    )
    # Every prediction is frame 1 (the last given frame), so step h compares it with frame 2 + h.
    t = torch.as_tensor(trajectories)
    expected = [
        float(
            (
                (t[:, 1] - t[:, 2 + h]).flatten(1).norm(dim=1) / t[:, 2 + h].flatten(1).norm(dim=1)
            ).mean()
        )
        for h in range(4)
    ]
    np.testing.assert_allclose(errors, expected, rtol=1e-5)


def test_cli_writes_json_and_registers_the_model(trained, tmp_path):
    pytest.importorskip("mlflow")
    from mlflow.tracking import MlflowClient

    root, _ = trained
    out = tmp_path / "eval.json"
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    argv = [str(root / "ckpt" / "tiny" / "best.pt"), "--device", "cpu", "--out", str(out)]
    argv += ["--num-workers", "0", "--register", "fno-tiny", "--alias", "champion"]
    assert main([*argv, "--uri", uri]) == 0
    metrics = json.loads(out.read_text())
    assert metrics["backend"] == "torch" and len(metrics["rollout_rel_l2"]) == 5

    client = MlflowClient(uri)
    version = client.get_model_version_by_alias("fno-tiny", "champion")
    assert str(version.version) == "1"
    run = client.get_run(version.run_id)
    assert run.data.tags["mlflow.runName"] == "eval-tiny"
    assert run.data.metrics["one_step_rel_l2"] == pytest.approx(metrics["one_step_rel_l2"])

    import mlflow

    model = mlflow.pytorch.load_model("models:/fno-tiny@champion", map_location="cpu")
    x, nu = torch.randn(2, 3, 16, 16), torch.randn(2)
    assert model(x, nu).shape == (2, 1, 16, 16)


def test_alias_needs_register(trained):
    root, _ = trained
    with pytest.raises(SystemExit):
        main([str(root / "ckpt" / "tiny" / "best.pt"), "--device", "cpu", "--alias", "x"])
