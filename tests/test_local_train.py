"""CPU checks for the local (non-Modal) training launcher.

Run with: python -B -m unittest discover -s tests -p 'test_local_train.py'
"""
import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

import local_train
from data import TokenDatasetConfig
from model_config import LMConfig
from model_io import CONFIG_FILENAME, WEIGHTS_FILENAME
from train import TrainConfig, checked_train_config, training_run_name


class LocalLaunchTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        root = Path(self.folder.name)
        rng = np.random.default_rng(0)
        for split in ("train", "val"):
            path = root / split
            path.mkdir()
            rng.integers(0, 32, size=(40, 8), dtype=np.uint16).tofile(path / "tokens.bin")
            (path / "metadata.json").write_text(
                json.dumps(dict(dtype="uint16", num_sequences=40, seq_len=8))
            )
        self.config = TrainConfig(
            model_config=LMConfig("tiny", 32, 8, 16, 32, 1, 2, 2, head_dim=8),
            train_dataset=TokenDatasetConfig("train", "test", 8, path=str(root / "train")),
            val_dataset=TokenDatasetConfig("val", "test", 8, path=str(root / "val")),
            num_train_sequences=40, batch_size=4, precision="fp32", num_evals=2,
            data_seed=None, lr_schedule="wsd0.0", warmup_steps=3,
            wandb_online=False, metric_loggers=(), torch_compile_mode=None,
            model_dir=str(root / "models"),
        )
        self.configs = [
            replace(self.config, learning_rate=lr, run_name_suffix=f"lr{lr}")
            for lr in (1e-3, 3e-3)
        ]
        # Job files and logs go under the scratch root; keep them in the temp folder.
        patcher = patch.object(local_train, "MODEL_DIR", str(root / "scratch" / "ckpts"))
        patcher.start()
        self.addCleanup(patcher.stop)

    def env(self, **values):
        environ = {key: value for key, value in os.environ.items()
                   if key not in {"CUDA_VISIBLE_DEVICES", "DL_ALCHEMY_LAUNCH_BACKEND"}}
        environ.update(values)
        return patch.dict(os.environ, environ, clear=True)

    def assert_saved(self, config):
        run_dir = Path(config.model_dir) / training_run_name(checked_train_config(config))
        self.assertTrue((run_dir / CONFIG_FILENAME).is_file(), run_dir)
        self.assertTrue((run_dir / WEIGHTS_FILENAME).is_file(), run_dir)

    def test_runs_jobs_one_after_another_on_cpu(self):
        with self.env(DL_ALCHEMY_LOCAL_ALLOW_CPU="1"), \
                patch.object(local_train, "visible_gpus", return_value=[]):
            jobs = local_train.launch_training_jobs(self.configs)
        self.assertEqual([job["returncode"] for job in jobs], [0, 0])
        self.assertEqual([job["device"] for job in jobs], [None, None])
        self.assertEqual([job["log_path"] for job in jobs], [None, None])
        for config in self.configs:
            self.assert_saved(config)

    def test_runs_one_job_per_gpu_with_log_files(self):
        # Two fake GPU ids: each job is pinned to one, and on a machine without CUDA
        # the child process trains on the CPU.
        with self.env(CUDA_VISIBLE_DEVICES="0,1"):
            jobs = local_train.launch_training_jobs(self.configs)
        self.assertEqual(sorted(job["device"] for job in jobs), ["0", "1"])
        for job, config in zip(jobs, self.configs):
            self.assertEqual(job["returncode"], 0)
            self.assertIn("Training on 40 sequences", Path(job["log_path"]).read_text())
            self.assert_saved(config)

    def test_max_parallel_runs_limits_gpus_used(self):
        with self.env(CUDA_VISIBLE_DEVICES="0,1,2"):
            slots = local_train._job_slots(max_parallel_runs=1, num_jobs=5)
            self.assertEqual(slots, ["0"])
            self.assertEqual(local_train._job_slots(None, num_jobs=2), ["0", "1"])

    def test_modal_launcher_delegates_when_backend_is_local(self):
        import modal_train

        with self.env(DL_ALCHEMY_LAUNCH_BACKEND="local", DL_ALCHEMY_LOCAL_ALLOW_CPU="1"), \
                patch.object(local_train, "visible_gpus", return_value=[]):
            jobs = modal_train.launch_training_jobs(self.configs[:1], gpu="H100")
        self.assertEqual(jobs[0]["backend"], "local")
        self.assert_saved(self.configs[0])

    def test_failed_job_raises_after_the_others_finish(self):
        broken = replace(
            self.configs[1],
            train_dataset=replace(self.config.train_dataset, path="/nonexistent/train"),
        )
        with self.env(CUDA_VISIBLE_DEVICES="0,1"):
            with self.assertRaisesRegex(RuntimeError, "Some local training jobs failed"):
                local_train.launch_training_jobs([self.configs[0], broken])
        self.assert_saved(self.configs[0])

    def test_refuses_cpu_without_opt_in(self):
        with self.env(), patch.object(local_train, "visible_gpus", return_value=[]):
            with self.assertRaisesRegex(RuntimeError, "No CUDA GPU is visible"):
                local_train.launch_training_jobs(self.configs)

    def test_requires_wandb_login_for_online_runs(self):
        online = [replace(config, wandb_online=True) for config in self.configs]
        with self.env(CUDA_VISIBLE_DEVICES="0"), \
                patch.object(local_train, "_wandb_is_configured", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "wandb login"):
                local_train.launch_training_jobs(online)

    def test_wandb_login_is_found_where_wandb_looks(self):
        netrc_file = Path(self.folder.name) / "netrc"
        netrc_file.write_text("machine api.wandb.ai\n  login user\n  password key\n")
        netrc_file.chmod(0o600)
        with self.env(NETRC=str(netrc_file)):
            for name in ("WANDB_API_KEY", "WANDB_IDENTITY_TOKEN_FILE", "WANDB_MODE"):
                os.environ.pop(name, None)
            self.assertTrue(local_train._wandb_is_configured())
            os.environ["NETRC"] = str(Path(self.folder.name) / "missing")
            self.assertFalse(local_train._wandb_is_configured())
            os.environ["WANDB_MODE"] = "offline"
            self.assertTrue(local_train._wandb_is_configured())

    def test_rejects_unknown_backend(self):
        from utils import launch_backend

        with self.env(DL_ALCHEMY_LAUNCH_BACKEND="slurm"):
            with self.assertRaisesRegex(ValueError, "Launch backend"):
                launch_backend()


if __name__ == "__main__":
    unittest.main()
