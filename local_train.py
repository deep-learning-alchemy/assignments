"""Run training jobs on this machine's CUDA GPUs instead of Modal.

`launch_training_jobs` here takes the same arguments as the Modal version in
modal_train.py, so experiment launchers work unchanged. Select it by setting
`CONFIG_LAUNCH_BACKEND = "local"` in utils.py, or for one command:

    DL_ALCHEMY_LAUNCH_BACKEND=local uv run python -m experiments.lr_tuning.launch_lr_tuning

Each config runs in its own Python process pinned to one GPU with
CUDA_VISIBLE_DEVICES, so every job keeps torch.compile. With several GPUs, jobs
run in parallel, one per GPU, and the rest wait in a queue. Unlike Modal, the
call blocks until every job has finished: run it inside tmux or screen on a
rented machine so it survives an SSH disconnect.

With one job slot, training output streams to this terminal. With several,
each job writes to its own log file, printed when the job starts.
"""
from __future__ import annotations

import netrc
import os
import pickle
import subprocess
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse

from metric_logging import importable_metric_loggers
from utils import MODEL_DIR, REPO_ROOT

if TYPE_CHECKING:
    from train import TrainConfig


ALLOW_CPU_ENV = "DL_ALCHEMY_LOCAL_ALLOW_CPU"
POLL_SECONDS = 2.0


def visible_gpus() -> list[str]:
    """GPU ids to hand out, one per job, honouring CUDA_VISIBLE_DEVICES."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        return [device.strip() for device in visible.split(",") if device.strip()]
    import torch

    return [str(index) for index in range(torch.cuda.device_count())]


def _netrc_path() -> Path:
    """The netrc file wandb reads: $NETRC, else ~/.netrc, else ~/_netrc."""
    if os.environ.get("NETRC"):
        return Path(os.environ["NETRC"]).expanduser()
    for name in (".netrc", "_netrc"):
        path = Path.home() / name
        if path.exists():
            return path
    return Path.home() / ".netrc"


def _wandb_is_configured() -> bool:
    """Whether wandb will find credentials, checking where `wandb login` saves them."""
    if os.environ.get("WANDB_API_KEY") or os.environ.get("WANDB_IDENTITY_TOKEN_FILE"):
        return True
    if os.environ.get("WANDB_MODE", "").lower() in {"offline", "disabled", "dryrun"}:
        return True
    host = urlparse(os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai")).hostname
    try:
        return netrc.netrc(str(_netrc_path())).authenticators(host) is not None
    except (OSError, netrc.NetrcParseError):
        return False


def _run_name(config: "TrainConfig", job_index: int) -> str:
    from train import checked_train_config, training_run_name

    try:
        return training_run_name(checked_train_config(config))
    except Exception:
        return f"job{job_index}"


def _job_slots(max_parallel_runs: int | None, num_jobs: int) -> list[str | None]:
    """One entry per concurrent job: a GPU id, or None for a CPU-only run."""
    gpus = visible_gpus()
    if not gpus:
        if os.environ.get(ALLOW_CPU_ENV) == "1":
            return [None]
        raise RuntimeError(
            "No CUDA GPU is visible, so local training would run on the CPU, which "
            "is far too slow for real runs. Check `nvidia-smi` and "
            "`uv run python -c 'import torch; print(torch.cuda.is_available())'`. "
            f"To run on the CPU anyway (tests only), set {ALLOW_CPU_ENV}=1."
        )
    if max_parallel_runs is None:
        max_parallel_runs = len(gpus)
    if max_parallel_runs < 1:
        raise ValueError(f"max_parallel_runs must be positive, got {max_parallel_runs}.")
    return gpus[: min(len(gpus), max_parallel_runs, num_jobs)]


def _start_job(job, device, *, stream_output):
    env = dict(os.environ)
    # An empty CUDA_VISIBLE_DEVICES hides every GPU, which keeps a CPU run on the CPU.
    env["CUDA_VISIBLE_DEVICES"] = "" if device is None else device
    command = [sys.executable, "-m", "local_train", str(job["config_path"])]
    if stream_output:
        log_file = None
        stdout = None
    else:
        log_file = open(job["log_path"], "w")
        stdout = log_file
    process = subprocess.Popen(
        command,
        cwd=REPO_ROOT,
        env=env,
        stdout=stdout,
        stderr=subprocess.STDOUT if log_file else None,
    )
    job.update(device=device, process=process, log_file=log_file, start=time.time())
    where = "CPU" if device is None else f"GPU {device}"
    log_note = "" if stream_output else f" log={job['log_path']}"
    print(f"[job {job['job_index']}] started on {where}: {job['run_name']}{log_note}", flush=True)


def _finish_job(job, returncode):
    if job["log_file"] is not None:
        job["log_file"].close()
    job["returncode"] = returncode
    job["elapsed_seconds"] = time.time() - job["start"]
    status = "finished" if returncode == 0 else f"FAILED (exit code {returncode})"
    minutes = job["elapsed_seconds"] / 60
    print(
        f"[job {job['job_index']}] {status} after {minutes:.1f} min: {job['run_name']}",
        flush=True,
    )


def _summary(job):
    return {
        "job_index": job["job_index"],
        "run_name": job["run_name"],
        "run_name_suffix": job["run_name_suffix"],
        "device": job.get("device"),
        "returncode": job.get("returncode"),
        "elapsed_seconds": job.get("elapsed_seconds"),
        "log_path": str(job["log_path"]) if job["logged"] else None,
        "backend": "local",
    }


def launch_training_jobs(
    configs: list["TrainConfig"],
    *,
    gpu: str | None = None,
    environment_name: str | None = None,
    max_parallel_runs: int | None = None,
):
    """Train each config on a local GPU and wait for all of them to finish.

    `gpu` and `environment_name` only matter on Modal and are ignored here.
    `max_parallel_runs` caps how many GPUs are used at once; by default every
    visible GPU is used. Models that already finished are skipped by `train`
    itself unless the config sets `force_run=True`.
    """
    assert isinstance(
        configs, list
    ), "launch_training_jobs expects a list[TrainConfig]; use [config] for one job."
    if not configs:
        raise ValueError("launch_training_jobs requires at least one TrainConfig.")

    slots = _job_slots(max_parallel_runs, len(configs))
    if any(config.wandb_online for config in configs) and not _wandb_is_configured():
        raise RuntimeError(
            "These configs log to W&B (wandb_online=True), but no W&B login was "
            "found. Run `uv run wandb login` once on this machine, or set "
            "WANDB_API_KEY, or set wandb_online=False in the configs."
        )

    stream_output = len(slots) == 1
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    job_dir = Path(MODEL_DIR).parent / "local_jobs" / timestamp
    job_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for job_index, config in enumerate(configs):
        run_name = _run_name(config, job_index)
        config_path = job_dir / f"job{job_index:03d}.pkl"
        portable = replace(
            config, metric_loggers=importable_metric_loggers(config.metric_loggers)
        )
        with config_path.open("wb") as f:
            pickle.dump(portable, f)
        jobs.append(
            {
                "job_index": job_index,
                "run_name": run_name,
                "run_name_suffix": config.run_name_suffix,
                "config_path": config_path,
                "log_path": job_dir / f"job{job_index:03d}-{run_name}.log",
                "logged": not stream_output,
            }
        )

    devices = "CPU" if slots == [None] else "GPU " + ", ".join(slots)
    print(
        f"Running {len(jobs)} training job(s) locally on {devices} "
        f"({len(slots)} at a time). Job files: {job_dir}",
        flush=True,
    )

    pending = list(jobs)
    running = []
    free = list(slots)
    try:
        while pending or running:
            while pending and free:
                job = pending.pop(0)
                _start_job(job, free.pop(0), stream_output=stream_output)
                running.append(job)
            for job in list(running):
                returncode = job["process"].poll()
                if returncode is None:
                    continue
                _finish_job(job, returncode)
                running.remove(job)
                free.append(job["device"])
            if running:
                time.sleep(POLL_SECONDS)
    except KeyboardInterrupt:
        print("Interrupted: stopping running jobs.", flush=True)
        for job in running:
            job["process"].terminate()
        for job in running:
            job["process"].wait()
            if job["log_file"] is not None:
                job["log_file"].close()
        raise

    failed = [job for job in jobs if job["returncode"] != 0]
    print(
        f"Local training done: {len(jobs) - len(failed)} succeeded, {len(failed)} failed.",
        flush=True,
    )
    if failed:
        lines = [
            f"  job {job['job_index']} {job['run_name']}"
            + (f" (log: {job['log_path']})" if job["logged"] else "")
            for job in failed
        ]
        raise RuntimeError("Some local training jobs failed:\n" + "\n".join(lines))
    return [_summary(job) for job in jobs]


def _run_job(config_path: str):
    from train import train

    with open(config_path, "rb") as f:
        config = pickle.load(f)
    train(config)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m local_train JOB_CONFIG.pkl")
    _run_job(sys.argv[1])
