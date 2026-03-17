"""Optional SLURM job submission via submitit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class SlurmConfig(BaseModel):
    partition: str = "GPU"
    account: str | None = None
    gpus_per_node: int = Field(ge=0, default=1)
    cpus_per_task: int = Field(ge=1, default=8)
    mem_gb: int = Field(ge=1, default=32)
    timeout_min: int = Field(ge=1, default=180)
    nodelist: str | None = None
    constraint: str | None = None
    setup: list[str] = Field(default_factory=list)


def _get_executor(log_dir: Path, slurm: SlurmConfig, local: bool = False, job_name: str = "radiosiren") -> Any:
    try:
        import submitit
    except ImportError:
        raise ImportError(
            "submitit is required for SLURM submission. "
            "Install it with: uv pip install radiosiren[slurm]"
        ) from None

    executor = submitit.AutoExecutor(folder=str(log_dir / "slurm_logs" / "%j"))

    if local:
        executor.update_parameters(timeout_min=slurm.timeout_min)
        executor.cluster = "local"
        return executor

    params: dict[str, Any] = {
        "slurm_job_name": job_name,
        "timeout_min": slurm.timeout_min,
        "slurm_partition": slurm.partition,
        "gpus_per_node": slurm.gpus_per_node,
        "cpus_per_task": slurm.cpus_per_task,
        "mem_gb": slurm.mem_gb,
    }
    if slurm.account is not None:
        params["slurm_account"] = slurm.account
    if slurm.nodelist is not None:
        params["slurm_additional_parameters"] = {"nodelist": slurm.nodelist}
    if slurm.constraint is not None:
        params["slurm_constraint"] = slurm.constraint
    if slurm.setup:
        params["slurm_setup"] = slurm.setup

    executor.update_parameters(**params)
    return executor


def submit_train(
    config_path: Path,
    output_dir: Path,
    device: str | None,
    run_name: str | None,
    steps: int | None,
    slurm: SlurmConfig,
    local: bool = False,
    name: str = "radiosiren-train",
) -> str:
    """Submit a train job to SLURM (or locally for testing). Returns the job ID."""
    log_dir = output_dir / (run_name or "slurm_train")
    log_dir.mkdir(parents=True, exist_ok=True)

    executor = _get_executor(log_dir, slurm, local=local, job_name=name)
    job = executor.submit(_run_train, config_path, output_dir, device, run_name, steps)
    return str(job.job_id)


def submit_tune(
    config_path: Path,
    output_dir: Path,
    device: str | None,
    slurm: SlurmConfig,
    local: bool = False,
    name: str = "radiosiren-tune",
) -> str:
    """Submit a tune job to SLURM (or locally for testing). Returns the job ID."""
    log_dir = output_dir / "slurm_tune"
    log_dir.mkdir(parents=True, exist_ok=True)

    executor = _get_executor(log_dir, slurm, local=local, job_name=name)
    job = executor.submit(_run_tune, config_path, output_dir, device)
    return str(job.job_id)


def _run_train(
    config_path: Path,
    output_dir: Path,
    device: str | None,
    run_name: str | None,
    steps: int | None,
) -> dict[str, Any]:
    """Entry point executed on the SLURM node for training."""
    from radiosiren.cli import load_config, save_config, _resolve_device, _final_loss, _best_loss
    from radiosiren.data import ImageFitting
    from radiosiren.training import train

    exp = load_config(config_path)

    if run_name is not None:
        exp = exp.model_copy(update={"name": run_name})
    if steps is not None:
        exp = exp.model_copy(
            update={"training": exp.training.model_copy(update={"total_steps": steps})}
        )

    exp = exp.model_copy(update={"model": _resolve_device(exp.model, device)})

    run_dir = output_dir / exp.name
    run_dir.mkdir(parents=True, exist_ok=True)

    exp = exp.model_copy(
        update={
            "training": exp.training.model_copy(
                update={
                    "model_out": run_dir / "model.pth",
                    "history_out": run_dir / "history.parquet",
                }
            )
        }
    )

    save_config(exp, run_dir / "config.yaml")

    dataset = ImageFitting(
        filename=exp.data.filename,
        sidelength=exp.data.sidelength,
        pixels_per_iter=exp.data.pixels_per_iter,
        weighted_selection=exp.data.weighted_selection,
        x0=exp.data.x0,
        y0=exp.data.y0,
    )

    result = train(exp.name, exp.model, exp.training, dataset)
    best_loss_val, best_step = _best_loss(result)

    return {
        "final_loss": _final_loss(result),
        "best_loss": best_loss_val,
        "best_step": best_step,
        "model_path": str(result.model_path),
        "history_path": str(result.history_path),
    }


def _run_tune(
    config_path: Path,
    output_dir: Path,
    device: str | None,
) -> dict[str, Any]:
    """Entry point executed on the SLURM node for tuning."""
    import pandas as pd
    import torch

    from radiosiren.cli import (
        ExperimentConfig,
        load_config,
        save_config,
        _resolve_device,
        _final_loss,
        _best_loss,
    )
    from radiosiren.data import ImageFitting
    from radiosiren.training import train
    from radiosiren.tuning import apply_overrides, generate_grid, generate_random

    exp = load_config(config_path)

    if exp.tune is None:
        raise RuntimeError("Config must have a 'tune' section for tuning.")

    tune = exp.tune
    exp = exp.model_copy(update={"model": _resolve_device(exp.model, device)})

    if tune.strategy == "grid":
        combos = generate_grid(tune.search)
    else:
        combos = generate_random(tune.search, tune.n_trials, tune.seed)

    sweep_dir = output_dir / exp.name
    sweep_dir.mkdir(parents=True, exist_ok=True)
    save_config(exp, sweep_dir / "config.yaml")

    dataset = ImageFitting(
        filename=exp.data.filename,
        sidelength=exp.data.sidelength,
        pixels_per_iter=exp.data.pixels_per_iter,
        weighted_selection=exp.data.weighted_selection,
        x0=exp.data.x0,
        y0=exp.data.y0,
    )

    base_dict = exp.model_dump(mode="json")
    summary_rows: list[dict[str, object]] = []
    param_keys = sorted(tune.search.keys())

    for i, combo in enumerate(combos):
        run_dir = sweep_dir / f"run_{i:03d}"
        run_dir.mkdir(parents=True, exist_ok=True)

        run_dict = apply_overrides(base_dict, combo)
        run_exp = ExperimentConfig.model_validate(run_dict)

        run_exp = run_exp.model_copy(
            update={
                "training": run_exp.training.model_copy(
                    update={
                        "model_out": run_dir / "model.pth",
                        "history_out": run_dir / "history.parquet",
                    }
                )
            }
        )

        save_config(run_exp, run_dir / "config.yaml")

        result = train(
            f"{exp.name}/run_{i:03d}", run_exp.model, run_exp.training, dataset
        )

        final_loss = _final_loss(result)
        best_loss_val, best_step = _best_loss(result)

        row: dict[str, object] = {"run_id": f"run_{i:03d}"}
        for k in param_keys:
            row[k] = combo.get(k)
        row["final_loss"] = final_loss
        row["best_loss"] = best_loss_val
        row["best_step"] = best_step
        summary_rows.append(row)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = pd.DataFrame(summary_rows)
    summary_path = sweep_dir / "summary.parquet"
    summary.to_parquet(summary_path, index=False)

    best_idx: int = int(summary["best_loss"].idxmin())
    best = summary.iloc[best_idx]

    return {
        "summary_path": str(summary_path),
        "best_run": str(best["run_id"]),
        "best_loss": float(best["best_loss"]),
        "best_step": int(best["best_step"]),
        "n_runs": len(combos),
    }
